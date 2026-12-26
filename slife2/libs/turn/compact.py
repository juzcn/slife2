"""The live view a turn's model sees, and the selection that shrinks it.

**The message-granularity half of the shipped context policy, message ids
included.**  The rules here are pure and are what
`slife2.libs.turn.policy.DualGranularityPolicy` delegates its message-id and
`compact_*` methods to; the two servers and the runtime reach them through the
selected policy, so a different kind can address and compact messages
differently.  Every live id is spelled here and nowhere else: `{turn_id}.{index}`
for a saved turn's message (`turn_message_id`) and `cur.{index}` for one of the
turn running (`live_id`), the `[MESSAGE:{"id": …}]` annotation the view writes,
the ids the view offers, and the schema `_context_compact` advertises
(`live_schema`).  Compaction is defined in terms of those ids, so a policy that
does not annotate them cannot be compacted — a kind that keeps this contract
must keep all of it.

**A compaction never touches the conversation.**  The live list is the record's
source and the store's accounting (`covered`, `turn_ids`, `carried`): a message
removed from it would be a message the next rebuild puts back, and on a failed
turn a tail read from the wrong end.  So a compaction is a *projection* —
:func:`view` builds the list the model is sent, from the list the conversation
holds minus what earlier selections hid.  The record keeps everything, the
turn's saved row is unchanged, and the next rebuild starts from the full list.
**A `_context_rebuild` resets the view**: hiding is per-turn, and a history edit
starts it over (`loop.hidden` is cleared).

**An annotation never goes into a message the model wrote, nor on a turn's
opening.**  The live id is a marginal note on what the model is *reading*: a
tool's result carries it in its content; an assistant message that carries
thinking carries it in its thinking — the reasoning replayed to the model, not
the answer it wrote.  An assistant message's content is what the model said,
and a marker written there is a sentence it never wrote that it copies into
the next answer (a live session showed the `cur.N` chain growing once per
call), so the content of an assistant message is never annotated.  An assistant
message without thinking that asked for tools is still addressable through its
exchange: its id is the one immediately before the first result's, and the
schema states that inference.  **Every person's message is its turn's opening
(or the running turn's), and it is fixed**: hiding a historical turn's opening
while keeping its later messages would leave an answer with no question, drop
the turn's only `[TURN:]` footnote, and — for the earliest kept turn — make the
request start with an assistant message, which the Anthropic wire refuses (its
first non-system message must be `user`).  A historical turn as a whole is
dropped by `_context_rebuild`, which is the turn-granularity half; compaction
only trims what lies between a turn's question and the running turn's opening.
A tool exchange is dropped by naming both members (see :func:`split_exchanges`),
and an exchange with a member the view cannot name is never dropped — its whole
group stays rather than leaving an orphan call or an orphan result behind.

**The selection is the model's; the harness checks it against the view.**  The
selector is asked which live messages this turn no longer needs, over the same
annotated view the model reads — one view and one annotation rule for both, so
an id the model names is an id the selector can name.  The harness checks the
id against the view; a
tool exchange named in part **stays in the view and the rest of the selection
is applied**, because a call without its answer — or an answer without its call
— is a history no provider accepts, and the pair is the unit the model has to
name whole.  An id the view did not offer is refused whole — a tool error for
the model's own call, a report for the automatic one — so the turn continues on
its full view instead of failing the next request.  Being wrong costs a call,
not a turn.

**A selection is read by one parser.**  The model's own `_context_compact` call
writes the same `compact` list the selector writes, so it is read by
`slife2.libs.turn.context.parse_live` and checked here — the shape and the ids
answer to one rule, whichever party wrote the list.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from slife2.libs.turn.context import context_usage, with_note
from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_turn_tokens


class Refusal(Exception):
    """A `_context_compact` call that cannot be applied, in the tool's own words.

    **The sentence is shared; the exception type is the server's.**  The tool
    body's refusal, the unreadable selection and the parser's own refusal are
    one decision — the call is not applied — and both servers raise their own
    tool error with this text, so the wording lives here and the type does not
    leak between plugins.
    """


#: The refusal a `_context_compact` call that names no selection gets.  **One
#: sentence for the two servers that serve the tool** (the agent's and an agent
#: task's): both bodies had their own copy, and it is model-facing text.
NO_SELECTION = (
    "a compaction needs a selection: pass `compact` (the live message ids to "
    "drop, or [] for none). An empty call is not a decision."
)


def unreadable_selection(value: object) -> str:
    """The refusal a selection that is a bare string gets.

    A string under `compact` is a malformed selection — a model that ignored
    the schema, not a list this build can apply; the tool result quotes it
    rather than the parser's "not an array", which loses the value.
    """
    return f"the compaction selection could not be read: {value}"


@dataclass(frozen=True)
class Compacted:
    """What one live compaction did: what it saw, what it dropped, and why not."""

    #: How many messages the selector read.
    seen: int
    #: How many it dropped.
    dropped: int
    #: `""` for a decision, otherwise why there was none — the provider's
    #: failure text (`failure_text`) or the parser's refusal.
    decision: str = ""
    #: Why the selection was refused before it was applied (an unreadable
    #: selection or an id this view did not offer), or `""`.  The selection
    #: could not be carried by the next request as it was written, so nothing
    #: was hidden.
    refused: str = ""
    #: The tool exchanges the selection named only in part, each as the ids that
    #: stayed.  **Pair-local, not selection-local**: a half-named exchange is
    #: kept whole and the other ids the model named are still applied, because
    #: the pair's own decision is the only one the model left unstated.
    held: list[list[str]] = field(default_factory=list)
    #: The view's size after the selection was applied, as `context_usage`
    #: formats it (`"45,231 (25.1%)"`); `""` when the caller did not estimate
    #: it.  **An estimate, and the report's `~` says so**: a compaction hides
    #: messages from the projection, so no model call has measured the list the
    #: next request will carry.
    tokens: str = ""


#: The prefix a message of the turn running carries in its live id.
CURRENT_PREFIX = "cur."


def opening(messages: Sequence[Message]) -> int | None:
    """The index of the message that opened the turn running, or `None`.

    **The last user message, because that is what a turn starts with.**  A
    message that arrives mid-turn is a harness tool pair and never a second user
    message (`slife2.libs.turn.loop`), so the last user message is the current
    turn's opening — the one message a compaction may not hide.
    """
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            return index
    return None


def turn_message_id(turn_id: int, index: int) -> str:
    """The live id of a saved turn's message at *index*: `{turn_id}.{index}`.

    **The one spelling a saved turn's ids have**, used both when the turn joins
    the live list (`address_turn`) and when a rebuild renders it from its row
    (`messages_from_turns`); the two readers of a historical message must
    address it identically.  The index is the message's position in the turn's
    row, so hovering no compaction and re-rendering the turn later keep the id.
    """
    return f"{turn_id}.{index}"


def live_id(messages: Sequence[Message], index: int) -> str:
    """The live view id of the message at *index*, including one not appended yet.

    **One spelling with `view`**: a message carrying a historical id keeps it,
    and a message of the turn running is `cur.{index - opening}`.  Future
    indices — an assistant answer and its tool results are appended as one
    batch after the calls return — count the same way, so an event can name the
    message a compaction will later hide.
    """
    if index < len(messages) and messages[index].mid:
        return messages[index].mid
    at = opening(messages)
    if at is None or index < at:
        return ""
    return f"{CURRENT_PREFIX}{index - at}"


def annotation(mid: str) -> str:
    """The `[MESSAGE:{"id": …}]` note the view writes for one live id."""
    return f'[MESSAGE:{{"id": "{mid}"}}]'


def _has_thinking(message: Message) -> bool:
    """Whether an assistant message carries reasoning the model reads back."""
    return message.role == "assistant" and bool((message.thinking or "").strip())


def _turn_position(mid: str) -> tuple[str, int] | None:
    """`(turn prefix, row index)` of a historical live id, or `None`.

    The running turn's `cur.N` ids are not historical positions, and an empty
    id (system, an unbacked or repaired message) has no turn at all.
    """
    if not mid or mid.startswith(CURRENT_PREFIX):
        return None
    prefix, dot, index = mid.rpartition(".")
    if not dot or not index.isdigit():
        return None
    return prefix, int(index)


def closing_ids(messages: Sequence[Message]) -> set[str]:
    """The live ids of historical turns' closing messages — the last of a turn.

    **Every historical turn ends with an assistant message**, the final reply to
    the turn's question.  It is fixed the way the opening is: a turn kept with
    its question but without its final reply is semantically a turn that never
    answered, and a thinking-carrying closing reply would otherwise be
    addressable and droppable on its own.  The whole turn is `_context_rebuild`'s
    to drop; compaction trims only what lies between the opening and the close.
    """
    last: dict[str, tuple[int, str]] = {}
    for message in messages:
        position = _turn_position(message.mid)
        if position is None:
            continue
        prefix, index = position
        held = last.get(prefix)
        if held is None or index > held[0]:
            last[prefix] = (index, message.mid)
    return {mid for _, mid in last.values()}


def view(
    messages: Sequence[Message],
    hidden: Collection[str],
) -> list[Message]:
    """The list the model is sent: the conversation minus what was hidden.

    **Every addressable message gains its live id here**, like the `[TURN:]`
    footnote a rebuilt turn carries: `{turn_id}.{index}` for a historical
    message (set by `messages_from_turns`), `cur.{index}` for one of the turn
    running, counted from its opening (the opening itself is `cur.0`).  The
    *annotation* — the `[MESSAGE:{"id": …}]` text — goes on what the model is
    reading: a tool's result in its content, and an assistant message's
    thinking when it has thinking.  An assistant message's content is what the
    model said and is never annotated — the model copies a marker written into
    its own words into the next answer; its id is still kept on the view's copy
    for the exchange rule, and an exchange's assistant message without thinking
    is named by the schema's one-before inference.  A user message is never
    annotated either: every user message opens a turn (the running turn's or a
    historical one), and every turn's opening is fixed — hiding a historical
    turn's opening would orphan its answer, lose its `[TURN:]` footnote and
    could make the request start with an assistant message.  A historical
    turn's closing assistant message is fixed the same way (`closing_ids`): a
    turn kept without its final reply is a question that was never answered,
    and its thinking is not annotated for that reason.  **One view for
    both readers**: the selector is sent this same annotated copy, so the
    model's own `_context_compact` call and the automatic selector see the same
    ids and infer the same assistant id.  Nothing is annotated that the view
    does not offer (`selectable`): the system prompt, every turn's opening and
    closing message, and a plain assistant answer carry no annotation, and an
    empty-content tool result gains one like any other — `with_note` writes
    the note alone — so every member of a tool exchange can be named.  Both the
    mid and the note are copies and never reach the record; `hidden` holds the
    same ids, so hiding a message does not renumber the ones around it.
    """
    at = opening(messages)
    hidden_ids = set(hidden)
    closing = closing_ids(messages)
    out: list[Message] = []
    for index, message in enumerate(messages):
        if message.role == "system":
            out.append(message)
            continue
        mid = message.mid or (
            f"{CURRENT_PREFIX}{index - at}" if at is not None and index >= at else ""
        )
        if mid and mid in hidden_ids:
            continue
        if not mid:
            out.append(message)
            continue
        note = annotation(mid)
        if index != at and message.role == "tool":
            out.append(
                replace(message, content=with_note(message.content, note), mid=mid)
            )
            continue
        if index != at and _has_thinking(message) and mid not in closing:
            out.append(
                replace(message, thinking=with_note(message.thinking, note), mid=mid)
            )
            continue
        out.append(replace(message, mid=mid))
    return out


def selectable(view: Sequence[Message], opening_mid: str) -> list[str]:
    """The view's ids a selector may drop: the nameable messages but the opening.

    **A message is a candidate only when it can be named.**  Tool results
    carry an annotation (`view`), and so does an assistant message that carries
    thinking; an assistant message that asked for tools is nameable as its
    exchange's leader whether or not it has thinking (the schema's one-before
    inference).  A plain assistant answer — neither thinking nor tool calls —
    is the model's own words with nothing to annotate it and no exchange to
    reach it, so it is not offered.  **A user message is never offered**: every
    user message opens its turn, and a turn's opening is fixed — hiding a
    historical turn's opening would leave its answer without its question, drop
    the turn's `[TURN:]` footnote, and could put an assistant message first,
    which the Anthropic wire refuses.  **A historical turn's closing assistant
    message is fixed too** (`closing_ids`): keeping a question while dropping
    its final reply is a turn that never answered, and a thinking-carrying
    closing reply would otherwise be offered on its own.  A historical turn as
    a whole is dropped by `_context_rebuild` (the turn-granularity half);
    compaction trims only what lies between the opening and the close.  A
    historical message hidden here is a view edit for this turn only; the
    conversation's durable shape is `_context_rebuild`'s.
    """
    closing = closing_ids(view)
    return [
        message.mid
        for message in view
        if message.mid
        and message.mid != opening_mid
        and message.mid not in closing
        and (
            message.role == "tool"
            or (
                message.role == "assistant"
                and (message.tool_calls or _has_thinking(message))
            )
        )
    ]


def candidates(view: Sequence[Message]) -> list[str]:
    """The ids a rendered view offers, or none when it has no opening.

    **One projection, for both callers**: `projection` asks a selector over
    it, and `TurnRuntime.compact_context` checks a model's own selection
    against it.  A view with no opening has nothing fixed to protect and is not
    a turn's view, so it offers nothing.
    """
    at = opening(view)
    if at is None:
        return []
    return selectable(view, view[at].mid)


def projection(
    messages: Sequence[Message], hidden: Collection[str]
) -> tuple[list[Message], list[str]]:
    """The view a selector reads and the ids it may drop, or two empty lists.

    **The one answer to "what would a compaction be asked about."**  The view is
    what the selector is sent — `view`'s annotated copy, the same one the
    turn's model reads — and the ids are the ones a selection may name
    (`candidates`) — the system prompt and the turn's opening message are the
    fixed two.  Two empty lists mean the turn has no opening, or nothing left
    to drop; both callers read that as "not due" and "nothing to ask".
    """
    at = opening(messages)
    if at is None:
        return [], []
    projected = view(messages, hidden)
    return projected, candidates(projected)


def due(
    messages: Sequence[Message],
    hidden: Collection[str],
    *,
    last_tokens: int,
    prompt_window: int,
    compact_at: float,
    held: bool,
) -> tuple[list[Message], list[str]] | None:
    """The view a due compaction asks over, or `None` when none is due.

    **One rule for the agent, its subagents and an agent task.**  The
    measurement is the last completed call's own, and the fraction is the
    selected policy's `compact_at` of the prompt budget the conversation started
    on.  A turn that began near its ceiling crosses it after one large batch;
    the just-appended batch is not in the measurement yet, and the fraction is
    below the window by enough to cover one.

    **Re-asked whenever the threshold is crossed again.**  A compaction that
    dropped something leaves the pass live, so a turn that grows back over the
    fraction is asked again at the next boundary.  A compaction that kept
    everything or failed is a decision about the whole context and stops the
    automatic pass for the turn (`held`); the model can still call the tool
    itself, and a later successful call resumes the pass.

    The answer is the projection the caller then asks its selector over, so the
    view and the candidate set are built once.
    """
    if compact_at <= 0 or held:
        return None
    if last_tokens < prompt_window * compact_at:
        return None
    projected, candidates = projection(messages, hidden)
    return (projected, candidates) if candidates else None


def unknown_ids(
    selectable: Collection[str],
    ids: Collection[str],
    hidden: Collection[str] = (),
) -> list[str]:
    """The selected ids this view does not offer, in selection order.

    **`selectable` is `selectable()`'s answer** — the annotated messages but the
    opening — and `hidden` is what this turn has already dropped.  Any id outside
    both is a message the model cannot name: the system prompt, the opening
    message, or an id no build wrote.  An id it already hid is not an error: a
    model that repeats a cumulative list is asking for the same view.

    The caller refuses the whole selection rather than applying the part of it
    that resolves, because the rest would be a decision the model did not make
    (`slife2.libs.turn.runtime.compact_context`).
    """
    offered = set(selectable) | set(hidden)
    return [mid for mid in ids if mid not in offered]


def split_exchanges(view: Sequence[Message], ids: Collection[str]) -> list[list[str]]:
    """The tool exchanges the selection named only in part.

    **A pair moves whole or not at all.**  An assistant message with tool_calls
    and every result of those calls are one exchange.  To drop it, the model
    names both members — the assistant message and each result; a selection
    that names one without the others **keeps that exchange whole while the
    rest of the selection is applied**.  The harness does **not** complete a
    half-named exchange: the safe direction is to keep the pair.  The harness
    does **not** accept a member the view cannot name as the other half either:
    an exchange whose assistant or any result carries no live id is never
    droppable, because the view has no id to name that member with and hiding
    the rest would leave an orphan tool call or tool result behind.  The
    returned groups are the ids that stayed; `compact_context` filters them out
    of the drop and records them in `Compacted.held`.
    """
    chosen = set(ids)
    split: list[list[str]] = []
    for index, message in enumerate(view):
        if message.role != "assistant" or not message.tool_calls:
            continue
        calls = {call.id for call in message.tool_calls}
        members = [message]
        for other in view[index + 1 :]:
            if other.role == "assistant":
                break
            if other.role == "tool" and other.tool_call_id in calls:
                members.append(other)
        group = {member.mid for member in members if member.mid}
        named = group & chosen
        if not named:
            continue
        unnameable = any(not member.mid for member in members)
        if unnameable or named != group:
            split.append(sorted(group))
    return split


def _held_note(held: Sequence[Sequence[str]]) -> str:
    """What a partial selection says about the exchange it left whole.

    **Named, not silent.**  The model's call carries the half-named ids, so the
    view it reads afterwards must say which of them stayed — otherwise the
    pair's presence looks like a drop that failed.  One sentence, because the
    pair is a local exception to an answer that still applied.
    """
    if not held:
        return ""
    if len(held) == 1:
        return " A tool exchange was named only in part and stayed in the view."
    return (
        f" {len(held)} tool exchanges were named only in part and stayed in the view."
    )


def live_schema() -> dict[str, Any]:
    """`_context_compact`'s tool schema: the selection's shape and its id rules.

    **The schema is where the model reads the message-id contract** — the
    annotation, which messages are annotated, the one inference for an
    exchange's assistant message without thinking, the fixed two and the
    exchange rule — so it is built here beside the scheme it describes, and the
    selected policy hands it out (`MessagesPolicy.compact_schema`).  The same
    text reaches the model calling the tool itself and the selector's forced
    call, because nothing in the schema differs between the two views: they
    annotate the same messages with the same ids.
    """
    return {
        "type": "object",
        "description": "The live messages this turn's later calls no longer need.",
        "additionalProperties": False,
        "required": ["compact"],
        "properties": {
            "compact": {
                "description": (
                    "The live message ids to drop: the ids the "
                    '`[MESSAGE:{"id": …}]` annotations show, historical or current. '
                    "Name only ids this view offers: the annotated ones — tool "
                    "results, and an assistant message's thinking when it "
                    "carries thinking — and, for a tool exchange, the "
                    "assistant message of the exchange: its id is annotated in "
                    "its thinking when it has thinking, and otherwise it is "
                    "the one immediately before the first result's in the same "
                    "numbering (`cur.N` for the running turn, `<turn_id>.N` "
                    "for an earlier one), the only id to write without an "
                    "annotation. The system prompt, every turn's opening "
                    "message (the person's message that starts the turn) and "
                    "a historical turn's closing assistant message (the turn's "
                    "final reply) are fixed and carry no id; a historical turn "
                    "as a whole is dropped by `_context_rebuild`, not here; "
                    "any other id the view does not offer is refused. A JSON array "
                    "of strings, never a string containing one; `[]` drops "
                    "nothing, and an empty object is not a decision. "
                    "Drop only what is completely irrelevant — a search or report "
                    "the turn has already used is the ordinary candidate. When the "
                    "context is not tight, prefer keeping a message later turns "
                    "might use; when it is filling up, keep only what this turn "
                    "still needs. A tool exchange goes as a whole: to drop one, "
                    "name both the assistant message of a tool exchange and every "
                    "result of its calls; a half-named exchange stays in the view "
                    "and the rest of the selection applies. An id this turn already "
                    "hid asks for the same view."
                ),
                "type": "array",
                "items": {"type": "string"},
            }
        },
    }


def report(result: Compacted, *, recorded: bool = True) -> str:
    """What the tool tells the model, in the transcript and the row.

    **The record is named where there is one.**  An agent server's turn is
    written down, so the model that hid something should know it is still there
    and that the next turn starts from the full conversation.  A task records no
    turn (`slife2.plugins.agent_task.server`), so its report says only what left
    the view — claiming a log it does not have would be a false fact.

    **A half-named exchange is reported beside the drops it did not stop.**  The
    selection applied everything else; a report that said only "Dropped N"
    would leave the pair's survival unexplained.

    **The figure is the view's messages, and estimated.**  `tokens` is the sum
    of the projection left after the selection, formatted like the rebuild's
    answer; the word `estimated` and the `~` are the report's, because no call
    has measured the list the next request carries.  **The tool schemas and the
    wire's overhead are not in it** — a compaction changes the messages, and
    the whole request is what `context_usage` reports.  A caller that did not
    estimate it leaves it silent.
    """
    subject = "turn" if recorded else "task"
    usage = f" Estimated message tokens ~{result.tokens}." if result.tokens else ""
    if result.refused:
        return (
            f"No compaction: {result.refused}. The {subject} continues on its "
            f"full view.{usage}"
        )
    if result.decision:
        return (
            f"No compaction: the selector did not answer ({result.decision}). "
            f"The {subject} continues on the full context.{usage}"
        )
    held = _held_note(result.held)
    if not result.dropped:
        return (
            f"Nothing dropped: the {subject} keeps all {result.seen} messages."
            f"{held}{usage}"
        )
    if not recorded:
        return (
            f"Dropped {result.dropped} message(s) from this task's model context."
            f"{held}{usage}"
        )
    return (
        f"Dropped {result.dropped} message(s) from this turn's model context."
        f"{held} The turn log keeps every one of them, and the next turn starts "
        f"from the full conversation.{usage}"
    )


def view_usage(
    messages: Sequence[Message], hidden: Collection[str], prompt_window: int
) -> str:
    """The projected view's estimated size, as `context_usage` formats it.

    **An estimate over the list the model is sent.**  A compaction hides
    messages from the projection, not from the record, so no call has measured
    the list that follows it; `estimate_turn_tokens` over the projected records
    — the `[MESSAGE:…]` annotations included, because the next request carries
    them — uses the rebuild answer's estimator and formatter on the list this
    turn actually runs on.  The caller marks it `~`, which is the report's and
    the tool's, not this function's.
    """
    shown = view(messages, hidden)
    return context_usage(
        estimate_turn_tokens([message.to_record() for message in shown]),
        prompt_window,
    )[0]


def usage_report(last_tokens: int, prompt_window: int, *, compact_at: float) -> str:
    """What `context_usage` answers: the last measured call, and the threshold
    it will be compacted at.

    **A measurement, not an estimate.**  The figure is the provider's own
    `total_tokens` for the last completed call — the number the status bar shows
    and `compact.due` compares — so the model and the automatic pass read one
    figure.  The rebuild and compaction reports carry estimates because a view
    they just edited has not been measured; this answers the call that did run.

    No threshold is named when there is no window or the automatic pass is off:
    a percentage of a window nobody declared means nothing, and a threshold
    nobody set is not a deadline.
    """
    if last_tokens:
        report = (
            "Last model call: token usage "
            f"{context_usage(last_tokens, prompt_window)[0]}."
        )
    else:
        report = "The last model call reported no token usage."
    if prompt_window > 0 and compact_at > 0:
        report += f" The harness compacts automatically at {compact_at:.0%}."
    return report
