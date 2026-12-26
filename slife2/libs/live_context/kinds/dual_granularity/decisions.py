"""The dual-granularity policy's decisions: schemas, parses, recall arithmetic, reports.

The context plugin's judgement for the `dual_granularity` kind lives here, and
none of it does I/O: a reply is parsed into a :class:`Decision`, a decision
becomes a list of turn ids, a list of ids becomes a list of messages.  The
shared transcript text — footnotes, markers, the turn-to-messages builder — is
`slife2.libs.turn.context`; the kind's package is
`slife2.libs.live_context.kinds.dual_granularity`.

Two ideas, and the implementation is deliberately faithful to them because each
one is load-bearing:

**The context is chosen, not accumulated.**  At each turn's first boundary the
agent says what to keep of the turns in hand and what to *recall* from the turn
log, and the turn runs on the two together.  One model call produces the
arguments of `_context_rebuild` — the *decision model*, called through the
helper `__context_rebuild_helper` — and the harness executes that tool with
them.  **The tool is the one check**: a selection it cannot read is a tool
error, which the agent reads and can correct itself.  There is no repair round
in the decision call; its only failure is the model call itself, and a failure
keeps the context in hand.

**The union is what makes "keep this and add that" expressible.**  Kept and
recalled are joined by id and never reconciled: a turn both kept and recalled is
the same turn, so there is no incumbent to defend.  An empty recall is therefore
*harmless* — a union with nothing is the base.  Clearing is only ever the
explicit clear.

**Recall is the coarse half; the screen is the fine half.**  Retrieval remembers
possibly relevant turns the way a person does, and the decision model then
makes a second keep over the complete context — the turns kept in hand and the
recalled turns together, in time order — naming the turns that truly serve the
current work (`SCREEN_REPLY`: only `keep.turn_ids`, an explicit list of the ids
to keep, `[]` for none).  That keep is authoritative: its answer is the context
the turn runs on.

**The live selection is the same decision, one question later.**  `_context_compact`
asks which of the running turn's messages it no longer needs; `parse_live` reads
that answer into the live message ids to drop.  Its message-id scheme, the
annotation the view writes and the schema `_context_compact` advertises belong
to the policy (`MessagesPolicy.compact_schema`), so a compaction is defined in
terms of the ids that policy names.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slife2.helpers.timeutil import BOUND_GRAMMAR, can_place
from slife2.libs.live_context.kinds.dual_granularity.tools import (
    CONTEXT_COMPACT,
    CONTEXT_REBUILD,
    RECALL_SCREEN,
)
from slife2.libs.turn.context import normalise_ids, normalise_mids
from slife2.libs.turn.prompt import render_instruction

#: The directory holding this kind's forced-call instructions.
TEMPLATES = Path(__file__).parent / "templates"


#: The decision model's instruction, **one template per decision**, shipped as
#: templates for the reason the system prompt is: each is text with holes in it,
#: and a template says where they are.  **The template is the forced call's
#: overlay** — the anti-injection guard, the one-call contract and the context
#: figure.  The task, the decision order and every field rule are the schema's,
#: because the model's own call sees the tool and its parameters but never a
#: template.  The guard and the one-call rules are repeated per template on
#: purpose: calibrating one decision's wording must not move the other.
DECISION_TEMPLATES = {
    CONTEXT_REBUILD: "context_rebuild.j2",
    CONTEXT_COMPACT: "context_compact.j2",
    RECALL_SCREEN: "recall_screen.j2",
}


#: The `keep` field both rebuild decisions answer: the first over the turns in
#: hand, the second (the recall screen, `SCREEN_REPLY`) over the complete
#: context — the turns kept in hand plus the recalled ones, in time order.
#: **One schema because the question is one question**, and **only an explicit
#: `turn_ids` list**: no `clear`/`keep` shorthand action, so every answer must
#: name its turns (`[]` keeps none), and a historical `_context_rebuild`
#: `{"keep": {"action": "clear"}, …}` object is not a legal reply that a provider
#: copying an argument shape from history can echo back.
_KEEP: dict[str, Any] = {
    "type": "object",
    "description": "The turns to keep.",
    "additionalProperties": False,
    "required": ["turn_ids"],
    "properties": {
        "turn_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": (
                "The turns to keep, from the turns shown in the conversation — "
                'by the id each turn\'s `[TURN:{"turn_id": …}]` footnote '
                "carries. Name every turn to keep; a turn not named is left "
                "out. The turn running has no turn id and is never named. A "
                "follow-up keeps the turn it continues, even when the input "
                "brings a new word. An empty array keeps none of them. Name "
                "only turns shown; an id not shown is ignored when another "
                "named id is shown, and a non-empty list naming none of the "
                "shown turns is refused. A JSON array of integers — for example "
                '[14, 15] — never a string containing one (`"[14, 15]"` is '
                "refused)."
            ),
        },
    },
}


#: The decision model's tool schema: the two halves of one decision, and the
#: rules that couple them.  **`keep` and `recall` are equally the answer**, and
#: both are required: the context is what the turn keeps of what it has and what
#: it recalls from the log, and an answer to one half is not a context.  `keep`
#: names the turns to keep as an explicit `turn_ids` list (`[]` keeps none) —
#: there is no `clear`/`keep` action word, so every reply has to read the turns
#: it names.  The field's wording is what the model fills, which is why the
#: field rules and the decision order are here; the template is the forced
#: call's overlay, and the model's own call never sees it.
RECALL_REPLY: dict[str, Any] = {
    "type": "object",
    "description": (
        "The context the turn running needs: `keep` names the turns in hand to "
        "keep, and `recall` adds earlier turns from the turn log. A follow-up — "
        "the last message continues a subject some turns in hand carry — names "
        "those turns in `keep.turn_ids`; a mix names only the turns that serve "
        "the work; when every turn serves it, name every turn in hand; a new "
        "subject lists no turns (`[]`) and recalls what it needs, and a "
        "follow-up whose subject is no longer in hand is that case."
    ),
    "additionalProperties": False,
    "required": ["keep", "recall"],
    "properties": {
        "keep": _KEEP,
        "recall": {
            "type": "object",
            "description": (
                "The earlier turns the current work needs and that are not in "
                "hand: questions (`sentences`), words (`query`), a period "
                "(`since`/`until`), and which end survives (`anchor`). An empty "
                "object `{}` says nothing outside is needed. The recall "
                "searches only the turn log outside the turns in hand."
            ),
            "additionalProperties": False,
            "properties": {
                "sentences": {
                    "description": (
                        "What the current work needs from the earlier turns, in "
                        "your own words, one sentence per idea. Read by meaning; "
                        "several sentences are several questions. A follow-up "
                        "whose subject is no longer in hand carries it into the "
                        "sentence."
                    ),
                    "type": "array",
                    "items": {"type": "string"},
                },
                "query": {
                    "description": (
                        "Words the keyword leg should find — names, paths, "
                        "exact strings — for what the current work needs. The "
                        "fallback when no sentence names the subject; without a "
                        "sentence it is also read by meaning. A query with no "
                        "word in it is dropped, and without a sentence that "
                        "drops the recall."
                    ),
                    "type": "string",
                },
                "since": {
                    "description": f"Start of a period. Takes {BOUND_GRAMMAR}.",
                    "type": "string",
                },
                "until": {
                    "description": ('End of a period, in the same grammar as "since".'),
                    "type": "string",
                },
                "anchor": {
                    "type": "string",
                    "description": (
                        "Which end of a period to recall from; omit for the "
                        "newest end. A period recall may truncate as the context "
                        "is bounded, and this chooses which end survives. A "
                        "question recall ignores it: relevance decides which end "
                        "the budget spends from. Alone, it reads the whole log "
                        "from that end."
                    ),
                    "enum": ["newest", "oldest"],
                },
            },
        },
    },
}


#: The recall screen's tool schema: the second keep, answered over the complete
#: context — the turns kept in hand and the recalled turns together, in time
#: order — with **the same `_KEEP` turn-id list** as the first decision, and no
#: `recall` half (the screen's answer is only which turns stay).  **Recall is
#: the coarse half and this is the fine half**: retrieval remembers turns that
#: might be relevant, and the second keep names the turns that truly serve the
#: current work.  That keep is authoritative — its answer is the context the
#: turn runs on, so it names every turn to keep and may leave a first-kept turn
#: out; `[]` keeps none.  **No action word and no `recall` half**: the complete
#: context carries the first decision's own `_context_rebuild` call, and an
#: ids-only reply cannot be copied from it.  The rules are here and not in the
#: template for the live selector schema's reason: the schema is what the model
#: fills, and the model's own call never sees a template.
SCREEN_REPLY: dict[str, Any] = {
    "type": "object",
    "description": (
        "The final keep for the turn running. The conversation above is the "
        "complete context assembled for the turn: the turns kept from the "
        "conversation in hand and earlier turns recalled from the turn log, in "
        "time order. Your answer is the context the turn runs on — name every "
        "turn to keep; a turn not named is left out. Keep only the turns the "
        "current work truly needs — a turn merely about the same project, about "
        "the same files, or topically near is left out."
    ),
    "additionalProperties": False,
    "required": ["keep"],
    "properties": {"keep": _KEEP},
}


#: The two ends a period can be read from.  Anything else is a reply this build
#: does not understand, and an unread reply is one it does not act on.
ANCHORS = ("newest", "oldest")


#: The fields of a recall condition, in the order they are read.
RECALL_KEYS = (
    "query",
    "sentences",
    "since",
    "until",
    "anchor",
)


#: Internal selection spellings for keep-all and keep-none.  The model-facing
#: reply spells neither — it names `turn_ids` (`[]` keeps none) — but the
#: internal selection parser (`_keep`) and the decision log still read them.
KEEP_ALL = "keep"


KEEP_NONE = "clear"


@dataclass(frozen=True)
class _Refused:
    """Why a reply is not the object that was asked for — one sentence, for the model.

    A refusal rather than `None`, because `None` is a *value* in both fields: it
    is what "keep everything" and "recall nothing" parse to.  Collapsing the two
    would make a malformed reply indistinguishable from a decision to do
    nothing, and those want opposite handling — one is asked to correct itself,
    the other is the ordinary case.

    `reason` names the field and the shape it takes, because its reader is the
    agent: the tool's error result carries it, and the agent is the party that
    corrects the call.  A reason it cannot act on would be a failure with no
    next step.
    """

    reason: str


@dataclass(frozen=True)
class Decision:
    """What one decision reply decided.

    `keep` is `None` for all the turns in hand, a list of ids for some of them,
    and an empty list for none.  `recall` is `None` for nothing to add, or a
    condition — see `RECALL_KEYS`.
    """

    keep: list[int] | None = None
    recall: dict[str, str | list[str] | bool | None] | None = None

    @property
    def asks_for_nothing(self) -> bool:
        """Whether this reply leaves the context exactly as it found it.

        The common case by a wide margin, and worth being able to name: the
        caller skips the whole rebuild — the fetch, the re-render, the write —
        rather than re-deriving a list that is already in hand.
        """
        return self.keep is None and self.recall is None


#: What the harness writes as a harness tool pair's result when the arguments
#: could not be assembled.  **The failure is attributed to the tool**, not to
#: the helper that was asking the model: the helper is agent-invisible, and the
#: agent reads the pair the harness wrote under the tool's own name.
ARGUMENT_ASSEMBLY_FAILED = "argument assembly failed: "


def assembly_failure(reason: str, outcome: str) -> str:
    """The harness tool pair's result when its arguments could not be assembled.

    A helper's only failure is its own LLM call failing; the harness then
    writes the tool's pair with `argument assembly failed: <reason>` as its
    result and runs nothing (there are no arguments to execute with).  The
    sentence names the fallback outcome too, so the agent reads what the
    failure left it with (SDD §5.3, Appendix C).
    """
    return f"{ARGUMENT_ASSEMBLY_FAILED}{reason}; {outcome}"


def rebuild_selection(keep: Any, recall: Any = None) -> dict[str, Any]:
    """The internal selection described by `_context_rebuild`'s arguments.

    **One mapping, used by both servers and by anything that checks a decision
    the way the tool does.**  The model-facing schema is `keep` + `recall`; the
    parser and the store speak `context` + `recall`.  `keep` is one object
    holding `turn_ids`, the explicit list of whole-number turn ids to keep
    (`[]` keeps none); a historical `{"action": "clear"}` or
    `{"action": "keep"}` object is not a selection and is refused.  `recall` is
    the condition for the turn log, and `{}` is no recall.  A `keep` without a
    `turn_ids` array of whole numbers, an extra key in `keep`, or a `recall`
    that is not one object is a `ValueError` the tool turns into its error
    result.  Both fields are checked: the context is the kept turns and the
    recalled turns together, so half an answer is refused rather than silently
    treated as no recall.

    **A string under `keep` is a malformed selection** — the model's own
    answer, or a non-object reply wrapped under the field by the transport —
    and is named as one.
    """
    if keep is None:
        raise ValueError(
            "a rebuild needs `keep`: an object holding `turn_ids`, or [] for none"
        )
    if isinstance(keep, str):
        raise ValueError(f"`keep` is not a selection: {keep}")
    if not isinstance(keep, dict):
        raise ValueError("`keep` is one object holding `turn_ids`")
    extra = set(keep) - {"turn_ids"}
    if extra:
        names = ", ".join(
            sorted(json.dumps(name, ensure_ascii=False) for name in extra)
        )
        raise ValueError(f'`keep` holds only "turn_ids", the reply also held {names}')
    turn_ids = keep.get("turn_ids")
    if not isinstance(turn_ids, list):
        raise ValueError(
            "`keep.turn_ids` is a JSON array of whole-number turn ids — "
            "[14, 15] — never a string containing one; [] keeps none"
        )
    if not all(_is_id(turn_id) for turn_id in turn_ids):
        raise ValueError("`turn_ids` is a JSON array of whole numbers")
    selection: dict[str, Any] = {"context": normalise_ids(turn_ids)}
    if recall is None:
        raise ValueError(
            "a rebuild needs `recall`: the query condition, or {} for none"
        )
    if not isinstance(recall, dict):
        raise ValueError("`recall` is one object holding the condition")
    selection["recall"] = dict(recall)
    return selection


def _is_id(value: Any) -> bool:
    """Whether one entry of a `context` list is a turn id.

    **The ints are *coerced* rather than trusted**, which is `normalise_ids`'s
    rule and therefore this function's: a reply is JSON, so `"7"` and `7` are
    the same id written by two encoders, and the model is asked for turn ids —
    the ones it read in a `[TURN:…]` footnote — not for a particular JSON type.

    Two values that look like ids are not:

    * `bool` is a subclass of `int`, and `true` would otherwise become turn 1;
    * a float, because a turn id is a whole count and the same rule
      `slife2.libs.turn.tools.read_timeout` states for a bound applies here:
      `1e999` is valid JSON, arrives as `inf`, and `int(inf)` raises
      `OverflowError` out of a function whose whole contract is that a malformed
      reply is refused rather than raised.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, str):
        try:
            int(value)
        except ValueError:
            return False
        return True
    return False


def _keep(raw: Any) -> list[int] | _Refused | None:
    """The `context` field, as a keep-list.

    Three answers and one refusal: absent or `"keep"` is every turn in hand,
    `"clear"` is none of them, a list of ids is those, and anything else is a
    reply this build does not act on.  `bool` is excluded from the ids on the
    way through, because it is a subclass of `int` and `true` would otherwise
    become turn 1.

    **The filter asks `_is_id` rather than `isinstance(item, int)`**, and that
    was a bug of the silent kind: a model that wrote `["7", "9"]` — JSON of
    whatever the encoder wrote, which is the source `normalise_ids`'s docstring
    names — made *every* id resolve to a refusal, so the parse answered no
    decision and dropped the other half of the reply with it.  A valid `recall` beside the
    keep-list was thrown away and the model's instruction was ignored, with only
    `recall_decision_unparsed` in the log to say so.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw.strip() == KEEP_ALL:
            return None
        if raw.strip() == KEEP_NONE:
            return []
        return _Refused(
            '"context" is a JSON array of turn ids — [14, 15] — or one of '
            '"keep" / "clear"; a string containing an array is refused'
        )
    if isinstance(raw, list):
        if not all(_is_id(item) for item in raw):
            return _Refused(
                '"context" is a JSON array of whole-number turn ids — [14, 15]'
            )
        return normalise_ids(raw)
    return _Refused(
        '"context" is a JSON array of turn ids — [14, 15] — or one of '
        '"keep" / "clear"; a string containing an array is refused'
    )


def _recall(raw: Any) -> dict[str, str | list[str] | bool | None] | _Refused | None:
    """The `recall` field, as one condition.

    **One condition, never several.**  A period and a question are the two halves
    of a single request — "about X, last month" — so they arrive together in one
    object rather than as a list of searches.  The question has two spellings:
    `sentences` are read by meaning (each one a separate question, and one that
    cannot cost a turn an earlier one found), while `query` is the words the
    keyword leg asks for — names, paths, exact strings — and the meaning
    fallback when there is no sentence, which is why a recalled turn may not
    carry them.  There is no separate input: the decision model reads the
    conversation the instruction is appended to.

    A key this build does not know is dropped rather than refused: the reply
    surface is written into the instruction, and a model that added a field of
    its own has still answered the question that was asked.  A *value* of the
    wrong type is different — that is a reply whose condition cannot be read, and
    acting on half of it would be worse than keeping the context.  Each refusal
    names the field, because its reader is the agent the tool error reaches.

    A value of the right type in a grammar this build does not speak is the same
    thing as a wrong type, and refused the same way.  `anchor` has always been
    checked that way; `since` and `until` were not, and were handed to the store
    to raise on (see the note at the check below).
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return _Refused('"recall" is one object holding the condition')
    sentences = raw.get("sentences")
    if sentences is not None:
        if not isinstance(sentences, list) or not all(
            isinstance(sentence, str) for sentence in sentences
        ):
            return _Refused(
                '"recall.sentences" is a list of strings, one sentence per idea'
            )
        sentences = [sentence for sentence in sentences if sentence.strip()]
    for key in RECALL_KEYS:
        if key == "sentences":
            continue
        value = raw.get(key)
        if value is not None and not isinstance(value, str):
            return _Refused(f'"recall.{key}" is a string')
    anchor = raw.get("anchor")
    if anchor is not None and anchor not in ANCHORS:
        return _Refused('"recall.anchor" is "newest" or "oldest"')
    # **A bound the store cannot place is the third kind of unreadable value.**
    # `since` and `until` are checked as *strings* above and for grammar here,
    # because the two are different questions: `2026-13-99` is the right type
    # and in no grammar this build speaks.  Left to the store it would raise
    # `InvalidTimeBound` from inside a query, and the exception would fail the
    # whole turn — the decision model's answer is not a caller the harness can
    # hand a refusal back to.  `slife2.helpers.timeutil.can_place` is the store's own
    # question asked while the answer is still "drop this reply".
    for key in ("since", "until"):
        bound = raw.get(key)
        if bound and not can_place(bound, role=key):
            return _Refused(
                f'"recall.{key}" is not a time I can place — expected {BOUND_GRAMMAR}'
            )
    condition = {key: raw.get(key) for key in RECALL_KEYS}
    # The filtered list, not the raw one: a list of blank sentences is a field
    # present and empty, and the `asked` below has to read it as nothing asked.
    condition["sentences"] = sentences
    # Nothing filled in is the same answer as no `recall` field at all, and it
    # has to be normalised here: a store asked for nothing at all cannot answer,
    # and "asked and given nothing" must not become an error downstream.
    asked = any(value for value in condition.values())
    return condition if asked else None


def _one_object(text: str) -> tuple[dict[str, Any] | None, str]:
    """The one JSON object a reply holds, or why there is none.

    **The outer braces are taken rather than the whole text parsed**, because a
    model that wraps its JSON in a sentence has still written the JSON; `find`
    and `rfind` are what make that tolerant without accepting a reply with two
    objects in it — that span is not one object and is refused.  Both decision
    replies are read here, because both are the same forced tool call: two
    spellings of "is this one object" would be two answers to one question.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None, "the reply is not one JSON object"
    try:
        raw = json.loads(text[start : end + 1])
    except ValueError:
        return None, "the reply is not one JSON object"
    if not isinstance(raw, dict):
        return None, "the reply is not one JSON object"
    return raw, ""


def parse_with_reason(text: str) -> tuple[Decision | None, str]:
    """The decision in the model's reply, and why there is none if there isn't.

    **The reason is for the model, not the log.**  A refusal names the field and
    the shape it takes (`_Refused`), which is what the caller hands back with the
    reply it refused so the model can write the object it was asked for.  `""`
    with a decision, and no decision with a reason — never both, never neither.

    Every malformation is refused, including a top-level key that is neither of
    the two fields — a reply that says something this build does not understand
    is not a reply it should half-obey.
    """
    raw, reason = _one_object(text)
    if raw is None:
        return None, reason
    unknown = set(raw) - {"context", "recall"}
    if unknown:
        names = ", ".join(
            sorted(json.dumps(name, ensure_ascii=False) for name in unknown)
        )
        return (
            None,
            f'only "context" and "recall" are read, and the reply also held {names}',
        )
    keep = _keep(raw.get("context"))
    if isinstance(keep, _Refused):
        return None, keep.reason
    recall = _recall(raw.get("recall"))
    if isinstance(recall, _Refused):
        return None, recall.reason
    return Decision(keep=keep, recall=recall), ""


#: The one task paragraph each decision carries.  **The envelope is shared and
#: the task is not**: `_context_rebuild` chooses turns for the current work,
#: while `_context_compact` edits the running turn's view and its job is to keep
#: that turn from growing past its window.  The paragraph used to be in the
#: template as one text, and the compact read turn-selection rules it could not
#: act on; the field rules stay in each schema.
def decision_instruction(usage: str, tool: str) -> str:
    """What a decision model is told, in that tool's own template.

    **One template per decision.**  The anti-injection guard and the one-call
    rules are repeated in `context_rebuild.j2`, `context_compact.j2` and
    `recall_screen.j2` on purpose: the decisions need different emphases, and a
    shared envelope made a calibration of one move the other.  Each template
    names its own tool and carries its own task; the field rules stay in its
    schema (`RECALL_REPLY` / the selected policy's `compact_schema` /
    `SCREEN_REPLY`).

    **The call is the whole answer.**  The model must not continue the
    conversation's own tool calls or answer in prose; it names the tool and
    nothing else.  An empty object is refused: every required field is answered,
    and the schema names what "nothing changes" looks like for that tool.

    **No input is passed beside the messages.**  A decision runs where the
    turn's own message is already in the list (or, mid-turn, the cut-in the loop
    delivered), so the instruction is the same every time and the decision is
    made from the conversation the call is made over.

    `usage` is the same figure the status bar shows: the last LLM call's size
    against the conversation's window.  A decision that did not know how full
    the context is could not weigh keeping against recalling — or what to give
    up.
    """
    template = DECISION_TEMPLATES.get(tool)
    if template is None:
        raise ValueError(f"no decision template for {tool!r}")
    return render_instruction(TEMPLATES / template, usage=usage)


def parse_live(text: str) -> tuple[list[str] | None, str]:
    """One live selector reply, as the message ids to drop — or why not.

    `[]` is a decision to drop nothing and `None` is no readable decision at
    all: the first is the model saying the turn needs everything, the second is
    an answer asked to correct itself.  An empty object and an absent `compact`
    are both "drop nothing" — the ordinary answer, and the one a model with
    nothing to drop writes.  The text is read by `_one_object`, the same reader
    the rebuild's reply is: the two answers are the same forced call, so they
    are not read to two different standards.

    **An id is the live view's id, not a position.**  The view annotates each
    message with `[MESSAGE:{"id": "12.3"}]` (or `cur.3` for the turn running),
    and the model writes the string back.  Whether an id is in the view the
    caller sent is the caller's to check — this module never sees the list — so
    a well-formed id this build does not know is left for the caller to refuse.
    """
    raw, reason = _one_object(text)
    if raw is None:
        return None, reason
    unknown = set(raw) - {"compact"}
    if unknown:
        names = ", ".join(
            sorted(json.dumps(name, ensure_ascii=False) for name in unknown)
        )
        return None, f'only "compact" is read, and the reply also held {names}'
    drop = raw.get("compact")
    if drop is None:
        return [], ""
    if not isinstance(drop, list):
        return None, 'the "compact" field is not a JSON array of message ids'
    ids: list[str] = []
    for value in drop:
        if not isinstance(value, str) or not value.strip():
            return None, f"the compact list holds {value!r}, which is not a message id"
        ids.append(value.strip())
    return normalise_mids(ids), ""


def parse_screen(text: str) -> tuple[list[int] | None, str]:
    """One recall-screen reply, as the list of turn ids to keep — or why not.

    The reply carries `SCREEN_REPLY`: `keep` is one object holding `turn_ids`,
    a JSON array of turn ids from the complete context shown: every turn to
    keep is named, a turn not named is left out, and `[]` keeps none of them.
    It is read by the same `rebuild_selection` as the first decision's `keep`,
    so an action object (`clear`/`keep`/`ids`) or a `recall` half is refused.
    `(None, reason)` with a reason is a reply this build cannot read.  Whether a
    named id is in the shown context is the caller's to check — this module
    never sees the context — so a well-formed id outside it is left for the
    caller to drop.
    """
    raw, reason = _one_object(text)
    if raw is None:
        return None, reason
    unknown = set(raw) - {"keep"}
    if unknown:
        names = ", ".join(
            sorted(json.dumps(name, ensure_ascii=False) for name in unknown)
        )
        return None, f'only "keep" is read, and the reply also held {names}'
    if "keep" not in raw:
        return None, 'the screen reply has no "keep" field'
    try:
        selection = rebuild_selection(raw.get("keep"), {})
    except ValueError as exc:
        return None, str(exc)
    return selection["context"], ""


def union(base: Sequence[int], recalled: Sequence[int]) -> list[int]:
    """Kept and recalled, joined by id, in time order.

    Sorted and not concatenated: membership is the union and *order* is time,
    because the render order is chronological in every case — that is the
    restore contract and not a choice.  A set rather than a merge, so that a turn
    both kept and recalled appears once without anything having to notice.
    """
    return sorted(set(base) | set(recalled))


def gate(
    ranked: Sequence[tuple[int, float | None]], minimum: float
) -> list[tuple[int, float | None]]:
    """Drop the ranked candidates whose *measured* similarity is below a floor.

    **A candidate with no number is exempt**, and that is the half worth stating:
    a fused score is a function of rank position and carries no magnitude to
    threshold, so a floor can only gate a similarity the store actually
    measured — and a turn found by the keyword leg alone has not been measured
    against anything.  An exact match is a stronger signal than a cosine
    neighbourhood, and "no number" is not evidence against it.
    """
    return [
        (turn_id, similarity)
        for turn_id, similarity in ranked
        if similarity is None or similarity >= minimum
    ]


def fit_budget(
    ranked: Sequence[int], costs: Mapping[int, int], budget: int
) -> list[int]:
    """Spend a token budget down a relevance ranking; answer chronologically.

    **Rank order decides membership**, which is the rule for a query: the axis
    the candidates are ordered by is relevance, so the cut falls at the relevance
    tail.  A candidate too large to fit is *skipped* rather than treated as the
    end of the list — a single enormous turn must not stop the ones after it, or
    one bad row would make a recall useless for the rest of the session.
    """
    kept: list[int] = []
    spent = 0
    for turn_id in ranked:
        cost = costs.get(turn_id, 0)
        if spent + cost > budget:
            continue
        kept.append(turn_id)
        spent += cost
    return sorted(kept)


def fit_window(
    ranked: Sequence[int], costs: Mapping[int, int], budget: int
) -> list[int]:
    """Spend a token budget from the head of a time-ordered list; answer the same.

    **The first candidate that does not fit ends the selection.**  With no query
    the axis is time, so the list is contiguous and the cut has to be too: a
    period read from its end is "the last N days", and skipping a large turn in
    the middle to reach a small one further back would answer a question nobody
    asked.  That is the whole of the difference from `fit_budget`, and it is why
    there are two functions rather than one with a flag.
    """
    kept: list[int] = []
    spent = 0
    for turn_id in ranked:
        cost = costs.get(turn_id, 0)
        if spent + cost > budget:
            break
        kept.append(turn_id)
        spent += cost
    return sorted(kept)


def rebuild_report(
    *,
    keep_in_hand: int,
    in_hand: int,
    recalled_pool: int,
    outside: int,
    final_keep: int,
    rerank: str,
    tokens: str,
    screen: str = "",
    headroom: str = "",
    over_budget: Sequence[int] = (),
) -> str:
    """What `_context_rebuild` answers on success, in one line.

    **Three counts, in the order the decision ran.**  `keep in hand K/M` is
    what the first keep kept of the caller's turns (`M`); `recalled R/O` is how
    many the recall funnel brought in from the log outside the context (`O`),
    before the screen; `final keep F` is how many turns the turn finally runs on
    after the screen (`F` = the final in-hand and recalled turns together).  A
    recall that found one candidate which the screen then dropped reads
    `recalled 1/346 … final keep 0`, where the old line said `recalled 0` and
    could not tell `not found` from `found and rejected`.
    `estimated message tokens ~N (P%)` is `context_usage`'s text for the
    rebuilt list — the sum of its messages, the system prompt among them, not
    the provider's measured request.  **The tool schemas and the wire's own
    overhead are not in it**: the selection changed the conversation, and the
    measured figure that covers the whole request is the last call's
    (`context_usage`, the tool).  The denominators say what there was to choose
    from: `keep in hand 0/5` is a clear where `keep in hand 0` alone reads as
    an empty history, and `recalled 0/90` says the search had 90 turns to draw
    from.

    **A failure is not this line.**  A selection that cannot be applied is the
    tool's error, carrying its reason; the agent reads it where it reads every
    other tool's error and can call again.  The report is only what a rebuild
    that ran produced.

    `rerank` non-empty means the recall ran but lost its cross-encoder; the
    fused order stands, and the note says so.  `screen` non-empty means the
    second keep could not judge; the recalled candidates stand as retrieval
    returned them, and the note says so.  **`headroom` non-empty means the kept
    turns already use the recall's budget**: no recall was run, and the note
    says so, so a recall the decision asked for is not read as one that found
    nothing.  **`over_budget` names the candidates the recall found but the
    budget could not add**: they are listed by id so the agent can `turn_read`
    them instead of never learning they exist.
    """
    rerank_note = f" (rerank {rerank})" if rerank else ""
    screen_note = f" (screen {screen})" if screen else ""
    headroom_note = (
        " (no recall: the kept turns already use the budget)" if headroom else ""
    )
    over_note = (
        f" ({len(over_budget)} over the budget, not recalled: "
        f"{', '.join(str(turn_id) for turn_id in over_budget)}; "
        "read with turn_read)"
        if over_budget
        else ""
    )
    return (
        f"keep in hand {keep_in_hand}/{in_hand}, "
        f"recalled {recalled_pool}/{outside}"
        f"{headroom_note}{rerank_note}{over_note}, "
        f"final keep {final_keep}{screen_note}, "
        f"estimated message tokens ~{tokens}."
    )


#: The two decision tools whose calls stay in a turn's record as pairs.
_DECISION_TOOLS = (CONTEXT_REBUILD, CONTEXT_COMPACT)


def conversation_text(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The conversation's text, without its tool trajectories or reasoning.

    **A one-shot decision reads what was said, not how it was produced.**  The
    system prompt, the person's messages and the model's own answers remain —
    footnotes included, so a keep-list still names the ids it read — while a
    tool call, its result and the assistant's reasoning are the past run's
    trace.  A model that reads them can copy a call or an older argument shape
    instead of deciding, and every past `_context_rebuild` pair leaves with
    them.  The copy never touches the live list or the record.
    """
    kept: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            continue
        if role == "assistant":
            if message.get("tool_calls") and not message.get("content"):
                continue
            if (
                message.get("tool_calls")
                or message.get("thinking")
                or message.get("reasoning")
            ):
                message = {
                    key: value
                    for key, value in message.items()
                    if key not in ("tool_calls", "thinking", "reasoning")
                }
        kept.append(dict(message))
    return kept


def _decision_call(call: Any) -> bool:
    """Whether one wire tool call names a decision tool."""
    function = call.get("function") if isinstance(call, Mapping) else None
    return isinstance(function, Mapping) and function.get("name") in _DECISION_TOOLS


def without_decision_pairs(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """The messages a decision model reads, without past decision pairs.

    **A past decision's pair is not an example.**  Every turn's first boundary
    leaves a `_context_rebuild` call and its report in the conversation, and a
    compaction leaves a `_context_compact` pair; each is a selection in the exact
    shape the one-shot decision model is about to fill, and a model that copies
    one (an empty `keep.turn_ids: []` above all) restates an older decision
    instead of making this one.  The pair stays in the agent's conversation,
    the record and its `[MESSAGE:…]` ids; only the decision call's input drops
    it, call and result together.  A mixed assistant message keeps its other
    calls, and a tool result whose call was dropped goes with it.
    """
    dropped: set[str] = set()
    kept: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            calls = list(message.get("tool_calls") or ())
            gone = {
                call.get("id")
                for call in calls
                if _decision_call(call) and isinstance(call.get("id"), str)
            }
            if gone:
                dropped.update(gone)
                remaining = [call for call in calls if not _decision_call(call)]
                if remaining:
                    message = {**message, "tool_calls": remaining}
                elif message.get("content"):
                    message = {
                        key: value
                        for key, value in message.items()
                        if key != "tool_calls"
                    }
                else:
                    continue
        if message.get("role") == "tool" and message.get("tool_call_id") in dropped:
            continue
        kept.append(dict(message))
    return kept
