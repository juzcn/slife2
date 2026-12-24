"""What a conversation's context *is* — the decision, as a pure function.

The context plugin's whole judgement lives here, and none of it does I/O: a
reply is parsed into a :class:`Decision`, a decision becomes a list of turn ids,
a list of ids becomes a list of messages.  `slife2.plugins.context.server` is the thin
half around it — the store, the embedder, the model call and the wire — and the
split is `slife2.libs.store.db`'s, for `slife2.libs.store.db`'s reason: the part that can be tested
without a process is the part worth stating on its own.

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
keeps the context in hand.  When the helper's model call fails, the harness
writes the tool's pair with `argument assembly failed: <reason>` as its result
and runs nothing; an answer whose arguments are wrong reaches the tool and is
refused there, as the model's own call is.

**The union is what makes "keep this and add that" expressible.**  Kept and
recalled are joined by id and never reconciled: a turn both kept and recalled is
the same turn, so there is no incumbent to defend.  An empty recall is therefore
*harmless* — a union with nothing is the base — where an overriding selection
would have discarded the context it replaced, so a query that merely failed to
match would empty it and the turn would be answered from the system prompt
alone.  Clearing is only ever the explicit clear.

**Recall is the coarse half; the screen is the fine half.**  Retrieval remembers
possibly relevant turns the way a person does, and the decision model then
makes a second keep over the complete context — the turns kept in hand and the
recalled turns together, in time order — naming the turns that truly serve the
current work (`SCREEN_REPLY`: only `keep.turn_ids`, an explicit list of the ids
to keep, `[]` for none).  That keep is authoritative: its answer is the context
the turn runs on.  The screen takes no action word (`clear`/`keep`) and no
`recall` half: the history's `_context_rebuild` call carries that other shape,
and a screen reply the model could copy from it was echoed back as a clear (or
a lazy keep-all); forcing every answer to name its turn ids removes both.

**The live selection is the same decision, one question later.**  `_context_compact`
asks which of the running turn's messages it no longer needs; `parse_live` reads
that answer into the live message ids to drop, and `LIVE_REPLY` is its schema.
The same call and failure rules apply (`slife2.plugins.context.server`; SDD
§5.3): the harness calls the tool with the selector's raw arguments, and the
tool checks them.  Its answer edits a view, never the history.

**Two annotations, one for a turn that ran and one for the turn running.**
`turn_note` is the `[TURN:{…}]` footnote rebuilt turns carry: it is derived from
a row every time a list is built and never stored.  `turn_prompt_note` is
`[TURN-PROMPT:{…}]`, the clock and the conversation's plan at the start of the
turn about to run: it is added to the user's message when the turn opens and
removed before the turn is saved, so it never reaches the row or the index — a
list rebuilt from the row does not carry it, and the turn a rebuild carries
verbatim does.  The second is the only place a per-turn fact can live without
becoming a fact about the turn for ever — and its payload is a mapping for
exactly that reason: what a turn needs to know can grow without giving the past
a copy of it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from slife2.helpers.clock import now
from slife2.helpers.timeutil import BOUND_GRAMMAR, can_place
from slife2.libs.harness.markers import wrap
from slife2.libs.turn.messages import UnreadableMessage
from slife2.libs.turn.prompt import render_instruction
from slife2.libs.turn.tools import (
    CONTEXT_COMPACT,
    CONTEXT_REBUILD,
    INTERRUPTED,
    RECALL_SCREEN,
)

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

#: The live selector's tool schema: the decision call's `parameters`, so the
#: live message ids are a typed argument rather than a sentence (`RECALL_REPLY`
#: states the same for the decision model).  **The rules are here and not in
#: the instruction** — the ids, the tool-exchange legality, the selection policy
#: and the no-change answer are what the model fills, and the model's own call
#: sees this schema but never a template (SDD §2.3).
LIVE_REPLY: dict[str, Any] = {
    "type": "object",
    "description": "The live messages this turn's later calls no longer need.",
    "additionalProperties": False,
    "required": ["compact"],
    "properties": {
        "compact": {
            "description": (
                "The live message ids to drop: the ids the "
                '`[MESSAGE:{"id": …}]` annotations show, historical or current. '
                "Name only ids this view offers: the annotated ones, and — for "
                "a tool exchange — the assistant message's id, which carries no "
                "annotation of its own. That id is the one immediately before "
                "the first result's in the same numbering (`cur.N` for the "
                "running turn, `<turn_id>.N` for an earlier one); it is the "
                "only id to write without an annotation, and any other id the "
                "view does not offer is refused. A JSON array of "
                "strings, never a string containing one; `[]` drops nothing, "
                "and an empty object is not a decision. "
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
#: template for `LIVE_REPLY`'s reason: the schema is what the model fills, and
#: the model's own call never sees a template.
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

#: The prefix and suffix a turn's footnote is wrapped in, and the marker is what
#: makes the footnote *findable* rather than merely present: a reader looking for
#: one has a string to look for.
#:
#: **The harness's own marker**, beside `slife2.plugins.wechat.server.marker`'s
#: `[Wechat:{…}]` on a turn somebody sent over WeChat.  This envelope holds one
#: thing — the footnote, on the user message a turn opened with.  A trim note
#: saying how many old turns had just been cut would be
#: a second occupant, but the trim is deferred here (SDD §14.2), which leaves
#: this envelope with one occupant — and an envelope with one occupant can say
#: what it holds.  `TURN` is what it holds: the turn this message opened.
#:
#: **A name in capitals, a colon, and the payload hard against it.**  These
#: markers have this shape, so the case is what tells them apart — by convention,
#: and convention is the whole of it: no code reads the case, and they are
#: never compared.  What the capitals are meant to say is where the marker lives.
#: This one is the harness's own annotation, derived every time a message list is
#: built and never stored, while `[Wechat:{…}]`'s name reads as a word because
#: that marker is content — it is in the row, and therefore in what the model
#: remembers.  A model reading the conversation is the reader both are written
#: for.  Nothing goes inside the brackets but the payload, because the payload is
#: the part a model copies out — one more character in it is one more character
#: to copy wrong.  The space that sets a marker off from the text beside it is
#: outside the bracket, and it belongs to whoever joins the two.
TURN_PREFIX = "[TURN:"
#: The per-turn prompt marker: the clock and the plan at the start of the turn
#: the model is about to answer.  **A second capitals marker, and the one that is
#: not derived from a row**: `[TURN:]` is a record of a turn that ran, while this
#: is a prompt for the turn about to run — added to the user's message before the
#: turn, and removed before the turn is saved.  It is therefore never stored and
#: never reconstructed from a row; its readers are the model answering and the
#: decision that reads the live conversation, and the running turn a rebuild
#: carries verbatim is the only place it survives one.  It is never seen by a
#: screen.  **No context figure**: the previous call's is stale before the
#: rebuild, and `_context_rebuild`'s report carries the turn's own estimate.
TURN_PROMPT_PREFIX = "[TURN-PROMPT:"
#: The harness's record of a turn that died, as a message of its own.  **A
#: capitals marker that is a message rather than a footnote**: the failure
#: belongs to the turn, but a footnote is derived from the row and a failure is
#: not a column — so it follows the turn as an assistant message the harness
#: wrote, which is stored, rebuilt, and still there after a restart.
TURN_FAILED_PREFIX = "[TURN-FAILED:"
#: The harness's record of a turn that was cut short — cancelled by its caller,
#: or stopped at the iteration cap.  The same shape and the same reason as
#: `TURN_FAILED_PREFIX`: a message, not a footnote, so the turn still ends with
#: an assistant line and a model reading its history knows why it stopped.
TURN_INTERRUPTED_PREFIX = "[TURN-INTERRUPTED:"
TURN_SUFFIX = "]"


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


def normalise_ids(values: Iterable[Any]) -> list[int]:
    """An id list with duplicates collapsed to their **first** position.

    First and not last, which is the only choice that keeps
    the list's meaning: the order *is* the content, so a later mention of an id
    already in the list is a repeat rather than a correction — nothing in a
    second mention says where in time it belongs.

    **The rule lives here and not in the store**, which has the same need and
    used to carry a byte-identical copy of this: a turn's context is what this
    module decides, and the list the decision produces *is* a context, so the
    two answers to "which ids, in what order" being one answer is the point
    rather than a convenience.  `slife2.libs.store.db` imports it.

    The ints are coerced rather than trusted, because the values arrive from two
    directions that neither type-check the other: a model's reply, which is JSON
    of whatever the encoder wrote, and a list read back out of the store, where
    a stringly `"7"` reaching a `rowid IN (…)` query matches nothing — and the
    failure would be a silently short context rather than an error.  `_is_id` is
    the other half of that rule — what *counts* as one id — and a caller that
    filters a reply before handing it here reads it, so the two cannot disagree
    about what a coerced id is (`_keep` did, and the cost was a whole reply).
    """
    seen: dict[int, None] = {}
    for value in values:
        seen.setdefault(int(value), None)
    return list(seen)


def normalise_mids(values: Iterable[Any]) -> list[str]:
    """A live message id list with duplicates collapsed to their first position.

    The same rule as `normalise_ids`, for the ids the live view carries
    (`{turn_id}.{index}` and `cur.{index}`): those are strings, not row ids, so
    the coercion is `str` rather than `int`.  The two live beside each other
    because they are one convention — first mention wins, order is the content —
    and the only difference is the id space the two selections address.
    """
    seen: dict[str, None] = {}
    for value in values:
        seen.setdefault(str(value), None)
    return list(seen)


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
    schema (`RECALL_REPLY` / `LIVE_REPLY` / `SCREEN_REPLY`).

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
    return render_instruction(template, usage=usage)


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


def _format_moment(value: str) -> str:
    """An ISO timestamp as `YYYY-MM-DD HH:MM`; anything else, unchanged.

    Truncated to the minute because the footnote is read by a model deciding
    whether a turn is the one it wants, and seconds are noise at that decision.

    **A stamp that will not parse comes back as it was written**, not as `""`.
    The two are different claims — an empty field says "there is no time here",
    and the raw text says what the column actually holds, which is the answer
    somebody looking at a hand-edited or restored file needs.  It is safe to
    pass on because the footnote is a `json.dumps` of its payload: whatever the
    stamp turns out to be, it is escaped before a model ever reads it.
    """
    if not value:
        return ""
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    return moment.strftime("%Y-%m-%d %H:%M")


def turn_footnote(
    turn_id: int,
    created_at: str,
    completed_at: str | None,
    channel: str = "",
) -> str:
    """The footnote's *payload* — the part of it that is not the envelope.

    The same string the model reads inside `[TURN:{…}]`, and it is one function
    `turn_note` calls rather than a copy, because the two readers must not
    disagree: a window showing a turn's id beside a message is showing the id a
    keep-list will be written with, and a second spelling of it would be a
    second thing to get wrong.

    `channel` is where the turn came from — `tui` for a window, and the key of a
    worker for a turn one of the agent's own subagents ran.  It is in the
    footnote because an id alone does not say whose turn it is, and the model
    reading a conversation is exactly the reader that cannot tell: two turns
    addressed the same way and answered by different parties look identical
    without it.

    The end collapses to a time when it shares the begin's day, which is the
    ordinary case and the one where repeating the date costs a token to say
    nothing.
    """
    begin = _format_moment(created_at)
    end = _format_moment(completed_at or "")
    day = begin[:10]
    if day and end.startswith(day):
        end = end[11:]
    payload: dict[str, Any] = {"turn_id": int(turn_id)}
    if channel:
        payload["channel"] = channel
    if begin:
        payload["begin"] = begin
    if end:
        payload["end"] = end
    return json.dumps(payload, ensure_ascii=False)


def context_usage(tokens: int, window: int) -> tuple[str, float]:
    """The status bar's context figure, as text and as a percentage.

    **One formatter, because the bar, the selector and the rebuild's answer read
    the same number.**  The TUI's status bar, the live selector's instruction and
    `_context_rebuild`'s report all answer "how full is this conversation", and
    two `f"{tokens:,} ({used:.1f}%)"` spellings would be two chances to round
    differently.  `(text, percentage)` because the bar colours the figure by the
    percentage and the report only prints it.

    A model with no declared window answers the count alone: a percentage of a
    window nobody declared is a number that means nothing (`StatusBar` says the
    same in its own branch).  `""` for zero tokens and no window: there is no
    figure to show.
    """
    if window > 0:
        used = tokens / window * 100
        return f"{tokens:,} ({used:.1f}%)", used
    return (f"{tokens:,}" if tokens else ""), 0.0


def turn_prompt_note(facts: Mapping[str, Any]) -> str:
    """The prompt a turn opens with, built from the facts its caller has.

    **A prompt for the turn about to run, not a record of one.**  It is added to
    the user's message when the turn opens — after the message is appended and
    before the turn's first model call — and removed before the turn is saved,
    so it never enters the row or the index; a list rebuilt from the row does
    not carry it, while the running turn a rebuild carries verbatim does.  The
    `[TURN:]` footnote is what a later reader sees.

    `facts` is the whole payload, and a mapping rather than a fixed argument
    list because this is where a per-turn fact belongs as it appears: today
    `now` and `plan`, tomorrow whatever the turn needs and no later turn
    should remember.  The caller omits what it does not know; a missing key is
    silence, not a zero.
    """
    return wrap(TURN_PROMPT_PREFIX, facts)


def turn_prompt_lead(
    plan: Sequence[Mapping[str, Any]] = (),
) -> str:
    """The `[TURN-PROMPT:{…}]` lead a turn opens with.

    **Two facts, one rule.**  The clock is sampled where the turn starts.  The
    context figure is **not** here: the last measured call is the previous
    turn's, and a rebuild can change the list before this turn's first call, so
    a figure drawn here would describe a context the turn does not run on.  The
    turn's own estimate comes from `_context_rebuild`'s report instead, which is
    computed after the rebuild (`rebuild_report`).

    **The plan is replayed here because a rebuild cannot decide about it.**  It
    is the model's current list (`slife2.libs.turn.plan`), read from the
    conversation's own file before every turn; the rebuild chooses *turns*, and
    a plan kept only as a turn could be dropped.  It rides the same marker for
    the marker's own reason — it is a fact for the turn about to run, not a
    record of it — and because it changes often enough that putting it in the
    system prompt would invalidate the cached prefix on every update.  An empty
    plan is omitted, like every fact the caller does not have.

    The two servers that run turns built this block each; it is here because
    what a turn is told at its start is prompt content, and this module already
    owns the marker's vocabulary.
    """
    facts: dict[str, Any] = {"now": now()}
    if plan:
        facts["plan"] = [dict(item) for item in plan]
    return turn_prompt_note(facts)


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


def turn_note(
    turn_id: int,
    created_at: str,
    completed_at: str | None,
    channel: str = "",
) -> str:
    """The footnote a rebuilt turn carries, naming its id, its channel and span.

    **This is how a turn id reaches the model at all**, and therefore how a
    keep-list is expressible: the ids a model writes back are the ids it read
    here.  It is added when a message list is *built* and never stored — the turn
    row holds the user's own words — so a footnote can never be persisted twice
    or drift from the row it describes.  `turn_footnote` is the same footnote
    without the marker, for the reader that is a screen.
    """
    return wrap(TURN_PREFIX, turn_footnote(turn_id, created_at, completed_at, channel))


def failure_text(failure: BaseException) -> str:
    """One failure, in the words every reader of it shares.

    **One spelling for the three places a failure is written down.**  The
    operator's `turn_done` line says what a turn died of, the `[TURN-FAILED:…]`
    message the turn ends with tells the model the same thing, and a context
    decision's answer names why it did not happen — so a second spelling would
    let the log, the conversation and the report describe one failure three
    ways, and no reader could tell which is the account.

    **The detail is the point.**  The type alone is the same line for a dead
    endpoint, a 400 and a timeout; the exception's own message names which.
    """
    return f"{type(failure).__name__}: {failure}"


def turn_failed_note(error: str) -> str:
    """The message a turn ends with when it could not go on, and why.

    **An assistant message the harness wrote, and the marker is what says so.**
    Capitals are the harness's (`[TURN:…]`, `[DUMP:…]`), so a model reading its
    own history does not take this for something it said; `by` names the side
    that failed, because a tool's failure is never this — it is text in the
    result the model was given, and the turn carries on.  What reaches here is
    the turn itself stopping, which is the harness's to report.

    **A message rather than a footnote**, and the difference is a design one:
    the turn's own `[TURN:…]` footnote is derived from its row, and a failure is
    not a column — so it rides its own message, which is stored, rebuilt, and
    still there after a restart.  `turn_failed_error` is the screen's reader.
    """
    return wrap(TURN_FAILED_PREFIX, {"by": "harness", "error": error})


def _marker_field(content: Any, prefix: str, field: str) -> str | None:
    """One string field of a harness marker message, or `None`.

    The shared reader for the two turn-ending notes: a content that is not a
    string, is not that marker, is torn, or holds no string under `field` is
    None — a message of any other shape is somebody else's.
    """
    if not isinstance(content, str) or not content.startswith(prefix):
        return None
    payload = content[len(prefix) :]
    if not payload.endswith(TURN_SUFFIX):
        return None
    try:
        found = json.loads(payload[: -len(TURN_SUFFIX)])
    except json.JSONDecodeError:
        return None
    value = found.get(field) if isinstance(found, dict) else None
    return value if isinstance(value, str) else None


def turn_failed_error(content: Any) -> str | None:
    """The error a `[TURN-FAILED:…]` message carries, or `None`.

    The reader a screen uses to draw the failure as the harness's line rather
    than as an answer — the same payload, one spelling.
    """
    return _marker_field(content, TURN_FAILED_PREFIX, "error")


def turn_interrupted_note(reason: str, *, by: str = "caller") -> str:
    """The message a turn ends with when it was cut short before its answer.

    **Every turn ends with an assistant message.**  A model's answer is its own
    ending; a failure is `turn_failed_note`; a cancellation or the iteration
    cap is this one, so the record never ends on `user` or `tool` and the model
    reads why the turn stopped rather than an unanswered question.  The
    capitals keep it in the harness's voice (`turn_failed_note`'s rule), and
    `by` names who stopped it: `caller` for a cancellation, `harness` for the
    cap or another interruption of the turn itself.  `reason` is the stable
    word the `turn_done` log line uses (`cancelled`, `max_iterations`).
    """
    return wrap(TURN_INTERRUPTED_PREFIX, {"by": by, "reason": reason})


def turn_interrupted_reason(content: Any) -> str | None:
    """The reason a `[TURN-INTERRUPTED:…]` message carries, or `None`.

    The screen's reader, beside `turn_failed_error`: a restored turn that was
    cut short is the harness's line, not an answer the model gave.
    """
    return _marker_field(content, TURN_INTERRUPTED_PREFIX, "reason")


def with_note(content: Any, note: str) -> Any:
    """A message's content with the footnote appended.

    Two shapes, because content is a string or a list of parts: text is appended
    to text, and a part-list gains a text part.  Appending to a list would be a
    type error and replacing it would drop an attachment's note, which is the one
    thing the stored turn still says about what was attached.

    Public because there are two places a message gains its footnote and they
    have to agree to the character: this module, when a list is *built*, and the
    agent server, on the turn it has just run and saved (`annotate_turn`).  The
    second is why it is a function rather than three lines inline — a rebuilt
    turn and the same turn in memory differ by a prompt-cache miss when their
    footnotes are not byte-identical.
    """
    if isinstance(content, str):
        # **The person's text is not trimmed, and only the empty case is.**
        # `f"{content} {note}".strip()` stripped the *whole* string, so the
        # one thing it could ever reach was the message's own leading
        # whitespace: a turn that opened with an indented block or a blank line
        # was stored as it was written and read back by the model with that
        # whitespace gone — the row in the transcript and the message in the
        # request were not the same message.
        return f"{content} {note}" if content.strip() else note
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return note


def with_lead(content: Any, note: str) -> Any:
    """A message's content with a leading note — the inverse of `without_lead`.

    Two shapes for `with_note`'s reason, and one rule of its own: the note is
    joined by a single space that `without_lead` takes back, so the person's own
    leading whitespace survives the round trip.  A prefix rather than a suffix
    because the turn's prompt is read before the user's words, while the
    `[TURN:]` footnote is a record read after them.
    """
    if isinstance(content, str):
        return f"{note} {content}" if content.strip() else note
    if isinstance(content, list):
        return [{"type": "text", "text": note}, *content]
    return note


def without_lead(content: Any, note: str) -> Any:
    """`with_lead`'s inverse, and the reason it is a pair rather than a strip.

    **Exactly the note and its one joining space**, not `lstrip`: the person's
    text is not trimmed (`with_note`'s rule), and `markers.strip` is a display
    function that strips the whitespace after a marker.  A content that does not
    start with the note is returned unchanged — a turn may have been folded or
    repaired before this ran, and removing something that is not there is the
    one way this could eat a message.
    """
    if isinstance(content, str):
        if content == note:
            return ""
        lead = f"{note} "
        return content[len(lead) :] if content.startswith(lead) else content
    if isinstance(content, list):
        if not content:
            return content
        first = content[0]
        if not isinstance(first, dict) or first.get("type") != "text":
            return content
        text = first.get("text")
        if not isinstance(text, str):
            return content
        if text == note:
            return content[1:]
        # **A lead that was merged into the first part is still the lead.**  A
        # string content becomes the person's text joined to the note, and a
        # mid-turn `attach_image` turns that string into parts — so the first
        # part is `"<note> <prompt>"`, not the note alone.  Requiring an exact
        # match left the marker in the row, the index and every rebuild, which
        # is the one place SDD §5.5 says it never reaches.
        joined = f"{note} "
        if not text.startswith(joined):
            return content
        rest = text[len(joined) :]
        if not rest:
            return content[1:]
        trimmed = dict(first)
        trimmed["text"] = rest
        return [trimmed, *content[1:]]
    return content


def messages_from_turns(
    turns: Sequence[Mapping[str, Any]], *, head: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """The **one** turn→messages builder, shared by restore and the rebuild.

    Shared and not written twice, because a restored turn and a rebuilt one have
    to render identically: they are the same conversation seen at two moments,
    and two builders is how a footnote drifts from what the keep-list addresses.

    `head` is the caller's system message, kept as the first element and never
    re-rendered — the prompt is a property of the conversation, and re-rendering
    it would be this module deciding something it was not asked about.

    Each turn contributes a footnote-carrying copy of its first message followed
    by the rest of the row verbatim, and every message carries its **live id**
    (`_mid`) — `{turn_id}.{index}` — so the view can annotate it the way the
    `[TURN:]` footnote annotates the turn.  **The first message is copied and not
    mutated**, because the row a caller handed in is the row as stored: a builder
    that wrote a footnote into it would corrupt the very thing it is reading, and
    the second turn of a rebuild would carry two.
    """
    built: list[dict[str, Any]] = [dict(head)] if head else []
    for turn in turns:
        messages = list(turn.get("messages") or [])
        if not messages:
            continue
        turn_id = int(turn.get("turn_id") or 0)
        note = turn_note(
            turn_id,
            str(turn.get("created_at") or ""),
            turn.get("completed_at"),
            str(turn.get("channel") or ""),
        )
        first = dict(messages[0])
        first["_mid"] = f"{turn_id}.0"
        if note:
            first["content"] = with_note(first.get("content"), note)
        built.append(first)
        for index, message in enumerate(messages[1:], start=1):
            carried = dict(message)
            carried["_mid"] = f"{turn_id}.{index}"
            built.append(carried)
    return built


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


def consistent(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Repair orphaned tool calls, so the list is one a provider will accept.

    **The one history state every provider rejects** is an assistant message
    whose tool calls are only partly answered, and a rebuild is a place it can
    appear from nothing: a selection is a subset of turns, and a subset's last
    turn is only well formed by accident.  The repair is idempotent — running it
    on a list that is already correct changes nothing — which is what makes it
    safe to run unconditionally here rather than only where a problem is
    suspected.

    The placeholder is `INTERRUPTED`, and it has two producers: this function,
    and the loop completing a batch an interruption cut short
    (`slife2.libs.turn.loop`, which keeps the batch rather than dropping it).  They
    share the one constant because both write the same sentence into a
    conversation, and a model reading one must not see two descriptions of one
    interruption.

    **The one invariant deliberately absent** is a history ending on `user` or
    `tool` getting a closing assistant line.  A new turn closes itself
    (`turn_interrupted_note`), but a row written before that rule may still end
    on `user` or `tool`, and a rebuilt list is handed straight to a loop that
    appends the user's message to it before anything is sent, so a closing line
    would be an assistant turn the user's message interrupts.

    **A result answers the call before it, and no other.**  The scan keeps the
    latest unanswered call per id, and a tool result closes that one: one result
    cannot answer two calls that share an id, and a duplicate id repeated across
    turns is repaired rather than silently covered.  Walking the list once also
    keeps a result from answering a call that appears *after* it — the old
    collect-all-ids-first walk did both badly, leaving the later turn's missing
    answer unrepaired, the exact state this function exists to fix.  Duplicate
    ids are not this build's writing (an id is one response's, and nothing
    checks uniqueness across turns), but a rebuild is handed stored rows it did
    not write.

    **A call that is not an object is damage, and it fails here.**  The store
    refuses a row that carries one
    (`slife2.libs.store.db._readable_message`), so a live list that does is a
    writer this build did not make; skipping it left the call unanswered and the
    provider then rejected the history further from the cause.
    `UnreadableMessage` names it instead.
    """
    # **A result answers the call nearest before it, and no other.**  The id
    # alone is not enough: a rebuilt row from another build can repeat one id
    # across turns, and a single result after two such calls used to answer
    # both — leaving the first call unanswered, the state this function exists
    # to repair.  The latest open call per id is what a result closes.
    answered: set[tuple[int, int]] = set()
    open_calls: dict[str, tuple[int, int]] = {}
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            closed = open_calls.pop(call_id, None) if call_id else None
            if closed is not None:
                answered.add(closed)
            continue
        if role != "assistant":
            continue
        for position, call in enumerate(message.get("tool_calls") or []):
            if not isinstance(call, Mapping):
                raise UnreadableMessage(
                    "an assistant message carries a tool_calls entry that is "
                    "not an object; the history is damaged"
                )
            call_id = str(call.get("id") or "")
            if call_id:
                open_calls[call_id] = (index, position)
    repaired: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        repaired.append(dict(message))
        if message.get("role") != "assistant":
            continue
        for position, call in enumerate(message.get("tool_calls") or []):
            if not isinstance(call, Mapping):
                raise UnreadableMessage(
                    "an assistant message carries a tool_calls entry that is "
                    "not an object; the history is damaged"
                )
            call_id = str(call.get("id") or "")
            if not call_id or (index, position) in answered:
                continue
            repaired.append(
                {
                    "role": "tool",
                    "content": INTERRUPTED,
                    "tool_call_id": call_id,
                }
            )
    return repaired
