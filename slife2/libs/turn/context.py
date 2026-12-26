"""The conversation text a context policy is rendered on: markers, footnotes and prompts.

What a conversation looks like once it is written down for a model — the
`[TURN:{…}]` footnote a turn opens with, the `[TURN-PROMPT:{…}]` lead the turn
about to run carries, the `[TURN-FAILED:…]` / `[TURN-INTERRUPTED:…]` closing
lines, the one formatter for a context figure and the one turn-to-messages
builder — plus the id-list rule every selection shares (`normalise_ids`,
`normalise_mids`).

**None of this is one policy's contract.**  Every `messages.live_context` kind
addresses the same stored turns and annotates the same transcript, so the text
lives here and the decisions about what to keep live in the kind's own package
(`slife2.libs.live_context`).  The parsing, the recall arithmetic and the report
of the shipped kind are `slife2.libs.live_context.kinds.dual_granularity.decisions`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

from slife2.helpers.clock import now
from slife2.libs.harness.markers import wrap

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


#: The harness's record of a turn that was cut short — cancelled by its caller
#: or stopped by the harness.  The same shape and the same reason as
#: `TURN_FAILED_PREFIX`: a message, not a footnote, so the turn still ends with
#: an assistant line and a model reading its history knows why it stopped.
TURN_INTERRUPTED_PREFIX = "[TURN-INTERRUPTED:"


TURN_SUFFIX = "]"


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
    ending; a failure is `turn_failed_note`; a cancellation or another
    interruption is this one, so the record never ends on `user` or `tool` and
    the model reads why the turn stopped rather than an unanswered question.
    The capitals keep it in the harness's voice (`turn_failed_note`'s rule), and
    `by` names who stopped it: `caller` for a cancellation, `harness` for
    another interruption of the turn itself.  `reason` is the stable word the
    `turn_done` log line uses (`cancelled`).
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
    turns: Sequence[Mapping[str, Any]],
    *,
    head: Mapping[str, Any] | None = None,
    message_id: Callable[[int, int], str] | None = None,
) -> list[dict[str, Any]]:
    """The **one** turn→messages builder, shared by restore and the rebuild.

    Shared and not written twice, because a restored turn and a rebuilt one have
    to render identically: they are the same conversation seen at two moments,
    and two builders is how a footnote drifts from what the keep-list addresses.

    `head` is the caller's system message, kept as the first element and never
    re-rendered — the prompt is a property of the conversation, and re-rendering
    it would be this module deciding something it was not asked about.

    Each turn contributes a footnote-carrying copy of its first message followed
    by the rest of the row verbatim.  `message_id` is the selected policy's
    live-id scheme (`MessagesPolicy.turn_message_id`): when it is handed in,
    every message carries its **live id** (`_mid`) as `message_id(turn_id,
    index)` — `{turn_id}.{index}` for the shipped kind — so the view can
    annotate it the way the `[TURN:]` footnote annotates the turn.  It is the
    policy's and not spelled here, because the ids a rebuild derives and the ids
    a live turn's own messages get must be one scheme; a caller with no view to
    annotate (the recall screen) passes none.  **The first message is copied and
    not mutated**, because the row a caller handed in is the row as stored: a
    builder that wrote a footnote into it would corrupt the very thing it is
    reading, and the second turn of a rebuild would carry two.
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
        if message_id is not None:
            first["_mid"] = message_id(turn_id, 0)
        if note:
            first["content"] = with_note(first.get("content"), note)
        built.append(first)
        for index, message in enumerate(messages[1:], start=1):
            carried = dict(message)
            if message_id is not None:
                carried["_mid"] = message_id(turn_id, index)
            built.append(carried)
    return built
