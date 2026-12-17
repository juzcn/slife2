"""The turn event vocabulary, and its encoding onto the MCP progress channel.

One vocabulary, three consumers: the loop emits these, the agent server encodes
them into `notifications/progress`, and the TUI decodes them back.  Keeping the
encode and decode halves in one module is what lets a single round-trip test
stand in for the whole contract.

Why a tagged union rather than a method per event
-------------------------------------------------
A method-per-event handler would need eight methods (`on_text_chunk`,
`on_tool_call`, `on_tool_approval`, ...).  The cost shows up the moment a ninth
event is added: every observer in the codebase — the TUI, the tests, the
recorder — has to grow a method, whether or not it cares about the new event.
Here, adding a variant is one dataclass and one `case` in `decode`; observers
that do not match on it keep working untouched.

The price is that observers pattern-match (`case TextDelta():`) rather than
implement a named method, which is slightly more verbose at the call site.  That
is the trade, and it is worth it at three observers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, assert_never

from slife2.libs.turn.messages import Usage

logger = logging.getLogger(__name__)

#: How much of a tool result travels in a progress notification.  The model
#: still receives the full result — this caps only what is *displayed*, and the
#: expanded tool panel scrolls what it is given.  Thirty-two thousand characters
#: is a few hundred terminal lines: enough to read a tool's answer through,
#: while a tool returning 100 KB is not duplicated into the notification stream
#: and held by every panel.  What does not fit is named by the count beside the
#: result (`tui/widgets.py`), so a cut is never mistaken for the whole.
PREVIEW_CHARS = 32000


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    """Truncate `text` for display, marking that it was truncated.

    The ellipsis is ASCII on purpose: this string reaches a Windows console via
    the server's log, and U+2026 is not representable in every codepage.
    """
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


@dataclass(frozen=True)
class ToolsCounted:
    """The model's tool list against the catalogue it was chosen from.

    **Two numbers because they answer two questions.**  `loaded` is the hub's
    loaded set — the rows the next request carries — and `total` is every row
    the catalogue holds, skills and CLI entries included and the rows of a
    server that is down among them.  A display that showed only `total` could
    not say what on-demand loading is doing; one that showed only `loaded` would
    hide how much there is to find.

    **Emitted before every model call, not once per turn**, because that is when
    the list is asked for.  The hub's answer is as fresh as that ask and no
    fresher — there is no timer behind it, deliberately (`slife2.plugins.toolhub.server`:
    freshness is "the next ask tries again").  So an unchanged count arrives
    again with each call; a display overwrites its own numbers and the wire cost
    is two integers per call.
    """

    total: int
    loaded: int


@dataclass(frozen=True)
class UsageReported:
    """The size one model call left the conversation at, reported as it ends.

    **One per model call, not one per turn.**  A turn that calls a tool makes
    several model calls and the conversation grows with each; a display that
    waited for `TurnFinished` held the previous turn's figure for the whole of a
    long loop.  `last_usage` is the quantity `TurnFinished.last_usage` carries —
    the call's own usage, which is what a "how full is the context" fraction is
    a fraction of — and the turn's end reports it once more, so a dropped
    notification cannot strand the bar on a stale number.
    """

    last_usage: Usage


@dataclass(frozen=True)
class ContextRebuilt:
    """A rebuild changed the durable live context, or cleared a compaction's view.

    **One event for both changes**, because a rebuild starts the turn's
    projection over even when the selection is what was already in hand: the
    view a compaction hid becomes whole again, and a display tracking the model's
    view has to redraw the history either way.  `turn_ids` is the live context
    the conversation now runs on, oldest first; the history rows themselves are
    read from `transcript` rather than carried on every notification.
    """

    turn_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class ViewCompacted:
    """A compaction hid messages from the running turn's view.

    **The whole hidden set, not a delta.**  A display that missed an event
    still converges from the next one, and `set` semantics is what the server's
    `hidden` is: ids are live ids (`{turn_id}.{index}` or `cur.{index}`), and a
    rebuild or a new turn clears them all.
    """

    hidden: tuple[str, ...] = ()


@dataclass(frozen=True)
class TextDelta:
    """A piece of the assistant's visible answer."""

    text: str


@dataclass(frozen=True)
class ThinkingDelta:
    """A piece of the model's reasoning.

    Carried separately from `TextDelta` because it is shown separately — folded
    away unless asked for — and because a model that reasons natively produces
    a great deal of it that nobody reads.
    """

    text: str


@dataclass(frozen=True)
class ToolCallStarted:
    """The model asked for a tool and the loop is about to run it."""

    call_id: str
    name: str
    #: What it was asked with.  Carried so the transcript can say *what* was
    #: read or computed rather than only which tool ran — "calc(e=6*7)" is a
    #: sentence; "calc" is a word.
    arguments: dict[str, Any] = field(default_factory=dict)
    #: Which model call of this turn asked for it (1-based), and the cap that
    #: turn is running under — `0` for no cap, the same spelling
    #: `max_iterations` uses everywhere else.  They are carried on the call
    #: rather than on an event of their own because a tool call is the only
    #: thing that marks an iteration, so this is where somebody watching a long
    #: turn sees it advancing.
    #:
    #: `iteration` of 0 is **"nobody said" rather than an iteration**: a rebuilt
    #: transcript has no iteration numbers to draw, so the counter is left off
    #: rather than drawn as `(0)`.
    iteration: int = 0
    max_iterations: int = 0
    #: The live id of the assistant message carrying this call (`cur.N` for
    #: the running turn), so a display can tie the call's panel to the message
    #: a compaction hides.  Empty for a message nobody can address.
    mid: str = ""


@dataclass(frozen=True)
class ToolApprovalRequested:
    """A tool call is waiting for somebody to confirm it.

    The model asked to be checked (`_approve`), and this is the request on its
    way to whoever is watching — the caller's approval callback emits it and
    then waits.  **The answer
    does not travel back on this stream**: it arrives as a *call* (`answer_
    approval`) on whatever is watching, because a turn's progress channel runs
    one way and a prompt that could only be answered by a reply to a
    notification would be a prompt nothing could answer.

    It is emitted only where somebody can be asked.  A caller with nobody to ask
    never sees one, and the call simply runs — so a display that shows this event
    and waits is a display that was promised an answer.
    """

    call_id: str
    name: str
    #: What is being asked about, carried here rather than read back off the
    #: tool panel: the panel is drawn *after* the answer (a refused call mounts
    #: nothing), so the prompt is the only place a reader can see what it is
    #: they are being asked to allow.
    arguments: dict[str, Any] = field(default_factory=dict)
    #: **The answer's key, and not the provider's call id.**  A provider's ids
    #: are unique only within one response, so a delayed answer naming an id a
    #: later call reused would decide a question its person never saw.  This
    #: token is minted per request, the answer presents it, and the waiting
    #: table is keyed by it.
    request_id: str = ""


@dataclass(frozen=True)
class ApprovalDelegated:
    """A tool call is waiting for another post's decision.

    **The turn is parked, and nobody here can answer.**  The line tells the
    window which post was asked, for which call, and its class; the verdict
    arrives as the call's own result, so there is no answer to this event.
    """

    call_id: str
    name: str
    post: str
    action_class: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SurfaceRequested:
    """A tool produced a blocking surface, and a window must show it.

    The surface itself is opaque to this module: `kind`, `lifecycle`, and
    `payload` are the renderer's contract, and `libs/turn` never imports one.
    **The answer does not travel on this stream** — like an approval, it arrives
    as a separate call (`answer_surface`), because the progress channel runs one
    way.  It is emitted only where somebody can answer; an unattended turn
    refuses the call instead of parking on a future no client saw.
    """

    call_id: str
    name: str
    surface: dict[str, Any] = field(default_factory=dict)
    #: The answer's key, for `ToolApprovalRequested.request_id`'s reason.
    request_id: str = ""


@dataclass(frozen=True)
class ToolCallFinished:
    """A tool ran.  `ok` is False when the tool reported an error.

    A failed tool is not an exception anywhere in this system — it is a result
    the model reads and reacts to — so this event carries failures too, and the
    TUI renders both.
    """

    call_id: str
    name: str
    ok: bool
    result_preview: str
    result_chars: int
    elapsed_ms: int
    #: The live id of this call's tool-result message, for the same reason as
    #: `ToolCallStarted.mid` — the exchange is hidden by both of its ids.
    mid: str = ""


@dataclass(frozen=True)
class MessageCutIn:
    """A message that arrived while the turn was running, and was handed to it.

    **One event, and every source of a mid-turn message goes through it** — the
    person typing in a window, a channel handing one over, a peer.  The loop
    emits it when it writes the `_check_new_input` pair, so the words here are
    the tool's own answer rather than something written beside it: the screen
    can no more invent what the sender said than the model can.

    `channel` is where the message came in on, unchanged from the `Pending` it
    waited in; the record keeps it, and it is what tells a real delivery from a
    `_check_new_input` pair that took nothing.  The display draws the words as
    the harness note every machinery-written pair's answer wears, not a bubble.

    `receipt` is the submission's own opaque id, echoed back by the server for
    the one reader that has to match a delivery to the request it answered: the
    window that submitted it.  Empty for a message from another caller — that
    caller has its own stream and this event is not for it.
    """

    text: str
    channel: str = ""
    receipt: str = ""
    #: The live ids of the harness pair behind this line (assistant call and
    #: tool result), so a display can hide the note with the exchange when a
    #: compaction drops it.  Empty for a line with no pair to address.
    mids: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnFinished:
    """The turn ended.  `text` is the final answer, and is authoritative.

    This duplicates the return value of `send_message` on purpose: the return
    value is what a *client* renders, while this event is what the progress
    stream reports.  When they disagree — a dropped notification, a coalescing
    layer, a late delivery — the return value wins.
    """

    text: str
    #: The turn's total across every model call — what it cost.
    usage: Usage
    #: The last call's own usage: how large the conversation had become, which
    #: is what a "how full is the context" display is asking about.  Carried
    #: separately because `usage` cannot answer it — on a turn that took three
    #: iterations, `usage` is the sum of three calls and reads as a context
    #: nearly three times its real size.
    last_usage: Usage
    iterations: int
    stop_reason: str


TurnEvent = (
    ToolsCounted
    | UsageReported
    | ContextRebuilt
    | ViewCompacted
    | TextDelta
    | ThinkingDelta
    | ToolCallStarted
    | ToolApprovalRequested
    | ApprovalDelegated
    | SurfaceRequested
    | ToolCallFinished
    | MessageCutIn
    | TurnFinished
)


class TurnObserver(Protocol):
    """Anything that wants to watch a turn as it happens.

    Deliberately one method.  See the module docstring for why.
    """

    async def on_event(self, event: TurnEvent) -> None: ...


class NullObserver:
    """Observer for callers that want a result and do not care about the middle.

    A real class rather than `None` so the loop never has to branch on whether
    anyone is watching, and so tests can assert against a default-constructed
    loop without special-casing.
    """

    async def on_event(self, event: TurnEvent) -> None:
        return None


#: The default observer.  Stateless and immutable in practice, so one shared
#: instance is enough.
NULL_OBSERVER = NullObserver()


async def emit(observer: TurnObserver, event: TurnEvent) -> bool:
    """Hand an event to the observer, swallowing its failures.

    A fact about observers, not about the loop: the loop emits its own events
    through this, and so do the callers that emit beside it (the agent server's
    approval request and tools-counted line, the agent task's), which is why it
    lives here rather than as a private method one of them asks the class for.

    A UI that throws must not end a turn — the answer is still correct and
    still returned.  `CancelledError` is deliberately not caught: it derives
    from BaseException precisely so that cancellation cannot be swallowed, and
    the loop depends on that.

    **`True` means the observer took it**, and the one caller that reads the
    answer is the approval request: a request nobody could be told about is a
    turn parked on a future no client saw, so the caller refuses the call
    instead of waiting (see `slife2.plugins.agent.server`'s `ask`).
    """
    try:
        await observer.on_event(event)
    except Exception:  # noqa: BLE001
        logger.warning("observer failed on %s", type(event).__name__, exc_info=True)
        return False
    return True


def encode(event: TurnEvent) -> str:
    """Encode a turn event for an MCP progress notification's `message` field.

    The field is a plain string, so the event travels as compact JSON.  Short
    keys (`t`, `d`) are used because this payload is sent once per token, and at
    that volume the key names are a measurable fraction of the bytes.

    `ensure_ascii=True` keeps the encoding pure ASCII.  The payload crosses a
    UTF-8 JSON-RPC boundary either way, but the same string can reach a server
    log on a console whose codepage is not UTF-8 — see `slife2.libs.turn.messages`.
    """
    # Bound before the match so the exhaustiveness guard below cannot leave it
    # unbound from the checker's point of view.
    payload: dict[str, Any] = {}

    match event:
        case ToolsCounted(total=total, loaded=loaded):
            # Two integers per model call; short keys like every other, because
            # the volume this convention is for is per token and this is not,
            # but a second spelling of either count would be.
            payload = {"t": "tools", "n": total, "l": loaded}
        case UsageReported(last_usage=last_usage):
            # One per model call, so the key names can be short like the rest.
            payload = {"t": "usage", "last": last_usage.to_wire()}
        case ContextRebuilt(turn_ids=turn_ids):
            payload = {"t": "context_rebuilt", "ids": list(turn_ids)}
        case ViewCompacted(hidden=hidden):
            payload = {"t": "view_compacted", "hidden": list(hidden)}
        case TextDelta(text):
            payload = {"t": "text", "d": text}
        case ThinkingDelta(text=text):
            payload = {"t": "thinking", "d": text}
        case ToolCallStarted(call_id=call_id, name=name, arguments=arguments):
            payload = {
                "t": "tool_start",
                "id": call_id,
                "name": name,
                # Omitted when empty: most calls carry no arguments in the
                # display sense, and a notification is not the place for an
                # empty object on every single tool.
                **({"args": arguments} if arguments else {}),
                # The iteration and the turn's cap, omitted at zero for the
                # reason above: "nobody said" is not a number, and a written `0`
                # would have to be read back as one.  `max_iterations: 0` is no
                # cap, so a turn that has one shows `(3/30)` and a turn that does
                # not shows a bare `(3)` — both keys absent hides the counter
                # entirely.
                **({"iteration": event.iteration} if event.iteration else {}),
                **(
                    {"max_iterations": event.max_iterations}
                    if event.max_iterations
                    else {}
                ),
                **({"mid": event.mid} if event.mid else {}),
            }
        case ToolApprovalRequested(
            call_id=call_id, name=name, arguments=arguments, request_id=request_id
        ):
            payload = {
                "t": "tool_approval",
                "id": call_id,
                "r": request_id,
                "name": name,
                **({"args": arguments} if arguments else {}),
            }
        case ApprovalDelegated(
            call_id=call_id, name=name, post=post, action_class=action_class
        ):
            payload = {
                "t": "approval_delegated",
                "id": call_id,
                "name": name,
                "post": post,
                **({"class": action_class} if action_class else {}),
                **({"args": event.arguments} if event.arguments else {}),
            }
        case SurfaceRequested(
            call_id=call_id, name=name, surface=surface, request_id=request_id
        ):
            payload = {
                "t": "surface",
                "id": call_id,
                "r": request_id,
                "name": name,
                "s": surface,
            }
        case ToolCallFinished(
            call_id, name, ok, result_preview, result_chars, elapsed_ms
        ):
            payload = {
                "t": "tool_end",
                "id": call_id,
                "name": name,
                "ok": ok,
                "d": result_preview,
                "n": result_chars,
                "ms": elapsed_ms,
                **({"mid": event.mid} if event.mid else {}),
            }
        case MessageCutIn(text=text, channel=channel, receipt=receipt):
            payload = {
                "t": "cut_in",
                "d": text,
                "c": channel,
                # Omitted when there is nobody to match it to.  The receipt is
                # the submitting window's, and a message from any other caller
                # has none.
                **({"r": receipt} if receipt else {}),
                **({"m": list(event.mids)} if event.mids else {}),
            }
        case TurnFinished(text, usage, last_usage, iterations, stop_reason):
            payload = {
                "t": "done",
                "d": text,
                "iterations": iterations,
                "stop": stop_reason,
                "usage": usage.to_wire(),
                # One per turn, not one per token, so the extra key costs
                # nothing that the short-key convention above is protecting.
                "last": last_usage.to_wire(),
            }
        case _:
            # `assert_never` rather than a bare raise: it is the idiom the type
            # checker understands, so adding a variant to TurnEvent without
            # teaching `encode` about it becomes a static error here instead of
            # a runtime one in production.
            assert_never(event)

    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


#: The four keys `Usage.to_wire()` writes.  A progress payload's breakdown
#: carries all four: `to_wire` always writes them, so a hole is a line this
#: build did not write, and `Usage` would have to invent the missing number.
_USAGE_FIELDS = tuple(Usage().to_wire())


def _int_at(payload: dict[str, Any], key: str) -> bool:
    """The named count is present and an int rather than a bool or a string."""
    return (
        key in payload
        and isinstance(payload[key], int)
        and not isinstance(payload[key], bool)
    )


def _counts_ok(payload: dict[str, Any], *keys: str) -> bool:
    """Every named count is present and an int rather than a bool or a string.

    **Absent is not zero.**  `encode` writes every count it has, so a payload
    with a hole was not written by this build; reading the hole as a number
    would put a figure nobody measured on the screen.  Such a line is dropped
    like any other this build cannot read (SDD Appendix C).
    """
    return all(_int_at(payload, key) for key in keys)


def _optional_counts_ok(payload: dict[str, Any], *keys: str) -> bool:
    """Every named count that is present is an int rather than a bool or a string."""
    return all(key not in payload or _int_at(payload, key) for key in keys)


def _strings_ok(payload: dict[str, Any], *keys: str) -> bool:
    """Every named key is present and a string."""
    return all(isinstance(payload.get(key), str) for key in keys)


def _usage_ok(raw: Any) -> bool:
    """The four counts `Usage.to_wire` writes, present and ints."""
    return isinstance(raw, dict) and all(_int_at(raw, key) for key in _USAGE_FIELDS)


def _int_list_ok(raw: Any) -> bool:
    """A list of turn ids: whole ints, never bools or text."""
    return isinstance(raw, list) and all(
        isinstance(value, int) and not isinstance(value, bool) for value in raw
    )


def _str_list_ok(raw: Any) -> bool:
    """A list of live message ids."""
    return isinstance(raw, list) and all(isinstance(value, str) for value in raw)


def decode(message: str) -> TurnEvent | None:
    """Decode a progress notification's `message` back into a turn event.

    Returns None when `message` is not one of ours, rather than raising.  Some
    other MCP server — or a future version of this one — may report progress
    this build has no word for, and the caller drops it: a progress stream is
    display, so an unreadable line is a line not shown rather than a turn that
    dies or an answer invented out of a log message.
    """
    try:
        payload = json.loads(message)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(payload, dict):
        return None

    # Every key `encode` always writes is required here: a hole is a line this
    # build did not write, not a value it may invent.  The keys `encode` omits
    # when they are empty (`args`, the iteration pair, a cut-in's receipt) are
    # the only ones absent may stand for.
    match payload.get("t"):
        case "tools" if _counts_ok(payload, "n", "l"):
            return ToolsCounted(total=payload["n"], loaded=payload["l"])
        case "usage" if _usage_ok(payload.get("last")):
            return UsageReported(last_usage=Usage.from_wire(payload["last"]))
        case "context_rebuilt" if _int_list_ok(payload.get("ids")):
            return ContextRebuilt(tuple(payload["ids"]))
        case "view_compacted" if _str_list_ok(payload.get("hidden")):
            return ViewCompacted(tuple(payload["hidden"]))
        case "text" if isinstance(payload.get("d"), str):
            return TextDelta(text=payload["d"])
        case "thinking" if isinstance(payload.get("d"), str):
            return ThinkingDelta(text=payload["d"])
        case "tool_start" if _strings_ok(payload, "id", "name") and _optional_counts_ok(
            payload, "iteration", "max_iterations"
        ):
            arguments = payload.get("args", {})
            if not isinstance(arguments, dict):
                # `args` is omitted when empty and written as a mapping
                # otherwise; anything else is not this build's line.
                return None
            mid = payload.get("mid", "")
            if not isinstance(mid, str):
                return None
            return ToolCallStarted(
                call_id=payload["id"],
                name=payload["name"],
                arguments=arguments,
                iteration=int(payload.get("iteration") or 0),
                max_iterations=int(payload.get("max_iterations") or 0),
                mid=mid,
            )
        case "tool_approval" if _strings_ok(payload, "id", "r", "name"):
            arguments = payload.get("args", {})
            if not isinstance(arguments, dict):
                return None
            return ToolApprovalRequested(
                call_id=payload["id"],
                name=payload["name"],
                arguments=arguments,
                request_id=payload["r"],
            )
        case "approval_delegated" if _strings_ok(payload, "id", "name", "post"):
            arguments = payload.get("args", {})
            if not isinstance(arguments, dict):
                return None
            action_class = payload.get("class", "")
            if not isinstance(action_class, str):
                return None
            return ApprovalDelegated(
                call_id=payload["id"],
                name=payload["name"],
                post=payload["post"],
                action_class=action_class,
                arguments=arguments,
            )
        case "surface" if _strings_ok(payload, "id", "r", "name"):
            surface = payload.get("s")
            if not isinstance(surface, dict):
                return None
            return SurfaceRequested(
                call_id=payload["id"],
                name=payload["name"],
                surface=surface,
                request_id=payload["r"],
            )
        case "tool_end" if (
            _strings_ok(payload, "id", "name", "d")
            and isinstance(payload.get("ok"), bool)
            and _counts_ok(payload, "n", "ms")
        ):
            mid = payload.get("mid", "")
            if not isinstance(mid, str):
                return None
            return ToolCallFinished(
                call_id=payload["id"],
                name=payload["name"],
                ok=payload["ok"],
                result_preview=payload["d"],
                result_chars=payload["n"],
                elapsed_ms=payload["ms"],
                mid=mid,
            )
        case "cut_in" if _strings_ok(payload, "d", "c"):
            receipt = payload.get("r", "")
            if not isinstance(receipt, str):
                return None
            raw_mids = payload.get("m", [])
            if not _str_list_ok(raw_mids):
                return None
            return MessageCutIn(
                text=payload["d"],
                channel=payload["c"],
                receipt=receipt,
                mids=tuple(raw_mids),
            )
        case "done" if (
            _strings_ok(payload, "d", "stop")
            and _counts_ok(payload, "iterations")
            and _usage_ok(payload.get("usage"))
            and _usage_ok(payload.get("last"))
        ):
            return TurnFinished(
                text=payload["d"],
                usage=Usage.from_wire(payload["usage"]),
                last_usage=Usage.from_wire(payload["last"]),
                iterations=payload["iterations"],
                stop_reason=payload["stop"],
            )
        case _:
            return None
