"""Handing a message to a conversation the caller is not inside.

**This is `slife2-tui`'s `submit` with the policy around it, and the policy is
the whole of the module.**  SDD §5.4 makes `submit` this system's one path for
"something outside the conversation became a turn in it" — a WeChat message, an
agent task's answer, a scheduled run coming due — and the design of that path is
one sentence: **the window, and only the window.**

**The window is the conversation, because the window is what runs it.**  An agent
is served by a window — a terminal or `--headless`, and both attach — so a
conversation with no window is not a conversation with fewer readers; it is one
nobody is running.  There used to be a second road for that case (the agent server
ran the turn anyway, and a window that opened later restored it), and it was
wrong in the way every fallback is: it made "the window is gone" a *state to
carry on in*, so work nobody could see went ahead anyway — spending the model,
advancing a conversation no one was reading, and answering a peer that believed
it had been heard.  A delivery that cannot be made is now a **hard failure**
(`DeliveryFailed`), and each caller says what that means for the work it was
trying to hand over.  None of them carries on as though it had landed.

**A subagent is the one destination that is not a window.**  It is defined as
never having one (SDD §4.5), so its messages become turns the only way they
can: `to_subagent` calls the agent server's `send_message` on the subagent's own
conversation — the same road the local network takes for every message to a
member.  That is a second destination by design, not a fallback from the window
road: the window road runs nothing without a window, and a subagent's turn is
run by the agent server with `watched=false` because there is nobody to ask.

**Retrying is for the gap, and the gap is seconds.**  An agent's window attaches
a moment after its stack comes up, and a window that loses its attach offers to
take it again within `pacing.reconnect` — so a first refusal is usually "the
terminal is starting", which is worth another try.  That retry lives *here*,
because it is a fact about the window rather than about the message: every caller
gets the same patience, and none of them has to know why the window was away.

**Three answers, and the middle one is why this is not a boolean.**  Everything a
tool handler raises arrives at this end as a `ToolError` (`house_server` pins
`mask_error_details=False`, which is what keeps the text), so the exception
*type* cannot tell a refusal from a dropped stream — `slife2.libs.plugin.vocabulary.refused`
has to be asked, and the predicate answers for the sentence the window writes.  A
refusal is the one failure that proves nothing was written, because the terminal
looks its session up before it posts anything; everything else means the words
may already be down the stream.  That distinction decides *what a retry is worth*
— a refusal may be tried again, and a call that did not come back may not, since
repeating it is how one message becomes two turns — and it is spent here rather
than passed on: what the callers get is one failure, whose reason is in it.

**One question here is not a hand-over at all.**  `window_attached` asks whether
a window is showing a conversation, for a caller that must decide *before*
starting work — a scheduled run whose answer would have nowhere to go.  It takes
the same road and the same patience for a starting window; what it does not take
is a message, because a question about a socket should not cost a turn.

**And one thing this module hands over is not a message at all.**  A *note*
(`note_to_window`) is a line the harness has to say and nobody has to answer, so
it goes to the window and stops there: a line no window took is a line nobody
needs, and it is never retried — a note is about the moment it describes, and a
`✗ offline` that arrives after the window has moved on is worth less than silence.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Sequence
from typing import Any

from fastmcp import Client

import slife2.helpers.timeouts as _T
from slife2.libs.harness.signature import SignatureRequest, SignatureVerdict
from slife2.libs.host.config import AGENT_SERVER_NAME, TUI_SERVER_NAME, Config
from slife2.libs.plugin.protocol import (
    UnreadableAnswer,
    close_server,
    describe,
    open_server,
    tool_payload,
    unreadable,
)
from slife2.libs.plugin.vocabulary import (
    ATTACHED,
    NOTE,
    SIGN,
    SUBMIT,
    refused,
)

logger = logging.getLogger(__name__)


def _classify(exc: Exception) -> bool | None:
    """The answer a failed call leaves: provably unwritten, or unknown.

    **The split between the three answers' last two, in one place.**  A refusal
    proves nothing was written — the terminal looks its session up before it
    posts anything — so it is `False`, the one result a caller may safely act
    on by trying again or somewhere else.  Every other exception means the
    words may already be down the stream: `None`, which no caller may repeat.
    The exception's *type* cannot tell the two apart (everything a handler
    raises arrives as a `ToolError`), so `refused` is asked — the module
    docstring carries the whole argument.  Each call site keeps its own log
    level and words.
    """
    return False if refused(exc) else None


async def submit_to(
    window: Client,
    agent: str,
    text: str,
    channel: str,
    images: Sequence[str] = (),
) -> bool | None:
    """One `submit`, classified: written, refused, or unknown.

    See the module docstring for why the last two are different answers.  The
    refusal comes back as `False` — the one result a caller may safely act on by
    trying somewhere else.  `images` are passed only when present, so a
    text-only submit keeps its existing payload shape.
    """
    payload: dict[str, Any] = {"agent": agent, "text": text, "channel": channel}
    if images:
        payload["images"] = list(images)
    try:
        await window.call_tool(
            SUBMIT,
            payload,
            timeout=_T.timeouts.transport.window,
        )
    except Exception as exc:  # noqa: BLE001 - three answers, and this is both
        answer = _classify(exc)
        if answer is False:
            logger.info("no window is showing %s: %s", agent, exc)
        else:
            logger.warning("the hand-over to %s did not come back: %s", agent, exc)
        return answer
    return True


@contextlib.asynccontextmanager
async def _peer(
    url: str,
    *,
    name: str,
    fallback_tool: str,
    timeout: float | None,
    client: Client | None,
) -> AsyncIterator[Client]:
    """Yield a client for one of our servers, closing it if we opened it.

    **The close belongs to whoever opened the connection, and that is the whole
    of what this decides.**  A client handed in is used as it is and left open —
    it belongs to the caller, which is how a test drives a hand-over with no
    network at all — so the close is conditional on `client is None`, and both
    hand-over paths answer that one question here rather than each spelling out
    the open, the `finally` and the close for itself.

    **And the close survives the cancellation it exists for.**  This `finally`
    runs on exactly the path where the caller was cancelled, which is why a
    close belongs there — but `CancelledError` is not an `Exception`, so a
    cancellation delivered while `close_server`'s `__aexit__` is awaiting would
    pass straight through its `contextlib.suppress(Exception)` and leave the
    connection open, the one outcome the close was there to prevent.  `shield`
    runs the close in a task of its own, out of this frame's reach, so it
    finishes either way; the cancellation still propagates from here once it
    has, so the caller's task is cancelled as it expected.
    """
    if client is not None:
        yield client
        return
    opened = await open_server(
        url, name=name, fallback_tool=fallback_tool, timeout=timeout
    )
    try:
        yield opened
    finally:
        await asyncio.shield(close_server(opened))


async def to_window(
    config: Config,
    agent: str,
    text: str,
    channel: str,
    *,
    client: Client | None = None,
    images: Sequence[str] = (),
) -> bool | None:
    """Hand a message to the window showing this agent's conversation.

    Opened per call and closed after it, the way `slife2-wechat` hands one over:
    a hand-over happens once per answer or once per fire rather than once per
    turn, and a long-lived connection to a plugin that may restart is a
    connection to re-establish.  An injected client is used as it is and left
    open — it belongs to whoever handed it in.

    `_peer` owns the open and the close; what is here is the window's address and
    the one answer a failure to reach it produces.
    """
    try:
        async with _peer(
            config.server("tui").url,
            name=TUI_SERVER_NAME,
            fallback_tool=SUBMIT,
            timeout=_T.timeouts.transport.window,
            client=client,
        ) as window:
            return await submit_to(window, agent, text, channel, images)
    except Exception as exc:  # noqa: BLE001 - nothing written, because nothing reached
        logger.info("no window for %s could be reached: %s", agent, exc)
        return False


async def note_to_window(
    config: Config,
    agent: str,
    text: str,
    *,
    client: Client | None = None,
) -> bool | None:
    """Draw one harness line in the window showing this agent, and nowhere else.

    **A line is not a message, and the difference is what happens when no window
    takes it.**  A message that reached no conversation is a hard failure
    (`hand_over`), because a message *is* work for the conversation; a note is a
    line about the moment it describes (`⚡ jill online`), it is addressed to
    nobody, and running a turn for one would spend a model call on a fact nobody
    has to act on.  So a note no window took is simply dropped, and the caller is
    told `False` rather than sent looking for a second place to put it.

    Answers like `submit_to` — `True` written, `False` provably not, `None` this
    cannot tell — because it takes the same road, and a caller reading one of
    these and then the other should not have to learn a second vocabulary.  What
    no caller may do with a note is retry it: everything a note says is about a
    moment that has passed.
    """
    try:
        async with _peer(
            config.server("tui").url,
            name=TUI_SERVER_NAME,
            fallback_tool=NOTE,
            timeout=_T.timeouts.transport.window,
            client=client,
        ) as window:
            try:
                await window.call_tool(
                    NOTE,
                    {"agent": agent, "text": text},
                    timeout=_T.timeouts.transport.window,
                )
            except Exception as exc:  # noqa: BLE001 - three answers, and this is both
                answer = _classify(exc)
                if answer is False:
                    logger.debug("no window is showing %s: %s", agent, exc)
                else:
                    logger.debug("the note to %s did not come back: %s", agent, exc)
                return answer
            return True
    except Exception as exc:  # noqa: BLE001 - nothing written, because nothing reached
        logger.debug("no window for %s could be reached: %s", agent, exc)
        return False


async def window_attached(
    config: Config, agent: str, *, client: Client | None = None
) -> bool | None:
    """Whether a window is showing *agent*'s conversation.

    **True, False, or "the terminal could not be asked".**  The third answer is
    not a `False`: a call that did not come back says nothing either way, and a
    caller that read it as "no window" would record a missed run that may have
    had somewhere to go.  The distinction is the one `submit_to` makes, for the
    same reason — an exception's type cannot tell a refusal from a dropped
    stream.

    **A `False` is retried at the window's own pace**, because an agent's window
    attaches a moment after its stack comes up and a caller may ask in that gap.
    That is `hand_over`'s patience, spent here rather than at the call site: it
    is a fact about the window rather than about the work.

    The question is the window plugin's `attached` tool, and it carries the
    ambient home like every call to one of our servers (`Peer`), so a ledger in
    another home is asked about that home's window.
    """
    try:
        async with _peer(
            config.server("tui").url,
            name=TUI_SERVER_NAME,
            fallback_tool=ATTACHED,
            timeout=_T.timeouts.transport.window,
            client=client,
        ) as window:
            for attempt in range(1, _T.timeouts.stream.handover + 1):
                try:
                    answer = await window.call_tool(
                        ATTACHED,
                        {"agent": agent},
                        timeout=_T.timeouts.transport.window,
                    )
                except Exception as exc:  # noqa: BLE001 - the third answer
                    logger.debug("the window for %s could not be asked: %s", agent, exc)
                    return _classify(exc)
                try:
                    value = tool_payload(answer).get("attached")
                except UnreadableAnswer as exc:
                    # A shape this build cannot read is not an answer; saying
                    # "no window" would turn a broken peer into a missed run.
                    logger.warning(
                        "the window for %s answered an unreadable shape: %s",
                        agent,
                        exc,
                    )
                    return None
                if value is True:
                    return True
                if value is not False:
                    # A parsed answer without a boolean is the same "cannot
                    # tell"; `None` and a missing key are not a claim about a
                    # window this build did not ask.
                    logger.warning(
                        "the window for %s answered without `attached`", agent
                    )
                    return None
                if attempt < _T.timeouts.stream.handover:
                    await asyncio.sleep(_T.timeouts.pacing.reconnect)
            logger.debug("no window is showing %s", agent)
            return False
    except Exception as exc:  # noqa: BLE001 - nothing reached, nothing asked
        logger.debug("no window for %s could be reached: %s", agent, exc)
        return None


async def sign_at_window(
    config: Config,
    agent: str,
    request: SignatureRequest,
    *,
    client: Client | None = None,
) -> SignatureVerdict:
    """Ask the person at *agent*'s window to sign one approval.

    **The window is the signer.**  A post with no window cannot sign; the caller
    gets a refusal, never a grant, and the request stays open for the caller to
    route to an attended post.  **Only the signature request is person-bounded**:
    the connect and handshake carry the window's own transport bound like every
    other hand-over, because a listener that accepts and never answers left this
    call — and the a2a session's drain behind it — wedged with no deadline.
    """
    try:
        async with _peer(
            config.server("tui").url,
            name=TUI_SERVER_NAME,
            fallback_tool=SIGN,
            timeout=_T.timeouts.transport.window,
            client=client,
        ) as window:
            try:
                answer = await window.call_tool(
                    SIGN,
                    {"agent": agent, "request": json.dumps(request.to_wire())},
                    timeout=(
                        _T.timeouts.deliver.approval + _T.timeouts.deliver.reply_first
                    ),
                )
            except Exception as exc:  # noqa: BLE001 - no person is a refusal, not a raise
                logger.debug("the signature for %s could not be asked: %s", agent, exc)
                return SignatureVerdict(
                    False, f"the window could not sign: {exc}", reached=False
                )
            payload = tool_payload(answer)
            approved = payload.get("approved")
            reason = payload.get("reason", "")
            # **The window's own answer to "was the person asked".**  A
            # signature the person did not answer, or one whose row went away
            # with the window, is not a refusal: the request stays open for the
            # next attended join (`SignatureVerdict.reached`).  An absent field
            # is a window that answered the question, which is what every real
            # verdict is.
            reached = payload.get("reached", True)
            if not isinstance(approved, bool) or not isinstance(reached, bool):
                return SignatureVerdict(
                    False,
                    "the window's signature answer was unreadable",
                    reached=False,
                )
            return SignatureVerdict(approved, str(reason or ""), reached=reached)
    except Exception as exc:  # noqa: BLE001 - the window could not be reached
        logger.debug("no window for %s could be reached: %s", agent, exc)
        return SignatureVerdict(
            False, f"the window could not be reached: {exc}", reached=False
        )


class DeliveryFailed(RuntimeError):
    """A message did not reach the conversation it was addressed to.

    **Hard on purpose.**  The window is what runs an agent, so a delivery that
    cannot be made is not a degraded success — it is the one thing a caller must
    not carry on past: the work has not happened, and every caller says so in its
    own terms (a run ends `failed`, an answer is `undelivered`, a peer's message
    is not answered).  An exception rather than a fourth return value because a
    caller that forgot to look at a value would go on as though the hand-over had
    happened, which is exactly the failure this module was rebuilt to stop.

    It carries the agent and the reason, since those are what a caller logs or
    records — not the words, which are the conversation's business.

    **`unknown` is the difference between "not delivered" and "cannot tell".**
    A refusal proves nothing was written (`submit_to` saw the terminal answer),
    while a call that did not come back may already have put the words in the
    conversation.  Both are failures a caller must not carry on past, but a
    caller that records an outcome must not record the second as the first: a
    peer told `rejected` for a message its conversation took has been lied to,
    and its later answer is refused because the task is already terminal.  So
    the flag is here rather than a second exception type — the difference is one
    fact about the same failure, not a different failure.
    """

    def __init__(self, agent: str, reason: str, *, unknown: bool = False) -> None:
        super().__init__(f"{agent}'s conversation could not be reached: {reason}")
        self.agent = agent
        self.reason = reason
        #: Whether the words may already be in the conversation.  True for a
        #: call that did not come back; False for a refusal, which proves it
        #: did not.
        self.unknown = unknown


async def hand_over(
    config: Config,
    agent: str,
    text: str,
    channel: str,
    *,
    what: str,
    window_client: Client | None = None,
    images: Sequence[str] = (),
) -> None:
    """Put a message into the agent's conversation, or fail.

    **A failure is raised, and it is the last word on the message**: nothing is
    handed anywhere else, because the only road is the window (`slife2.libs.harness.handover`'s
    module docstring has the argument), and nothing here retries a call that may
    already have landed.

    `what` is the caller's own name for the thing being handed over — "agent task
    research", "the run due at 09:00" — and it is here because the lines this
    function logs are the only place it appears; a caller that had to write them
    would be a caller writing this function again.

    `images` are `data:` URLs the channel received with the message; they ride
    the same `submit` and become image parts on the turn they start.

    **The retry below is for the window's own gap**: an agent's window attaches a
    moment after its stack comes up, and one that lost its attach takes it again
    within `pacing.reconnect`.  So a refusal is tried again at that pace — the
    wait the terminal itself uses — and a call that did not come back is not,
    since its words may be in the conversation already.
    """
    for attempt in range(1, _T.timeouts.stream.handover + 1):
        handed = await to_window(
            config, agent, text, channel, client=window_client, images=images
        )
        if handed is True:
            return
        if handed is None:
            # The words may already be in the conversation — a call that did not
            # come back says nothing either way — so this is not repeated, and
            # the count is logged rather than the words: the words are the
            # conversation's business and the log's line is only "this much of it
            # went nowhere we can prove".  `unknown` carries the same fact to a
            # caller that records an outcome: it is the one failure here that may
            # have landed, so it must not be reported as a refusal.
            raise DeliveryFailed(
                agent,
                f"the hand-over did not come back, so it ({len(text)} characters) "
                f"was not repeated",
                unknown=True,
            )
        if attempt < _T.timeouts.stream.handover:
            await asyncio.sleep(_T.timeouts.pacing.reconnect)
    raise DeliveryFailed(
        agent,
        f"no window is showing it after {_T.timeouts.stream.handover} attempts ({what})",
    )


async def to_subagent(
    config: Config,
    agent: str,
    subagent: str,
    text: str,
    channel: str,
    *,
    client: Client | None = None,
) -> str:
    """Put a message into a subagent's conversation, and answer with what it said.

    **The road a subagent has instead of a window, and it is the second road on
    purpose rather than a fallback.**  `hand_over` argues the point for an
    *agent*: the window is what runs it, and a delivery that finds no window is
    a hard failure — because work advancing where no person can see it,
    answering a peer that believes it was heard, is the thing that argument
    refuses.  A subagent is defined as not having a window and never getting
    one, so there is nothing to find; and its answer does not go to a person at
    all.  It goes to its maker, which is a model, and what the maker is handed is
    a message in *its own* conversation — the member's turn is in the member's
    store, where its maker can read it.  SDD §4.5 states that cost and accepts
    it.

    **The turn is run by the agent server, so it is an ordinary turn**: the same
    loop, the same tools, the same store, addressed by the conversation id the
    message named — `send_message(agent=<maker>, subagent=<receiver>)`, which is
    the shape an agent task already has.  `watched` is left False for the reason
    `Pending.watched` gives: nobody is watching, so a tool call the model puts up
    for approval is granted rather than waiting for an answer nobody will send.

    **No progress stream and no deadline.**  A caller with no handler gets none —
    `report_progress` is a silent no-op without a progress token — and this is a
    caller with nothing to draw.  `timeout=None` on the call because the turn's
    length is the answer's own business, and `timeout=None` on the *connection*
    because a deadline there is one on every request that crosses it, which for
    this client is the whole turn (the turn runtime's own `hub()` says the same
    thing about the same trap).

    **What comes back is the turn's final text, and it is not a reply.**  A
    subagent answers with a tool call of its own — a `task_response`, or a
    `subagent_send_message` — and that call is what reaches the peer; this
    value is the log line and a test's evidence.  A turn that ends in prose
    has said nothing to anybody: the harness injects the message it received
    and does not speak for the member, which is what keeps a turn free to stay
    silent.

    **An answer this build cannot read is a hard failure.**  The peer is checked
    when the client is opened, so a same-build server's answer carries `text`;
    anything else is damage or a server this build did not open, and it is
    raised rather than read as an empty turn.

    Raises:
        DeliveryFailed: The agent server could not be reached, so the message did
            not reach the conversation it was addressed to.  Its own type, so
            each caller says that in its own words and does not carry the
            message on anywhere — the same answer the window road gives for the
            same situation.
        UnreadableAnswer: The agent server answered a shape this build does not
            read.  Raised rather than softened to `""`, because unreadable
            evidence is not a member that answered with silence.
    """
    opened = client is None
    try:
        peer = client or await open_server(
            config.server("agent").url,
            name=AGENT_SERVER_NAME,
            fallback_tool="send_message",
            timeout=None,
        )
    except Exception as exc:  # noqa: BLE001 — a peer that is not there is a delivery that did not happen, and every way it can be missing means that
        raise DeliveryFailed(
            describe((agent, subagent)),
            f"the agent server could not be reached: {exc}",
        ) from exc
    try:
        answer = await peer.call_tool(
            "send_message",
            {
                "agent": agent,
                "subagent": subagent,
                "prompt": text,
                "channel": channel,
            },
            timeout=None,
        )
    finally:
        if opened:
            # `shield`, for `_peer`'s reason: a cancellation arriving while the
            # close is awaiting would pass straight through it and leave the
            # connection open — `CancelledError` is not an `Exception` — and
            # the cancellation still propagates once the close has finished,
            # so the caller's turn is cancelled as it expected.
            await asyncio.shield(close_server(peer))
    # **A shape this build cannot read is a hard failure.**  The client this
    # call uses was checked when it was opened (`open_server` compares the
    # build), so a same-build server's answer always carries `text`; anything
    # else is damage or a server this build did not open.  Reading it as `""`
    # would report a member that answered with silence (SDD Appendix C).
    payload = tool_payload(answer)
    said = payload.get("text")
    if not isinstance(said, str):
        raise unreadable(
            "the agent server", "answer send_message with a `text`", payload
        )
    return said
