"""How the TUI talks to the servers it needs.

Five protocols, because a window holds five conversations with the outside: it
*asks* the agent server for turns (:class:`AgentClient`); it *is asked* by the
plugin that hands it messages from other channels (:class:`WindowClient`); it
*holds a place* for its agent on the A2A mesh (:class:`MeshClient`); it lists
the agent tasks the picker offers (:class:`AgentTaskClient`); and a watch screen
*reads* a conversation or task it is not running (:class:`WatchClient`).  The
last four point the other way round from the first — a call held open rather
than anything polled — which is why the window's own liveness is what they
report: a window that goes away drops them, and a peer sees the agent leave the
mesh at the same moment the inbox closes.

All five are Protocols, so the TUI never imports FastMCP at the point of use and
tests can inject scripted clients.  That seam is the whole reason the widgets can
be built and verified without a server running.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from fastmcp import Client
from fastmcp.client.progress import ProgressHandler
from fastmcp.exceptions import ToolError

import slife2.helpers.timeouts as _T
from slife2.clients.toolclient import LIST_TOOLS, SERVERS, ServerCounts
from slife2.libs.host.config import (
    A2A_SERVER_NAME,
    AGENT_SERVER_NAME,
    AGENT_TASK_SERVER_NAME,
    DEFAULT_AGENT,
    TOOLHUB_SERVER_NAME,
    TUI_SERVER_NAME,
)
from slife2.libs.plugin.audience import conversation_meta
from slife2.libs.plugin.protocol import close_server, open_server, tool_payload
from slife2.libs.plugin.vocabulary import (
    AGENT_TASK_LIST,
    ANSWER_SIGN,
    ATTACH,
    JOIN,
    TRANSCRIPT,
    Handover,
)
from slife2.libs.plugin.vocabulary import decode as decode_handover
from slife2.libs.turn import plan
from slife2.libs.turn.events import TurnEvent, decode
from slife2.libs.turn.watch import WatchItem
from slife2.libs.turn.watch import decode as decode_watch
from slife2.tui.widgets import WINDOW_CHANNEL


def _unreadable(
    what: str, answer: Any, *, server: str = "the agent server"
) -> ConnectionError:
    """The loud failure a tool's answer that is not its shape raises, worded once.

    The answers here are contracts rather than data — a turn's `text`, the
    transcript's `turns`, the subagent list, the task list, and the switch
    `model_switch` reports — and each has an obvious empty that reads as a
    legitimate one: an answer with no words, a conversation that never ran, an
    agent with no subagents or tasks, a switch that worked.  So each quotes the
    payload rather than summarising it, because a shape this build cannot read
    is the only evidence there is that the far end is a different build (SDD
    Appendix C: a value that cannot be read is not a value that is absent).
    """
    return ConnectionError(f"{server} did not {what} (it said {answer!r})")


@dataclass(frozen=True)
class TurnReply:
    """What one submission was answered with, and by whose turn.

    `text` is the authoritative answer, as it always was.  `injected` is the
    half the window could not previously see: **whether this submission ran a
    turn of its own or was folded into one that was already running.**  A folded
    submission produces no events — the absorbing turn's stream carries them —
    so a window that waited for events to open a block would show a person's
    message with no answer, and one that always opened a block would draw the
    same answer twice.  The server says which, and this is where it arrives.
    """

    text: str
    injected: bool = False


@dataclass(frozen=True)
class Conversation:
    """What a window opens with: the conversation's turns and its current plan.

    **One read, because the plan is drawn beside the history.**  `turns` is the
    context store's and `plan` is the conversation's own file
    (`slife2.libs.turn.plan`), validated here as the shape this build accepts.
    A window and a watcher that open at the same moment must start from the
    same pair, which is why the server answers both together and `Snapshot`
    carries the same two fields.
    """

    turns: list[dict[str, Any]]
    plan: list[dict[str, str]]


class AgentClient(Protocol):
    """The TUI's view of the agent."""

    @property
    def connected(self) -> bool:
        """Whether a live connection is held right now.

        Asked rather than remembered by the caller.  A turn that fails at the
        transport drops the connection here, and a window keeping its own latch
        would go on believing it was connected — every later turn failing the
        same way, against a server nothing is talking to.
        """
        ...

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def switch_model(self, ref: str) -> dict[str, Any]:
        """Make `provider/model` what this machine runs on, and say what changed.

        **The facts are the agent server's**, because it is the only place that
        says what a switch does to a conversation already running: `default`,
        `previous`, and how many conversations moved.  What the *window* draws
        with them is the window's (`slife2.libs.harness.i18n`), like every other line it
        shows.  A refusal arrives as a `ToolError` — the server answered, the
        connection is fine, and its sentence is written for a person to read —
        which is what this used to infer from a `[refused]` prefix in the text.

        **It needs the agent server and not the model**, which is the whole
        reason the key exists: switching away from a model that is down is the
        one thing to do about it, and it has to work precisely then.  Nothing
        here calls the model.
        """
        ...

    async def models(self) -> list[dict[str, Any]]:
        """The models the config defines, for the model picker.

        **The agent server's answer, read at the key.**  It is the process that
        resolves a reference and writes `default:`, and it reads the file for
        this answer — so the rows and the switch cannot disagree about what
        exists, and a model the model itself added or removed a moment before
        the key is offered as it is now rather than as start-up saw it.

        Each row has `ref`, `provider`, `model`, `name`, `marks` (any of
        `default`, `reasoning`, `image`), `context_window` and `max_tokens`.
        A list this build cannot read raises rather than answering empty: a
        config with no models is a real, empty list, and the two must not look
        alike (SDD Appendix C).
        """
        ...

    async def subagents(self) -> list[dict[str, Any]]:
        """The subagents this agent has made, for the conversation picker.

        **The agent server's answer, not the mesh's.**  A subagent is a
        directory carrying its record, and the server that owns the
        conversations is the one that reads those directories; the model's
        `subagent_list` is a different question — it connects the mesh and wakes
        members to answer, neither of which a picker may do.

        Each entry has `name`, `model` (empty for the maker's own) and `role`.
        A list this build cannot read raises rather than answering
        empty: an agent with no subagents is a real, empty list, and the two
        must not look alike (SDD Appendix C).
        """
        ...

    async def transcript(self) -> Conversation:
        """The turns this conversation is made of, and its plan, for a window.

        Empty turns are the honest answer for a new name and not a failure, and
        so is an empty plan.  Read once, when the window opens: the history is
        the server's, so a window that failed to read it has lost nothing but
        the sight of it.

        **A read that is missing `turns` or `plan` is not that empty.**  A name
        with no history is answered with a real turn list that happens to be
        empty (`slife2.plugins.agent.core.transcript`, over `restore`'s own
        `{"turns": []}`), and a conversation with no plan with a real empty
        list; a payload whose `turns` or `plan` cannot be read is damage, and
        reading it as empty is a window that shows a blank history or no plan
        and marks itself restored (SDD Appendix C: a value that cannot be read
        is not a value that is absent).
        """
        ...

    async def run_turn(
        self,
        prompt: str,
        on_event: Callable[[TurnEvent], None],
        *,
        channel: str = WINDOW_CHANNEL,
        images: list[str] | None = None,
        receipt: str = "",
    ) -> TurnReply:
        """Run a turn, calling `on_event` as it goes.

        Returns the final assistant text and whether a running turn took this
        message instead of this call running one.  The text is authoritative —
        `on_event` is a display channel and its events may be dropped or
        delayed.  A reply without it is not an answer, and it raises rather than
        returning `""`, which the window would draw as a question with no answer
        and no error.

        `receipt` is the window's own id for this submission.  The server echoes
        it on a `MessageCutIn` event when a running turn folds the message in, so
        the window can match that delivery to the request it answered; it is
        absent for every caller that does not draw.

        `channel` is where the message came in on.  The window passes its own for
        what the person typed, and something else when it is running a message
        another channel handed it (`slife2.tui.app.deliver`) — the turn is
        recorded with it and the line wears it as a bubble.

        `images` are `data:` URLs to send with the prompt.
        """
        ...

    async def answer_approval(self, request_id: str, approved: bool) -> str:
        """Answer the `_approve` request a turn is waiting on, and say what happened.

        **`request_id` is the token the event carried**, not the tool call's id:
        a provider may reuse a call id in a later response, and a delayed answer
        naming it must not decide a question its person never saw.

        **It is a call of its own because the turn's channel runs one way**: the
        request arrives as a progress notification (`ToolApprovalRequested`), and
        a notification cannot carry an answer back.  So the window answers here,
        on the same connection, while the turn that asked is still parked inside
        `send_message` — which is why this must not wait for anything the server
        holds per conversation: the waiting turn holds that.

        The returned sentence is the server's, and it is empty when a waiting
        turn took the answer.  **Losing the race is not an error**: the turn may
        have ended (the person pressed Esc a moment before pressing `y`), and a
        client that raised over it would call a prompt that arrived too late a
        failure of the connection.
        """
        ...

    async def answer_surface(
        self,
        request_id: str,
        action: dict[str, Any] | None,
        cancelled: bool = False,
    ) -> str:
        """Answer the blocking surface a turn is waiting on.

        `request_id` is the token the `SurfaceRequested` carried, for
        `answer_approval`'s reason.

        The same handshake and the same race semantics as `answer_approval`: the
        request arrives as a progress event (`SurfaceRequested`), the answer is
        this call, and an empty sentence means a waiting turn took it.  `action`
        is the renderer's resolved action; `cancelled` is the user dismissing
        the surface.
        """
        ...


class WatchClient(Protocol):
    """A screen's view of one conversation it is not running.

    A second Protocol rather than three more methods on :class:`AgentClient`,
    because the two callers are different in kind: the window *runs* its
    conversation, and a watch screen only reads somebody else's.  The screen
    gets its own client — and therefore its own connection — so a watch that
    drops cannot take the window's turn with it.
    """

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def watch(self, on_item: Callable[[WatchItem], None]) -> None:
        """Hold this conversation's watch open, calling `on_item` as it goes.

        **Does not return while the conversation is watchable.**  The first item
        is a `Snapshot` of the stored history, then `TurnStarted` and the turn
        events (`slife2.libs.turn.watch`).  It returns when the server closes the
        conversation — a removed subagent's last frame is `Closed` — and a
        cancelled call is the detach.
        """
        ...


class AgentTaskClient(Protocol):
    """The picker's view of the agent-task server.

    A second connection rather than methods on :class:`AgentClient`, because
    the tasks are another plugin's state: the agent server lists conversations
    and the agent-task server lists the turns it is running, and a picker that
    asked one of them about the other would be reading a table that does not
    hold it.  It is separate from :class:`WatchClient` too: the list is one
    call, and the watch screen opens its own client for the stream.
    """

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def tasks(self) -> list[dict[str, Any]]:
        """The tasks this agent has, as `agent_task_list` answers.

        Each row has at least `name` and `status`; `running` is the only state a
        watch can join.  A list this build cannot read raises rather than
        answering empty: an agent with no tasks is a real, empty list, and the
        two must not look alike (SDD Appendix C).
        """
        ...


class ServersClient(Protocol):
    """The status bar's view of the tool servers the hub knows about.

    **A read, and one question.**  Adding, switching and retrying a server is
    the model's surface (`mcp_*`, `rest_api_*`); the window asks only how many
    are answering, so that "why is my tool missing" has an answer that does not
    need a turn.  A failure here is a status bar that says nothing, never a
    window that cannot run: the capability is the agent's, and this is a fact
    about it.
    """

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def counts(self) -> ServerCounts:
        """Every configured server, reduced to the row a status bar can draw.

        **`fresh=False` is the window's ask**: it reads the states the hub last
        recorded and starts a refresh in the background, because a display must
        not hold itself open for a plugin round trip while somebody is typing.
        The hub's own `servers()` stays the fresh answer for the model.
        """
        ...


def _progress[T](
    decode: Callable[[str], T | None], deliver: Callable[[T], None]
) -> ProgressHandler:
    """Build a stream's handler from its line decoder and its sink.

    Every stream here is progress notifications whose `message` is one line in
    a vocabulary one module owns; a line this build has no word for is dropped
    rather than killing the view, which is that decoder's contract
    (`slife2.libs.turn.events.decode`).  The three streams read different
    vocabularies and hand the result to different callbacks, and differ in
    nothing else — so the "drop the unreadable, forward the rest" half is
    spelled here, once.
    """

    async def on_progress(
        progress: float, total: float | None, message: str | None
    ) -> None:
        item = decode(message or "")
        if item is not None:
            deliver(item)

    return on_progress


async def _keepalive(progress: float, total: float | None, message: str | None) -> None:
    """A progress handler whose only job is to exist.

    What arrives on the mesh's held call is the plugin's keepalive — the write
    that makes a dead window noticeable at the far end
    (`slife2.plugins.a2a.server._hold_open`) — so receiving it is the signal,
    and there is nothing to decode.  A caller that sent *no* progress token
    would get no keepalive at all, because `report_progress` is then a silent
    no-op; sending this handler is what makes the departure a fact rather than
    a hope.
    """
    return


class _MCPClient:
    """One held connection to one of our servers, and the rule every call follows.

    **A transport failure drops the connection; a `ToolError` does not.**
    `ToolError` is the server *answering* — a refusal it wrote for a person to
    read — and the connection is fine, so dropping it would turn a bad request
    into a reconnect storm on every retry.  Anything else is the transport
    itself, and dropping the client is what lets the app's lazy retry reconnect
    instead of believing it is connected to a server nothing is talking to
    (see `run_turn`).

    **The rule lives here, once, because the callers that need it differ only
    in their arguments.**  It used to be copied into every streaming call and
    into the task list — six copies of one `try`/`except`, exactly the shape
    the next caller copies wrongly.  `_call` owns the rule now and `_stream_call`
    states what is a stream's alone; `close`, which every client spelled
    identically too, is the other half of the connection.
    """

    #: None means not connected.  `connect` sets it; `close` clears it before
    #: awaiting, so a second close or a call failing during the first sees
    #: "not connected" rather than a client being torn down twice.
    _client: Client | None = None

    async def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            await close_server(client)

    async def _call(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        timeout: float | None,
        meta: dict[str, Any] | None = None,
        progress: ProgressHandler | None = None,
    ) -> Any:
        """Call one tool, with the transport rule stated in one place.

        `payload` is the arguments; `meta` is the out-of-band identity a shared
        server needs to know which conversation is asking; `progress` is the
        handler that both receives a stream and — by existing — makes the
        server's `report_progress` anything but a silent no-op.  `timeout` is
        the caller's, because the two intentions here have different clocks: a
        management call has a patience, a stream has none (`_stream_call`).
        """
        if self._client is None:
            raise ConnectionError("not connected")
        try:
            return await self._client.call_tool(
                name,
                payload,
                meta=meta,
                progress_handler=progress,
                timeout=timeout,
            )
        except ToolError:
            raise
        except Exception:
            await self.close()
            raise

    async def _stream_call(
        self,
        name: str,
        payload: dict[str, Any],
        progress: ProgressHandler | None = None,
        *,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        """Call one tool that streams until the view that made it goes away.

        **No deadline**, because the call lasts exactly as long as the screen:
        the management patience would detach a view that had merely been open
        for a while.  **A progress handler is attached**, because passing one
        is what makes the SDK attach a progress token and every server's
        `report_progress` is a silent no-op without it — a stream minus its
        handler is a view handed nothing while every submit still succeeds.

        The transport rule is `_call`'s.
        """
        return await self._call(
            name, payload, timeout=None, meta=meta, progress=progress
        )


class MCPAgentClient(_MCPClient):
    """An :class:`AgentClient` backed by an MCP connection.

    **This class holds an identity, not a conversation.**  The server keeps the
    history — that is what makes a message sent to a busy agent wait its turn
    instead of displacing it — and it addresses that history by the conversation id
    this client already knows: who it is (`agent`) and which of that agent's
    conversations it is (`subagent`).

    So there is nothing here to lose.  The id this class used to be handed was a
    thing that could go stale — a daemon restart, an idle window — and every
    caller then had to carry a path for "your conversation is gone".  A name
    cannot go stale: the server starts the conversation when a message arrives
    under a key it has not seen, so "the first message of a new session" and
    "the first message after a restart" are the same code path and the same
    non-event.
    """

    def __init__(
        self,
        url: str,
        *,
        agent: str = DEFAULT_AGENT,
        subagent: str = "",
        model: str = "",
        timeout: float | None = None,
        watched: bool = True,
    ):
        self._url = url
        #: Whether this caller can be asked a question mid-turn and will answer
        #: it — the `watched` its turns carry.  True for a window with a person
        #: at it; **False for `--headless`**, which draws nothing and reads no
        #: key, so a `_approve` row would park on a question nobody answers.
        #: An unwatched turn follows §7.7's no-person rule: the call runs
        #: unasked (or, on an unattended org post, is refused with the
        #: delegation sentence) and a blocking surface is refused at once.
        self._watched = watched
        #: Who this client is.  It selects the conversation's system prompt and
        #: is the name its turns are recorded under.
        self._agent = agent
        #: Which of that agent's conversations.  Empty for the one a person is
        #: watching; a name for a subagent's, which is a different conversation
        #: with its own history and its own store.  A window is always the
        #: former; the watch screen is the one caller that picks a name, which
        #: is why the window does not expose this as a flag.
        self._subagent = subagent
        #: Which model to ask for, as `provider/model`.  The server reads it when
        #: a conversation *starts*, so sending it every turn is idempotent rather
        #: than wrong.  What changes a model is `model_switch`, and it is why
        #: `switch_model` moves this too: the next conversation to start — after
        #: an idle conversation is let go, or a window reopened — must start on
        #: the model that was just chosen, and not on the one this client was
        #: built with.
        self._model = model
        # None means "the registry's management patience", resolved here
        # rather than in the signature: a def-time default captures the value at
        # import (`slife2.helpers.timeouts` states the rule).
        self._timeout = _T.timeouts.work.management if timeout is None else timeout
        #: Serialises `connect`, which has an await between its check and its
        #: use.  See the comment there.
        self._connecting = asyncio.Lock()

    @property
    def conversation_id(self) -> tuple[str, str]:
        """The conversation this client serves, as every server here spells it."""
        return (self._agent, self._subagent)

    @property
    def connected(self) -> bool:
        """Whether a live connection is held.  See `AgentClient.connected`."""
        return self._client is not None

    async def connect(self) -> None:
        """Open the connection, or raise with a message worth showing.

        The URL is in the error because "connection refused" without an address
        is the least useful thing a terminal can say, and so is a bare timeout.
        Both come from `slife2.libs.plugin.protocol.open_server`, which is where every
        client in this system connects to a peer and where the rule about what
        to do when one is missing lives.
        """
        if self._client is not None:
            return
        # Under a lock, because the check above and the connection below are
        # separated by an await and two callers overlap in that gap: a prompt
        # typed while `on_mount`'s connect worker is still handshaking is the
        # ordinary case on a slow start.  Without this both calls enter a client
        # and `self._client` keeps whichever finished last — the other is
        # unreachable, so `close` never closes it and its task group and
        # connection live on for the session.
        async with self._connecting:
            if self._client is not None:
                return
            self._client = await open_server(
                self._url,
                name=AGENT_SERVER_NAME,
                fallback_tool="send_message",
                # **No clock on the connection**, because a connection-level
                # deadline is a deadline on *every* call that crosses it — turns
                # included (see `slife2.helpers.timeouts.work.management`).  Each call states
                # its own patience below, which is where a number that applies to
                # one thing belongs.
                timeout=None,
            )

    async def _call_tool(self, name: str, payload: dict[str, Any]) -> Any:
        """Call one management tool on the management patience.

        The transport rule is `_call`'s; what belongs here is the deadline — an
        ordinary ask of our own daemon, and why
        `slife2.helpers.timeouts.work.management` is the number.
        """
        return await self._call(name, payload, timeout=self._timeout)

    async def switch_model(self, ref: str) -> dict[str, Any]:
        result = await self._call_tool("model_switch", {"ref": ref})
        answer = getattr(result, "data", None)
        # **The answer *is* the adoption.**  A refused switch raises out of
        # `_call_tool` (`ToolError`, re-raised untouched), so reaching this line
        # means the server switched and the reference is the one to carry.  A
        # shape this build cannot read raises rather than adopting: `_unreadable`
        # has the argument (SDD Appendix C).
        if not isinstance(answer, dict) or "default" not in answer:
            raise _unreadable("answer with the switch it made", result)
        self._model = ref
        return answer

    async def transcript(self) -> Conversation:
        """Read the conversation back, for the window that has just opened.

        The transport rule is `_call`'s: a failure that is not the server
        *answering* means the connection is gone, and a client that kept it
        would look connected to a server nothing is talking to for the rest of
        the session.

        A `turns` that is not a list raises rather than answering `[]`: an empty
        read is a name with no history, and a damaged one read as empty is a
        window that shows nothing and calls itself restored for the session.
        `plan` is read the same way — and through the plan's own validator, so a
        plan this build would not have written is not drawn as one it did.  The
        checks are outside `_call_tool`, so the connection stays — the server
        answered, and it is the answer this build cannot read.
        """
        result = await self._call_tool(
            TRANSCRIPT, {"agent": self._agent, "subagent": self._subagent}
        )
        payload = result.data
        turns = payload.get("turns") if isinstance(payload, dict) else None
        if not isinstance(turns, list):
            raise _unreadable("return a turn list", payload)
        raw_plan = payload.get("plan") if isinstance(payload, dict) else None
        if not isinstance(raw_plan, list):
            raise _unreadable("return a plan", payload)
        try:
            items = plan.from_wire(raw_plan, where="the plan")
        except plan.PlanError as exc:
            raise _unreadable("return a plan", payload) from exc
        return Conversation(list(turns), items)

    async def models(self) -> list[dict[str, Any]]:
        """Read the models the config defines.  See `AgentClient.models`.

        The transport rule is `_call`'s: a failure that is not the server
        answering drops the connection, because a client that kept it would look
        connected to a server nothing is talking to for the rest of the session.
        The shape check is outside that, so a damaged answer keeps the link —
        the server answered, and it is the answer this build cannot read.
        """
        result = await self._call_tool("model_list", {})
        payload = result.data
        found = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(found, list) or not all(
            isinstance(one, dict) and isinstance(one.get("ref"), str) for one in found
        ):
            raise _unreadable("return a model list", payload)
        return list(found)

    async def subagents(self) -> list[dict[str, Any]]:
        """Read the subagent list.  See `AgentClient.subagents`.

        The transport rule is `_call`'s: a failure that is not the server
        answering drops the connection, because a client that kept it would look
        connected to a server nothing is talking to for the rest of the session.
        The shape check is outside that, so a refusal keeps the link — the
        server answered, and it is the answer this build cannot read.
        """
        result = await self._call_tool("subagents", {"agent": self._agent})
        payload = result.data
        found = payload.get("subagents") if isinstance(payload, dict) else None
        if not isinstance(found, list) or not all(
            isinstance(one, dict) and isinstance(one.get("name"), str) for one in found
        ):
            raise _unreadable("return a subagent list", payload)
        return list(found)

    async def answer_approval(self, request_id: str, approved: bool) -> str:
        """Answer one `_approve` request.  See `AgentClient.answer_approval`."""
        result = await self._call_tool(
            "answer_approval",
            {
                "agent": self._agent,
                "subagent": self._subagent,
                "request_id": request_id,
                "approved": approved,
            },
        )
        # **The empty sentence is a real answer — a waiting turn took it — so
        # a shape this build cannot read is refused, not read as that empty.**
        # The server writes `text` on both outcomes; a payload without one is
        # a different build, and reporting it as "the turn moved on" would
        # present a failure as a verdict (SDD Appendix C, invariant 11).
        payload = result.data
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise _unreadable("answer the approval", payload)
        return text

    async def answer_surface(
        self,
        request_id: str,
        action: dict[str, Any] | None,
        cancelled: bool = False,
    ) -> str:
        """Answer one blocking surface.  See `AgentClient.answer_surface`."""
        result = await self._call_tool(
            "answer_surface",
            {
                "agent": self._agent,
                "subagent": self._subagent,
                "request_id": request_id,
                "action": action,
                "cancelled": cancelled,
            },
        )
        # The empty sentence is a real answer, exactly as it is for an approval;
        # a payload without `text` is a different build rather than that empty.
        payload = result.data
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise _unreadable("answer the surface", payload)
        return text

    async def watch(self, on_item: Callable[[WatchItem], None]) -> None:
        """Hold this conversation's watch open.  See `WatchClient.watch`.

        A transport failure drops this client — the screen's own, never the
        window's — so a watch that goes away cannot cost a running turn.
        """
        await self._stream_call(
            "watch",
            {"agent": self._agent, "subagent": self._subagent},
            _progress(decode_watch, on_item),
        )

    async def run_turn(
        self,
        prompt: str,
        on_event: Callable[[TurnEvent], None],
        *,
        channel: str = WINDOW_CHANNEL,
        images: list[str] | None = None,
        receipt: str = "",
    ) -> TurnReply:
        payload: dict[str, object] = {
            "agent": self._agent,
            "subagent": self._subagent,
            "prompt": prompt,
            # Where this turn came in on, as the caller knows it.  For a message
            # the person typed that is this window; for one another channel
            # handed the window, it is that channel's key, and the window is only
            # the thing running it.
            "channel": channel,
            # **Only a window with a person at it can be asked and will answer.**
            # A terminal draws the `_approve` prompt and answers it with
            # `answer_approval` below, so a turn whose model asks to be checked
            # waits for a person here rather than running unasked — which is the
            # only reason the meta-parameter exists.  A `--headless` window has
            # nobody to press the key and declares False, like every other
            # caller in the system, and its turns grant the request.
            "watched": self._watched,
        }
        # Omitted rather than sent empty: an empty string and an absent key mean
        # the same thing to the server — "you choose" — and a payload that says
        # nothing once is clearer than one that says it twice.
        if self._model:
            payload["model"] = self._model
        if images:
            payload["images"] = images
        # Absent for a caller that does not draw, and for the server it means
        # exactly that: there is nobody to echo the receipt to.  One key fewer
        # than sending `""` and no second spelling to read back.
        if receipt:
            payload["receipt"] = receipt

        result = await self._stream_call(
            "send_message", payload, _progress(decode, on_event)
        )

        # **The turn's answer is `text`, and a payload without it is refused.**
        # Reading it as `""` draws a question with no answer and no error — a
        # failed turn presented as a finished one (SDD Appendix C).  Raised here,
        # after the call, so the connection stays: the server answered, and it
        # is the answer this build cannot read.
        payload = result.data
        if not isinstance(payload, dict):
            raise _unreadable("answer the turn", payload)
        text = payload.get("text")
        if not isinstance(text, str):
            raise _unreadable("answer the turn", payload)
        # **A folded reply is not a missing one**, and the flag travels with the
        # text for the same reason the text is read here rather than from the
        # events: the window has to know whether to open a block, and no event
        # can tell it when there are none.  The server's one reply literal
        # always writes it, so a missing or non-bool flag is an answer this
        # build cannot read — reading it as False draws a folded reply as its
        # own turn.
        injected = payload.get("injected")
        if not isinstance(injected, bool):
            raise _unreadable("answer the turn", payload)
        return TurnReply(text=text, injected=injected)


class MCPAgentTaskClient(_MCPClient):
    """The agent-task server's list and one task's watch, over MCP.

    **Two lifetimes in one class.**  The picker makes one with no `name`, calls
    :meth:`tasks`, and closes it; the watch screen makes one with a name and
    holds :meth:`watch` open for the screen's life.  Keeping the list here means
    the tasks are read from the server that holds them, not from the agent
    server's subagent directories — the two are different questions with
    different answers.

    The transport rule is `_call`'s: a failure that is not the server answering
    drops the connection, so a later call reconnects instead of talking to a
    dead one.  The watch call is the one with no deadline: it lasts as long as
    the view does.
    """

    def __init__(
        self,
        url: str,
        *,
        agent: str = DEFAULT_AGENT,
        name: str = "",
        timeout: float | None = None,
    ) -> None:
        self._url = url
        self._agent = agent
        #: Which task this client watches; empty for the picker's list-only
        #: client.  The task's name is its handle in the registry.
        self._name = name
        self._timeout = _T.timeouts.work.management if timeout is None else timeout

    async def connect(self) -> None:
        if self._client is not None:
            return
        self._client = await open_server(
            self._url,
            name=AGENT_TASK_SERVER_NAME,
            fallback_tool=AGENT_TASK_LIST,
            # No clock on the connection: a connection-level deadline is a
            # deadline on every call that crosses it, and the watch is one.
            timeout=None,
        )

    async def tasks(self) -> list[dict[str, Any]]:
        """Read the task list.  See :class:`AgentTaskClient`.

        The list is one management call, so it keeps the management patience
        and carries the conversation id a shared server needs to know whose
        tasks are being asked about.
        """
        result = await self._call(
            AGENT_TASK_LIST,
            {},
            timeout=self._timeout,
            meta=conversation_meta(self._agent),
        )
        payload = result.data
        found = payload.get("tasks") if isinstance(payload, dict) else None
        if not isinstance(found, list) or not all(
            isinstance(one, dict) and isinstance(one.get("name"), str) for one in found
        ):
            raise _unreadable(
                "return a task list", payload, server="the agent-task server"
            )
        return list(found)

    async def watch(self, on_item: Callable[[WatchItem], None]) -> None:
        """Hold one task's watch open.  See :class:`WatchClient`."""
        await self._stream_call(
            "watch",
            {"name": self._name},
            _progress(decode_watch, on_item),
            meta=conversation_meta(self._agent),
        )


class MCPServersClient(_MCPClient):
    """The hub's `servers` answer, reduced to what a status bar draws.

    **One short read at a time.**  The window opens it when it wants the count
    and closes it when the window goes away; it holds no session of its own and
    takes no part in any turn.  `fresh=False` keeps the ask cheap: the hub
    answers from the states it last recorded and starts its own refresh in the
    background, where waiting for one would hold a fraction in the bar hostage
    to somebody else's `npx`.

    **The rows are not kept.**  What a person acts on is a count and, when one
    server is the problem, its name — the kind, transport, error and log belong
    to the hub's own answer, which the model can read (`servers()`), and a
    second copy in the window would be a second thing to keep in step.
    """

    def __init__(self, url: str, *, timeout: float | None = None) -> None:
        self._url = url
        #: The management patience, resolved here rather than in the signature
        #: (`slife2.helpers.timeouts` states the rule).
        self._timeout = _T.timeouts.work.management if timeout is None else timeout

    async def connect(self) -> None:
        if self._client is not None:
            return
        self._client = await open_server(
            self._url,
            name=TOOLHUB_SERVER_NAME,
            fallback_tool=LIST_TOOLS,
            # No clock on the connection: the per-call patience below is the one
            # this client wants, and a connection-level deadline would apply to
            # every call that crossed it (`make_client`'s rule).
            timeout=None,
        )

    async def counts(self) -> ServerCounts:
        """Read the hub's rows and reduce them.  See :class:`ServersClient`.

        The reduction is `ServerCounts.from_rows`, where the states' vocabulary
        is read: an unknown word is `connecting`, not a failure this build
        invented, and a row without a name or state is a refused answer rather
        than a hole the bar fills with zero.
        """
        if self._client is None:
            await self.connect()
        result = await self._call(SERVERS, {"fresh": False}, timeout=self._timeout)
        return ServerCounts.from_rows(tool_payload(result).get("servers"))


class WindowClient(Protocol):
    """The window's view of its own inbox, from the receiving end."""

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def attach(self, on_handover: Callable[[Handover], None]) -> None:
        """Announce this window and be handed messages until it goes away.

        **Does not return while the window is up**, and that is the mechanism
        rather than an oversight: the session *is* this call, so a message handed
        over by a channel arrives as a progress notification on it and is passed
        straight to `on_handover` — which is the app's `deliver`, the same method
        the person's own typing goes through.

        Returns, or raises, only when the window is done: a cancelled call is the
        detach (`slife2.plugins.tui.server`).
        """
        ...

    async def answer_sign(self, ticket: int, approved: bool, reason: str = "") -> str:
        """Answer the signature row the window is showing.

        **A call of its own, on a connection of its own**: `attach` holds this
        client's one call open for the window's life, so the answer cannot ride
        it.  The returned sentence is the plugin's — empty when a waiting row
        took the answer, which is the same race every answer here has.
        """
        ...


class MeshClient(Protocol):
    """The window's view of the A2A mesh, from the end that keeps it up."""

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def hold(self) -> None:
        """Put this window's agent on the mesh, and keep it there.

        **Does not return while the window is up**, and that is the mechanism
        rather than an oversight: `slife2.plugins.a2a.server`'s `join` is the other end of
        it, so the mesh connection lives exactly as long as this call and
        cancelling it is the departure.  A window that quits, is killed, or loses
        the stream therefore takes its agent *offline* with nothing to send, which
        is what makes `✗ offline` true rather than noticed late — the same
        lifetime `attach` has on the window's own inbox.

        Returns, or raises, only when the window is done — or when the mesh
        refused the agent, which arrives as a `ToolError` carrying the reason.
        """
        ...


class MCPWindowClient(_MCPClient):
    """A :class:`WindowClient` backed by an MCP connection.

    Holds an identity and nothing else — which window this is — because
    everything a message does afterwards belongs to the app: this class never
    sees the queue, the turn or the transcript.
    """

    def __init__(self, url: str, *, agent: str = DEFAULT_AGENT):
        self._url = url
        #: Whose conversation this window is showing, which is the whole of what
        #: it tells the plugin: one session per agent, and this is the key.
        self._agent = agent
        #: The second connection, for answers that cannot ride `attach`'s held
        #: call.  Opened on the first signature and kept for the window's life.
        self._answer_client: Client | None = None

    async def connect(self) -> None:
        """Open the connection, or raise with a message worth showing.

        The named-peer check is the point: a `tui:` address pointed at anything
        else fails here, by name, rather than as a window that silently receives
        nothing (`slife2.libs.plugin.protocol.identifies`).
        """
        if self._client is not None:
            return
        self._client = await open_server(
            self._url, name=TUI_SERVER_NAME, fallback_tool=ATTACH
        )

    async def attach(self, on_handover: Callable[[Handover], None]) -> None:
        await self._stream_call(
            ATTACH, {"agent": self._agent}, _progress(decode_handover, on_handover)
        )

    async def answer_sign(self, ticket: int, approved: bool, reason: str = "") -> str:
        if self._answer_client is None:
            self._answer_client = await open_server(
                self._url, name=TUI_SERVER_NAME, fallback_tool=ANSWER_SIGN
            )
        client = self._answer_client
        try:
            answer = await client.call_tool(
                ANSWER_SIGN,
                {
                    "agent": self._agent,
                    "ticket": ticket,
                    "approved": approved,
                    "reason": reason,
                },
                timeout=_T.timeouts.transport.window,
            )
        except ToolError:
            raise
        except Exception:
            # **The same transport rule every other call keeps.**  A link that
            # failed at the transport is dead; keeping it would make every
            # later signature fail the same way for the life of the window,
            # with only `approval_undelivered` to say so and the peer's `sign`
            # call timing out behind it.
            if self._answer_client is client:
                self._answer_client = None
            with contextlib.suppress(Exception):
                await close_server(client)
            raise
        payload = tool_payload(answer)
        # **The empty sentence is a real answer — a waiting row took it — so a
        # shape this build cannot read is refused, not read as that empty.**
        # The server writes `text` on both outcomes; a payload without one is a
        # different build, and reporting it as "the row was answered" would
        # lose the person's verdict with nothing saying so.
        text = payload.get("text")
        if not isinstance(text, str):
            raise _unreadable("answer the signature", payload)
        return text

    async def close(self) -> None:
        if self._answer_client is not None:
            with contextlib.suppress(Exception):
                await close_server(self._answer_client)
            self._answer_client = None
        await super().close()


class MCPMeshClient(_MCPClient):
    """A :class:`MeshClient` backed by an MCP connection to the A2A plugin.

    **Held rather than opened per call**, which is the opposite of
    `slife2.libs.harness.handover`'s way and deliberately so: a hand-over happens once per
    message and a connection that dropped costs one retry, where being *on* the
    mesh is a state other people can see — an agent that reconnected per message
    would be watched coming and going by every peer on it.

    What the mesh does with the agent name is the a2a plugin's business, and none
    of it is here: this class knows where the door is and how long to hold it.
    """

    def __init__(self, url: str, *, agent: str = DEFAULT_AGENT):
        self._url = url
        #: Whose mesh this window is responsible for.  The name *is* the mesh
        #: identity (`slife2.plugins.a2a.mesh`), so this is not a label: it is the MQTT
        #: client id and the last segment of the request topic a peer will use.
        self._agent = agent

    async def connect(self) -> None:
        """Open the connection, or raise with a message worth showing.

        The named-peer check is the point here too: an `a2a_peer_agent:` address pointed at
        something else — a stale port, another plugin — fails by name rather than
        as a window whose agent silently never appears on the mesh
        (`slife2.libs.plugin.protocol.identifies`).
        """
        if self._client is not None:
            return
        self._client = await open_server(
            self._url, name=A2A_SERVER_NAME, fallback_tool=JOIN
        )

    async def hold(self) -> None:
        await self._stream_call(JOIN, {"agent": self._agent}, _keepalive)
