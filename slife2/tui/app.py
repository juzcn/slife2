"""The Textual application.

Four things here are worth knowing before changing them:

1. **The MCP client is created in `on_mount`, never in `__init__`.**  Its anyio
   task group has to live in the app's event loop, and `__init__` runs before
   there is one.
2. **Every submission is sent at once; the server's inbox is the only queue.**
   Two turns' event streams cannot be ordered into one transcript, so holding
   a message until the running turn ended would make the window the one caller
   excluded from the agent server's cut-in mechanism: a message typed here
   could not reach the running turn, while a peer's could. Every message —
   typed, handed over by a channel, from a headless window — is submitted
   immediately, and the server's lock orders the turns while its inbox holds a
   message for the running turn's next iteration boundary. What the window
   keeps is only the *display's* order: one block at a time, in submission
   order, and a message the running turn folded in is drawn by the cut-in
   event inside that turn rather than as a block of its own.
3. **Every event is stamped with the submission it belongs to.**  Textual
   delivers events as queued messages, so a delta from the turn that just
   finished can be handled after the *next* turn's block is already open — and
   land in it.  The ticket is what makes that a held event or a dropped fragment
   instead of a wrong transcript; the flush before a turn is declared over is
   what makes "finished" mean its events have been applied.
4. **`ctrl+c` interrupts the running turn, never the queue.**  The message the
   user is still waiting on must not go with the one they gave up on.  With no
   turn running it quits, because a user cannot stop a runaway turn otherwise.
   It is also the copy key — a selection in the prompt or in the transcript is
   copied and nothing is interrupted — and that first refusal is why `escape` is
   bound to the interrupt alone: the one that always fires, and the one that
   cannot close the window.

**And another process can hand this window a message**, which is how a channel
like WeChat reaches the screen: the message goes into the same queue the person's
own typing goes into and is run as the same kind of turn, so there is one path and
one display for both.  It arrives on a call this window *holds open* to
`slife2-tui` — the plugin that owns a session per agent — and the channel rides
along, so the line wears the right bubble and the turn is recorded with where it
came from.

**And the window can be run with no terminal** (`slife2 --headless`), which is
the same window: there is no `headless` field here and no branch, because a run
with nobody in front of it is not a different kind of window.  It is the same
three connections, the same queue, the same turns, the same prompts; the driver
writes nothing and reads nothing.  What it is told is the one fact a prompt
cannot answer for the server: nobody can press an approval row or fill a surface
here, so its turns are constructed with `watched=False` (`slife2.tui.client`)
and follow the no-person rule of SDD §7.7 — `_approve` runs unasked and a
blocking surface is refused at once.  What tells a *model* that nobody is there
is its system prompt (`AgentClaim.headless`, rendered into the template by
`slife2.plugins.agent`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from fastmcp.exceptions import ToolError
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.driver import Driver
from textual.message import Message as TextualMessage
from textual.worker import Worker

import slife2.helpers.timeouts as _T
from slife2.clients.toolclient import ServerCounts, ToolCounts
from slife2.libs.a2ui.envelope import SurfaceEnvelope
from slife2.libs.harness import notes
from slife2.libs.harness.i18n import t
from slife2.libs.harness.signature import SignatureRequest
from slife2.libs.host.config import DEFAULT_AGENT, prompt_budget
from slife2.libs.host.runtime import DamagedRecord, read_claim
from slife2.libs.plugin.vocabulary import NOTE, RUNNING, SIGN, Handover
from slife2.libs.turn.events import (
    ApprovalDelegated,
    ContextRebuilt,
    MessageCutIn,
    SurfaceRequested,
    ToolApprovalRequested,
    ToolsCounted,
    TurnEvent,
    TurnFinished,
    UsageReported,
    ViewCompacted,
)
from slife2.tui.client import (
    AgentClient,
    AgentTaskClient,
    MCPAgentClient,
    MCPAgentTaskClient,
    MCPMeshClient,
    MCPServersClient,
    MCPWindowClient,
    MeshClient,
    ServersClient,
    TurnReply,
    WatchClient,
    WindowClient,
)
from slife2.tui.draw import draw
from slife2.tui.restore import redraw, restore
from slife2.tui.screen import SlifeScreen
from slife2.tui.surface.panel import FallbackRenderer, SurfacePanel
from slife2.tui.surface.registry import factory_for
from slife2.tui.theme import css_variables, textual_theme
from slife2.tui.watch import WatchScreen
from slife2.tui.widgets import (
    WINDOW_CHANNEL,
    ApprovalPrompt,
    ChatView,
    ConversationPicker,
    HistoryInput,
    ModelChoice,
    ModelPicker,
    PlanView,
    QuestionStrip,
    StatusBar,
    WatchChoice,
)

logger = logging.getLogger(__name__)


class TurnEventMessage(TextualMessage):
    """A turn event, carried from the client callback into Textual's handling."""

    def __init__(self, ticket: int, event: TurnEvent) -> None:
        self.ticket = ticket
        self.event = event
        super().__init__()


class EventsFlushed(TextualMessage):
    """A marker posted after a turn's events, so the renderer can wait for them.

    Textual's queue is FIFO, so a message posted after every event of a turn is
    handled after them.  That is the one ordering the display needs and the one
    it cannot get from the response's own task wakeup: the response and the
    progress notifications are separate deliveries on one connection.
    """

    def __init__(self, done: asyncio.Future[None]) -> None:
        self.done = done
        super().__init__()


class HistorySnapshot(TextualMessage):
    """The history read for a live-mode redraw, carried into the pump.

    `generation` supersedes an older read; `epoch` names the live turn it was
    requested under, so a read that crossed a turn boundary is fetched again
    rather than drawn over a turn it did not include.
    """

    def __init__(
        self, generation: int, epoch: int, turns: list[dict[str, Any]]
    ) -> None:
        self.generation = generation
        self.epoch = epoch
        self.turns = turns
        super().__init__()


class InboxMessage(TextualMessage):
    """One hand-over, carried from the inbox's push into Textual's handling.

    **A note is a widget write, and a widget write outside this pump is out of
    order.**  The push arrives on the MCP client's task; drawn from there, a note
    about a peer arriving could land above a `TextDelta` already queued, so the
    transcript showed text streamed before the line it preceded.  Carrying it in
    a message is the same road `_on_event` takes for every turn event.
    """

    def __init__(self, handover: Handover) -> None:
        self.handover = handover
        super().__init__()


@dataclass
class _Submission:
    """One message on its way into the conversation, and the window's account of it.

    **The send is the submission.**  The task starts the moment the words arrive,
    whether or not a turn is running: the agent server's inbox is the one queue,
    and a message that reaches it while a turn runs is folded in at that turn's
    next iteration boundary.  What is left here is only the *display's* state —
    which submission's turn is on screen, and whether the running turn has
    already drawn this one as a cut-in.
    """

    ticket: int
    prompt: str
    channel: str
    images: tuple[str, ...] = ()
    task: asyncio.Task[TurnReply] | None = None
    #: This submission's line is on screen — either its own turn opened it, or a
    #: `MessageCutIn` carrying its receipt did while another turn was running.
    #: The second case means its call produces no events and must not open a
    #: second block; `TurnReply.injected` is what says whether an answer is still
    #: owed.
    drawn: bool = False


def context_of(turns: Sequence[Mapping[str, Any]]) -> int:
    """How large the conversation was, from the turns a window has just drawn.

    **The same quantity a live turn reports, and the only place it can come from
    on a window that has run no turn.**  `_context_tokens` is set from the
    stream's `UsageReported` (and settled by `TurnFinished`), so a window that
    has only restored keeps its initial zero — a rebuilt conversation would show
    `0 (0.0%)` directly under a note saying its turns had come back.

    `TurnRecord.context_tokens` is documented as exactly this question ("how
    large the conversation had become by the end of it — the number the *next*
    request would resend"), so the bar reads one quantity either way.  A turn
    stored before that column meant anything answers 0, which is what the bar
    says for a size nobody has measured rather than a guess from an older turn.
    """
    if not turns:
        return 0
    # **The last row may be one `restore` could not draw**, and its size is not
    # a fact either.  `transcript` validates the *list*, not its elements, so a
    # damaged row is this function's to skip the way `restore` skips it; asking
    # a non-mapping for a key killed the drain the row was supposed to cost.
    last = turns[-1]
    if not isinstance(last, Mapping):
        last = next(
            (turn for turn in reversed(turns) if isinstance(turn, Mapping)), None
        )
        if last is None:
            return 0
    value = last.get("context_tokens")
    return value if isinstance(value, int) and value > 0 else 0


def model_choices(rows: Sequence[Mapping[str, Any]]) -> list[ModelChoice]:
    """The picker's rows, from the `model_list` answer the server just gave.

    **Read at the key, not at start-up**, because the config moves under a
    running window: the model itself can `model_set` or `model_remove` one in
    the middle of a conversation, so a list built when the window opened would
    offer a model `model_switch` then refuses.  The server is the reader
    because it is the process that resolves a reference and writes `default:`,
    which is what makes the rows and the switch one answer rather than two.

    `model_list` answers a model's own id as `name` when the config wrote no
    `name:`.  The picker draws a label only where somebody wrote one, and the
    reference beside it already ends in that id, so the fallback is dropped
    here rather than drawn twice.
    """
    choices: list[ModelChoice] = []
    for row in rows:
        model = str(row.get("model") or "")
        name = str(row.get("name") or "")
        marks = row.get("marks") or ()
        choices.append(
            ModelChoice(
                ref=str(row.get("ref") or ""),
                label="" if name == model else name,
                context_window=int(row.get("context_window") or 0),
                prompt_window=prompt_budget(
                    int(row.get("context_window") or 0),
                    int(row.get("max_tokens") or 0),
                ),
                thinking="reasoning" in marks,
                vision="image" in marks,
            )
        )
    return choices


#: What a picker's future resolves to — `ModelChoice` or `WatchChoice`.  The
#: question strip's helper is the one shape both keys share.
_Choice = TypeVar("_Choice")


def _windows_driver_class() -> type[Driver] | None:
    """The Windows driver, quieter in the modes a hard kill would leave on.

    **Kitty is popped at once.**  The protocol's enable is unconditional in
    Textual's Windows driver; VS Code's integrated terminal answers it with
    malformed key events, and a terminal left in the mode after a hard kill
    then sends `CSI … u` reports to the shell.  This app does not need the
    protocol: Shift+Enter reads the modifier from Win32
    (`slife2.tui.widgets._shift_held`).  Popping it immediately keeps the
    terminal out of the mode even when the process is killed before its
    shutdown path runs.

    **Mouse reporting is a held button's motion, never every motion.**  Textual
    also enables `SET_ANY_EVENT_MOUSE` (1003), which reports every pointer move;
    a terminal left in that mode after a hard kill floods the shell with motion
    escape sequences.  `BUTTON_EVENT_MOUSE` (1002) plus SGR encoding (1006)
    still delivers the wheel, clicks and — unlike `VT200_MOUSE` (1000), press
    and release alone — the motion a drag sends while its button is held, which
    is what selecting text is.  A terminal left in it reports on an action
    rather than on every movement.
    """
    if sys.platform != "win32":
        return None
    from textual.drivers.windows_driver import WindowsDriver

    class _QuietWindowsDriver(WindowsDriver):
        def start_application_mode(self) -> None:
            super().start_application_mode()
            self.write("\x1b[<u")
            self.flush()

        def _enable_mouse_support(self) -> None:
            if not self._mouse:
                return
            self.write("\x1b[?1002h")  # press/release + a held button's motion
            self.write("\x1b[?1006h")  # SGR encoding
            self.flush()

        def _disable_mouse_support(self) -> None:
            if not self._mouse:
                return
            self.write("\x1b[?1002l")
            self.write("\x1b[?1006l")
            self.flush()

    return _QuietWindowsDriver


class SlifeApp(App[None]):
    """The conversation window."""

    CSS_PATH = "app.tcss"

    BINDINGS = [
        # Deliberately *not* priority.  The priority pass runs before the
        # focused widget, so binding ctrl+c here with `priority=True` takes the
        # key from the two copy actions that want it first: the focused
        # `TextArea`'s ("copy the selection") and the screen's ("copy the mouse
        # selection").  Both skip themselves when there is nothing selected,
        # and that skip is what lands the key here — so ctrl+c copies when
        # there is a selection and interrupts when there is not.
        Binding("ctrl+c", "interrupt", "Interrupt or quit", show=False),
        # Escape interrupts and only interrupts; see `action_cancel`.  The
        # two keys are separate actions rather than one because escape must not
        # be able to close the window — it is the interrupt to reach for while
        # something is selected, and that has to be safe to press.
        Binding("escape", "cancel", "Interrupt", show=False),
        # The switch, and the key is `s` for switch.  Not ctrl+m, which
        # Textual aliases to enter, and not ctrl+g, which VS Code keeps for its
        # own goto-line.  What it opens is the picker; what applies the choice
        # is the *tool* the model calls (`model_switch`), so a person and a
        # model switching a model are one behaviour with one implementation
        # rather than two that can drift apart.
        Binding("ctrl+s", "switch_model", "Switch model", show=False),
        # The display mode: `classic` is the event transcript this window has
        # always drawn; `live` follows the model's view, redrawing the history
        # after a rebuild and hiding what a compaction hides.  The toggle is
        # also written back to `tui.display:` so the next start restores it.
        Binding("ctrl+l", "toggle_display_mode", "Toggle display mode", show=False),
        # The conversation switcher: `Ctrl+O` opens the list of this agent's
        # subagents and its running agent tasks, and choosing one pushes a
        # read-only screen that watches it (`slife2.tui.watch`).  `o` for open;
        # not a tab bar, because a subagent or a task is a place to look rather
        # than a second prompt to type into, and a screen leaves the window's
        # own conversation running underneath it.
        Binding("ctrl+o", "watch", "Watch a subagent or task", show=False),
        # Home/End go to the transcript rather than to the draft, and
        # `priority` is what makes that true: the priority pass runs *before*
        # the focused widget, and the focused widget is the prompt, whose
        # `TextArea` binds both keys to the ends of the line the cursor is on.
        # TextArea keeps the Emacs spelling of each (Ctrl+A / Ctrl+E), so the
        # bargain — the transcript gets the obvious keys, the draft keeps a way
        # to reach the line's ends — is affordable.
        # PageUp/PageDown need no binding here: they are taken on the prompt
        # itself, because `TextArea` claims them; an expanded tool panel keeps
        # them when its own result is what is being paged.
        Binding("home", "scroll_home", "Scroll to top", priority=True),
        Binding("end", "scroll_end", "Scroll to bottom", priority=True),
        # The approval row's answers, kept here so they survive a blur: every
        # printable key moves the focus to the prompt (`redirect_printable`),
        # and a row-scoped binding is then no longer in the chain — the person
        # presses `y` or `n` and types it instead.  `check_action` leaves both
        # disabled while no call is waiting, so an ordinary draft still gets its
        # `y` and its `n`; while one is, the answer wins wherever focus is.
        Binding("y", "approve_request", "Approve", show=False, priority=True),
        Binding("n", "deny_request", "Deny", show=False, priority=True),
    ]

    def __init__(
        self,
        url: str,
        *,
        agent: str = DEFAULT_AGENT,
        model: str = "",
        model_label: str = "",
        context_window: int = 0,
        thinking: bool = False,
        vision: bool = False,
        tool_counts: ToolCounts | None = None,
        control_url: str = "",
        mesh_url: str = "",
        task_url: str = "",
        servers_url: str = "",
        client_factory: Callable[[], AgentClient] | None = None,
        window_factory: Callable[[], WindowClient] | None = None,
        mesh_factory: Callable[[], MeshClient] | None = None,
        watch_client_factory: Callable[[str], WatchClient] | None = None,
        task_client_factory: Callable[[], AgentTaskClient] | None = None,
        task_watch_client_factory: Callable[[str], WatchClient] | None = None,
        servers_client_factory: Callable[[], ServersClient] | None = None,
        display_mode: str = "classic",
        config_path: str | Path | None = None,
        watched: bool = True,
    ) -> None:
        if display_mode not in ("classic", "live"):
            raise ValueError(
                f"display_mode must be `classic` or `live`, not {display_mode!r}"
            )
        # `App.__init__` takes no title, so it is assigned after the fact; the
        # attribute is reactive and the header picks it up.
        super().__init__(driver_class=_windows_driver_class())
        #: The display mode: `classic` (the existing event transcript) or
        #: `live` (the model's live view, redrawn after rebuilds/compactions).
        #: `Ctrl+L` toggles it and writes it to `config_path` when one was
        #: passed, so the next start restores the last mode.
        self._display_mode = display_mode
        self._config_path = str(config_path) if config_path else ""
        #: The latest projection a compaction hid from the model's view, tracked
        #: even in classic mode so switching to live applies the current view.
        self._live_hidden: set[str] = set()
        #: Bumped for every live-mode history read; a snapshot with an older
        #: generation is dropped.
        self._history_generation = 0
        #: Bumped when a live turn opens or ends, so a history read that
        #: crossed a turn boundary is re-read instead of drawn stale.
        self._live_epoch = 0
        # **The stock widgets wear the window's palette.**  A surface's Inputs,
        # Selects and Buttons are Textual's own widgets, and their default CSS
        # reads the theme rather than `app.tcss`; registering the palette as a
        # theme is what keeps them from looking like a framework demo inside
        # the window (`slife2.tui.theme.textual_theme`).
        self.register_theme(textual_theme())
        self.theme = "slife"
        # The agent's name is the window title.  The window changes nothing else:
        # there is no per-agent port, process or config, because the servers are
        # shared infrastructure and an identity is not a piece of topology.  (The
        # name *is* an identity, and is claimed as one — `claim_agent` — which is
        # a fact about the machine rather than about this window.)
        self.title = f"slife2 - {agent}"
        # (The address is *not* kept as an attribute: the client factory below
        # closes over the parameter.)
        self._agent = agent
        self._model = model
        self._model_label = model_label or model
        #: The model's **prompt budget**, from its config, for the percentage in
        #: the status bar: the window minus the completion request, because a
        #: provider counts both against one window.  Zero when the config does
        #: not say, and then no percentage is shown rather than one against a
        #: number somebody invented.
        self._context_window = context_window
        #: The model's own two capabilities, also from its config: it reasons
        #: natively, and it can be shown a picture.  Both are facts about the
        #: model rather than about a turn, which is why they are read once here
        #: instead of being reported by the server per turn — the TUI is what
        #: decides `@image` is worth offering, and the server is what refuses one
        #: a model cannot read.
        self._thinking = thinking
        self._vision = vision
        #: What the model held against what the catalogue held when this window
        #: opened, from the start-up ask that makes the catalogue
        #: (`slife2._open_catalogue`).  **`None` is "nobody has said yet"**, not
        #: an empty catalogue: the hub always holds at least its own tools, so
        #: the bar shows nothing until the first ask answers — and the start-up
        #: ask is that answer for a window launched the ordinary way.  A turn's
        #: own refreshes replace it live (`ToolsCounted`).
        self._tool_counts = tool_counts
        #: Whether a picker is on screen.  A second ctrl+s would stack a second
        #: one and leave the first's future unresolved, so the second press is
        #: the one that does nothing — a guard, and a reason for it.
        self._switching = False
        #: Whether the subagent picker is being opened, or is on screen.  The
        #: same guard as `_switching` and for the same reason: a second press
        #: while the first is still reading the list would stack a second
        #: picker, and the first's future would never resolve.
        self._choosing = False
        #: The approval row on screen, if one is.  Held so a cancelled turn can
        #: refuse the call it was holding: the loop is parked on that future, and
        #: a prompt nothing ever answers would keep the turn from ending.
        self._approval: ApprovalPrompt | None = None
        #: What the row is asking, kept beside it: `(name, arguments, future)`,
        #: so a prompt whose screen goes away can be mounted again on the one
        #: that is showing.  The verdict is the future, so a second widget is a
        #: second view of one question rather than a second question.
        self._approval_question: (
            tuple[str, dict[str, Any], asyncio.Future[bool]] | None
        ) = None
        #: The signature row, if one is up: the same widget shape as an approval
        #: because it is the same question — y or n — with a peer's approval as
        #: the thing being signed.  `_signature_question` keeps the ticket the
        #: answer goes back on, the request, and the person's verdict.
        self._signature: ApprovalPrompt | None = None
        self._signature_question: (
            tuple[int, SignatureRequest, asyncio.Future[bool]] | None
        ) = None
        #: Signatures that arrived while another row was up.  **One question at
        #: a time**: a second row used to overwrite the first, whose future was
        #: then left pending with no widget — the person could answer only the
        #: newer ticket and the first requester timed out.  The queue shows the
        #: next when the current row is answered.
        self._signature_queue: list[Handover] = []
        #: The blocking surface on screen, if one is.  Like `_approval`, the
        #: turn is parked on its answer; unlike it, the surface is a panel above
        #: the plan strip rather than a row in the transcript, and its submit
        #: ends the question with an action.
        self._surface: SurfacePanel | None = None
        #: The request token the surface panel is answering, kept beside it so
        #: the submit or cancellation knows which future to resolve.
        self._surface_request_id: str | None = None
        #: Set while a cancelled or failed turn's queued events are being
        #: flushed.  The turn is gone, so an approval among them has nobody left
        #: to answer it — `_apply` drops it rather than mounting the row.
        self._turn_over = False
        #: Where this window *attaches* so a message arriving on another channel
        #: can be handed to it (`slife2.plugins.tui.server`) — the plugin's address, and
        #: the window is its client.  Empty means no inbox, which is what a test
        #: wants and what a window started without a config address gets.
        self._control_url = control_url
        #: Where this window puts its agent *on the A2A mesh*, and the two halves
        #: of that are the same object as everywhere else here: the window is the
        #: mesh's client, and holding the call is what keeps the agent online
        #: (`slife2.tui.client.MeshClient`).  Empty means this machine is not on
        #: the mesh at all — no `a2a_peer_agent:` section — and then nothing is held and no
        #: line is drawn, which is the whole of what the absence means.
        self._mesh_url = mesh_url
        #: Injectable so the TUI can be driven by a scripted client, with no
        #: server and no network.  `watched` is the window's own answer to "can
        #: a person answer a question here": True on a terminal, False for
        #: `--headless`, whose turns then run unattended (§7.7) instead of
        #: parking on an approval row nobody can press.
        self._client_factory = client_factory or (
            lambda: MCPAgentClient(url, agent=agent, model=model, watched=watched)
        )
        #: The other half, and injectable for the same reason: the connection
        #: this window *receives* on, held open for as long as it is up.
        self._window_factory = window_factory or (
            lambda: MCPWindowClient(control_url, agent=agent)
        )
        #: And the third: the mesh membership this window holds for its agent.
        self._mesh_factory = mesh_factory or (
            lambda: MCPMeshClient(mesh_url, agent=agent)
        )
        #: The fourth, and it points the other way again: a screen that watches
        #: one of this agent's subagents gets a connection of its own, so a
        #: watch that drops cannot take the window's turn with it.  Injectable
        #: for the scripts, like the other three.
        self._watch_client_factory = watch_client_factory or (
            lambda name: MCPAgentClient(url, agent=agent, subagent=name)
        )
        #: The task half of the same key, and **the fifth and sixth connections**
        #: for the same reason as the fourth: the list is read on one short-lived
        #: client and the screen gets another, so a watch that drops cannot take
        #: the list with it.  Empty `task_url` is a machine whose config has no
        #: agent-task server: the picker then offers subagents only, and there is
        #: no key that looks broken because a plugin is not there.
        self._task_client_factory = task_client_factory
        self._task_watch_client_factory = task_watch_client_factory
        if task_url:
            if self._task_client_factory is None:
                self._task_client_factory = lambda: MCPAgentTaskClient(
                    task_url, agent=agent
                )
            if self._task_watch_client_factory is None:
                self._task_watch_client_factory = lambda name: MCPAgentTaskClient(
                    task_url, agent=agent, name=name
                )
        #: Where the window reads the tool servers' states, or no factory on a
        #: hand-built window with no hub to ask.  **One short-lived client**, and
        #: not a connection held open: the read is a management call, and the
        #: bar it feeds is a courtesy rather than a capability.  The client is
        #: made on the first read and closed with the window.
        self._servers_factory = servers_client_factory
        if servers_url and self._servers_factory is None:
            self._servers_factory = lambda: MCPServersClient(servers_url)
        self._servers: ServersClient | None = None
        #: The last answer the hub gave, or `None` before the first read and
        #: after one that failed.  **`None` draws nothing**: a bar showing
        #: `0/0` would be a count this window does not have, and the hub always
        #: has at least its own tools (`slife2.libs.turn.events.ToolsCounted`
        #: states the same rule for the tool pair).
        self._server_counts: ServerCounts | None = None
        #: One read at a time.  A turn that ends while the previous read is
        #: still on its way does not need a second one queued behind it.
        self._reading_servers = False
        self._client: AgentClient | None = None
        self._window: WindowClient | None = None
        self._mesh: MeshClient | None = None
        self._connected = False
        #: Whether the connection word is a pending attempt rather than a
        #: failure.  `_connected` is false in both, and the bar's colour is the
        #: difference a person reads: a window that is still opening must not
        #: wear the red a lost server wears.
        self._connecting = True
        #: What the status bar says when there is no connection.  **Resolved in
        #: the interface's language where it is set**, rather than stored as a
        #: state and translated at render time: the language is decided once
        #: before this window exists (`slife2.libs.harness.i18n`), so the two are the same
        #: answer and the second spelling is one more thing `_refresh_status`
        #: would have to know.
        self._connection_text = t("connection_connecting")
        #: Whether the previous conversation is drawn, or being drawn.  Once
        #: per window: reading it again would append a second copy of a history
        #: the transcript is already showing.  **Set when the draw is finished**,
        #: not when it starts, so it answers "is the history on the screen" —
        #: which is the question `_ensure_connected` and `_drain` have to ask.
        self._restored = False
        #: Serialises the read that `_restored` reports on.  The flag alone is
        #: not enough: it is set at the *end* of `_restore`, so two callers
        #: arriving while a read is in flight both see it unset, and one of them
        #: going on to mount a turn is the interleaving this lock prevents.  The
        #: second caller waits for the first and then finds the flag set, which
        #: is the ordering `_ensure_connected` promises — see `_restore`.
        self._restoring = asyncio.Lock()
        #: Every submission still owed a place in the transcript, oldest first.
        #:
        #: **This is a *display* order, not a send queue.**  Each entry's call is
        #: already in flight — the agent server's lock and inbox order the turns,
        #: and a message that arrives while one runs is folded into it — so what
        #: this list decides is only which block the window draws next.  The
        #: dict holds the same entries by ticket; `_order` is the order they
        #: have to be drawn in.
        self._submissions: dict[int, _Submission] = {}
        self._order: deque[int] = deque()
        #: The id the next submission is given.  **It is the server's receipt
        #: too** (`slife2.tui.client.TurnReply`): a `MessageCutIn` echoes it back
        #: so the window can tell which submission the running turn took.
        self._next_ticket = 0
        self._worker: Worker[None] | None = None
        self._draining = False
        #: The worker serving the control surface, held so unmounting stops it.
        self._control: Worker[None] | None = None
        #: The worker holding this agent's place on the mesh, held for the same
        #: reason and with the same consequence: cancelling it is the departure.
        self._held_mesh: Worker[None] | None = None
        #: The submission whose turn the window is drawing, as its own task so
        #: that cancelling it leaves the queue alone.  Cancelling the worker
        #: would take the queue with it.  It resolves to the server's reply,
        #: which is what says whether this message ran a turn of its own.
        self._turn: asyncio.Task[TurnReply] | None = None
        #: Whether the cancellation in flight was ours.  Without it there is no
        #: way to tell "the user stopped this turn" from "the app is closing",
        #: and they want opposite handling.
        self._interrupting = False
        #: Which submission's events the transcript is currently accepting.  A
        #: later ticket's event is held until the display reaches it; an earlier
        #: one's is a tail of a turn that is over and is dropped.
        self._render_ticket: int | None = None
        #: Events that arrived before their submission's block was open.  A
        #: turn of its own can only start after the previous one ends, so the
        #: tail of a turn is ordinary — but the *delivery* of those events and
        #: the response that ends the previous turn travel on different halves
        #: of one connection, and nothing orders them.
        self._held: dict[int, list[TurnEvent]] = {}
        #: The highest ticket whose turn is over.  A late event at or below it
        #: is a tail of a finished turn and is dropped; the flush before every
        #: finalisation is what makes that a statement about events already
        #: applied rather than about a race.
        self._last_finished = 0
        self._context_tokens = 0

    def get_default_screen(self) -> SlifeScreen:
        """The window's screen, whose copy survives a blank last row.

        See :class:`SlifeScreen` for the Textual bug this is here for.
        """
        return SlifeScreen(id="_default")

    def compose(self) -> ComposeResult:
        # The transcript signs its messages with the agent name, so a
        # conversation reads `You> ...` / `jack> ...` on both sides.
        yield ChatView(self._agent)
        # A question is current state while it asks, so it waits here, out of
        # the transcript's scroll — and stacked above the plan strip, which
        # stays the strip directly above the prompt.  Hidden until a question
        # opens (`QuestionStrip`).
        yield QuestionStrip(id="question-strip")
        # A blocking surface is a question with a body, so it waits here too:
        # the fixed strip directly above the plan, never over the window.  The
        # transcript and the prompt stay readable while it asks.  Hidden until
        # one arrives (`SurfacePanel`).
        yield SurfacePanel()
        # The plan sits between the question and the prompt: it is current
        # state rather than history, so it stays put while the transcript
        # scrolls.  Hidden until there is a plan (`PlanView`).
        yield PlanView()
        yield HistoryInput(
            # The agent's name, not the program's: the prompt is addressed to
            # whoever this instance is, and it is the one place the name is
            # read before anything has been said.
            placeholder=t("input_placeholder", agent=self._agent),
            id="user-input",
            # `focus` rather than `indent`: Tab in a prompt should reach the
            # rest of the app, not insert whitespace nobody can see.
            tab_behavior="focus",
        )
        yield StatusBar()

    def get_css_variables(self) -> dict[str, str]:
        """Publish the palette to the stylesheet.

        This is what keeps the design in one place: `app.tcss` says
        `$slife-amber`, the widgets say `PALETTE["amber"]`, and neither owns a
        hex value.  A palette duplicated in two places is how a stylesheet and
        the code that renders into it drift apart.
        """
        return {**super().get_css_variables(), **css_variables()}

    # --- lifecycle -----------------------------------------------------------

    async def on_mount(self) -> None:
        self._client = self._client_factory()
        self.query_one(HistoryInput).focus()
        self._refresh_status()
        if self._control_url:
            self._window = self._window_factory()
            self._control = self.run_worker(
                self._attach_inbox(), group="control", exit_on_error=False
            )
        if self._mesh_url:
            self._mesh = self._mesh_factory()
            self._held_mesh = self.run_worker(
                self._hold_mesh(), group="mesh", exit_on_error=False
            )
        # Connecting can take a moment; a worker keeps the first paint prompt.
        self.run_worker(self._connect(), group="connect", exit_on_error=False)
        # The server count needs the hub, not the agent, so it starts beside the
        # connect rather than behind it: the bar can say what the tool servers
        # are doing while the window is still opening its conversation.
        self._start_servers_read()

    async def on_unmount(self) -> None:
        if self._control is not None:
            control, self._control = self._control, None
            # Cancelling the worker drops the attach call, and the plugin sees
            # that as the window going away — there is no `detach` to send.
            control.cancel()
        if self._held_mesh is not None:
            held, self._held_mesh = self._held_mesh, None
            # The same mechanism on the mesh: cancelling this worker drops the
            # `join` call, and its cancellation is what publishes the agent's
            # offline card.  There is no `leave` to send.
            held.cancel()
        if self._window is not None:
            await self._window.close()
        if self._mesh is not None:
            await self._mesh.close()
        if self._servers is not None:
            await self._servers.close()
        if self._client is not None:
            await self._client.close()

    async def _attach_inbox(self) -> None:
        """Hold this window's session open, so messages can be handed to it.

        A worker of its own, because the call does not return while the window is
        up: `attach` *is* the session (`slife2.plugins.tui.server`), and what arrives on
        it is posted into the message pump — where a note is drawn and a message
        goes through `deliver`, the same method the person's own typing goes
        through, which is the whole of the pass-through.

        Retried rather than fatal, for `_connect`'s reason: a plugin that is not
        answering must not make the window unusable.  What is lost while it is
        down is a message somebody else tried to hand over, and that caller is
        told so by its own failed call.
        """
        assert self._window is not None
        complained = False
        while True:
            try:
                await self._window.connect()
                await self._window.attach(self._take)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a missing inbox is operational
                # Said once rather than once per attempt.  This retries until it
                # works, and a terminal left open beside a stopped plugin would
                # otherwise write the same line every two seconds for as long as
                # somebody is looking at it.
                (logger.debug if complained else logger.warning)(
                    "TUI inbox unavailable: %s", exc
                )
                complained = True
                await self._window.close()
                await asyncio.sleep(_T.timeouts.pacing.reconnect)
            else:
                return

    async def _hold_mesh(self) -> None:
        """Put this agent on the A2A mesh, and hold it there while the window is up.

        A worker of its own, for `_attach_inbox`'s reason exactly: the call does
        not return while the window is up, because the call *is* the membership
        (`slife2.tui.client.MeshClient`).  Cancelling it — which unmounting does —
        is what takes the agent off the mesh, so a window that quits, crashes or
        is killed is reported to every peer as `✗ offline` without anything being
        sent.

        **A successful join draws nothing, on purpose.**  The call succeeds by
        *not returning*, so a window that waited for a return to draw a line
        would report a successful join as a silence.  And the agent's own
        arrival is not news to its own window (`join`: `⚡ jack online` in
        jack's window would be the harness telling somebody what they already
        are).  What this worker draws is what went wrong.

        Retried rather than fatal, for `_connect`'s reason: a plugin that is not
        answering must not make the window unusable, and what is lost while it is
        down is a place on the mesh rather than any words.  A *refusal* — the name
        taken, the broker gone — is said once rather than once per attempt: the
        reason does not change between them, and a terminal left open beside it
        would otherwise write the same line every two seconds.
        """
        assert self._mesh is not None
        #: A transport failure and a refusal are two different facts: an early
        #: connection error used to set the one flag a later refusal was gated
        #: on, so the line a person could act on — a name taken, a broker that
        #: is not there — was only logged at debug.
        unreachable = False
        refusal_said = False
        while True:
            try:
                await self._mesh.connect()
                await self._mesh.hold()
            except asyncio.CancelledError:
                raise
            except ToolError as exc:
                # The mesh answered and said no.  Worth a line of its own,
                # because it is the one failure the person can act on — a name
                # another instance is holding, a broker that is not running —
                # and because the window would otherwise look exactly like one
                # on a mesh that is working.  Said once: the reason does not
                # change between attempts.
                if not refusal_said:
                    self._transcript.add_note(notes.not_on_the_mesh(str(exc)))
                    refusal_said = True
                else:
                    logger.debug("A2A mesh still refusing %s: %s", self._agent, exc)
                await self._mesh.close()
                await asyncio.sleep(_T.timeouts.pacing.reconnect)
            except Exception as exc:  # noqa: BLE001 - a missing mesh is operational
                (logger.debug if unreachable else logger.warning)(
                    "A2A mesh unavailable: %s", exc
                )
                unreachable = True
                await self._mesh.close()
                await asyncio.sleep(_T.timeouts.pacing.reconnect)
            else:
                return

    def _take(self, handover: Handover) -> None:
        """Take one hand-over, from the plugin's push.  Does not touch widgets.

        A method of its own rather than `deliver` passed straight through,
        because the two say different things: this is the wire's shape arriving
        (`slife2.plugins.tui.server`), and `deliver` is the window's one way in.

        **The branch happens in the pump** (`on_inbox_message`): a note is a
        widget write, and this callback runs on the MCP client's task, where a
        note could jump ahead of deltas already queued for the same screen.
        """
        self.post_message(InboxMessage(handover))

    def deliver(self, text: str, channel: str, images: tuple[str, ...] = ()) -> None:
        """Take a message from another channel, to run as if it were typed.

        **The whole of the pass-through**: it is submitted exactly where a
        person's own typing is, so the agent server's inbox is its queue too —
        and a message that arrives while a turn runs is folded into that turn
        like any other.  The channel travels with it, and that is what the
        bubble and the turn's own record are made of.

        `images` are the `data:` URLs a channel received with the message and
        ride the same `run_turn(images=…)` the agent server takes.

        **Nothing is held back for the transcript.**  Hand-overs are not queued
        until the running turn ends: the server's lock orders the turns, and its
        inbox is the cut-in path, so holding a message here would hold it out of
        the conversation it was addressed to.
        """
        self._submit(text, channel, images)

    def _submit(self, text: str, channel: str, images: tuple[str, ...] = ()) -> None:
        """Put one message on its way, and put it in the display's order.

        **The call starts here, not when its turn comes up.**  That is what
        makes cut-in uniform: the server appends to its inbox before it takes
        the lock, so a message submitted while a turn is running is available to
        that turn's next iteration boundary.  A window that waited to send would
        decide, on everyone else's behalf, that the message could not cut in.

        The task runs immediately and the window awaits it in arrival order
        (`_drain`), so the transcript still reads as the conversation happened
        while the sends overlap.  A folded submission's call produces no events;
        its line was drawn by the cut-in, and its reply says so.
        """
        self._next_ticket += 1
        ticket = self._next_ticket
        entry = _Submission(ticket, text, channel, images)
        self._submissions[ticket] = entry
        self._order.append(ticket)
        # The receipt is the ticket, spelled as the wire's string.  Unique for
        # the life of this window, which is all the match has to be.
        entry.task = asyncio.create_task(
            self._send(text, ticket, channel, receipt=str(ticket), images=images),
            name=f"turn-{ticket}",
        )
        self._start_draining()
        self._refresh_status()

    async def _connect(self) -> bool:
        """Connect, recording the outcome.  Never raises.

        A server that is not running is an operational problem, not a fatal one:
        the app stays usable, the status bar says why, and the next prompt tries
        again.
        """
        assert self._client is not None
        # **A retry is a pending connection again, not the failure it started
        # from.**  The words and the colour both belong to the attempt in
        # flight: a bar that kept the previous error while retrying would say
        # the retry had already failed.
        self._connecting = True
        self._connection_text = t("connection_connecting")
        self._refresh_status()
        try:
            await self._client.connect()
        except Exception as exc:  # noqa: BLE001 - a dead server is operational, not fatal
            self._connected = False
            self._connecting = False
            self._connection_text = t("connection_disconnected", err=exc)
            logger.warning("agent server connection failed: %s", exc)
        else:
            self._connected = True
            self._connecting = False
            # Deliberately not through `t()`: the bar draws `connection` only
            # when there is none, so this is a state this window is in rather
            # than a word anybody reads.
            self._connection_text = "connected"
        self._refresh_status()
        if self._connected:
            # Here rather than in `on_mount`, because a window opened before the
            # servers were is the ordinary case on a cold start: the connect
            # this ends is the lazy retry, and that is the first moment there is
            # anything to ask.  **It is also before anything is mounted** — see
            # `_ensure_connected`, which is what keeps the history from landing
            # under the prompt that triggered the connect.
            await self._restore()
        return self._connected

    def _start_servers_read(self) -> None:
        """Ask the hub what the tool servers are doing, unless one read is running.

        **A read, not a subscription.**  It starts at mount and after every turn;
        a read already in flight is the one this call wants, so a turn ending
        while it runs does not queue a second behind it.  The only repetition
        is `_read_servers`'s own: it settles while a server is still connecting
        and stops when none is.
        """
        if self._servers_factory is None or self._reading_servers:
            return
        self._reading_servers = True
        self.run_worker(self._read_servers(), group="servers", exit_on_error=False)

    async def _read_servers(self) -> None:
        """Read the tool servers' states, and settle while any is still connecting.

        **A failure is an absent segment, not a bar full of red.**  The count is
        a courtesy; a hub too slow to answer, or a window with no hub to ask,
        leaves the bar saying nothing rather than claiming every server is down.
        The next turn asks again, and a transport failure has already dropped
        the client this read would otherwise reuse (`_MCPClient._call`).

        **The first read is often taken while nineteen servers are still
        starting**, so the bar would freeze on a true-at-the-time `2/23` until
        the next turn ended.  While anything is still connecting the read
        repeats on `pacing.status_poll`; the moment nothing is, it stops.  That
        is a settle loop rather than a heartbeat: it exists because a cold start
        is a period, and a bar that only updates on a turn is not a status.
        """
        try:
            assert self._servers_factory is not None
            if self._servers is None:
                self._servers = self._servers_factory()
            await self._servers.connect()
            while True:
                self._server_counts = await self._servers.counts()
                if not self._running:
                    break
                self._refresh_status()
                if not self._server_counts.connecting:
                    break
                await asyncio.sleep(_T.timeouts.pacing.status_poll)
        except asyncio.CancelledError:
            self._reading_servers = False
            raise
        except Exception as exc:  # noqa: BLE001 - a display is not worth a turn
            logger.debug("the tool servers' status could not be read: %s", exc)
            self._server_counts = None
        self._reading_servers = False
        if self._running:
            self._refresh_status()

    async def _ensure_connected(self) -> None:
        """Connect if this window is not, and restore before returning either way.

        **Called before a turn mounts anything, and that is the whole point.**
        `_restore` draws the conversation this name already had; a window that
        had already mounted the prompt would draw that history *underneath* it,
        so the transcript would read as though the old conversation had been
        pasted into the middle of the new one.

        **Connected is not the same as restored, and this is where the difference
        bites.**  `_connect` sets the connected flag *before* it reads the
        history, so a caller that stops at "connected" sails past a read that is
        still in flight and mounts its turn under history that lands afterwards.
        The gap is not exotic: a large conversation takes a moment to read, and
        a prompt typed (or a `deliver` from another channel) in that moment is an
        ordinary thing to happen.  So the restored half is awaited here too;
        `_restore` is single-flight, so a window whose history is already up
        returns from it at once.

        The lazy retry, for the case the window opened before the servers were
        up.  Both halves of the condition matter: the window's own flag says
        whether the last attempt worked, and the client's says whether the
        transport is still there — a turn that failed at the transport closes
        the connection inside `run_turn`, so a window consulting only its own
        flag would stay "connected" to a server nothing is talking to.
        """
        if self._connected and self._client is not None and self._client.connected:
            await self._restore()
            return
        await self._connect()

    async def _require_connected(self) -> None:
        """Connect, restore, and raise when a server still cannot be reached.

        `_ensure_connected` plus the check it leaves to its caller, written once:
        `_send`, `_switch_model`, `_finish_approval` and `_choose_watch` all
        need the same two statements, and the sentence the raise carries is a
        fact about this window rather than about any one of them — so it is
        stated here once, with the reason the caller wants it: a turn, a switch,
        an answer and a subagent choice all need a transport, and the failure
        reads the same to a person watching.
        """
        await self._ensure_connected()
        if not self._connected:
            raise ConnectionError(t("not_connected", state=self._connection_text))

    async def _restore(self) -> None:
        """Show the conversation this name already had.  Once.

        A restart is not a new conversation.  The server has restored the
        *context* the moment a loop is built, so a window that drew nothing
        would be the only part of the system acting as though the conversation
        were over — it would sit blank while the model answered from a history
        the user could not see.

        **The read is single-flight, and a second caller waits rather than
        returning.**  The flag is claimed at the *end*, under a lock, so it means
        "the history is on the screen" — and a caller that arrives while the read
        is in flight blocks until it is, then finds the flag set and returns.  A
        claim made before the await would let that caller go on to mount a turn
        the history then landed under; that is the ordering `_ensure_connected`
        promises, and keeping it is the reason the lock is here and not a plain
        check.  `connect` is guarded the same way and for the same reason — it is
        the shape of anything with an await between its check and its use.
        """
        if self._restored:
            return
        async with self._restoring:
            if self._restored:
                return
            assert self._client is not None
            try:
                conversation = await self._client.transcript()
            except Exception as exc:  # noqa: BLE001 - a window is not worth losing
                # Given back (the flag stays unset) because this is the retry
                # path: a read that failed because the servers were still coming
                # up should be tried again when they are.  Nothing is lost by
                # waiting — the history is the server's, and the conversation
                # continues either way.
                logger.warning("the previous conversation could not be read: %s", exc)
                self._connected = False
                self._connecting = False
                self._connection_text = t("connection_disconnected", err=exc)
                self._refresh_status()
                return
            restore(self._transcript, conversation.turns)
            # **The plan comes with the history, once.**  A live write reaches
            # the strip through the turn events (`_apply`); this is the other
            # half, the state a window that has just opened was not there to
            # see.  It is set from the same opening read for the watcher's
            # reason: a window and a watcher opened together draw one plan.
            self.query_one(PlanView).set_plan(conversation.plan)
            # Set only now, so it reports what has actually happened.  `restore`
            # cannot raise on its own data — it drops a row it cannot read — so
            # the only failure left outside the `try` is the transport's, above.
            self._restored = True
        # The bar is the one part of the window that would not otherwise know
        # the conversation had come back — see `context_of`.
        self._context_tokens = context_of(conversation.turns)
        self._refresh_status()

    # --- the queue of turns --------------------------------------------------

    @property
    def _transcript(self) -> ChatView:
        return self.query_one(ChatView)

    def _active_transcript(self) -> ChatView:
        """The transcript of the screen in front — a watch screen's when one is up.

        The app's scroll keys are priority bindings, so they run on whatever
        screen is showing.  `_transcript` resolves through the app's own DOM and
        therefore the *default* screen: with a watch up, Home/End moved the
        hidden transcript underneath while the watched one stayed put.
        """
        found = list(self.screen.query(ChatView))
        return found[0] if found else self._transcript

    async def on_history_input_submitted(self, message: HistoryInput.Submitted) -> None:
        self.query_one(HistoryInput).remember(message.text)
        self._submit(message.text, WINDOW_CHANNEL)

    def _start_draining(self) -> None:
        """Be the one worker that draws submitted turns, if there is not one already.

        The flag rather than the worker's state: `run_worker` returns before the
        worker has started, so a second submission in the same tick would see a
        worker that is set and not yet running, and start a second one.
        """
        if self._draining:
            return
        self._draining = True
        self._worker = self.run_worker(self._drain(), group="turn", exit_on_error=False)

    async def _drain(self) -> None:
        """Draw submissions in the order they were sent, one turn at a time.

        **The sends are already in flight; this only applies them.**  The agent
        server owns the only turn queue — a lock and an inbox — so what is left
        here is the transcript's order.  A block opens when the display reaches
        a submission, and a submission the running turn folded in has no block
        of its own: its line was drawn by the cut-in event, inside the turn that
        took it, and its reply says `injected` so no answer is drawn twice.

        A submission whose call is still waiting on the server's lock therefore
        waits here too, which is what the status bar counts.  Nothing is held
        back on the wire.
        """
        try:
            while self._order:
                # **Connected — and therefore restored — before anything is
                # mounted.**  On a cold start this is where the connect
                # happens, and `_restore` draws the conversation this name
                # already had; doing it after `add_user` would put the history
                # between the prompt and its answer.  It waits, too, for a read
                # another caller already has in flight — the mount-time connect
                # sets "connected" before it reads, so this is the call that
                # keeps a prompt typed in that gap below the whole history.
                await self._ensure_connected()
                ticket = self._order[0]
                entry = self._submissions[ticket]
                assert entry.task is not None
                self._render_ticket = ticket
                self._turn = entry.task
                opened_turn = not entry.drawn
                if opened_turn:
                    # **A turn's projection is the previous turn's no longer.**
                    # `hidden` is per-turn in the loop, so the live view is whole
                    # again as this turn opens.
                    if self._live_hidden:
                        self._live_hidden = set()
                        if self._display_mode == "live":
                            self._transcript.set_hidden(set())
                    # Its own line.  The channel is the caller's, and `add_user`
                    # is what turns it into a bubble and unwraps a marker for a
                    # line that came in on somebody else's
                    # (`slife2.tui.widgets`).
                    self._transcript.begin_live_turn()
                    self._live_epoch += 1
                    self._transcript.add_user(entry.prompt, channel=entry.channel)
                    # The reader's own message owns the view: sending it goes to
                    # the end and re-arms following, however far up they had
                    # read.  `add_user` follows the tail like every other mount,
                    # and that does nothing for a reader who is not at it — so a
                    # message sent from up in the history would be written below
                    # the fold.
                    self._transcript.jump_to_tail()
                    entry.drawn = True
                # **Nothing is read out of the prompt here.**  A picture arrives
                # by way of `attach_image`, which the model calls for itself
                # when the words name a path or a URL — so every caller can
                # attach one, not only this terminal
                # (`slife2.libs.turn.attachments`).  The prompt goes as it was
                # written, and the tool's answer names the source.
                #
                # Opened even when the line came from a cut-in: a message that
                # was folded into a turn which then failed runs a turn of its
                # own, and its answer has to land in a block.  A block is created
                # by the first thing that has something to put in it, so an
                # injected reply leaves nothing behind.
                self._transcript.begin_assistant()
                # Events that arrived before this block was the display's are
                # applied now, in the order the turn produced them.
                self._replay(ticket)
                # **The task before the refresh, so the bar can see it.**  The
                # bar's "working" comes from `_turn` being set, and a refresh
                # that ran first would find it `None` and draw an idle bar — for
                # the whole turn, since nothing else refreshes until it ends.
                self._refresh_status()
                try:
                    reply = await entry.task
                except asyncio.CancelledError:
                    if not self._interrupting:
                        raise
                    # **Everything posted before this point is applied before
                    # the turn is declared over.**  A cancelled turn's ticket is
                    # retired below, so an event still in the pump would be
                    # dropped — and `[interrupted]` is the last thing it is owed.
                    # The turn is gone, though, so an approval waiting in that
                    # queue is a question nobody can answer (`_turn_over`).
                    self._turn_over = True
                    await self._flush_events()
                    # `append_text` is guarded by `_turn_open`, which the
                    # `ends_turn` below clears, but `add_tool_start` is guarded
                    # by neither: a late `ToolCallStarted` would mount a panel
                    # under `[interrupted]`, as though the turn had gone on.
                    # Retiring the ticket before the next entry does the same
                    # for the turn's tail — the cancel just does it early.
                    self._finish_entry(ticket)
                    self._transcript.add_note(notes.interrupted(), ends_turn=True)
                except Exception as exc:
                    logger.exception("turn failed")
                    # The same flush and retirement the cancel branch makes, for
                    # the same reason: a turn that is over must not mount
                    # anything later, and the ticket is retired before the line
                    # below so no event can arrive under it.
                    #
                    # **A prompt whose turn died is settled first.**  This is
                    # the third ending that owes an approval an answer, beside
                    # `TurnFinished` and the cancel path: a transport that
                    # drops while the turn is parked arrives here and never as
                    # a finish, and a row left `pending` keeps y/n writing to a
                    # turn that is gone and keeps Ctrl+O refused.  `_turn_over`
                    # is set before the deny so a request still in the flush
                    # below cannot mount a replacement.
                    self._turn_over = True
                    if self._approval is not None and self._approval.pending:
                        self._approval.action_deny()
                    self._dismiss_surface(answer=False)
                    await self._flush_events()
                    self._finish_entry(ticket)
                    self._transcript.add_error(str(exc))
                    # **A transport that died is the bar's news too.**  The
                    # turn's failure is in the transcript, but the bar is the
                    # part that says whether the window still has a server —
                    # and the client's own flag, not the exception, is what
                    # tells a dropped link from a server that answered with a
                    # failure.  `_ensure_connected` reconnects on the next
                    # send; until then the bar says what is true.
                    if self._client is not None and not self._client.connected:
                        self._connected = False
                        self._connecting = False
                        self._connection_text = t("connection_disconnected", err=exc)
                else:
                    # **The reply is the authority on whether this message ran a
                    # turn of its own.**  A folded message produces no events at
                    # all — the absorbing turn's stream carried them — so the
                    # display cannot infer it from the event channel, which may
                    # also be dropped.  `injected` is the server's own answer to
                    # exactly this question.
                    await self._flush_events()
                    # Opened above for the possibility that this message owned a
                    # turn; an injected reply has nothing to put in it, and
                    # `finish_assistant("")` leaves no block — it only closes
                    # the turn state the entry opened.
                    self._transcript.finish_assistant(
                        "" if reply.injected else reply.text
                    )
                finally:
                    self._interrupting = False
                    self._turn_over = False
                    self._turn = None
                    if opened_turn:
                        # The anchor goes with the turn, letting a later history
                        # redraw replace the completed turn from the store; the
                        # hidden set stays until the next turn opens, so the
                        # model's last view is readable in the meantime.
                        self._transcript.end_live_turn()
                        self._live_epoch += 1
                    # **Whatever the turn was still waiting on has no ending
                    # coming.**  A tool call ends through `ToolCallFinished`, and
                    # the three ways out of here that skip it — cancelled, failed,
                    # and a transport that died mid-call — all leave the panel
                    # that opened for it claiming to be running.  Done here rather
                    # than in the two branches because it is a fact about *every*
                    # ending, including the next one somebody adds.  The plan
                    # strip parks writes the same way and settles at the same
                    # seam (`PlanView.settle`).
                    self._transcript.settle_tools()
                    self.query_one(PlanView).settle()
                    if ticket in self._submissions:
                        self._finish_entry(ticket)
                    self._refresh_status()
                    # The turn is the moment the tool set was last asked
                    # about, so it is the moment the servers behind it may
                    # have changed.  A read in flight is reused; nothing is
                    # queued behind it.
                    self._start_servers_read()
        finally:
            self._draining = False
            self._render_ticket = None

    def _finish_entry(self, ticket: int) -> None:
        """Retire one submission: its turn is over and its events are no longer wanted.

        `_last_finished` is what `on_turn_event_message` compares against, and
        it is a high-water mark rather than a set: submissions are drawn in
        order, so everything at or below it is over.  That is what keeps a late
        fragment of a turn (`TextDelta` after the result, a tool call that was
        already answered) out of the next turn's block — the module docstring's
        ticket rule, with the submission's own id as the ticket.
        """
        self._last_finished = ticket
        with contextlib.suppress(ValueError):
            self._order.popleft()
        self._submissions.pop(ticket, None)
        self._held.pop(ticket, None)

    def _replay(self, ticket: int) -> None:
        """Apply the events that arrived before this submission's block opened."""
        for event in self._held.pop(ticket, []):
            self._apply(event)

    async def _flush_events(self) -> None:
        """Wait until every event posted before this call has been applied.

        **A notification and the response that ends its turn travel on one
        connection but arrive as two things**: the event is posted to Textual's
        pump and the response resolves the awaited call, and nothing orders the
        two task wakeups.  The turn's line, its answer and `[interrupted]` are all
        written from the pump, so a renderer that finalised an entry on the
        response alone could retire the ticket while the event was still queued
        — and then drop it as a late fragment of a finished turn.  Posting a
        marker after them and waiting for it is the ordering Textual already
        promises (its queue is FIFO), asked for once.
        """
        done: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self.post_message(EventsFlushed(done))
        await done

    async def _send(
        self,
        prompt: str,
        ticket: int,
        channel: str,
        *,
        receipt: str,
        images: tuple[str, ...] = (),
    ) -> TurnReply:
        """Run one turn and return the server's reply.

        The reply is returned rather than posted so the queue can apply it
        before the next turn opens a block.  Ordering against the deltas is the
        ticket's job, not the message queue's.

        The prompt is sent as the person wrote it: nothing here reads a path out
        of it.  A picture is attached by the model's own `attach_image` call, and
        a caller that resolved sources itself would be a second implementation
        of one rule — which is also how an image ends up attached twice.  The
        `images` a channel received with the message are the exception: they
        arrived as bytes, not as a path in a sentence, so they travel as parts.
        """
        assert self._client is not None

        # Lazy retry, and the same call `_drain` makes before it mounts
        # anything — asking the client is what keeps one drop from costing a
        # restart, rather than a window that has to be closed and opened again.
        # Restoring is part of it here too: this is the retry path a cold start
        # takes, and the history has to be up before this turn's block opens.
        await self._require_connected()

        return await self._client.run_turn(
            prompt,
            lambda event: self._on_event(ticket, event),
            channel=channel,
            images=list(images) or None,
            receipt=receipt,
        )

    def _on_event(self, ticket: int, event: TurnEvent) -> None:
        """Called by the client for every progress event.  Does not touch widgets.

        **The pump is the only place the display learns anything.**  This used
        to mark a folded submission "drawn" here, in the progress callback — so
        a callback that landed after the absorbing turn's ticket was retired
        marked a line drawn whose event the pump then dropped by the
        `_last_finished` rule: the person's message vanished with neither its
        own line nor the cut-in note.  The mark belongs where the event is
        actually applied (`_apply`), where the dropped event cannot set it.
        """
        self.post_message(TurnEventMessage(ticket, event))

    # --- message handlers (the only places widgets are mutated) --------------

    def on_events_flushed(self, message: EventsFlushed) -> None:
        if not message.done.done():
            message.done.set_result(None)

    def on_inbox_message(self, message: InboxMessage) -> None:
        """One hand-over, applied inside the pump — the display's ordering seam.

        **The two kinds part here.**  A message becomes a turn and joins the
        queue, so it is drawn when its turn starts like anything the person
        typed.  A note is drawn now, because that is what it is: a line about
        the moment it describes — a peer arriving, most of them — and one that
        waited behind a running turn would be telling the person about a peer
        who has since left.  Being drawn *now* is a position in the pump's FIFO
        queue, not a position on the wire: text streamed before the note was
        posted is above it.
        """
        handover = message.handover
        if handover.kind == NOTE:
            self._transcript.add_note(handover.text)
            return
        if handover.kind == SIGN:
            self._ask_signature(handover)
            return
        self.deliver(handover.text, handover.channel, handover.images)

    def on_turn_event_message(self, message: TurnEventMessage) -> None:
        # Late fragments of a turn that is over.  Dropping them is what keeps
        # one turn's tail out of the next turn's block — see the module
        # docstring.  The flush before every finalisation is what makes "over"
        # mean everything it posted has already been applied.
        if message.ticket <= self._last_finished:
            return
        if message.ticket != self._render_ticket:
            # A turn of its own can only start after the previous one ends, but
            # its notifications and that previous turn's response are separate
            # wakeups.  Held, not dropped, and replayed when its block opens.
            self._held.setdefault(message.ticket, []).append(message.event)
            return
        self._apply(message.event)

    def _apply(self, event: TurnEvent) -> None:
        """One event, applied to the transcript.

        **The display half is `slife2.tui.draw.draw`'s**, shared with the screen
        that watches a conversation the window is not running, so a watched turn
        and a typed one cannot render differently.  The events that are the
        *window's* — the approval prompt, the bill in the status bar, the
        catalogue's size and the plan strip — are handled here, because they are
        facts about this view rather than about the conversation.
        """
        # **The plan's live half.**  The opening read sets the plan the window
        # was not there to see; every turn after it reaches the strip through
        # this call, and a successful `plan_write` is what changes it.
        self.query_one(PlanView).observe(event)
        if isinstance(event, ContextRebuilt):
            # **The durable context moved (or a compaction's projection was
            # reset).**  The hidden set is cleared first; live mode redraws the
            # history from the conversation's stored rows, keeping the running
            # turn's widgets below its anchor.
            self._live_hidden = set()
            if self._display_mode == "live":
                self._transcript.set_hidden(set())
                self._request_history_refresh()
            return
        if isinstance(event, ViewCompacted):
            # **The turn's view shrank.**  The server sends the whole hidden set,
            # so this display converges whichever events it saw; classic mode
            # only remembers it for a later toggle to live.  Live mode hides
            # the tagged widgets at once and redraws the history from the store,
            # which is also what gives turns that ran live their historical ids
            # (`{turn_id}.{index}`) for a later compaction to address.
            self._live_hidden = set(event.hidden)
            if self._display_mode == "live":
                self._transcript.set_hidden(self._live_hidden)
                self._request_history_refresh()
            return
        if isinstance(event, ToolsCounted):
            # The hub's answer to the ask this model call was built from: the
            # pair the bar shows, both halves from the same ask
            # (`slife2.libs.turn.events.ToolsCounted`).
            self._tool_counts = ToolCounts(loaded=event.loaded, total=event.total)
            self._refresh_status()
            return
        # A per-call report of the conversation's size.  **This is what makes
        # the bar move during a turn**: a turn that calls tools makes several
        # model calls, and waiting for `TurnFinished` showed the previous turn's
        # figure until the whole turn was over.  `TurnFinished` reports the last
        # call's size again, which is what repairs a report the stream dropped.
        if isinstance(event, UsageReported):
            self._context_tokens = event.last_usage.total_tokens
            self._refresh_status()
            return
        if isinstance(event, ToolApprovalRequested):
            # **A late prompt is not a prompt.**  The cancel/failure flush waits
            # for everything posted before it, and a request the turn made
            # before it died can be in that queue: its future was dropped with
            # the turn, so mounting the row would put up a question nobody will
            # ever answer.  A live turn is what gives the question a meaning.
            if self._turn is None or self._turn_over:
                return
            # **The turn is parked on this**, so it is answered off the message
            # pump rather than in it — see `_ask_approval`.
            self._ask_approval(event.request_id, event.name, event.arguments)
            return
        if isinstance(event, ApprovalDelegated):
            # **A wait with no answer here.**  The post decides; the call's
            # result is the verdict.  A late line for a turn that is over is
            # not news.
            if self._turn is None or self._turn_over:
                return
            line = t("approval_delegated", post=event.post, name=event.name)
            if event.action_class:
                line = f"{line} ({event.action_class})"
            self._transcript.add_note(line)
            return
        if isinstance(event, SurfaceRequested):
            # A late surface is the same non-question a late approval is: the
            # turn that would answer it is gone, so mounting the screen would
            # leave an unanswered modal over the window.
            if self._turn is None or self._turn_over:
                return
            self._ask_surface(event)
            return
        if isinstance(event, TurnFinished):
            # **A turn's end settles its pending approval.**  The server refuses
            # an unanswered request after its own bound and continues without a
            # tool event, so the window could keep a row "requests approval"
            # after the turn was over — leaving y/n live and Ctrl+O refused for
            # a question nobody was waiting on.  Denying it is the same answer
            # the cancel path gives, and the worker's `answer_approval` reports
            # that the turn had already moved on.
            if self._approval is not None and self._approval.pending:
                self._approval.action_deny()
            # A surface whose turn ended is settled the same way: the panel is
            # closed without a new answer, because the turn it would answer has
            # already moved on (or is gone).
            self._dismiss_surface(answer=False)
            # Two numbers, two questions.  `last_usage` is how large the
            # conversation had become by the end — the only thing a context
            # percentage can be a percentage of.  `usage` is the turn's bill
            # across every model call it took, which is what the line under the
            # answer reports.  Taking the bill for the size reads as a context
            # two or three times fuller than it is on any turn that called a
            # tool.
            self._context_tokens = event.last_usage.total_tokens
            self._transcript.set_usage(event.usage.total_tokens)
            self._refresh_status()
            return
        if isinstance(event, MessageCutIn) and event.receipt.isdigit():
            # **The cut-in note is the folded submission's line**, so the line
            # is not drawn twice when its own turn opens (`_drain`).  The mark
            # is set here — where the event is actually applied — rather than
            # in the progress callback: a callback that lands after the
            # absorbing turn's ticket is retired posts an event the pump drops,
            # and marking it in the callback would suppress the submission's
            # own line with nothing drawn in its place.  A submission whose
            # line is already on screen (or is gone) gets no second note.
            submission = self._submissions.get(int(event.receipt))
            if submission is None or submission.drawn:
                return
            submission.drawn = True
        draw(self._transcript, event)

    # --- keyboard ------------------------------------------------------------

    def _cancel_turn(self) -> bool:
        """Interrupt the turn in flight, reporting whether there was one.

        The flag is set before the cancel so the drain can tell this
        interruption from the one an exit or a reset causes; see
        `_interrupting`.

        **A turn is in flight even where the drain holds no live task.**
        `_turn` is None while the drain connects and restores before it mounts
        the first block, and done while a reply's tail events are flushed after
        the answer arrived — windows where the submission's call is still the
        work in flight and `_order` still holds it.  The head of the display
        order is that submission, so the interrupt lands on its task; reporting
        "no turn" here would quit the app over work that is still running,
        which is the one thing the module docstring's ctrl+c promise refuses.
        """
        # **The prompt is refused first.**  The loop is parked on that future,
        # and a row left undecided on a turn that is going away is an answer
        # nobody will ever give — so the prompt is denied *because* the turn
        # is being cancelled rather than left for the cancellation to sweep
        # up.  Before the early return, so a row whose turn has already ended
        # is still answered rather than left hanging.
        if self._approval is not None:
            self._approval.action_deny()
        self._dismiss_surface(answer=False)
        turn = self._turn
        if turn is None or turn.done():
            if not self._order:
                return False
            # The drain is between holds — connecting, restoring, or flushing
            # a reply's tail.  The head submission's task is the work still in
            # flight; where the reply already arrived the cancel is a no-op,
            # and the report is the point: there is something to stop, so the
            # interrupt does not quit.
            turn = self._submissions[self._order[0]].task
            assert turn is not None
        self._interrupting = True
        turn.cancel()
        return True

    def action_cancel(self) -> None:
        """Refuse the call that is being asked about, or stop the running turn.

        **A pending question owns escape, wherever the focus is.**  The row and
        the surface panel have their own `escape` bindings while focused, but
        every printable key moves focus to the prompt, and there the key used to
        fall through to this action and cancel the whole turn — a person
        answering the one call the model asked about, and losing the work around
        it.  Refusing the call is the smaller answer, and it is the one Esc
        means beside a question.

        With nothing being asked, this is the turn interrupt and nothing else,
        which is the point: escape is never a way out of the app.  That is what
        makes it the interrupt to offer while something is selected, where
        ctrl+c is busy deciding whether to copy.
        """
        if self._surface is not None and self._surface.active:
            self._surface.action_cancel()
            return
        if self._approval is not None and self._approval.pending:
            self._approval.action_deny()
            return
        if self._signature is not None and self._signature.pending:
            self._signature.action_deny()
            return
        self._cancel_turn()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Whether one of this app's bindings applies right now.

        The two approval answers exist only while a call is waiting for one:
        with no prompt up they are disabled, and `y`/`n` reach the prompt as
        ordinary letters — the draft keeps every key it had before.

        **Home and End belong to a surface's control while it has the keys.**
        The app binds both as `priority` so the prompt's `TextArea` does not
        keep them for the line ends; a surface's `Input`, `TextArea` or slider
        is the same case one panel up, and the app's transcript scroll must not
        eat the cursor keys it advertises.  With the focus outside the panel
        the bindings stay the transcript's.
        """
        if action in ("approve_request", "deny_request"):
            return bool(
                (self._approval is not None and self._approval.pending)
                or (self._signature is not None and self._signature.pending)
            )
        if action in ("scroll_home", "scroll_end") and self._surface_has_focus():
            return False
        return super().check_action(action, parameters)

    def _surface_has_focus(self) -> bool:
        """Whether the keys are in an active surface's panel."""
        panel = self._surface
        focused = self.focused
        if panel is None or not panel.active or focused is None:
            return False
        return focused is panel or panel in list(focused.ancestors)

    def action_approve_request(self) -> None:
        """Approve the waiting call — the row's `y`, wherever the focus is."""
        if self._approval is not None and self._approval.pending:
            self._approval.action_approve()
        elif self._signature is not None and self._signature.pending:
            self._signature.action_approve()

    def action_deny_request(self) -> None:
        """Refuse the waiting call — the row's `n`, wherever the focus is."""
        if self._approval is not None and self._approval.pending:
            self._approval.action_deny()
        elif self._signature is not None and self._signature.pending:
            self._signature.action_deny()

    def action_interrupt(self) -> None:
        """Stop the running turn, or quit when there is nothing to stop.

        Bound to ctrl+c, where the copy actions get first refusal: this runs
        only when there was no selection to copy.  Quitting is what is left
        here rather than in `action_cancel` because a user with no turn running
        and nothing selected is trying to leave.
        """
        if not self._cancel_turn():
            self.exit()

    def action_scroll_home(self) -> None:
        """Scroll the transcript to the top, and stop following the tail.

        `scroll_home` rather than `scroll_to(y=0)`: it states the request
        through the same funnel as every other mover, which is where following
        is decided.
        """
        self._active_transcript().scroll_home(animate=False)

    def action_scroll_end(self) -> None:
        """Scroll to the bottom *and* follow from there.

        `jump_to_tail` rather than `scroll_end`, because End is the reader
        saying they are done with the history: `scroll_end` would leave
        following to be re-armed by the request's own deferred landing, and a
        token streamed inside that window would find it still off.
        """
        self._active_transcript().jump_to_tail()

    def action_toggle_display_mode(self) -> None:
        """Switch between the classic transcript and the model's live view.

        **The choice is written to `tui.display:`** when the window was opened
        with a config path, so the next start restores the mode last left.
        Switching to live applies the projection already known (a compaction
        seen while classic) and re-reads the history (a rebuild seen while
        classic); switching back to classic only stops following the model's
        view and shows what a compaction had hidden.
        """
        mode = "live" if self._display_mode == "classic" else "classic"
        self._display_mode = mode
        if mode == "live":
            self._transcript.set_hidden(self._live_hidden)
            self._request_history_refresh()
        else:
            self._transcript.show_classic()
        self._refresh_status()
        self._persist_display_mode(mode)

    def _persist_display_mode(self, mode: str) -> None:
        """Write the chosen mode to `tui.display:` when a config path is known."""
        if not self._config_path:
            return
        from slife2.libs.host import configfile

        try:
            configfile.set_tui_display(mode, path=Path(self._config_path))
        except Exception as exc:  # noqa: BLE001 - a key that raises takes the window down
            logger.warning("the display mode was not written to config: %s", exc)
            self._transcript.add_error(
                t("display_mode_unsaved", err=exc), ends_turn=False
            )

    def _request_history_refresh(self) -> None:
        """Read the stored history again for a live-mode redraw.

        One worker per request; a newer request supersedes an older one by
        generation, so a slow read can never overwrite a later one.  The read
        goes through the message pump's `HistorySnapshot`, because widgets are
        mutated there.
        """
        if self._client is None or not self._connected:
            return
        self._history_generation += 1
        generation = self._history_generation
        epoch = self._live_epoch
        self.run_worker(
            self._fetch_history(generation, epoch), group="history", exit_on_error=False
        )

    async def _fetch_history(self, generation: int, epoch: int) -> None:
        assert self._client is not None
        try:
            conversation = await self._client.transcript()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a display read is not fatal
            logger.warning("the live history could not be read: %s", exc)
            return
        self.post_message(HistorySnapshot(generation, epoch, conversation.turns))

    async def on_history_snapshot(self, message: HistorySnapshot) -> None:
        if (
            self._display_mode != "live"
            or message.generation != self._history_generation
        ):
            return
        if message.epoch != self._live_epoch:
            # The turn boundary moved while the read was in flight: the rows may
            # be from before the turn was stored.  Ask again against the new
            # epoch rather than drawing a stale history.
            self._request_history_refresh()
            return
        await redraw(self._transcript, message.turns, self._live_hidden)

    def action_switch_model(self) -> None:
        """Open the model picker: the list, a cursor, and a future for the choice.

        **Sync, and that is not a style choice.**  A binding action runs inside
        the key handler, so awaiting the list and then the choice here would
        block the message pump — and the message pump is what would deliver the
        very `Enter` that resolves the picker.  A worker does both, which leaves
        the pump free to deliver it.

        **The list is read now, from the agent server, not once at start-up.**
        The config moves under a running window — the model itself can add or
        remove one a moment before the key — so a picker offering what start-up
        saw would list a model that no longer exists.  What it decides with is
        `model_switch`, the tool the model itself calls, so there is one
        implementation of "switch the model" and one answer as to whether it
        worked.
        """
        if (
            self._switching
            or self._choosing
            or (self._surface is not None and self._surface.active)
        ):
            # **One question at a time, and it is the user's to finish.**  A
            # second key would steal the focus from the open picker, whose blur
            # cancels it: the first question gone without an answer.  The next
            # key works once the first is picked or `Esc`ed.
            return
        # **Only the window's own screen offers this**, for `action_watch`'s
        # reason: with a watch up, the picker would mount in the window's own
        # question strip underneath it — invisible — and the latch would make
        # the key look dead until the watch closed.
        if self.screen is not self.screen_stack[0]:
            return
        self._switching = True
        self.run_worker(self._switch_model(), group="model", exit_on_error=False)

    async def _ask_picker(
        self,
        picker: ModelPicker | ConversationPicker,
        future: asyncio.Future[_Choice | None],
        css_class: str,
    ) -> _Choice | None:
        """Put a picker in the question strip and wait for its decision.

        **One question at a time.**  The caller's latch is what ignores the
        other key while this one waits; two pickers would fight over the focus,
        and the second would cancel the first on the blur it caused.

        **The strip, not the transcript.**  A picker mounted at the tail of the
        transcript scrolls away under the loop that is still writing: the keys
        keep reaching it while the list stops being readable.  The strip is
        fixed, and the plan strip above the prompt stays visible underneath it.

        **The choice writes no line of its own.**  `Ctrl+O` opens the watch
        screen, whose header names what is being watched; `Ctrl+S` ends in the
        server's own note after the switch; `Esc` closes the question, and
        nothing happened worth recording.  Adding a "Selected" line would be a
        second spelling of a fact the interface already says.

        **The prompt takes the focus back whether or not anything was chosen**:
        the picker had it while it asked, and what the person did before the key
        was type.  The one exception is a surface that opened while the picker
        asked: mounting it focuses its first control, which is also what
        cancels the picker (its blur), so the newer question keeps the keys.
        A cancelled worker (the window closing) leaves no record — nothing was
        decided.
        """
        strip = self.query_one(QuestionStrip)
        strip.display = True
        # The class is the question's clothes (`app.tcss`): the strip's cap and
        # the drawn edge both hang off it.
        picker.add_class(css_class)
        strip.mount(picker)
        picker.focus()
        try:
            choice = await future
        finally:
            await picker.remove()
            strip.display = False
            # **A surface that opened while this question was up owns the
            # keys.**  Mounting the surface focuses its first control, and that
            # blur is what cancels this picker; pulling the focus back to the
            # prompt here would take the surface's first field away the moment
            # it arrived.
            if self._surface is None or not self._surface.active:
                self.query_one(HistoryInput).focus()
        return choice

    async def _switch_model(self) -> None:
        """Read the models, ask which one, and switch the conversation onto it.

        One worker for the whole key, so the latch has one owner: every way out
        — no connection, no models, a cancelled picker, a refused switch — puts
        it back in the `finally`, and a key that came back is a key that works
        again.

        A worker rather than a plain task so the window unmounting cancels it:
        the thing it is waiting on is a key, and nothing is going to press one
        in a window that is closing.
        """
        try:
            await self._require_connected()
            assert self._client is not None
            try:
                rows = await self._client.models()
            except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
                self._transcript.add_error(
                    t("model_list_failed", err=exc), ends_turn=False
                )
                return
            choices = model_choices(rows)
            if not choices:
                # Said rather than shown as an empty picker: a list with no
                # rows is a key that looks broken, and the tool that would fix
                # it is the thing to name.
                self._transcript.add_error(t("no_models"), ends_turn=False)
                return
            future: asyncio.Future[ModelChoice | None] = asyncio.Future()
            choice = await self._ask_picker(
                ModelPicker(choices, self._model, future), future, "model-picker"
            )
            if choice is None:
                return  # cancelled — nothing to switch, nothing to say

            try:
                answer = await self._client.switch_model(choice.ref)
            except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
                self._transcript.add_error(
                    t("model_switch_failed", err=exc), ends_turn=False
                )
                return
            # **A note, and it is this window's sentence.**  What the server said
            # is the *facts* — which model it is now, which it was, how many
            # conversations moved — and the line a person reads is the window's,
            # like every other one it draws (`slife2.libs.harness.i18n`); what it draws
            # from them is the half only the server knows, which is why `moved`
            # is in the sentence at all.
            self._transcript.add_note(
                t(
                    "model_switched",
                    default=str(answer["default"]),
                    previous=str(answer.get("previous") or "(none)"),
                    moved=(
                        t("model_switched_moved", n=answer.get("moved"))
                        if answer.get("moved")
                        else ""
                    ),
                )
            )
            self._apply_model(choice)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
            self._transcript.add_error(t("model_list_failed", err=exc), ends_turn=False)
        finally:
            self._switching = False

    # --- watching a subagent or a task ---------------------------------------

    def action_watch(self) -> None:
        """Open the watch picker; the choice pushes a read-only screen.

        **Sync, for the model picker's reason** (`action_switch_model`): an
        action runs inside the key handler, so awaiting the lists and then the
        choice there would block the pump that has to deliver the `Enter` that
        resolves the picker.  A worker does both.
        """
        if (
            self._choosing
            or self._switching
            or (self._surface is not None and self._surface.active)
        ):
            # See `action_switch_model`: one question at a time, until the
            # person picks or presses `Esc`.
            return
        # **Only the window's own screen offers this.**  With a watch screen
        # up, the picker would mount in the window's own question strip
        # underneath it — invisible — and the choice would push a second screen
        # over the first.  `Esc` is how you leave a watch; the next `Ctrl+O`
        # then opens the picker again.
        if self.screen is not self.screen_stack[0]:
            return
        # **And not over a question the person has to answer.**  The approval row
        # would be covered by the watch screen, which is the hidden-prompt state
        # `_ask_approval` exists to prevent; the call is one key away after the
        # answer, so the answer comes first.
        if self._approval is not None and self._approval.pending:
            return
        self._choosing = True
        self.run_worker(self._choose_watch(), group="watch", exit_on_error=False)

    async def _choose_watch(self) -> None:
        """Read both lists, ask which one, and push the screen that watches it.

        **Each list comes from the server that owns it.**  Subagents are the
        agent server's (`subagents`) and not the mesh's: a subagent is a
        directory, and the roster that connects the network and wakes members is
        a different question (`slife2.tui.client.AgentClient`).  Tasks are the
        agent-task server's, because that process holds the running turns; a
        window asking the agent server about them would be reading a table that
        does not hold them.  Only running tasks are offered — a stopped task has
        no events left to watch.

        The two reads are independent: a task server that cannot answer must not
        take the subagents away, so its failure is said and the picker still
        opens with what is there.
        """
        try:
            await self._require_connected()
            assert self._client is not None
            found = await self._client.subagents()

            running: list[dict[str, Any]] = []
            if self._task_client_factory is not None:
                tasks = self._task_client_factory()
                try:
                    await tasks.connect()
                    running = [
                        row
                        for row in await tasks.tasks()
                        if row.get("status") == RUNNING
                    ]
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - the other half of the picker still works
                    self._transcript.add_error(
                        t("tasks_failed", err=exc), ends_turn=False
                    )
                finally:
                    await tasks.close()

            if not found and not running:
                # Said rather than shown as an empty picker: a list with no
                # rows is a key that looks broken, and the tools that would fix
                # it are the things to name.
                self._transcript.add_note(t("nothing_to_watch", agent=self._agent))
                return
            choices = [WatchChoice("subagent", str(one["name"])) for one in found] + [
                WatchChoice("task", str(row["name"])) for row in running
            ]
            future: asyncio.Future[WatchChoice | None] = asyncio.Future()
            choice = await self._ask_picker(
                ConversationPicker(choices, future), future, "conversation-picker"
            )
            if choice is None:
                return  # cancelled — nothing to watch, nothing to say

            def show_window(_result: None) -> None:
                """The watch is gone; put a pending question back in front."""
                # The refresh is what makes this run after the screen has
                # actually gone: during the dismissal it is still the app's
                # current one.
                self.call_after_refresh(self._rehome_approval)

            if choice.kind == "task":
                task_watch = self._task_watch_client_factory
                if task_watch is None:
                    self._transcript.add_error(
                        t("tasks_failed", err="no task watch client is configured"),
                        ends_turn=False,
                    )
                    return
                screen = WatchScreen(
                    choice.name, lambda: task_watch(choice.name), task=True
                )
            else:
                screen = WatchScreen(
                    choice.name, lambda: self._watch_client_factory(choice.name)
                )
            self.push_screen(
                screen,
                # **A question the watch was covering comes back with the
                # window.**  The row was mounted on the watch screen (it is the
                # one in front), so dismissing that screen takes it; the turn is
                # still parked on the same future and the row is mounted again
                # on the window's transcript (`_rehome_approval`).
                show_window,
            )
            # **And a question that arrived while the picker was open follows
            # the screen** — the one race the guard above cannot cover, since
            # the request landed after the key did.
            self.call_after_refresh(self._rehome_approval)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
            self._transcript.add_error(t("subagents_failed", err=exc), ends_turn=False)
        finally:
            self._choosing = False

    def _ask_approval(
        self, request_id: str, name: str, arguments: dict[str, Any]
    ) -> None:
        """Put one tool call to the person, and answer it off the message pump.

        **Sync, for the picker's reason** (`action_switch_model`): this runs
        inside the message pump, and awaiting the answer here would block the
        very pump that has to deliver the `y` or the `Esc` that gives it.  The
        answer is awaited by a worker instead.

        **The row goes on the screen in front, not the window's own.**  With a
        watch screen up the default transcript is hidden, so a row mounted there
        asks a question nobody can see and parks the turn until the watch closes
        — `_active_transcript` is the same answer the scroll keys use.  The
        answer is the app's (`action_approve_request`), so it works wherever the
        row was drawn; what the row adds is that there *is* something to answer.

        **One at a time, structurally.**  The loop runs a batch's calls one after
        another and waits on each answer before the next, so two prompts cannot
        arrive together — no lock is needed, because the shape of the loop is
        the guarantee.
        """
        future: asyncio.Future[bool] = asyncio.Future()
        self._approval_question = (name, dict(arguments), future)
        self._mount_approval()
        self.run_worker(
            self._finish_approval(request_id, future),
            group="approval",
            exit_on_error=False,
        )

    def _mount_approval(self) -> None:
        """Mount the pending question on the transcript in front, and focus it.

        **A row being re-homed is removed from where it was.**  The question is
        one, and two widgets showing it would leave a stale row `pending` for
        ever on the screen it was first drawn on — the state the re-home exists
        to end.  The old widget cannot answer anything on its own: the verdict
        is the future, and the new row is handed the same one.
        """
        assert self._approval_question is not None
        name, arguments, future = self._approval_question
        previous = self._approval
        if previous is not None and previous.is_mounted:
            previous.remove()
        prompt = self._active_transcript().add_approval(
            ApprovalPrompt(name, arguments, future)
        )
        self._approval = prompt
        prompt.focus()

    def _rehome_approval(self) -> None:
        """Put a still-pending question back on the screen that is showing.

        **A watch screen closing takes the row with it.**  The turn is parked on
        the same future, so the question is not lost — but a row that vanished
        with the screen it was drawn on leaves the person with nothing to
        answer, which is the state this re-mount is here to end.  A decided
        question is not re-mounted: its verdict has been given and its row
        stays the status line it became.

        Called after the refresh that finishes a dismissal, because during the
        dismissal callback the outgoing screen is still the app's current one.
        A signature row has the same fate and the same re-home.
        """
        self._rehome_signature()
        if self._approval_question is None:
            return
        prompt = self._approval
        if prompt is not None and not prompt.pending:
            return
        if prompt is not None and prompt in list(self.screen.query(ApprovalPrompt)):
            return
        self._mount_approval()

    async def _finish_approval(
        self, request_id: str, future: asyncio.Future[bool]
    ) -> None:
        """Send the answer back to the turn that is waiting.

        A worker rather than a plain task so the window unmounting cancels it:
        the thing it is waiting on is a key, and nothing is going to press one in
        a window that is closing.
        """
        approved = await future
        self._approval = None
        self._approval_question = None
        # The prompt takes the focus back, whether or not anything was approved,
        # when the screen in front has a draft to take it: what the person did
        # before `y` was type.  A watch screen has none — a subagent has no
        # prompt — and taking focus to the hidden window's draft would leave
        # the watched view unable to receive the keys its own bindings carry.
        draft = self._active_transcript().screen.query_one_optional(HistoryInput)
        if draft is not None:
            draft.focus()
        assert self._client is not None
        try:
            await self._require_connected()
            answer = await self._client.answer_approval(request_id, approved)
        except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
            self._transcript.add_error(
                t("approval_undelivered", err=exc), ends_turn=False
            )
            return
        # **A sentence means nobody was waiting for it**: the turn ended while
        # the prompt was up — a cancel, or another window answering the same
        # call.  Said rather than dropped, because a prompt that silently did
        # nothing looks exactly like one that failed.
        if answer:
            self._transcript.add_note(answer)

    # --- signatures ----------------------------------------------------------

    def _ask_signature(self, handover: Handover) -> None:
        """Put one approval's signature to the person, and answer it off the pump.

        **A person's decision, not the model's.**  The request arrives on the
        inbox stream because the post's a2a writer asked the window directly;
        the row is the same question an approval is (y/n), and the answer goes
        back through `answer_sign` on a connection of its own.
        """
        try:
            request = SignatureRequest.from_wire(json.loads(handover.text))
        except (ValueError, json.JSONDecodeError) as exc:
            self._transcript.add_note(f"A signature request was unreadable: {exc}")
            self.run_worker(
                self._answer_sign(handover.ticket, False, "unreadable request"),
                group="signature",
            )
            return
        if self._signature_question is not None:
            # **One row at a time, and none is lost.**  A second request is
            # queued until the person answers the first; showing it now would
            # replace the row whose future is still the one the first requester
            # is parked on.
            self._signature_queue.append(handover)
            self._transcript.add_note(t("signature_queued"))
            return
        future: asyncio.Future[bool] = asyncio.Future()
        self._signature_question = (handover.ticket, request, future)
        self._mount_signature()
        self.run_worker(
            self._finish_signature(handover.ticket, future), group="signature"
        )

    def _mount_signature(self) -> None:
        """Mount the pending signature on the transcript in front, and focus it."""
        assert self._signature_question is not None
        _ticket, request, future = self._signature_question
        previous = self._signature
        if previous is not None and previous.is_mounted:
            previous.remove()
        arguments: dict[str, Any] = {
            "class": request.action_class or "(none)",
            "tool": request.tool,
        }
        # The files the call is about: a name and the path this post can open.
        # One row each, ahead of the argument dump, because for a file approval
        # the files *are* the question and the row shows only its first six
        # arguments.
        for index, one in enumerate(request.files, 1):
            name = str(one.get("name") or f"file {index}")
            detail = str(one.get("media_type") or "")
            where = str(one.get("path") or one.get("url") or "")
            arguments[f"file {index}"] = (
                f"{name} ({detail}) — {where}" if detail else f"{name} — {where}"
            )
        arguments["arguments"] = request.arguments
        prompt = self._active_transcript().add_approval(
            ApprovalPrompt(f"{request.requester} → {request.post}", arguments, future)
        )
        self._signature = prompt
        prompt.focus()

    def _rehome_signature(self) -> None:
        """Put a still-pending signature back on the screen that is showing."""
        if self._signature_question is None:
            return
        prompt = self._signature
        if prompt is not None and not prompt.pending:
            return
        if prompt is not None and prompt in list(self.screen.query(ApprovalPrompt)):
            return
        self._mount_signature()

    async def _finish_signature(
        self, ticket: int, future: asyncio.Future[bool]
    ) -> None:
        """Send the person's signature answer back to the a2a writer."""
        approved = await future
        self._signature = None
        self._signature_question = None
        draft = self._active_transcript().screen.query_one_optional(HistoryInput)
        if draft is not None:
            draft.focus()
        try:
            if self._window is None:
                return
            try:
                answer = await self._window.answer_sign(ticket, approved)
            except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
                self._transcript.add_error(
                    t("approval_undelivered", err=exc), ends_turn=False
                )
                return
            if answer:
                self._transcript.add_note(answer)
        finally:
            # The row is gone whether the answer was delivered or not; a
            # queued request must not wait for a transport failure.
            self._show_next_signature()

    def _show_next_signature(self) -> None:
        """Put the next queued signature up, if the person has answered."""
        if self._signature_question is None and self._signature_queue:
            self._ask_signature(self._signature_queue.pop(0))

    async def _answer_sign(self, ticket: int, approved: bool, reason: str) -> None:
        if self._window is None:
            return
        try:
            await self._window.answer_sign(ticket, approved, reason)
        except Exception as exc:  # noqa: BLE001 - reported where the row was
            self._transcript.add_error(
                t("approval_undelivered", err=exc), ends_turn=False
            )

    # --- surfaces ------------------------------------------------------------

    def _ask_surface(self, event: SurfaceRequested) -> None:
        """Show one blocking surface in the fixed strip above the plan.

        The registry decides who draws it: A2UI is one `kind`, and a build
        without a renderer for another kind shows its payload as text rather
        than dropping it.  The panel is the one on the screen in front — a
        watch screen, like the window, has a strip — so a surface that arrives
        while somebody is watching is drawn where it can be answered.  The
        submit and the cancellation are the app's, so the answer is sent off
        the message pump exactly like an approval's.
        """
        # Register the A2UI renderer on first use: importing it loads
        # `a2ui-core`, and a window that never sees a surface should not pay for
        # a protocol it is not drawing.
        try:
            import importlib

            importlib.import_module("slife2.tui.a2ui")
        except Exception:  # noqa: BLE001 - the fallback renderer is the answer
            pass
        try:
            envelope = SurfaceEnvelope.from_wire(event.surface)
        except ValueError as exc:
            self._transcript.add_note(f"A surface from the model was unreadable: {exc}")
            self._surface_request_id = event.request_id
            self._finish_surface(None)
            return
        factory = factory_for(envelope.kind)
        try:
            renderer = (
                factory(envelope.payload)
                if factory is not None
                else FallbackRenderer(envelope.kind, envelope.payload)
            )
        except Exception as exc:  # noqa: BLE001 - a renderer's failure is text
            renderer = FallbackRenderer(
                envelope.kind, {"error": str(exc), **envelope.payload}
            )
        panel = self.screen.query_one(SurfacePanel)
        if self._surface is not None:
            # **One question at a time.**  A second blocking surface while the
            # first is still up used to overwrite the panel's renderer and body
            # without removing the old one: the first form stayed mounted, its
            # buttons answered the *second* call id, and the first call waited
            # out its whole deadline with a question on screen that could no
            # longer answer it.  A new question means the model moved on, so the
            # old call is answered as cancelled and its form is closed and
            # disposed.
            self._finish_surface(None)
        self._surface_request_id = event.request_id
        self._surface = panel
        panel.show(
            envelope.title or t("surface_untitled", kind=envelope.kind), renderer
        )

    def on_surface_panel_submitted(self, message: SurfacePanel.Submitted) -> None:
        """A Button on the surface resolved an action: that is the answer."""
        if message.panel is not self._surface:
            return
        self._finish_surface(message.action)

    def on_surface_panel_cancelled(self, message: SurfacePanel.Cancelled) -> None:
        """The person left the surface without an answer — a cancellation."""
        if message.panel is not self._surface:
            return
        self._finish_surface(None)

    def _finish_surface(self, action: dict[str, Any] | None) -> None:
        """Close the panel and send its action (or cancellation) to the turn."""
        panel, self._surface = self._surface, None
        request_id = self._surface_request_id
        self._surface_request_id = None
        if panel is not None:
            panel.close()
        if request_id is None:
            return
        self.run_worker(
            self._answer_surface(request_id, action),
            group="surface",
            exit_on_error=False,
        )

    async def _answer_surface(
        self, request_id: str, action: dict[str, Any] | None
    ) -> None:
        """Deliver the surface's answer to the waiting turn."""
        assert self._client is not None
        try:
            await self._require_connected()
            answer = await self._client.answer_surface(
                request_id, action, cancelled=action is None
            )
        except Exception as exc:  # noqa: BLE001 - a key that raises takes the whole app down
            self._transcript.add_error(
                f"surface answer was not delivered: {exc}", ends_turn=False
            )
            return
        # A sentence means nobody was waiting: the turn ended while the panel
        # was up.  Said rather than dropped, for `_finish_approval`'s reason.
        if answer:
            self._transcript.add_note(answer)

    def _dismiss_surface(self, *, answer: bool) -> None:
        """Close an open surface panel.

        `answer=False` is a turn that ended, failed, or was cancelled: it owns
        no waiting surface any more, so the panel is closed without calling
        `answer_surface` — a race that would only write a note about a call
        nobody is waiting on.  The panel's own close still disposes its
        renderer.
        """
        panel, self._surface = self._surface, None
        if panel is None:
            return
        if not answer:
            self._surface_request_id = None
        panel.close()

    def _apply_model(self, choice: ModelChoice) -> None:
        """Move the bar onto the model the switch just put the conversation on.

        All of it moves together, and that is the point: what the bar says
        about a model is a fact about the *model* — its window, whether it
        reasons, whether it reads pictures — so a bar that kept the old
        window's percentage or the old model's capability marks would be
        describing a model that is not the one answering.

        The reference rather than the config's name, which is what the bar
        shows for a window that has not switched anything: one spelling of
        "which model is this" is worth more than the prettier of the two.
        """
        self._model = choice.ref
        self._model_label = choice.ref
        self._context_window = choice.prompt_window
        self._thinking = choice.thinking
        self._vision = choice.vision
        self._refresh_status()

    # --- status --------------------------------------------------------------

    def _agent_label(self) -> str:
        """The name the bar draws: the agent, and the post this run holds.

        A post is a role, not a second name, so the bar shows both —
        `jack.coder.dev`, the spelling `--post coder.dev` takes.  The claim is
        the binding, and the peer plugin rewrites it on
        `peer_agent_take_post`/`peer_agent_leave_post`, so reading it here is
        what makes the bar follow the role without a second notification path.
        A damaged claim falls back to the plain name: a status row must not be
        the thing that ends the window.
        """
        try:
            claim = read_claim(self._agent)
        except DamagedRecord:
            return self._agent
        if claim is None or not claim.post or not claim.post_profile:
            return self._agent
        return f"{self._agent}.{claim.post}.{claim.post_profile}"

    def _refresh_status(self) -> None:
        """Derive the bar from what is left to do, not from a worker's state.

        Asking the worker whether it is running is wrong at exactly the moment
        the last refresh happens: it is the final statement of the worker's own
        body, so it sees `RUNNING` for a turn that has already finished, and
        nothing afterwards corrects it — the bar says working until the next
        turn, and then until the one after that.  A queue and a task are the two
        things that actually describe the situation.
        """
        self.query_one(StatusBar).update_status(
            connection=self._connection_text,
            connected=self._connected,
            connecting=self._connecting,
            agent=self._agent_label(),
            model=self._model_label,
            busy=self._turn is not None or bool(self._submissions),
            # What is still waiting rather than including the turn being
            # watched: a submission whose line is already on screen — its own or
            # a cut-in's — is not queued any more.
            queued=sum(1 for entry in self._submissions.values() if not entry.drawn),
            context_tokens=self._context_tokens,
            context_window=self._context_window,
            thinking=self._thinking,
            vision=self._vision,
            tools=self._tool_counts,
            servers=self._server_counts,
            display_mode=self._display_mode,
        )
