"""slife2-a2a — the A2A mesh, as a plugin.

The two things worth stating first are SDD §2.6's and SDD §5.4's rather than
anything about the mesh.

**SDD §2.6: one process, one mesh per member.**  slife2's servers are shared,
so one mesh, one set of queues and one identity live in a :class:`Session`
keyed by the **conversation id every call carries**, exactly as `slife2-wechat`'s
login does.
That is not a formality here: the name *is* the mesh identity — the MQTT client
id and the request topic's last segment — so a second member is a second
connection with a second card, and the name-collision check that protects it is
per member rather than per machine.  A peer on this machine and a peer on another
one are the same thing to all of this: both are agents on the broker, and nothing
in the code can tell them apart.

**A member is an agent, or one of an agent's subagents** — and the second half of
the conversation id is an identity on the **local** network and only there, which is the
whole of the difference between the two instances of this module.  Everything the
local one adds is the part a peer without a process needs: a place held for it by
somebody else (:data:`MEMBER`), a road that is not a window (`run_turn`), and a
send path that gives the receiver its place before it publishes (`send_message`).
`SDD` §3.2 and SDD §4.5 are where those are argued.

**SDD §5.4: there is no drain tool, because there is no harness seam.**  What
stands in its place is two roads out of one queue: an inbound message for an
*agent* is handed to the terminal showing that conversation —
`slife2.libs.harness.handover`, the same queue the person's own typing goes
into — and one for a subagent, which has no window and never will, is run as a
turn in its own conversation (`run_turn`).  So there is **one ordering queue
per session** with one writer behind it: it keeps arrival order, and it keeps a
mesh callback from blocking the MQTT reader loop.

**It carries a second kind of thing, which is not a message at all.**  A
presence transition — a peer arriving, a peer going — is a *note*: the window
draws it and nothing else happens, no turn is run and the conversation never
learns of it.  Presence stays out of the inbox for that reason: the roster a
model can ask for is `peer_agent_list`, and a peer that wants to be answered
sends a task.
One queue, one writer, two kinds — because arrival order is worth keeping across
both.

**Who is on the mesh is a window.**  A shared process has to decide: the mesh
is joined by `join` for as long as a window holds that call, and by an A2A
call for as long as the task it started may be answered.

**A restart drops the inbound tasks the previous process was holding**, and that
is a closed loop rather than a loss: their bridges died with it, so nothing can
complete them — but the *requester* re-sends a task it never heard back about,
and the re-send arrives as a fresh request with a fresh bridge.  The harness
stores nothing and announces nothing; a peer's own `task_list` is where a task
still waiting is visible, and where it can cancel or re-send.

**`__check` is deliberately absent.**  There is no `system_health` and no
`__`-prefixed tool at all, and what it reported is `peer_agent_list`' answer,
which is where a model would look anyway.

**And the broker is started rather than merely probed**, which is the
operator's call rather than a discovery: mosquitto is not left to the user with
a listener treated as the feature's on/off switch — a config that says
`peer_agent:` has said it wants the mesh.
`slife2/plugins/a2a/broker.py` holds the policy and the hard failure.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import uuid
from collections.abc import AsyncGenerator, Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import aiomqtt
from fastmcp import Client, Context, FastMCP
from fastmcp.exceptions import ToolError

import slife2.helpers.timeouts as _T
from slife2.libs.harness.handover import (
    DeliveryFailed,
    hand_over,
    note_to_window,
    sign_at_window,
)
from slife2.libs.harness.signature import SignatureRequest
from slife2.libs.host import configfile, organization_doc
from slife2.libs.host.config import (
    AGENT_SERVER_NAME,
    APPROVAL_HUMAN,
    APPROVAL_REQUEST,
    BROADCAST,
    CANCEL_TASK,
    CONTINUE_TASK,
    DEFAULT_CONFIG_NAME,
    GROUP_LEAVE,
    GROUP_LIST,
    GROUP_MEMBER_LIST,
    GROUP_REMOVE,
    GROUP_SEND_MESSAGE,
    GROUP_SET,
    LEAVE_POST,
    LIST,
    LOCAL,
    LOCAL_AGENT,
    ORGANIZATION_BROKER,
    ORGANIZATION_CREATE,
    ORGANIZATION_GET,
    ORGANIZATION_LIST,
    ORGANIZATION_REMOVE,
    ORGANIZATION_SET,
    REMOTE,
    SEND_MESSAGE,
    TAKE_POST,
    TASK_LIST,
    TASK_RESPONSE,
    A2ASettings,
    Config,
    ConfigError,
    Net,
    is_member_name,
    is_profile_name,
    load,
    load_cached,
    net_settings,
    organization_profiles_mapping,
    parse_organization_profiles,
    post_for,
    post_reference,
    post_refusal,
)
from slife2.libs.host.paths import (
    a2a_inbox_db,
    digest,
    home,
    home_key,
    in_home,
    known_homes,
    runtime_dir,
    subagent_dirs,
)
from slife2.libs.host.runtime import (
    STAFFING_ATTENDED,
    post_of,
    read_claim,
    staffing_of,
    write_claim,
)
from slife2.libs.plugin.audience import FOR_THE_MODEL
from slife2.libs.plugin.protocol import (
    close_server,
    conversation_reader,
    describe,
    house_server,
    open_server,
    serve_plugin,
    tool_payload,
    unreadable,
)
from slife2.libs.plugin.vocabulary import FORGET, JOIN
from slife2.plugins.a2a import groups as group_store
from slife2.plugins.a2a import inbox_store, mesh
from slife2.plugins.a2a import parts as wire
from slife2.plugins.a2a.approval import (
    APPROVAL_ARGUMENT_CHARS,
    ApprovalInfo,
    ApprovalWait,
)
from slife2.plugins.a2a.broker import ensure as ensure_broker
from slife2.plugins.a2a.inbound_store import InboundTask
from slife2.plugins.a2a.mesh import (
    A2AMesh,
    AgentCard,
    format_presence_line,
    member_name,
    safe_name,
)

logger = logging.getLogger(__name__)

SERVER_NAME = REMOTE.server_name

#: This instance's key in the config's `servers:` table.  **Three names, three
#: readers**: `peer-agent` is the plugin key a `status` line prints, `peer_agent`
#: is the section a person writes — the one section here whose *presence* is a
#: setting: a machine with no `peer_agent:` is a machine that is not on that
#: network (`slife2.libs.host.config.A2ASettings`) — and `slife2-a2a` is the
#: process that serves it.
CONFIG_KEY = REMOTE.plugin_key

# **Every registration composes its name with `net.tool(verb)`**, the remote
# instance and the local one alike (`slife2.libs.host.config.Net`), so a second
# spelling here would be a list to keep in step with the registrations.
# **Sending, settling and continuing are three verbs**, not one send with a
# `message_type` that also means "settle": the profile's continuation has its
# own shape (the same task, the same context, a fresh correlation) and the
# settlement has its own outcome axis.  A model choosing by intent is the
# point.  `task_list` is not a fourth *operation* — it reads the tables the
# others leave behind, and it exists because "what is still open" is the one
# question none of them can answer.  The group tools are derived the same way.

# The two calls that are not the model's, imported from
# `slife2.libs.plugin.vocabulary`: `join` puts an agent *on* the mesh and is
# held open by a window (`slife2.tui.client`); `forget` gives up a member's
# place and is called by the agent server in the middle of `subagent_remove`.
# A name crossing a process boundary is written once, in the vocabulary module.

#: The three reasons a member is on the mesh (`Session.reasons`), and they differ
#: in whether they ever go away.  `USED` is a tool's: it is added when a call
#: needs the mesh and is not released by that call, because what follows a send
#: is a reply the agent is waiting for — and a local roster read that takes the
#: caller's place is a call that needs the mesh too, since nothing else on that
#: network speaks for the maker.  What ends it is the window: once the last
#: `join` has been gone for `pacing.mesh_departure`, the process that could have
#: taken a reply has gone too, and `Session.leave_later` takes the agent off the
#: mesh — `USED` does not keep a card up with no window to draw on.  `WINDOW` is
#: a window's (`join`), and it is released the moment that window stops holding
#: the call.  `MEMBER` is a subagent's, and it is never released — but for a
#: different reason, and that is why it is a third word rather than `USED`:
#: nothing here is waiting for a reply, it is that a *name* has to be listened
#: for before the message that would wake it can arrive (`send_message`).  A
#: member holds it for as long as the process serves its maker, and leaving with
#: the process is the offline card being honest.
USED = "used"
WINDOW = "window"
MEMBER = "member"

# The channel an inbound message arrives on is `Net.channel`'s — `peer_agent` —
# and the first half of what it is keyed by: `peer_agent:jill`.  The window draws
# a bubble from the channel alone (`slife2.tui.widgets.channel_prefix`), so the
# peer has to be *in* it for a person to see who spoke — and what it draws is
# `PeerAgent(jill)> `, the same word the marker below opens with.

#: The marker's spelling is `Net.marker`'s (`config.REMOTE`), and the window
#: strips it from the same table rather than through a constant here: the name
#: is written by `marker` below and read by `slife2.tui.widgets.MARKERS`.
#:
#: **`PeerAgent`, because `Agent` alone is the one word this marker must not
#: say.**  Its `from` field is a peer and never the receiver, for the reason the
#: marker's own docstring gives — receivers read the sender as themselves — and
#: a name that says "an agent did this" reintroduces exactly that ambiguity on
#: the line where the model is told who spoke.  `Peer` is what settles it, and
#: it is the word the window's bubble uses too
#: (`slife2.tui.widgets.channel_prefix`).

#: How many inbound messages may be waiting for a hand-over.  A peer flooding a
#: conversation must not grow this process without limit.  Past the bound the
#: *oldest* waiting message is dropped, which is the one whose moment has most
#: likely passed.
MAX_QUEUED = 500
#: How many approvals one member may have in flight.  A bound on a requester
#: that asks the same question in a loop; the agent server asks one at a time.
MAX_APPROVALS = 16

#: How many subagent turns may be in flight at once.  **The member road submits
#: a turn instead of awaiting it**, so the next message is in the conversation's
#: inbox while the current turn runs — which is what `_check_new_input` folds in
#: at its next iteration, exactly as a window's hand-over does.  This bound keeps
#: a burst from overrunning the agent server's own inbox (32) and keeps the
#: shutdown set small; the rest wait in `Session.queue`, which is the arrival
#: order.  It is not the agent server's constant because a plugin does not import
#: another plugin's internals: 8 is the smaller number on purpose.
MAX_MEMBER_TURNS = 8


def marker(
    net: Net,
    agent_name: str,
    task_id: str | None = None,
    type: str = "task_request",
) -> str:
    """Content prefix for ANY inbound A2A message — one envelope, a type field.

    **``net`` is the *sender's* vocabulary**, which is `REMOTE` on the remote
    network and one of its two speakers on the local one (`sender_net`): the
    envelope's first word says whether an agent or a subagent sent this, and
    that is the fact the receiving model needs.  ``[PeerAgent:{"from": …,
    "type": …}] ``, ``[Agent:{…}] `` or ``[Subagent:{…}] ``; ``from`` names the
    *sending* peer (never the receiver).  ``type`` tells what it is:
    ``task_request`` (an inbound task to answer with the task-response tool —
    it may take many turns), ``task_input`` (the peer continued an interrupted
    task; answer the same task id again), ``task_response`` (an auto-delivered
    task result), ``cancel_task`` (the peer withdrew that task — its completion
    bridge died with it, so a response for it is refused: answer with a plain
    message or stay silent), ``message`` (a bare conversation), ``broadcast`` (a
    fire-and-forget event, informational).  ``task_id`` rides for tasks, results
    and withdrawals.

    The key is ``from``, not ``agent_name`` — that word in a system prompt is
    the agent's own identity, and a receiver reading it would take the sender
    for itself.  The marker is machine-facing; the window drops it for display
    (the ``PeerAgent(<peer>)> `` bubble prefix instead).
    """
    payload: dict[str, str] = {"from": agent_name, "type": type}
    if task_id is not None:
        payload["task_id"] = task_id
    return f"{net.marker}{json.dumps(payload, ensure_ascii=False)}] "


def channel_for(net: Net, peer: str) -> str:
    """The channel an inbound message from *peer* arrives on: `<net>:<peer>`."""
    return f"{net.channel}:{peer}"


def sender_net(session: Session, source: str) -> Net:
    """The vocabulary of an inbound message's sender: `net`, or its other speaker.

    **The local network is the one with two kinds of speaker, and a subagent
    has to be able to tell which one it is reading.**  Its conversation is
    entered by its maker and by a sibling; `[Agent:…]` and `Agent(name)> ` say
    the first, `[Subagent:…]` and `Subagent(name)> ` the second, and the word
    is stored in the turn's row along with the message, so a rebuilt transcript
    gives the same answer.

    The agent is the mesh's maker, and `Session.agent` is the maker's name for
    every session of that mesh (`Net.namespace` makes the agent's name the
    unit), so `source == session.agent` is the identity rather than a naming
    convention.  The remote network has nothing to choose between: every member
    is a peer agent and `REMOTE` is the whole of its vocabulary.

    **Asked per message rather than kept on the session**, because the sender
    is per message: one session hears from the maker and from siblings, and the
    words belong to the message being delivered.
    """
    if session.net is LOCAL and source == session.agent:
        return LOCAL_AGENT
    return session.net


def peer_phrase(net: Net, peer: str) -> str:
    """How a line about the far end names it: `Peer **jill**`, or `**jill**`.

    **`Peer` is the remote network's word and the subagent network's is nothing**,
    which is why this is a function rather than a hole in a template — the hole
    would be empty.  The remote network needs the word for the reason its marker
    is `PeerAgent`: its `from` must not be read as the receiver.

    On the subagent network the same sentence has two possible readers — a maker
    reading about one of its subagents, and a subagent reading about its maker or
    a sibling — and no relationship word is true for both: "your subagent" is
    false for a subagent reading about its maker, and so is plain `Subagent`.
    What the far end *is* is already on the line, in the sender's word this
    project uses for it: the `[Agent:…]`/`[Subagent:…]` envelope, and the
    `Agent(<name>)> `/`Subagent(<name>)> ` bubble the window draws from the
    channel.
    """
    return f"Peer **{peer}**" if net is REMOTE else f"**{peer}**"


# ── one agent's mesh, and what is waiting to be handed over ──────────────────


@dataclass
class Session:
    """One member's mesh, its connect state, and its delivery queue.

    The queue is the piece SDD §5.4's removal of the drain leaves behind.  A mesh
    callback runs on the MQTT reader's stack, so it must not await a hop to
    another server; and arrival order is the order the model should read things
    in.  One queue with one writer behind it is both.

    **`agent` is the maker and `subagent` the member, which is the conversation id
    every server in this system addresses by** — and which of them a delivery runs a
    turn for is decided by the second: an agent's conversation is run by its
    window, a subagent's by this plugin, because a subagent has none.
    """

    agent: str
    #: Which network this member is on.  On the Session rather than passed to
    #: every function, because everything a member says or is told is in *its*
    #: network's vocabulary — the four tool names, the channel a turn arrived
    #: on, the envelope a message opens with (`Net`).
    net: Net
    mesh: A2AMesh
    #: The home this member's files resolve in.  A mesh callback runs on a
    #: reader loop with no call's home around it, so the files a message
    #: delivers are written under this directory rather than the daemon's own.
    root: Path = field(default_factory=home)
    #: The other half of this session's conversation id, and empty for an agent's own.
    #: **It is what the member answers as** (`mesh.agent_name` is `subagent or
    #: agent`), so it is also what a delivery that is not the window's has to
    #: address its turn with (`run_turn`).
    subagent: str = ""
    #: The groups this member knows on this network, loaded from the member's
    #: own groups file — `groups.yaml` for the peer network and
    #: `subagent-groups.yaml` for the local one
    #: (`slife2.plugins.a2a.groups.groups_path`).  A directly constructed
    #: Session in a test gets the in-memory store; only `session_of` loads the
    #: file.
    groups: group_store.GroupStore = field(default_factory=group_store.GroupStore)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    #: Why the last connect attempt failed.  A failed mesh is discarded, so this
    #: is the only place the reason survives to `peer_agent_list` — otherwise it
    #: reports a bare "not connected" for what is really a name collision.
    connect_error: str = ""
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(MAX_QUEUED))
    #: The approvals this process is waiting on, by task id.  **Registered
    #: before the publish**, so a fast approver cannot answer a task whose
    #: waiter does not exist; the completion path pops and resolves it.
    approvals: dict[str, ApprovalWait] = field(default_factory=dict)
    writer: asyncio.Task | None = None
    #: The departure waiting out the window's retry — see :meth:`leave_later`.
    departure: asyncio.Task | None = None
    #: Why this agent is on the mesh — and the mesh lives exactly as long as this
    #: table has something in it.  `USED` is added by any call that needs the mesh
    #: and is not taken back by that call: a send is followed by a reply the
    #: agent is waiting for, so an agent with a task outstanding *is* on the
    #: mesh.  What takes it back is the window's departure — a reply is delivered
    #: to a window, and one whose last `join` ended cannot take it
    #: (`leave_later`).  `WINDOW` is added by `join` for as long as its call is
    #: open, which is what makes a closed window show up as `✗ offline` rather
    #: than as a card nobody retires.
    #:
    #: **A count per reason rather than a set of them**, so two holders of one
    #: reason are two reasons to stay (`hold`).
    reasons: dict[str, int] = field(default_factory=dict)
    #: How many reasons have been taken, ever.  The departure timer reads it to
    #: tell a holder that was already there when the wait began from one that
    #: arrived during it — see :meth:`_depart`.
    holds: int = 0

    def hold(self, reason: str) -> None:
        """Add one reason for this agent to be on the mesh: one more *holder*.

        **Two holders of one reason are two reasons to stay.**  A set held one
        entry for each *kind*, so a second `join` for an agent was a no-op and
        the first holder to finish tore the mesh down while the other was still
        holding it — leaving the agent falsely `offline` and losing every task a
        peer sent to it.  The class's contract is that the mesh lives exactly as
        long as this has something in it, and a count is what makes a second
        holder something.
        """
        self.reasons[reason] = self.reasons.get(reason, 0) + 1
        self.holds += 1

    def release(self, reason: str) -> bool:
        """Give up one holder of *reason*.  True when it was the last one."""
        held = self.reasons.get(reason, 0)
        if held <= 1:
            self.reasons.pop(reason, None)
        else:
            self.reasons[reason] = held - 1
        return not self.reasons

    def leave_later(self) -> None:
        """Take this agent off the mesh unless its window comes back first.

        **A `join` that ended is not yet a window that has gone.**  It ends for
        two reasons — the process is exiting, or its stream dropped and
        `slife2.tui.app._hold_mesh` retries the call — and only the first is a
        departure.  So the teardown waits `pacing.mesh_departure`, a little
        longer than the retry's own pause, and a `join` that arrives inside it
        keeps the mesh where it is.

        **And `USED` does not keep it here.**  A tool's reason says a reply may
        be on its way, and while a window is held that is exactly right.  But a
        reply is delivered *to a window*, and a window whose last `join` ended
        is a process on its way out: an agent kept online by `USED` alone is one
        nothing can reach, which is the card's job to say (SDD §9.2: presence
        follows a window).
        """
        if self.departure is not None and not self.departure.done():
            return
        # The baseline is taken here, under the caller's lock, and not when the
        # task first runs: a call that takes the mesh between the two is an
        # arrival during the wait, and a baseline read a loop turn later would
        # count it as one that was already there.
        self.departure = asyncio.create_task(self._depart(self.holds))

    async def _depart(self, taken: int) -> None:
        """The wait `leave_later` starts: leave once no window is held.

        **A reason taken during the wait restarts it.**  That holder is a call
        this process accepted after the window went — a send whose retry ladder
        is in flight — and the teardown at the original deadline would cancel a
        message the caller was told was sent.  Giving it its own window lets the
        send finish; the next deadline still leaves, so a call cannot keep an
        unreachable card up for ever.  `taken` (the count when the wait began)
        is what tells that arrival apart from the `USED` holders that were
        already there.
        """
        while True:
            await asyncio.sleep(_T.timeouts.pacing.mesh_departure)
            async with self.lock:
                if self.reasons.get(WINDOW):
                    return  # the window came back; its `join` is the presence again
                if self.holds != taken:
                    taken = self.holds
                    continue  # a call accepted during the wait: its own window
                # The callers that held `USED` belonged to the process that has
                # just gone; a reason nothing can act on is not a reason to stay.
                self.reasons.pop(USED, None)
                try:
                    await self.mesh.disconnect()
                except Exception as e:  # noqa: BLE001 - a teardown that carries a protocol fact is reported, not swallowed: the offline card is how a peer is told this agent left (SDD §9.2)
                    logger.error(
                        "a2a %s: the mesh would not leave the broker as its window "
                        "left, so the agent may stay advertised: %s",
                        self.agent,
                        e,
                    )
                return

    def settle(self, task_id: str, outcome: str, text: str = "") -> None:
        """Settle the round a queued line belongs to, when it can.

        **The writer's answer to "this never reached the conversation".**  The
        responder is holding the peer's stream open on that round, and a
        message that no window takes has nobody else to end it — the peer
        already has the `submitted` acknowledgment, so its requester ladder
        has stopped and it will not re-send.  Ending the round is what tells
        it the truth.

        A line with no round of its own (a note, a completion, a broadcast, a
        group message) has no `task_id` and is left alone.  A round that is
        already gone — the peer cancelled, or a test drove the callback
        directly — answers with an error rather than raising: a bookkeeping
        miss must not take the writer down.
        """
        if not task_id:
            return
        said = self.mesh.task_response(task_id, outcome, text)
        if said != "ok":
            logger.debug("a2a_round_gone task=%s: %s", task_id, said)

    def post(
        self,
        text: str,
        peer: str,
        what: str,
        *,
        note: bool = False,
        group: str = "",
        task_id: str = "",
        kind: str = "",
    ) -> None:
        """Queue one line for the writer — a message, or a note with `note`.

        Never blocks and never raises: this runs on the mesh's reader, and a
        delivery that has to wait is a delivery that stops the mesh reading.
        Overflow drops the oldest waiting message rather than the newest, and
        settles its round if it had one — a peer waiting on a line no writer
        will read is the failure this queue exists to prevent, not a way to
        make room.

        **Nothing is retried here.**  Everything on this queue has a peer behind
        it, and a second copy of its message is worse than a late one; what a
        message that cannot be delivered gets instead is an ending
        (`settle`), so the peer is told rather than left to re-send on the
        assumption that it will.

        `note` says this line is the harness's rather than anybody's: the writer
        draws it in the window that is showing this agent and goes no further
        (`slife2.libs.harness.handover.note_to_window`), so it is never a turn and never
        stored.

        `group` says the line arrived in a named group, and is what the writer
        turns into the group's channel; empty is every other kind of delivery.
        It is part of the queue tuple beside `peer` because the two are what
        the channel is made from and nothing else in the pipeline can recover
        the group from the text (the marker is stripped for display).

        `task_id` and `kind` are the round this line belongs to, when it is one
        (an inbound task or message).  The writer needs them to settle a
        delivery that failed: the responder is holding the peer's stream open
        on that round, and nothing else can end it.  A note, a completion, a
        broadcast and a group line have no round of their own and leave them
        empty.
        """
        if self.queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                _text, _peer, _what, _note, _group, dropped, _kind = (
                    self.queue.get_nowait()
                )
                self.settle(
                    dropped,
                    mesh.REJECTED,
                    "the agent's delivery queue overflowed, so this was not "
                    "handed over; send it again",
                )
            logger.warning("a2a_delivery_overflow dropped=1 peer=%s", peer)
        with contextlib.suppress(asyncio.QueueFull):
            self.queue.put_nowait((text, peer, what, note, group, task_id, kind))


async def _hold_open(ctx: Context) -> None:
    """Wait for the window that called `join` to go away, and notice by writing.

    **Silence is not a signal.**  A stream closed while nothing was being written
    on it may sit unnoticed until something tries to write — and this call is
    *defined* by writing nothing, so a window that was killed rather than quit
    could leave its agent advertised online for the life of the process.  That is
    the lie this whole arrangement exists to avoid, so the hold says something
    instead: the same keepalive `MeshResponder` pings a working task's stream
    with, on the same cadence, and the first ping that fails is the departure —
    it raises, and `join`'s `finally` takes the agent off the mesh.

    **A caller that sent no progress token gets no keepalive**, because
    `report_progress` is then a silent no-op (`slife2.libs.turn.events`): such a window is
    still held and still leaves when its stream is cancelled, but nothing here
    can hasten the noticing, and that is a fact about the caller rather than
    something to paper over.

    The tick is a **counter**, not a constant zero: MCP requires a progress
    value to increase on every notification (`progress: 0` repeated would
    break that rule).  The caller reads the notification, not the number.
    """
    tick = 0
    while True:
        await asyncio.sleep(_T.timeouts.deliver.keepalive)
        tick += 1
        await ctx.report_progress(tick, None, None)


async def run_turn(
    config: Config,
    agent: str,
    subagent: str,
    text: str,
    channel: str,
    *,
    client: Client | None = None,
) -> str:
    """Run one turn in a subagent's conversation, and answer with what it said.

    **This is the road a subagent has instead of a window, and it is the second
    road on purpose rather than a fallback.**  `slife2.libs.harness.handover` argues the
    point for an *agent*: the window is what runs it, and a delivery that finds
    no window is a hard failure — because work advancing where no person can see
    it, answering a peer that believes it was heard, is the thing that argument
    refuses.  A subagent is defined as not having a window and never getting one,
    so there is nothing to find; and its answer does not go to a person at all.
    It goes to its maker, which is a model, and what the maker is handed is a
    message in *its own* conversation — the member's turn is in the member's
    store, where its maker can read it.  SDD §4.5 states that cost and
    accepts it.

    **The turn is run by the agent server, so it is an ordinary turn**: the same
    loop, the same tools, the same store, addressed by the conversation id the
    message named — `send_message(agent=<maker>, subagent=<receiver>)`, which is the
    shape an agent task already has.  `watched` is left False for the reason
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
            `_drain` says that in its own words and does not carry the message on
            anywhere — the same answer the window road gives for the same
            situation.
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
            # `shield`, for `slife2.libs.harness.handover._peer`'s reason: a cancellation
            # arriving while the close is awaiting would pass straight through
            # it and leave the connection open — `CancelledError` is not an
            # `Exception` — and the cancellation still propagates once the close
            # has finished, so the caller's turn is cancelled as it expected.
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


def _wire(session: Session) -> None:
    """Attach this session's callbacks to its mesh.

    Each one renders the message that event produces, from the fields the
    event carries — the shapes are fixed deliberately, because a stable
    rendering is one less thing for a reader of the transcript to relearn.
    """

    def on_inbound_task(
        source: str,
        content: str,
        task_id: str,
        kind: str = "task",
        approval: ApprovalInfo | None = None,
    ) -> None:
        # Only TASK_REQUEST messages are tasks (task_id present); a MESSAGE
        # conversation arrives task-less with kind="message" — no completion.
        # The marker's `from` names the sending peer — never the receiver — and
        # its task id, so the model can attribute the turn and reference the
        # task it is responding to instead of making one up.
        #
        # **Scrubbed first, and the channel is the reason.**  `source` comes off
        # the MQTT wire with nothing having validated it, and it becomes not only
        # the marker's `from` but the *channel* the message is handed over on
        # (`channel_for`), which the window draws verbatim as the bubble prefix
        # (`slife2.tui.widgets.channel_prefix`), which is stored in the turn row
        # and which the log lines below name.  A peer calling itself `jill` plus a
        # newline and `✗ offline`, or carrying an ESC, forges lines in every
        # window showing this agent's conversation — the shape `safe_name` exists
        # to refuse, and every callback here has to pass its peer through it or
        # the one that does not is the hole.
        source = safe_name(source)
        marker_id = (
            (task_id or None) if kind in ("task", "task_input", "approval") else None
        )
        marker_type = {
            "task": "task_request",
            "task_input": "task_input",
            "message": "message",
            "approval": "approval",
        }.get(kind, "task_request")
        session.post(
            f"{marker(sender_net(session, source), source, marker_id, type=marker_type)}"
            f"{content}",
            source,
            f"an inbound {marker_type} from {source}",
            task_id=task_id,
            kind=kind,
        )

    def on_task_completion(
        corr_id: str,
        result: str,
        outcome: str,
        peer: str,
        kind: str = "task",
        acknowledged: bool = False,
    ) -> None:
        """Say what became of a send, in the send's own words.

        `outcome` is one value and the renderer switches on it: `completed`,
        `cancelled`, `failed` and `rejected` are verdicts the peer had;
        `input_required`/`auth_required` mean the task is paused and still open,
        so the line names the question and the tool that continues it;
        `unreachable` is the requester's own failure — no verdict arrived.  A
        peer that *answered* with a failure must not render as "completed": that
        is the confident negative SDD Appendix C forbids.

        `acknowledged` says a reply did arrive before the failure.  It only
        changes an `unreachable` line's sentence: the peer has the request, and
        telling the model it "was never reached" invited a second copy of work
        the peer already held.
        """
        # **An approval's terminal is the parked call's answer, not a line.**
        # The requester registered this waiter before it published; resolving it
        # is the whole delivery.  A waiter whose future is already done timed
        # out a moment earlier, and its late answer falls through to the
        # ordinary line rather than disappearing.
        waiter = session.approvals.get(corr_id)
        if waiter is not None and not waiter.future.done():
            # **A persistent session's `unreachable` is not an answer.**  The
            # requester ladder ran out because the post was away, but the broker
            # may still hold the request; the waiter keeps waiting for the
            # terminal the returning post publishes.
            if outcome == mesh.UNREACHABLE and session.mesh.session_persistent:
                return
            session.approvals.pop(corr_id, None)
            waiter.resolve(outcome, result, peer)
            return
        # A waiter that timed out a moment earlier, or no waiter at all: the
        # late answer falls through to the ordinary line.
        session.approvals.pop(corr_id, None)
        # Nothing to say about an empty *success*.  A withdrawal, a failure and
        # an unreachable peer are worth a line even with no words in them: the
        # conversation is waiting for an answer that will not come.
        if not result and outcome == mesh.COMPLETED:
            return
        # The words of whoever is answering: on the local network a subagent
        # may be hearing from its maker or from a sibling, and the two are
        # different senders (`sender_net`).
        words = sender_net(session, peer)
        if outcome == mesh.UNREACHABLE and acknowledged:
            # **An acknowledged send is not a miss.**  The peer replied before
            # the mesh went down, so it has the request; "was never reached"
            # would invite a resend of work already in its hands.  The result
            # really is lost with the routes the teardown dropped, so the
            # outcome stays `UNREACHABLE` — only the sentence changes.
            if kind == "message":
                text = (
                    f"{marker(words, peer, type='message')}"
                    f"**{peer}** received your message before the A2A mesh went "
                    f"down; a reply will not arrive here:\n\n{result}"
                )
            else:
                text = (
                    f"{marker(words, peer, corr_id or None, type='task_response')}"
                    f"**{peer}** acknowledged this task before the A2A mesh went "
                    f"down; it may still be running there, but no result will "
                    f"arrive here (ID: `{corr_id}`):\n\n{result}"
                )
        elif outcome == mesh.UNREACHABLE:
            # **A send that never landed is told as itself.**  The mesh's
            # requester ladder ran out with no reply at all (`_deliver`), so
            # this is not the peer answering and must not be rendered as one:
            # "completed"/"replied" over a message no peer sent is exactly the
            # confident negative the model would act on instead of re-sending
            # (SDD Appendix C).  The words are the mesh's — the failure is the
            # requester's, not the peer's — and the marker and channel stay a
            # terminal reply's, so the line lands where the task was discussed.
            if kind == "message":
                text = (
                    f"{marker(words, peer, type='message')}"
                    f"**{peer}** was never reached, so nothing will answer your "
                    f"message:\n\n{result}"
                )
            else:
                text = (
                    f"{marker(words, peer, corr_id or None, type='task_response')}"
                    f"**{peer}** was never reached, so no result will arrive for "
                    f"this task (ID: `{corr_id}`):\n\n{result}"
                )
        elif kind == "message":
            # A MESSAGE conversation was answered: a bare message reply, no
            # task involved.  A failure/rejection is still a verdict, not a
            # reply: the line must not say the peer answered.
            if outcome in (mesh.FAILED, mesh.REJECTED):
                text = (
                    f"{marker(words, peer, type='message')}"
                    f"{peer_phrase(session.net, peer)} could not answer your "
                    f"message ({outcome}):\n\n{result}"
                )
            else:
                text = (
                    f"{marker(words, peer, type='message')}"
                    f"{peer_phrase(session.net, peer)} replied to your message:"
                    f"\n\n{result}"
                )
        elif outcome in (mesh.INPUT_REQUIRED, mesh.AUTH_REQUIRED):
            # **The task is paused, not ended.**  The line names the question
            # and the two verbs that can settle it; the task id is repeated
            # because the continue call needs it and the marker is the only
            # place the model can read it back.
            need = (
                "wants more input"
                if outcome == mesh.INPUT_REQUIRED
                else "requires authentication"
            )
            text = (
                f"{marker(words, peer, corr_id or None, type='task_input')}"
                f"{peer_phrase(session.net, peer)} paused async task "
                f"(ID: `{corr_id}`) and {need}:\n\n{result}\n\n"
                f"Continue it with `{session.net.tool(CONTINUE_TASK)}` "
                f"(task_id, message), or withdraw it with "
                f"`{session.net.tool(CANCEL_TASK)}`."
            )
        else:
            # The peer answered, and this is what it said: `completed`,
            # `cancelled`, `failed` or `rejected`, in the peer's own word.  Each
            # is a verdict it had, which is what separates them from
            # `UNREACHABLE`.
            text = (
                f"{marker(words, peer, corr_id or None, type='task_response')}"
                f"{peer_phrase(session.net, peer)} {outcome} async task "
                f"(ID: `{corr_id}`):\n\n{result}"
            )
        session.post(text, peer, f"a reply from {peer}")

    def on_agent_change(card: AgentCard, event: str) -> None:
        # Only real transitions are worth anybody's attention: a cold retained
        # offline card is cached by the mesh and never announced, and a
        # non-transition event renders as None (`format_presence_line`).
        #
        # **A note, not a message** — which is where this parts company with
        # every other callback here.  A peer coming online asks the model for
        # nothing: the peer that wants to talk sends a task, and the roster is
        # `peer_agent_list`' answer.  Handing a transition to the conversation
        # instead spends a whole turn and a context on a fact nobody has to act
        # on, so presence stays out of the inbox.
        #
        # **And on the local network nothing is drawn at all.**  The cards here
        # are the maker's own subagents, so the line this would draw in the
        # maker's window is `⚡ the member you woke is now awake` — the member
        # waking up *because* something was sent, which the sender knows.  What a
        # subagent's coming and going should look like on a terminal is not
        # designed yet, so this draws nothing rather than inventing it: the card
        # is still cached, which is what the roster reads
        # (`peer_agent_list`), and `_drain` drops the note a member's own session
        # would otherwise hand to a window it does not have.
        if session.net is LOCAL:
            return
        # **A role change is the organization's news, and it is a turn.**
        # A classic run has no posts and no delegated `_approve`, so it is not
        # told; a member is, because the prompt's staffing sentence only
        # re-renders at a turn boundary — a note would leave the leader reading
        # yesterday's roster until somebody happened to speak to it.
        if event == "post":
            # **The claim is the session home's file**, and this callback runs
            # on the MQTT reader with no call's home around it.  A daemon serves
            # several homes, so the ambient one may be another home's — and the
            # same agent name there may hold no post at all, which would drop
            # the announcement (the same reason `write_roster_for` sets the
            # home before reading).
            with in_home(session.root):
                own_post, own_profile = post_of(session.agent)
            if not own_post or card.profile != own_profile:
                # **Only this organization's members are woken.**  A post name
                # can exist in two profiles meeting in one mesh; the card's
                # profile is what tells "our coder" from another's.
                return
            text = format_presence_line(card, event)
            if text is None:
                return
            name = safe_name(card.agent_name)
            session.post(
                f"{text} The organization's staffing changed.",
                name,
                f"{name} changed its post",
            )
            return
        text = format_presence_line(card, event)
        if text is None:
            return
        # **Scrubbed once and used for both**, rather than scrubbed for the peer
        # and left raw in the sentence beside it.  `what` is the delivery's own
        # name for itself and it reaches log lines, which is the third place the
        # module's `safe_name` docstring names — so a card whose name carries a
        # newline was still forging a line there while the peer beside it was
        # clean.  `text` is safe on its own: `format_presence_line` scrubs the
        # name it renders, which is why this is the log and not the window.
        name = safe_name(card.agent_name)
        session.post(
            text,
            name,
            f"{name} is {event}",
            note=True,
        )

    def on_peer_cancel(task_id: str, peer: str) -> None:
        """A peer withdrew an inbound task — hand the withdrawal to the model.

        **The task is settled where the withdrawal is accepted, and the work is
        the model's to stop.**  The responder has already recorded the task
        terminal by the time this runs (`Responder._on_cancel`), so a later
        `task_response` for the id is refused; what the model gets instead is
        this message, and it owes no answer.  The line reaches the conversation
        the same way every other inbound line does — at the running turn's next
        boundary, or as a turn of its own.

        **Nothing cancels a turn, on either network.**  A peer's turn is in
        another process and cannot be reached.  A member's turn runs in this one
        (`run_turn`), which makes an interrupt look possible, but a turn is not
        a task: one turn can fold in several tasks' messages, a task can outlive
        the turn that started it, and only the model knows which of them it is
        working on.  An interrupt would either miss the work (the task was
        folded into another turn) or reach work nobody withdrew (another task
        folded into this one).  Both networks say the same thing, in the same
        envelope.

        **The peer is scrubbed here too**, for the reason `on_inbound_task`
        gives: a withdrawal is handed over like any other message, so its
        `peer` is the channel this line arrives on and the name in the log —
        both of them drawn or written verbatim.
        """
        peer = safe_name(peer)
        session.post(
            f"{marker(sender_net(session, peer), peer, task_id, type='cancel_task')}"
            f"The sender withdrew this task — it is settled as cancelled, so "
            f"stop working on it; no task_response is needed.",
            peer,
            f"a withdrawal from {peer}",
        )

    def on_broadcast_event(sender: str, text: str) -> None:
        # **And the third one.**  A broadcast carries the same untrusted sender
        # as everything else on this wire, and it takes the same road into a
        # channel, a stored turn and a log line.
        sender = safe_name(sender)
        session.post(
            f"{marker(sender_net(session, sender), sender, type='broadcast')}{text}",
            sender,
            f"a broadcast from {sender}",
        )

    def save_groups() -> None:
        """Persist what the last event taught this member.

        **A receive path must not die on a disk**, so a write failure is logged
        and the in-memory store stands: the message is still delivered, and the
        next successful write reconciles the file.  The mutating tools take the
        other half of this rule — their save failure is a `ToolError`, because
        there the caller asked for the change and has to know it did not stick.
        """
        try:
            session.groups.save()
        except (OSError, group_store.GroupError) as exc:
            logger.error(
                "a2a_group_store_unwritable agent=%s: %s",
                describe((session.agent, session.subagent)),
                exc,
            )

    async def on_group_message(data: dict[str, Any]) -> None:
        """A group message: learn the roster, then hand the words to the turn.

        The store is updated before delivery, so a member that missed the
        invitation has the group's name in `group_list` when it answers.  The
        marker and channel use the validated wire names verbatim — `safe_name`
        would collapse whitespace and silently rename an identity the store and
        the roster both key by.

        **The files are written on a thread.**  Decoding and fsyncing up to
        8 files / 16 MB is disk work, and the reader this runs on also routes
        replies and artifacts; the direct inbound path's `to_thread` is the
        same rule (SDD §9.2, rule 23).
        """
        if session.groups.load_error:
            logger.error(
                "a2a_group_event_dropped agent=%s — %s",
                describe((session.agent, session.subagent)),
                session.groups.load_error,
            )
            return
        event = group_store.parse_event(data)
        if event is None or event.kind != group_store.GROUP_MESSAGE:
            logger.warning(
                "a2a_group_event_invalid agent=%s — dropped",
                describe((session.agent, session.subagent)),
            )
            return
        result = group_store.apply_event(session.groups, event, session.mesh.agent_name)
        if result.changed:
            save_groups()
        if not result.deliver:
            return
        text = event.text
        if event.files:
            # **A group has no task id, so the sender names the batch.**  Every
            # recipient stores the same parts under the same digest, and the
            # delivered line names the paths this member can open.
            received = await asyncio.to_thread(
                wire.receive_files,
                session.root,
                session.agent,
                session.subagent,
                event.event_id or f"group-{event.group}-{event.gid}",
                event.files,
            )
            text = wire.with_files(text, received)
        session.post(
            f"{group_store.group_marker(session.net, event.sender, event.group, event.owner)}"
            f"{text}",
            event.sender,
            f"a group message from {event.sender} in {event.group}",
            group=event.group,
        )

    def on_group_control(data: dict[str, Any]) -> None:
        """A group control: change what this member knows, tell nobody.

        Membership changes are silent by design — the conversation learns the
        current roster through `group_list`, and a note per join/leave would
        spend a window line and a model's attention on bookkeeping.  The next
        group message carries the same roster anyway.
        """
        if session.groups.load_error:
            logger.error(
                "a2a_group_event_dropped agent=%s — %s",
                describe((session.agent, session.subagent)),
                session.groups.load_error,
            )
            return
        event = group_store.parse_event(data)
        if event is None or event.kind not in group_store.GROUP_KINDS:
            logger.warning(
                "a2a_group_event_invalid agent=%s — dropped",
                describe((session.agent, session.subagent)),
            )
            return
        result = group_store.apply_event(session.groups, event, session.mesh.agent_name)
        if result.changed:
            save_groups()

    session.mesh.on_inbound_task = on_inbound_task
    session.mesh.on_task_completion = on_task_completion
    session.mesh.on_agent_change = on_agent_change
    session.mesh.on_peer_cancel = on_peer_cancel
    session.mesh.on_broadcast_event = on_broadcast_event
    session.mesh.on_group_message = on_group_message
    session.mesh.on_group_control = on_group_control


def _delivery_failed(
    session: Session,
    task_id: str,
    kind: str,
    exc: DeliveryFailed,
    *,
    peer: str,
    text: str,
) -> None:
    """The one rule for a hand-over that failed, applied by both writers.

    **An unknown outcome leaves a task round open.**  The words may already be
    in the conversation, so recording `rejected` would tell the peer a task it
    is working on is dead and then refuse the model's own answer because the
    task is terminal.  A bare message has no later answer of its own, so only a
    task round can wait.

    The two writers — the member's own turn and the window's — had a copy each,
    and they had already drifted in what they logged around the decision.
    """
    logger.error(
        "a2a_delivery_unreachable agent=%s peer=%s chars=%d: %s",
        describe((session.agent, session.subagent)),
        peer,
        len(text),
        exc,
    )
    if exc.unknown and kind != "message":
        logger.error(
            "a2a_delivery_unverified agent=%s task=%s — the message may have "
            "landed, so its round stays open for the model's answer",
            describe((session.agent, session.subagent)),
            task_id,
        )
    else:
        session.settle(task_id, mesh.REJECTED, exc.reason)


def _signature_arguments(text: str) -> dict[str, Any]:
    """The approval's serialized arguments, as the signer's row shows them."""
    try:
        value = json.loads(text)
    except Exception:  # noqa: BLE001 - the signer sees the raw text rather than nothing
        return {"raw": text}
    return value if isinstance(value, dict) else {"value": value}


async def _approval(
    session: Session,
    config: Config,
    task_id: str,
    window_client: Client | None,
) -> bool:
    """Resolve one inbound approval; True when this writer is done with it.

    **The approver's charter decides, not the requester.**  No charter cannot
    judge; a `human` class needs an attended post and a person's signature; a
    `machine` class falls through to the ordinary turn, where the model decides.
    A signature the window could not take leaves the task pending and parks its
    round, so the next join re-offers it.
    """
    record = session.mesh.inbound(task_id)
    if record is None or record.approval is None:
        session.settle(task_id, mesh.REJECTED, "the approval record is missing")
        return True
    info = record.approval
    post_name, post_profile = post_of(session.agent)
    post = post_for(config, post_name, post_profile)
    if post is None:
        session.settle(
            task_id,
            mesh.REJECTED,
            f"{session.agent!r} has no charter, so it cannot approve this task",
        )
        return True
    level = post.level(info.action_class)
    session.mesh.set_approval_level(task_id, level)
    if level != APPROVAL_HUMAN:
        # A machine class: the ordinary member turn, and the model's answer.
        return False
    if staffing_of(session.agent) != STAFFING_ATTENDED:
        session.settle(
            task_id,
            mesh.REJECTED,
            f"{session.agent!r} is unattended; a signature needs a person at "
            f"a terminal. Send the approval to an attended post.",
        )
        return True
    verdict = await sign_at_window(
        config,
        session.agent,
        SignatureRequest(
            requester=info.requester,
            post=post_name,
            tool=info.tool,
            arguments=_signature_arguments(info.arguments_text),
            action_class=info.action_class,
            task_id=task_id,
            files=tuple(record.files),
        ),
        client=window_client,
    )
    if not verdict.reached:
        # **A window that could not be asked is not a "no".**  Settling it here
        # would lose a signature to a transport failure.  The task stays
        # pending in the durable inbox, and the round is parked rather than
        # left waiting: otherwise every unanswered signature holds a responder
        # slot, and sixteen of them stop new rounds from running at all.
        session.mesh.park(task_id)
        return True
    session.settle(
        task_id,
        mesh.COMPLETED if verdict.approved else mesh.REJECTED,
        verdict.reason,
    )
    return True


async def _reoffer(
    session: Session,
    config: Config,
    record: InboundTask,
    window_client: Client | None,
) -> bool:
    """Offer one pending approval to the window that has just joined.

    True when the record was settled (signed or refused); False when it stays
    pending — an unattended post, a machine class with no live round, or a
    window that could not be asked.  The record may be one that outlived the
    process or one whose live round was parked; the durable inbox is where both
    waited.
    """
    info = record.approval
    if info is None:
        return False
    post_name, post_profile = post_of(session.agent)
    post = post_for(config, post_name, post_profile)
    if post is None:
        return False
    level = post.level(info.action_class)
    if level != APPROVAL_HUMAN:
        # A restored machine class has no live round to answer it and no model
        # turn without a window; its requester's `task_list` names it unknown.
        return False
    if staffing_of(session.agent) != STAFFING_ATTENDED:
        return False
    verdict = await sign_at_window(
        config,
        session.agent,
        SignatureRequest(
            requester=info.requester,
            post=post_name,
            tool=info.tool,
            arguments=_signature_arguments(info.arguments_text),
            action_class=info.action_class,
            task_id=record.task_id,
            files=tuple(record.files),
        ),
        client=window_client,
    )
    if not verdict.reached:
        return False
    await session.mesh.settle_persisted(
        record,
        mesh.COMPLETED if verdict.approved else mesh.REJECTED,
        verdict.reason,
    )
    return True


async def _drain(
    session: Session,
    config: Config,
    window_client: Client | None,
    agent_client: Client | None = None,
) -> None:
    """Hand over what the mesh delivers, one message at a time, in order.

    **Two kinds of thing take this one queue, and that is the point of it.**  A
    message is a turn somewhere — in the conversation the window is running
    (`slife2.libs.harness.handover.hand_over`: the window, and nothing else) or, when it is
    addressed to a subagent, in *that* conversation, run here (`run_turn`) — and
    a note is drawn in a window and nowhere else.  Sharing the queue is what
    keeps them in arrival order with each other — a peer's arrival line lands
    between the two turns it happened between — and one writer is what keeps a
    mesh callback off the MQTT reader's stack.

    **A member's turn is submitted, not awaited.**  The writer starts the turn
    as a task and reads the next arrival, so the next `send_message` is in the
    conversation's inbox while the current turn runs — which is exactly what
    `_check_new_input` folds in at its next iteration, the same way a window's
    hand-over does.  `MAX_MEMBER_TURNS` bounds what is in flight; the rest wait
    here, which is the arrival order.

    **The client is shared by those turns**, when the build did not inject one,
    for the same reason the window's client is: one connection is what keeps the
    queue's order at the agent server, and one connection is what the cut-in
    needs.  It is opened lazily and dropped after a failed call, so the next
    turn reconnects rather than reusing a dead one.

    **A delivery that fails is an error, and the message is not carried on
    anywhere.**  There is no second road for it (`slife2.libs.harness.handover`), so a peer's
    message that reached no conversation has not been answered.  **Its round is
    settled rather than left open**: the peer already has the `submitted`
    acknowledgment, which stopped its requester ladder, so a re-send is not
    something this process may assume — the rejected status is what tells it.
    Nothing is softened into a state here: this plugin has no record of its own
    and no right to claim the work happened.

    **Except where the outcome is unknown.**  A hand-over that did not come back
    may already have put the words in the conversation
    (`DeliveryFailed.unknown`), and settling that as `rejected` tells the peer a
    task it is working on is dead — then refuses the model's answer because the
    task is terminal.  So a task round whose delivery is unverified stays open,
    and the model's own `task_response` is what settles it.  A bare message has
    no later answer of its own, so it is still settled: the peer's only choice
    is whether to re-send it.

    **A member's turn is delivered to its conversation, and the harness does
    not speak for the member.**  The inbound message becomes a turn there
    (`run_turn`); a reply is the member's own `subagent_send_message` or
    `task_response` call, and a turn that ends in prose ends there.  The
    harness injects what arrived; it does not answer for the member.

    **A message that cannot be delivered must not take the writer with it.**
    This task is one per member for the life of the process and nothing watches
    it until shutdown, so a raise escaping the loop is silent and permanent:
    the mesh still reports connected, and every later arrival queues behind a
    writer that no longer exists.  So each message is guarded on its own and a
    failure is logged and dropped, and the loop goes on to the next.
    """
    #: The one agent-server connection this writer's member turns share, when
    #: the build did not inject one.  Lazily opened, and replaced after a
    #: failed call rather than reused.
    member_client: Client | None = agent_client
    member_client_ours = False
    member_client_lock = asyncio.Lock()
    #: The member turns currently running.  Each removes itself in its own
    #: `finally`; the writer caps the set and cancels it on teardown.
    member_turns: set[asyncio.Task] = set()

    async def ensure_member_client() -> Client:
        """The shared agent-server connection, opened once and on demand."""
        nonlocal member_client, member_client_ours
        if member_client is not None:
            return member_client
        async with member_client_lock:
            if member_client is not None:
                return member_client
            try:
                member_client = await open_server(
                    config.server("agent").url,
                    name=AGENT_SERVER_NAME,
                    fallback_tool="send_message",
                    timeout=None,
                )
            except Exception as exc:  # noqa: BLE001 - every way the agent server can be missing is one answer
                raise DeliveryFailed(
                    describe((session.agent, session.subagent)),
                    f"the agent server could not be reached: {exc}",
                ) from exc
            member_client_ours = True
            return member_client

    async def drop_member_client() -> None:
        """Forget a failed connection, closing it if this writer opened it."""
        nonlocal member_client, member_client_ours
        async with member_client_lock:
            client, member_client = member_client, None
            ours, member_client_ours = member_client_ours, False
        if ours and client is not None:
            with contextlib.suppress(Exception):
                await close_server(client)

    async def member_turn(
        text: str, peer: str, channel: str, task_id: str, kind: str
    ) -> None:
        """One member's turn, submitted without holding the writer."""
        try:
            try:
                client = await ensure_member_client()
                said = await run_turn(
                    config,
                    session.agent,
                    session.subagent,
                    text,
                    channel,
                    client=client,
                )
                if kind == "message":
                    # A bare message owes its sender no answer, so its round
                    # ends once the turn was taken — **after** `run_turn`, so a
                    # `DeliveryFailed` below can still settle it REJECTED.  Settled
                    # first, the refusal came back "already resolved" and the
                    # peer was acknowledged for a message no conversation took.
                    session.settle(task_id, mesh.COMPLETED)
                # The length and not the words: the member's answer is its
                # own, and what it says to its maker is the reply it sends
                # (`run_turn`).  This line is the evidence that the turn ran.
                logger.info(
                    "a2a_turn_answered agent=%s peer=%s chars=%d",
                    describe((session.agent, session.subagent)),
                    peer,
                    len(said),
                )
            except DeliveryFailed as exc:
                _delivery_failed(session, task_id, kind, exc, peer=peer, text=text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad turn must not end the writer
                # **Not fatal, and the difference is this agent's whole mesh.**
                # A turn that failed is one message dropped, and the round is
                # settled so the peer learns it — the acknowledgment stopped
                # its ladder, so nothing else would tell it.  A *transport*
                # failure replaces the connection too, because the next turn is
                # what finds out whether it healed.  A `ToolError` is the agent
                # server answering — the turn ran and failed — and the link is
                # fine: dropping it here closes the connection every other
                # in-flight member turn on this session is still using.
                logger.exception(
                    "a2a_delivery_failed agent=%s peer=%s — that message dropped",
                    describe((session.agent, session.subagent)),
                    peer,
                )
                if not isinstance(exc, ToolError) and kind != "message":
                    # **A call that did not come back may have landed.**  A
                    # `ToolError` is the server's own answer — the turn ran and
                    # failed — while every other exception is a broken link
                    # whose write may already be down the stream.  Only the
                    # first may be settled as a rejection; the second leaves
                    # the round for the member's own answer.
                    logger.error(
                        "a2a_delivery_unverified agent=%s task=%s — a transport "
                        "failure may have landed, so its round stays open for "
                        "the model's answer",
                        describe((session.agent, session.subagent)),
                        task_id,
                    )
                else:
                    session.settle(
                        task_id,
                        mesh.REJECTED,
                        "the agent's harness failed before the turn could run",
                    )
                if not isinstance(exc, ToolError):
                    await drop_member_client()
        finally:
            member_turns.discard(asyncio.current_task())

    #: One held delivery, retried ahead of the queue.  A window that is away is
    #: not a reason to settle the peer's task; the writer waits for it, and the
    #: order is kept because the next arrival goes behind this one.
    retry: tuple[str, str, str, bool, str, str, str] | None = None
    try:
        while True:
            item = retry if retry is not None else await session.queue.get()
            retry = None
            text, peer, what, note, group, task_id, kind = item
            try:
                if note:
                    if session.subagent:
                        # **A note has no second road, and a subagent has no
                        # window.**  Presence is what these lines are — a peer
                        # arriving, a peer going — and the roster a subagent can
                        # ask for is `subagent_list`, so drawing one for it would
                        # be a turn spent on a fact nobody here has to act on;
                        # and it cannot be drawn in its maker's window either,
                        # which is where it would read as the harness telling
                        # somebody their own subagent is online.  Dropped, and
                        # said at debug.
                        logger.debug(
                            "a2a_note_no_window agent=%s line=%s",
                            describe((session.agent, session.subagent)),
                            what,
                        )
                        continue
                    # A harness line for whoever is looking, and that is the
                    # whole of where it goes: a note is not a turn anybody runs,
                    # and it is not retried (a `✗ offline` that arrives after
                    # the window has moved on is worth less than silence).
                    if (
                        await note_to_window(
                            config, session.agent, text, client=window_client
                        )
                        is False
                    ):
                        logger.debug(
                            "a2a_note_no_window agent=%s line=%s", session.agent, what
                        )
                    continue
                # **An approval is resolved before it becomes a turn.**  The
                # approver's charter decides: no charter or a `human` class is
                # settled here (a person signs, or the request is refused); a
                # `machine` class falls through to the ordinary delivery, where
                # the model decides and `task_response` is its answer.
                if kind == "approval":
                    if await _approval(session, config, task_id, window_client):
                        continue
                # **Group traffic wears the network's group vocabulary, not the
                # sender's.**  On the local network the maker and its subagents
                # both read `SubagentGroup`; the sender is `@`-named inside it.
                # A direct message keeps the old rule (`sender_net`), where the
                # maker and a sibling do wear different words.
                channel = (
                    group_store.group_channel_for(session.net, group, peer)
                    if group
                    else channel_for(sender_net(session, peer), peer)
                )
                if session.subagent:
                    # **Wait for a slot, not for the turn.**  The queue holds
                    # the rest; this is the only backpressure.  Each turn is
                    # submitted while the ones before it may still be running,
                    # so the agent server's `_check_new_input` finds the next
                    # message waiting at its next iteration.
                    while len(member_turns) >= MAX_MEMBER_TURNS:
                        await asyncio.wait(
                            set(member_turns),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    task = asyncio.create_task(
                        member_turn(text, peer, channel, task_id, kind),
                        name=f"a2a-turn-{session.subagent}",
                    )
                    member_turns.add(task)
                    continue
                try:
                    await hand_over(
                        config,
                        session.agent,
                        text,
                        channel,
                        what=what,
                        window_client=window_client,
                    )
                except DeliveryFailed as exc:
                    if (
                        session.mesh.session_persistent
                        and kind != "message"
                        and not exc.unknown
                    ):
                        # **The window is away, not the post.**  The task stays
                        # open and this writer retries it; the broker queues
                        # what it never delivered.  An unknown write may have
                        # landed, and retrying that is how one task runs twice.
                        logger.info(
                            "a2a_delivery_held agent=%s task=%s: the window is away",
                            describe((session.agent, session.subagent)),
                            task_id,
                        )
                        retry = item
                        await asyncio.sleep(_T.timeouts.pacing.reconnect)
                        continue
                    _delivery_failed(session, task_id, kind, exc, peer=peer, text=text)
                else:
                    if kind == "message":
                        # A bare message owes its sender no answer, so its
                        # round ends where its delivery does: the conversation
                        # has taken it.  A task keeps its round open for the
                        # model's own reply.
                        session.settle(task_id, mesh.COMPLETED)
            except asyncio.CancelledError:
                # `shutdown` cancels this writer; a cancellation is not a
                # delivery failure and must reach the awaiting task as one.
                raise
            except Exception:  # noqa: BLE001 — one bad message must not end the writer
                # **Not fatal, and the difference is this agent's whole mesh.**
                # This task is never awaited until shutdown, so a raise escaping
                # here is silent and permanent: every later inbound task,
                # result, broadcast and presence event would queue behind a
                # writer that no longer exists, while the mesh still looked
                # connected.  One message that cannot be rendered or handed over
                # is dropped — but its round is settled first, so the peer that
                # was acknowledged learns it did not land.
                logger.exception(
                    "a2a_delivery_failed agent=%s peer=%s — that message dropped",
                    describe((session.agent, session.subagent)),
                    peer,
                )
                session.settle(
                    task_id,
                    mesh.REJECTED,
                    "the agent's harness could not hand it over",
                )
    finally:
        # **Cancellation is what a session teardown looks like.**  The writer is
        # cancelled by `drop_session`/the lifespan; the turns it submitted are
        # its children and must go with it, and the client this writer opened
        # must be closed.  The tasks remove themselves from the set, so the
        # snapshot is what is still running.
        ending = list(member_turns)
        for task in ending:
            task.cancel()
        if ending:
            await asyncio.gather(*ending, return_exceptions=True)
        await drop_member_client()


def build_server(
    *,
    net: Net = REMOTE,
    window_client: Client | None = None,
    agent_client: Client | None = None,
    source: Callable[[], Config] | None = None,
    connecting: bool = True,
) -> FastMCP:
    """Build the A2A server.

    **Three seams, and every one is a peer**: the window and the agent server,
    which are the two places a message can be handed to (`slife2.libs.harness.handover` for
    the first, `run_turn` for the second), and the config source.  A test wires
    recorder versions of the peers over the in-memory transport and drives the
    mesh's callbacks directly; there is no seam for the mesh itself, because the
    mesh is the thing under test and a broker is what a test would need to
    replace — see `tests/plugins/a2a/test_a2a.py`, which tests the driver
    without one.

    `connecting=False` is for a build that must not dial a broker: the lifespan
    resumes nothing.  The section is still read, so the tools answer with what
    the config says rather than with a connection nobody asked for.
    """
    live: Callable[[], Config] = source or load_cached
    #: One session per **(home, agent, subagent)** — see `session_of` for why
    #: neither the name alone nor the pair is the identity this process serves.
    sessions: dict[tuple[str, str, str], Session] = {}

    def mesh_settings() -> A2ASettings:
        """This network's settings, as the config has them *now*.

        Read per use rather than once at build, which is `current`'s rule for
        the model config: the section is a file an operator edits, and whether
        this machine is on the network at all is a live answer.  A member built
        on an older address is moved by `rebind` — the mesh is not re-pointed
        underneath a live connection, it is replaced on the next call.
        """
        return net_settings(live(), net)

    def settings_for(maker: str) -> A2ASettings:
        """The address and namespace this maker's mesh belongs to, as the
        config has them *now*.

        Split from `mesh_for` because the two readers need it apart: building a
        member reads it once, and an existing member compares its mesh's own
        settings with it on every call (`rebind`).

        **A remote member's taken profile may name another mesh.**  The
        profile is the run's (`--post coder.dev`), recorded in the claim, and
        its `mesh:` override moves that member — not the whole file — because
        two agents on one home may take posts whose profiles meet in two
        namespaces.  `peer_agent:` remains the base and the organization
        document's rendezvous.
        """
        found = mesh_settings()
        org, unit = net.namespace(found, maker)
        if net is REMOTE:
            _, profile_name = post_of(maker)
            profile = (
                live().organization.profiles.get(profile_name) if profile_name else None
            )
            if profile is not None:
                org = profile.mesh.org or org
                unit = profile.mesh.unit or unit
        return replace(found, org=org, unit=unit)

    def mesh_for(maker: str, subagent: str = "", root: Path | None = None) -> A2AMesh:
        """A member's mesh, on this network and in the mesh it belongs to.

        `Net.namespace` is the whole of the difference between the two networks
        here: the remote one is the file's `{org}/{unit}`, which is a room
        somebody shares, and a subagent network is **one mesh per agent** — the
        unit is the agent's name, so two agents that each named a subagent
        `researcher` get two meshes rather than one MQTT identity a broker
        settles by kicking the older one offline.

        **The mesh is the maker's and the identity is the member's**, which is
        why both are arguments here and neither is derivable from the other: a
        subagent meets its peers in its maker's mesh and is addressed by its own
        name inside it — and the maker is a peer of that same mesh, which is what
        lets a subagent answer it by name.

        **Nothing dials from here.**  A mesh is built rather than connected
        (`session_of`), and the mesh's own `connect` is what joins — so building
        one for a name that never joins is a card and an in-flight table, not a
        connection.

        **The card's post facts are the remote network's, and a post is the
        run's.**  A subagent is not a post; a classic run took none and keeps
        the card today's peers already know.  An agent that took one advertises
        the post's name, so a peer can resolve `_approve: "<post>"` to the agent
        holding it, and its description is the declared charter.
        """
        description = mesh.DEFAULT_CARD_DESCRIPTION
        staffing = ""
        durable = None
        persistent = False
        post_name = ""
        post_profile = ""
        if net is REMOTE:
            live_config = live()
            post_name, post_profile = post_of(maker)
            post = post_for(live_config, post_name, post_profile)
            if post is not None:
                description = post.description
            if post_name:
                staffing = staffing_of(maker)
                # **The broker holds the session for an absent post.**  A
                # classic run keeps the clean session it always had; a post's
                # request topic and reply topic outlive the window.
                persistent = True
                # **A post's approvals are the ones that outlive a restart.**
                # The file is the member's own; a damaged one fails this session
                # by name rather than being served as empty.
                path = a2a_inbox_db(maker)
                try:
                    durable = inbox_store.InboxStore.open(path, agent=maker)
                except Exception as exc:  # noqa: BLE001 - damage is named, not healed
                    raise ToolError(f"{path}: {exc}") from exc
        return A2AMesh(
            settings_for(maker),
            maker,
            subagent=subagent,
            description=description,
            staffing=staffing,
            post=post_name,
            post_profile=post_profile,
            durable=durable,
            persistent=persistent,
            root=root,
        )

    async def post_holder(session: Session, post: str) -> str:
        """The agent name holding *post* on this member's mesh.

        **A post is a role; an approval is addressed to whoever holds it now.**
        The roster's cards carry the post each agent took, so the name in
        `_approve` resolves to an agent rather than being sent to a name that no
        longer exists.  The retained cards arrive right after the subscription
        is acknowledged, so a first approval waits the probe window for them
        rather than refusing a holder that is on its way.

        More than one holder is refused: an approval has one approver, and
        picking one of two is a decision this build must not make silently.
        """
        own_post, own_profile = post_of(session.agent)
        if own_post == post:
            raise ToolError("a post cannot approve its own call; name another post.")
        deadline = asyncio.get_running_loop().time() + _T.timeouts.ready.probe
        while True:
            cards = session.mesh.list_agents()
            holders = [
                str(card.agent_name)
                for card in cards
                if str(card.agent_name) != session.agent
                and card.post == post
                and card.profile == own_profile
            ]
            if len(holders) == 1:
                return holders[0]
            if len(holders) > 1:
                raise ToolError(
                    f"more than one agent holds the post {post!r} "
                    f"({', '.join(sorted(holders))}); an approval needs one "
                    f"approver."
                )
            if asyncio.get_running_loop().time() >= deadline:
                break
            await asyncio.sleep(_T.timeouts.pacing.broker_poll)
        # **An agent named exactly the post is the old contract.**  A peer that
        # took no post has no extension to match, and before roles and names
        # were separate the two words were one; the send keeps working rather
        # than being refused for a card that never carried the extension.
        if any(str(card.agent_name) == post for card in cards):
            return post
        raise ToolError(
            f"no agent is holding the post {post!r} on this mesh; "
            f"`peer_agent_list` names the post each agent holds."
        )

    async def put_organization(
        profiles: dict[str, Any], *, replace: bool
    ) -> dict[str, Any]:
        """Validate, write this home's profiles, and publish them.

        **The one write path for the family.**  A tool that changed one post
        and a tool that wrote the whole document differ only in the mapping they
        hand here; the validation, the publisher conflict, the file write, the
        retained publish and the local cache are one sequence because a second
        spelling of them is a second place to forget one.
        """
        config = live()
        settings = net_settings(config, REMOTE)
        if not settings.configured:
            raise ToolError(switch_off(REMOTE))
        organization = config.organization
        if organization.source == ORGANIZATION_BROKER:
            raise ToolError(
                "this home reads the domain's organization document; change it "
                "from the home that publishes it (`organization.publish: true`)."
            )
        try:
            parsed = parse_organization_profiles(profiles)
        except ConfigError as exc:
            raise ToolError(str(exc)) from exc
        if not parsed:
            raise ToolError("the organization needs at least one profile.")
        org = organization.document_org or settings.org
        unit = organization.document_unit or settings.unit
        topic_name = organization_doc.topic(org, unit)
        publisher = str(home().resolve())
        try:
            current = await asyncio.to_thread(
                organization_doc.fetch_retained,
                settings.broker_host,
                settings.broker_port,
                topic_name,
                timeout=organization_doc.publish_check_timeout(),
            )
        except organization_doc.DocumentError as exc:
            raise ToolError(
                f"the domain's document at {topic_name} could not be read: {exc}"
            ) from exc
        if current is not None:
            try:
                before = organization_doc.decode(current, topic_name)
            except organization_doc.DocumentError as exc:
                if not replace:
                    raise ToolError(
                        f"{topic_name} is not a document this build reads: "
                        f"{exc}. Pass replace=true to overwrite it."
                    ) from exc
            else:
                if before["publisher"] != publisher and not replace:
                    raise ToolError(
                        f"{topic_name} is published by {before['publisher']!r}; "
                        f"pass replace=true to take it over."
                    )
        target = configfile.config_path()

        def write() -> None:
            configfile.set_organization(profiles=profiles, path=target)

        try:
            await asyncio.to_thread(write)
        except (ConfigError, OSError) as exc:
            raise ToolError(
                f"{target}: the organization section could not be written: {exc}"
            ) from exc
        payload = organization_doc.encode(profiles, publisher)
        try:
            await asyncio.to_thread(
                organization_doc.publish_retained,
                settings.broker_host,
                settings.broker_port,
                topic_name,
                payload,
                timeout=organization_doc.fetch_timeout(),
            )
        except organization_doc.DocumentError as exc:
            raise ToolError(
                f"{target} now says this home publishes the organization, but "
                f"the document did not reach {settings.address}: {exc}. The "
                f"peer plugin keeps trying."
            ) from exc
        try:
            await asyncio.to_thread(
                organization_doc.write_cache,
                settings.broker_host,
                settings.broker_port,
                org,
                unit,
                payload,
            )
        except OSError as exc:
            logger.warning(
                "organization write: %s could not be cached: %s",
                organization_doc.cache_path(
                    settings.broker_host, settings.broker_port, org, unit
                ),
                exc,
            )
        logger.info(
            "organization_document_written topic=%s publisher=%s profiles=%d",
            topic_name,
            publisher,
            len(parsed),
        )
        return {
            "topic": topic_name,
            "publisher": publisher,
            "profiles": sorted(parsed),
            "posts": {name: sorted(profile.posts) for name, profile in parsed.items()},
        }

    async def post_taken_by(
        session: Session,
        post: str,
        *,
        timeout: float | None = None,
        profile: str = "",
    ) -> str:
        """The online peer holding *post*, or `""` when it is free.

        **A post has one holder at a time.**  The roster is the domain's shared
        view: a retained card names the post its agent took, and an offline card
        is a holder who left.  The retained cards arrive just after the
        subscription is acknowledged, so a cold roster is waited out rather
        than read as "free" — the one answer that would let two agents hold one
        role.  The caller chooses the wait: a deliberate take can afford the
        probe window, while a window's `join` should not sit for it on a domain
        where nobody else holds a post.
        """
        if timeout is None:
            timeout = _T.timeouts.ready.probe
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            for card in session.mesh.list_agents():
                if (
                    str(card.agent_name) != session.mesh.agent_name
                    and card.status == "online"
                    and card.post == post
                    and card.profile == profile
                ):
                    return str(card.agent_name)
            if asyncio.get_running_loop().time() >= deadline:
                return ""
            await asyncio.sleep(_T.timeouts.pacing.broker_poll)

    async def bind_post(agent: str, desired: str, profile: str) -> dict[str, Any]:
        """Bind or clear *agent*'s post; the one path the two tools share.

        **The name is the memory and the post is the role**, so this never
        renames anything: the conversation, its store and its identity stay
        under the agent's name, and only the claim, the card, the roster and the
        approval rules change.  An empty `desired` is clocking off.
        """
        config = live()
        settings = net_settings(config, REMOTE)
        if not settings.configured:
            raise ToolError(switch_off(REMOTE))
        refusal = post_refusal(config, desired, profile)
        if refusal:
            raise ToolError(refusal)
        try:
            claim = await asyncio.to_thread(read_claim, agent)
        except Exception as exc:  # noqa: BLE001 - damage is named, not guessed
            raise ToolError(
                f"the claim for {agent!r} could not be read, so its post "
                f"cannot be changed: {exc}"
            ) from exc
        if claim is None:
            raise ToolError(
                f"{agent!r} holds no claim: a run that nothing is holding "
                f"cannot take a post."
            )
        # **A take or a leave is a domain act, so the card must be there to
        # say it.**  The session is connected for this — even one built
        # without a broker: the check reads the roster's retained cards, which
        # only a live subscription delivers, and a cold cache would read as
        # "nobody holds it".  A broker that is not answering fails the call
        # rather than leaving a role the domain never heard about.
        session = await connected(agent, USED, "")
        if desired:
            holder = await post_taken_by(session, desired, profile=profile)
            if holder:
                raise ToolError(
                    f"the post {desired!r} is already taken by {holder!r}; it "
                    f"has to leave it first."
                )
        try:
            await asyncio.to_thread(
                write_claim,
                replace(claim, post=desired, post_profile=profile),
            )
        except OSError as exc:
            raise ToolError(
                f"the claim for {agent!r} could not be written, so its post "
                f"was not changed: {exc}"
            ) from exc
        charter = post_for(config, desired, profile)
        description = (
            charter.description
            if charter is not None
            else mesh.DEFAULT_CARD_DESCRIPTION
        )
        # **Crossing the classic/post line changes the broker session and the
        # durable inbox**, which are constructor facts: only a new mesh can
        # make a taken post's approvals outlive the process, or give a left
        # post its clean session back.  A move between two posts — and a
        # namespace move — is `rebind`'s own comparison.
        crossing = (claim.post == "") != (desired == "")
        async with session.lock:
            try:
                await rebind(session, rebuild=crossing)
            except Exception:
                # **A binding that cannot produce a mesh is not a binding.**
                # The claim was written before the build — the holder check
                # and the card both need it first — so a damaged inbox that
                # refuses `mesh_for` must hand the old claim back: the model
                # is told the take failed, and the run stays the role it had.
                with contextlib.suppress(OSError):
                    await asyncio.to_thread(write_claim, claim)
                raise
            if not session.mesh.is_connected:
                # A rebuilt mesh is not connected; the role reaches the
                # domain as the card its connect publishes.
                try:
                    await session.mesh.connect()
                except Exception as e:  # noqa: BLE001 - the claim is the binding; the card is a hint and the next join publishes it
                    logger.warning(
                        "the mesh for %s could not rejoin after a post change: %s",
                        agent,
                        e,
                    )
            changed = session.mesh.refresh_card(
                description=description,
                staffing=staffing_of(agent),
                post=desired,
                post_profile=profile,
            )
        if changed:
            try:
                await session.mesh.republish_card()
            except Exception as e:  # noqa: BLE001 - the card is a hint; the next join republishes
                logger.warning(
                    "the card for %s could not be republished after a post change: %s",
                    agent,
                    e,
                )
        logger.info(
            "a2a_post_bound agent=%s post=%s profile=%s",
            agent,
            desired or "(none)",
            profile or "(none)",
        )
        return {
            "agent": safe_name(agent),
            "post": desired,
            "profile": profile,
            "description": description if desired else "",
            "principal": charter.principal if charter is not None else "",
            "approvals": dict(charter.approvals) if charter is not None else {},
        }

    async def rebind(session: Session, *, rebuild: bool = False) -> None:
        """Move a member onto the address the config names now, if it moved.

        **The caller holds the session's lock.**  That is the same lock every
        connect and departure takes, so the mesh cannot be swapped under a call
        deciding whether it is up.  The section is read per use, but a member is
        built once; without this an edit reached only members built afterwards,
        and an existing one kept the old broker and namespace until a restart —
        two members of one network talking past each other.  The old mesh is
        abandoned, not revived: a send on it is over, and its ladder is told so
        like any other teardown.  A pending departure belonged to the mesh being
        replaced and is cancelled with it.

        **The replacement is built by `mesh_for`, because the address is not
        the only constructor fact.**  The card's description, staffing and post,
        the broker session's persistence and the durable approval inbox are all
        read from the claim there; a bare `A2AMesh(wanted, …)` dropped every one
        of them on a config edit, so an org run came back with a classic card
        and no approvals that outlive the process.

        **`rebuild` replaces the mesh even when the address did not move.**
        `peer_agent_take_post`/`peer_agent_leave_post` change the claim without
        changing the namespace, and crossing the classic/post boundary is a
        persistence change no card can make: the broker session and the inbox
        are constructor facts, so the mesh has to be built again.
        """
        with in_home(session.root):
            wanted = settings_for(session.agent)
            if not rebuild and session.mesh.settings == wanted:
                return
            if session.departure is not None:
                session.departure.cancel()
                session.departure = None
            previous = session.mesh
            session.mesh = mesh_for(session.agent, session.subagent, session.root)
        # The callbacks are the mesh's, so the new one has none until this runs.
        _wire(session)
        watch_roster(session)
        logger.info(
            "a2a_mesh_rebound agent=%s from=%s/%s/%s to=%s/%s/%s",
            describe((session.agent, session.subagent)),
            previous.settings.broker_host,
            previous.settings.broker_port,
            f"{previous.settings.org}/{previous.settings.unit}",
            session.mesh.settings.broker_host,
            session.mesh.settings.broker_port,
            f"{session.mesh.settings.org}/{session.mesh.settings.unit}",
        )
        try:
            await previous.disconnect()
        except Exception as e:  # noqa: BLE001 - a teardown that carries a protocol fact is reported, not swallowed: the old card is how a peer sees this member leave that network (SDD §9.2)
            logger.error(
                "a2a %s: the mesh replaced by a config edit would not leave its "
                "broker, so the agent may stay advertised there: %s",
                describe((session.agent, session.subagent)),
                e,
            )

    async def writer_in(root: Path, session: Session) -> None:
        """Run *session*'s writer **in its own home**, for the life of this process.

        **A loop outlives the call that started it**, so by the time it resolves
        a path the ambient home is the daemon's own — and everything this writer
        does resolves one: `hand_over` stamps the caller's home on the call it
        makes to the window (`conversation_meta`), and the window it reaches is the one
        showing *that* home's conversation.  Leaving the home to the ambient one
        would hand another home's message to this one's window, which the tui
        refuses with `a2a_delivery_unreachable` while the peer is told nothing.
        The shape is `slife2.plugins.wechat.server.Wechat._spawn_in_home`'s, for the
        same reason.  It is the same fact for a subagent's turn: `run_turn` opens
        its own client inside this, so the agent server writes the turn into the
        store of the home the member is in.
        """
        with in_home(root):
            await _drain(session, live(), window_client, agent_client)

    def write_roster_for(session: Session) -> None:
        """Write the staffing snapshot the prompt reads.

        **One writer per session, called from the mesh's card events.**  The
        config is the session's home's, because the mesh callbacks run outside
        any call's home; the namespace is the taken profile's, because that is
        the mesh the cards are from.  A missing profile or a broker-down config
        leaves the last snapshot alone: this is a hint, not the session's
        authority.
        """
        if session.net is not REMOTE:
            return
        try:
            with in_home(session.root):
                config = live()
                post_name, post_profile = post_of(session.agent)
                if not post_name:
                    return
                profile = config.organization.profiles.get(post_profile)
                if profile is None:
                    return
                settings = settings_for(session.agent)
                held = {
                    card.post: card
                    for card in session.mesh.list_agents()
                    if card.post and card.profile == post_profile
                }
                posts = {
                    safe_name(name): (
                        {
                            "agent": safe_name(held[name].agent_name),
                            "status": safe_name(held[name].status),
                        }
                        if name in held
                        else {"agent": "", "status": "unfilled"}
                    )
                    for name in profile.posts
                }
                organization_doc.write_roster(
                    settings.broker_host,
                    settings.broker_port,
                    settings.org,
                    settings.unit,
                    post_profile,
                    posts,
                )
        except (ConfigError, OSError) as exc:
            logger.warning(
                "the staffing snapshot for %s could not be written: %s",
                session.agent,
                exc,
            )
        except Exception as exc:  # noqa: BLE001 - a snapshot, not the session's authority
            logger.warning(
                "the staffing snapshot for %s could not be built: %s",
                session.agent,
                exc,
            )

    def watch_roster(session: Session) -> None:
        """Point *session*'s mesh at the snapshot writer.

        **Every mesh this session ever builds, not only the first.**  `rebind`
        replaces the mesh, and the callback is a field of the mesh: a
        replacement that is not rewired stops writing the snapshot, so the
        prompt's staffing sentence freezes at the last card the old mesh saw.
        """
        session.mesh.on_roster = lambda: write_roster_for(session)

    def session_of(agent: str, subagent: str = "", root: Path | None = None) -> Session:
        """This member's mesh, built on first use and kept.

        **Keyed by the home and by the whole conversation id, because neither the
        name nor the pair is an identity here.**  One process serves every home, two
        homes may each be running an agent called `jack`, and a table keyed by
        the name alone answers the second home with the first one's mesh — the
        arrangement `slife2.libs.plugin.audience.conversation_key` and
        `slife2.plugins.tui.server.Windows` exist to prevent.  The second half
        is the same argument one level in: on the local network two agents may
        each have a `researcher`, and a table keyed by the member's name alone
        would answer one with the other's mesh — one MQTT identity for two
        agents' subagents.

        *root* is the home the caller means, and it is what the mesh and the
        writer resolve their files in.  A caller inside a served call passes
        nothing and gets the ambient home, which `slife2.libs.plugin.protocol.serve`
        has already made the caller's.

        Built rather than connected, and the difference is the whole of what
        enrollment means here: building joins nothing.  What connects is `join`
        (a window is showing the agent), the first A2A call that needs the
        mesh, or a message to a subagent, which gives it its place before
        publishing (`place_for`).
        """
        where = root or home()
        # The key is the *directory*, not the spelling a call happened to
        # carry; `home_key` is the one place that is decided, and both callers
        # here and `forget` use it or one home becomes two meshes — two MQTT
        # identities for one agent.  The path itself stays as written: what a
        # key fixes is equality, and what `in_home` needs is a directory.
        key = (home_key(where), agent, subagent)
        found = sessions.get(key)
        if found is None:
            # Both of these resolve a home's own files — the member's groups
            # file under `agents/`, one level in for a subagent — so the home
            # goes around the build rather than being read off whatever
            # directory the daemon happens to be started in.
            with in_home(where):
                found = Session(
                    agent=agent,
                    net=net,
                    mesh=mesh_for(agent, subagent, where),
                    root=where,
                    subagent=subagent,
                    # **Per network**: the peer server and the local one both
                    # serve this member's directory, and one shared file would
                    # be a store each process rewrites from its own stale copy.
                    groups=group_store.GroupStore.load(
                        group_store.groups_path(agent, subagent, net=net)
                    ),
                )
            _wire(found)
            watch_roster(found)
            found.writer = asyncio.create_task(writer_in(where, found))
            sessions[key] = found
        return found

    async def drop_session(session: Session, key: tuple[str, str, str]) -> None:
        """Give up one session: **its writer, its connections, and its entry.**

        Three things, and they are one act: a session is a task and a pair of
        connections that only mean something together.  The writer goes first,
        because it is what delivers what the mesh hands it — nothing new is taken
        on — and it is cancelled rather than asked to finish, which is what a
        forced cleanup means for a session that happens to be mid-turn.  Then the
        connections are retired: `disconnect` publishes the offline card, which is
        how a broker stops advertising a name nobody holds.  The entry is dropped
        last, so a caller arriving in between finds something coherent rather than
        half of a session.

        **Never its own caller.**  A session's writer is `_drain`, and a teardown
        that cancelled the frame it was called from would never return
        (`mesh.A2AMesh.disconnect` states the same rule for the same reason).
        Nothing does that today — the callers are `forget` and the lifespan — and
        the guard is one comparison.

        **A teardown that could not retire the name is reported, not swallowed**
        (SDD §9.2): the offline card is how a peer is told this member left,
        and a failure here leaves it advertised with nobody to retire it.
        """
        writer, session.writer = session.writer, None
        if writer is not None and writer is not asyncio.current_task():
            writer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await writer
        try:
            await session.mesh.disconnect()
        except Exception as e:  # noqa: BLE001 - a teardown that carries a protocol fact is reported, not swallowed: the offline card is how a peer is told this member left, and a failure here leaves it advertised online with nobody to retire it (SDD §9.2)
            logger.error(
                "a2a %s: the mesh would not leave the broker, so it may stay "
                "advertised: %s",
                describe((session.agent, session.subagent)),
                e,
            )
        # **Last, and only if it is still this session's entry.**  Popping
        # first let a call arriving during either await build a second session
        # and mesh for the same name while the predecessor was still connected;
        # by identity, a successor's entry is not removed by the teardown it
        # replaced.
        if sessions.get(key) is session:
            sessions.pop(key, None)

    async def connected(agent: str, reason: str, subagent: str = "") -> Session:
        """This member's mesh, connected — or a refusal naming why it is not.

        Double-checked under the session's lock: two calls arriving
        together must not both dial the broker, and a mesh whose connect failed
        is discarded rather than half-kept, so a retry starts from nothing.

        **The address is the config's, as it is now.**  A member's mesh is built
        once, so a section edited after that is a different mesh: `rebind` swaps
        it under this lock before anything reads whether the mesh is up, and a
        call that finds it changed dials the new address rather than the one the
        member was born on.

        **The fast path is inside that lock too, and the lock is the same one the
        release takes** (`join`'s `finally`), because the two are one decision
        read from either end: a caller may hold this mesh only if nothing is
        taking it down.  `disconnect` only clears `_connected` once the
        cancelled outbound task has reached its client context, so a check
        outside the lock could hand a tool call a mesh on its way out and hold
        `USED` on it for ever — its publish landing on a client whose reply
        subscription was being dropped.  Held under this lock, either the hold
        comes first and the release finds the mesh still wanted, or the teardown
        comes first and this sees a mesh that is genuinely down and re-dials it.

        **`reason` is the caller's, and it is what the mesh's lifetime is made
        of** (`Session.reasons`).  A caller that is waiting for something back —
        every tool here but `join` — holds `USED`, for the rest of this process's
        life: what follows a send is a reply the agent is waiting for, and an
        agent with a task outstanding is on the mesh in the only sense that
        matters to the peer answering it.  A window passes `WINDOW`, which it
        gives back when its call ends.  Which one it is has to be said by the
        caller: a `join` that inherited a tool's reason would keep the agent
        online after the window it was joining for had gone.

        **And a subagent's is `MEMBER`, which the same caller takes on somebody
        else's behalf** — see `place_for`, which is the only caller that passes a
        `subagent` at all.
        """
        settings = mesh_settings()
        if not settings.configured:
            raise ToolError(switch_off(net))
        session = session_of(agent, subagent)
        async with session.lock:
            await rebind(session)
            if session.mesh.is_connected:
                session.hold(reason)
                return session
            try:
                await session.mesh.connect()
            except Exception as e:
                session.connect_error = str(e)
                # connect() can fail mid-way (broker refused, timeout, our name
                # already taken) — never leak a half-started mesh on retry.
                try:
                    await session.mesh.disconnect()
                except Exception as teardown:  # noqa: BLE001 - a teardown that carries a protocol fact is reported, not swallowed: a responder that advertised before the outbound connect failed is still on the broker, and a failure here leaves it advertised with nobody to retire it (SDD §9.2)
                    logger.error(
                        "a2a %s: the mesh would not be torn down after a failed "
                        "connect, so it may stay advertised: %s",
                        describe((agent, subagent)),
                        teardown,
                    )
                raise ToolError(
                    f"could not join the mesh as {session.mesh.agent_name!r} on "
                    f"{settings.address}: {e}"
                ) from e
            session.connect_error = ""
            session.hold(reason)
            logger.info("a2a_mesh_connected agent=%s", describe((agent, subagent)))
        return session

    def speaker(ctx: Any) -> tuple[str, str]:
        """The `(agent, subagent)` a call is for — its conversation id.

        **Both halves, because on the local network the second one is who is
        speaking.**  A subagent's tool call carries the pair it is run under, and
        a message from it has to leave as *it* rather than as its maker: the
        maker is a peer it addresses (`subagent_send_message(agent="slife2")`),
        and a reply published under the maker's own name would be the maker
        talking to itself — and would find no completion bridge, because the task
        it is answering is on *its* responder.

        Empty for a subagent on the remote network, and that is not a gap: a
        remote peer sees an agent name, a subagent is not an instance and never
        claimed one (SDD §3.5), so its maker is the name anybody out there knows.
        """
        agent, subagent = conversation_reader(
            "mesh it could be sent from",
            "",
            why="one process serves every agent, and the agent name is "
            "the identity a peer sees",
        )(ctx)
        return agent, (subagent if net is LOCAL else "")

    async def outgoing_files(files: list[str] | None) -> list[dict[str, Any]]:
        """The A2A parts a call's `files` sources become, or the refusal.

        The read is off the event loop — up to the batch cap arrives here — and
        a bad source is the call's answer rather than a message with the rest
        of the batch: the model named it, and sending half of what it meant is
        the silent partial the other tools refuse.
        """
        if not files:
            return []
        try:
            return await asyncio.to_thread(wire.outgoing_files, files, home())
        except wire.FileError as exc:
            raise ToolError(str(exc)) from exc

    def membership(agent: str) -> set[str]:
        """The names of this agent's subagents, off the filesystem.

        `subagent_dirs` is the whole of what "a member" means
        (`slife2.libs.host.paths`): a directory under the agent's own carrying a
        `subagent.yaml`, which is `schedule_dbs`' principle one level in.  Read
        per use rather than cached, so a subagent made while everything is up is
        a member by the next look — which is the look the send path takes anyway,
        and the reason nothing has to keep a list of them.
        """
        return {directory.name for directory in subagent_dirs(agent)}

    def addressable(agent: str) -> set[str]:
        """The names a send on the subagent network may address.

        **On this network a name is a directory, so an unknown one is not a
        peer that may appear later** — it is a typo or a member that was
        removed.  `membership` is the whole of it, plus the caller's own agent
        name: a subagent addresses its maker that way (the maker has no
        directory under its own `subagents/`), and a maker addressing itself
        is a real, listening identity rather than a ghost.  The remote network
        has no such authoritative look: its roster is retained cards, and a
        peer that has not published one yet is still addressable.
        """
        return membership(agent) | {agent}

    def refuse_unknown_member(agent: str, peer: str) -> None:
        """Refuse a local send to a name that is not one of `addressable`'s.

        **Before the mesh is dialled and before anything is published.**  A
        send to a name nobody holds cannot be delivered by the requester
        ladder, only reported as unreachable after it has been retried three
        times; the answer that would have told the model was a notice from a
        member that never existed (`on_task_completion`).  The roster here is
        a filesystem read and complete, so the call fails now and names the
        members the model may address instead.
        """
        names = addressable(agent)
        if peer in names:
            return
        roster = ", ".join(sorted(names)) if names else "none"
        raise ToolError(
            f"{peer!r} is not a member of this subagent network "
            f"(members: {roster}). {LOCAL.tool(LIST)} reads the roster."
        )

    async def place_for(agent: str, peer: str) -> bool:
        """Give *peer* its place on this network, when it is one of *agent*'s.

        **The one thing a send has to do that publishing does not**, and a
        subagent is the only member that needs it: a message published to a name
        whose responder is not subscribed goes to nobody and reports nothing —
        the requester ladder then runs out and the sender is told the peer was
        never reached.  An agent's own window holds its `join`, and a peer on
        the remote network is somebody else's process, so on those there is
        nothing to ensure; here nothing else is holding the name at all.

        True when *peer* names a member of this agent's.  False is an ordinary
        answer — the name may be the agent itself, which its own call has already
        connected, or a peer on the remote network, which this process does not
        place — and it is not an error for a send either way: what a send to a
        name nobody holds does is the ladder's business.
        """
        if net is not LOCAL or not peer or peer not in membership(agent):
            return False
        await connected(agent, MEMBER, peer)
        return True

    async def place_for_all(agent: str) -> None:
        """Give every member of *agent*'s its place — what a broadcast needs.

        One rule rather than two: a broadcast is delivered to whoever is
        subscribed, so publishing one to a maker's own network without this
        reaches only the subagents some earlier message happened to wake.  The
        roster is the same look (`membership`), taken once.
        """
        if net is not LOCAL:
            return
        for peer in sorted(membership(agent)):
            await connected(agent, MEMBER, peer)

    async def place_for_group(
        agent: str, peers: Iterable[str], speaker_name: str
    ) -> None:
        """Give every local recipient a place before a group fan-out.

        **`place_for` cannot do this, and the gap is the maker**: it connects a
        *subagent* by its name, so a group sent by a subagent to a roster that
        includes its maker would publish to the maker's topic with nobody
        subscribed — the same silent loss `place_for` exists to prevent, one
        name over.  The maker's session is the empty-subagent one and is
        connected explicitly here.
        """
        if net is not LOCAL:
            return
        for peer in sorted(set(peers)):
            if not peer or peer == speaker_name:
                continue
            if peer == agent:
                await connected(agent, USED, "")
            elif peer in membership(agent):
                await connected(agent, MEMBER, peer)

    def start_broker(settings: A2ASettings) -> None:
        """Bring **this network's** broker up, or refuse the start.

        A machine whose config says `peer_agent:` — or whose `subagent:` names a
        network — has said it wants the mesh, so an absent broker is a missing
        dependency rather than a preference.  One that will not serve raises out
        of the lifespan — this plugin failing to start, which is `slife2`
        refusing to start rather than handing the model tools attached to
        nothing (`slife2/plugins/a2a/broker.py`).

        **The settings are the network's, not the file's remote section.**  This
        process serves one network, chosen by `net`; the local one reads
        `subagent.network`, and handing `peer_agent` to `ensure` started a broker
        at the remote address while every local mesh dialled its own — a stack
        whose every subagent tool timed out, with a stray broker left behind.
        `mesh_settings()` is the same answer the gate below uses.

        **Nothing else happens at start.**  Nothing joins the mesh (a window does
        that, `join`), and nothing is announced: a restart has no inbound bridges
        of its own, and a peer that never heard back about a task re-sends it —
        which arrives as a fresh request with a fresh bridge, so the loop closes
        without the harness remembering anything.
        """
        logger.info("a2a_broker %s", ensure_broker(settings))

    async def cache_organization_document(message: Any, settings: A2ASettings) -> None:
        """Keep the domain's document cached where a config load can read it.

        **A message that is not a document this build reads is named and
        skipped, and the last good cache stays.**  The subscriber is the only
        party that sees the broker's copy; emptying the cache on damage would
        turn one bad publish into every home's config refusing to load, and
        serving the damaged bytes would be worse.  A cleared retained message
        (an empty payload) is different: it means the domain has no document,
        so the cache goes and the next read names the topic.

        **`settings` is the broker the message arrived on.**  The topic names
        the namespace but not the address, and the cache is keyed by the whole
        domain: two homes on this machine may meet in one `{org}/{unit}` on two
        brokers, and a document from one is not the other's.
        """
        found = organization_doc.namespace(str(message.topic))
        if found is None:
            return
        org, unit = found
        payload = bytes(message.payload)
        if not payload:
            cleared = await asyncio.to_thread(
                organization_doc.clear_cache,
                settings.broker_host,
                settings.broker_port,
                org,
                unit,
            )
            if cleared:
                logger.info("organization_document_cleared topic=%s", message.topic)
            return
        topic_name = str(message.topic)
        try:
            organization_doc.decode(payload, topic_name)
        except organization_doc.DocumentError as exc:
            logger.error(
                "organization_document_damaged topic=%s: %s — the last good "
                "cache is kept",
                topic_name,
                exc,
            )
            return
        try:
            await asyncio.to_thread(
                organization_doc.write_cache,
                settings.broker_host,
                settings.broker_port,
                org,
                unit,
                payload,
            )
        except OSError as exc:
            logger.error(
                "organization_document_unwritable topic=%s: %s", topic_name, exc
            )

    async def publish_organization_documents() -> None:
        """Publish every publishing home's document, once per change.

        **A home's `organization.publish: true` is the claim, and its
        `profiles:` are what the domain says.**  The publisher re-reads the
        registry every tick so a home registered after this process started is
        picked up, and re-reads each home's config so an edited profile reaches
        the broker without a restart.

        **A document another home published is refused, not overwritten.**
        Two publishers of one namespace would otherwise alternate retained
        messages, and every home would read whichever won last.  The check is a
        retained read before the publish rather than trust in what the
        subscription has seen: the very first publish races the subscription's
        own retained delivery.
        """
        published: dict[str, str] = {}
        while True:
            for root in known_homes():
                try:
                    config = load(root / DEFAULT_CONFIG_NAME)
                except (ConfigError, OSError) as exc:
                    # A consumer home with a missing cache, or a file being
                    # repaired, is not this task's to judge: its own readers
                    # refuse it by name.  A publisher's file that becomes
                    # unreadable keeps the last document it published.
                    logger.debug(
                        "organization publisher: %s is not readable now: %s",
                        root,
                        exc,
                    )
                    continue
                organization = config.organization
                if not organization.publish or not organization.profiles:
                    continue
                topic_name = organization_doc.topic(
                    organization.document_org, organization.document_unit
                )
                publisher = str(root.resolve())
                profiles = organization_profiles_mapping(organization.profiles)
                fingerprint = json.dumps(profiles, sort_keys=True, ensure_ascii=False)
                if published.get(topic_name) == fingerprint:
                    continue
                try:
                    current = await asyncio.to_thread(
                        organization_doc.fetch_retained,
                        config.peer_agent.broker_host,
                        config.peer_agent.broker_port,
                        topic_name,
                        timeout=organization_doc.publish_check_timeout(),
                    )
                except organization_doc.DocumentError as exc:
                    logger.error(
                        "organization publisher: %s could not be read, so %s "
                        "did not publish: %s",
                        topic_name,
                        root,
                        exc,
                    )
                    continue
                if current is not None:
                    try:
                        before = organization_doc.decode(current, topic_name)
                    except organization_doc.DocumentError as exc:
                        logger.error(
                            "organization publisher: %s is not a document this "
                            "build reads, so %s did not overwrite it: %s",
                            topic_name,
                            root,
                            exc,
                        )
                        continue
                    if before["publisher"] != publisher:
                        logger.error(
                            "organization publisher: %s is published by %s; %s "
                            "will not overwrite it",
                            topic_name,
                            before["publisher"],
                            root,
                        )
                        continue
                payload = organization_doc.encode(profiles, publisher)
                try:
                    await asyncio.to_thread(
                        organization_doc.publish_retained,
                        config.peer_agent.broker_host,
                        config.peer_agent.broker_port,
                        topic_name,
                        payload,
                        timeout=organization_doc.fetch_timeout(),
                    )
                except organization_doc.DocumentError as exc:
                    logger.warning(
                        "organization publisher: %s did not reach %s: %s",
                        topic_name,
                        config.peer_agent.address,
                        exc,
                    )
                    continue
                published[topic_name] = fingerprint
                logger.info(
                    "organization_document_published topic=%s publisher=%s",
                    topic_name,
                    publisher,
                )
            await asyncio.sleep(_T.timeouts.pacing.organization_document)

    async def watch_broker(settings: A2ASettings) -> None:
        """Keep one broker's retained documents cached; reconnect until cancelled.

        The wildcard covers every namespace on the address, so one connection
        serves every domain that meets there.  The identifier is **the
        machine's and the address's**: the builder identity keeps two
        installations off one broker from kicking each other, and the address
        keeps two brokers on one machine apart.
        """
        machine = str(runtime_dir())
        address = f"{machine}\x00{settings.broker_host}\x00{settings.broker_port}"
        identifier = f"slife2-org-{digest(address)}"
        while True:
            try:
                async with aiomqtt.Client(
                    hostname=settings.broker_host,
                    port=settings.broker_port,
                    identifier=identifier,
                    protocol=aiomqtt.ProtocolVersion.V5,
                    timeout=_T.timeouts.deliver.mqtt_connect,
                ) as client:
                    await client.subscribe(organization_doc.WILDCARD, qos=1)
                    async for message in client.messages:
                        await cache_organization_document(message, settings)
            except asyncio.CancelledError:
                raise
            except (aiomqtt.MqttError, OSError, ValueError) as exc:
                logger.warning(
                    "organization sync to %s failed: %s — retrying",
                    settings.address,
                    exc,
                )
                await asyncio.sleep(_T.timeouts.pacing.mesh_retry_delay)

    def configured_brokers() -> tuple[dict[tuple[str, int], A2ASettings], bool]:
        """Every broker this machine's homes are configured to meet on.

        Read from the same registry and with the same loader the publisher
        uses.  **One entry per broker, not per namespace.**  The subscription
        is the wildcard over every namespace on the address, so two homes that
        meet on one broker in two `{org}/{unit}` namespaces share one
        connection (and must: a second connection with the same client id would
        kick the first offline).

        The second answer is whether every home was readable.  **A home that
        is not readable now is exactly what a broker-sourced consumer looks
        like after its cache is deleted**, and the subscription is what
        repairs that cache — so its broker must not be treated as gone.  Only
        a complete read may retire a watcher.
        """
        found: dict[tuple[str, int], A2ASettings] = {}
        complete = True
        for root in known_homes():
            try:
                config = load(root / DEFAULT_CONFIG_NAME)
            except (ConfigError, OSError) as exc:
                logger.debug("organization sync: %s is not readable now: %s", root, exc)
                complete = False
                continue
            settings = config.peer_agent
            if settings.configured:
                found[(settings.broker_host, settings.broker_port)] = settings
        return found, complete

    async def stop_watcher(task: asyncio.Task) -> None:
        """Cancel one subscriber and let it finish leaving its broker."""
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    async def organization_sync() -> None:
        """Keep every broker this machine's homes meet on cached.

        **One subscriber per broker, not one per process.**  The peer plugin is
        shared by every home on the machine while `peer_agent:` is a home's
        section, so the second home may meet somewhere else — and its document
        is read by a config load this process never otherwise sees.  The
        registry is re-read every tick, so a home registered after start-up is
        picked up and an edited broker moves its subscription.

        **The publisher is one task, not one per broker.**  It reads each
        home's own config and publishes to that home's broker, so the direction
        is already per home; only the subscription needed splitting.

        A broker that goes away is retried at the mesh's own delay; the last
        cache stays until a document replaces it.
        """
        watchers: dict[tuple[str, int], asyncio.Task] = {}
        publisher = asyncio.create_task(publish_organization_documents())
        try:
            while True:
                if publisher.done() and not publisher.cancelled():
                    logger.error(
                        "organization publisher stopped: %s",
                        publisher.exception(),
                    )
                    publisher = asyncio.create_task(publish_organization_documents())
                try:
                    wanted, complete = await asyncio.to_thread(configured_brokers)
                except (OSError, ValueError) as exc:
                    logger.error(
                        "organization sync: the home registry could not be read: %s",
                        exc,
                    )
                    wanted, complete = {}, False
                if complete:
                    for key in set(watchers) - set(wanted):
                        await stop_watcher(watchers.pop(key))
                for key, settings in wanted.items():
                    task = watchers.get(key)
                    if task is not None and task.done():
                        await stop_watcher(task)
                        task = None
                    if task is None:
                        watchers[key] = asyncio.create_task(watch_broker(settings))
                await asyncio.sleep(_T.timeouts.pacing.organization_document)
        finally:
            tasks = [publisher, *watchers.values()]
            for task in tasks:
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    @contextlib.asynccontextmanager
    async def lifespan(_server: FastMCP) -> AsyncGenerator[dict[str, object]]:
        """Bring the broker up — the one start-up fact that is not a window's.

        **Nothing joins the mesh here, and that is deliberate.**  A shared
        process has no moment at which it is simply online.  What puts an agent
        on the mesh is a window showing it (`join`), and an A2A call for as
        long as the task it started may be answered.

        **And nothing is announced.**  A restart starts with no inbound bridges —
        they died with the previous process — so there is nothing here to finish.
        The party that can close a task nobody answered is the peer that sent it:
        its `task_list` names it, and a re-send arrives as a fresh request.

        On shutdown every mesh disconnects, which publishes the offline card that
        retires the names this process was holding rather than leaving cards
        nobody holds.

        **The start-up work is inside the guard, and that is the point of the
        guard.**  A start that fails halfway — the broker comes up, one agent's
        session is built, and the next step raises — would otherwise leave that
        session's `_drain` writer running with nothing watching it.  The `finally`
        is what hands those back, so it has to be entered *before* the first
        session exists rather than after the last one succeeded.
        """
        organization_task: asyncio.Task | None = None
        try:
            settings = mesh_settings()
            if connecting and settings.configured:
                start_broker(settings)
            # **The document is the domain's, so only the remote network has
            # one.**  The local network's members are an agent's subagents, not
            # posts, and the section this task reads is `organization:` —
            # remote-only by construction.
            #
            # **The manager is started even when the ambient home has no
            # `peer_agent:`**, because a shared process serves the other homes
            # too: whether *this* process's starting directory is on a domain
            # says nothing about a publisher or consumer home registered later.
            # It discovers brokers from the registry itself, and with none it
            # simply sleeps.  `connecting=False` is a build that must not dial,
            # so a test's process keeps it off.
            if connecting and net is REMOTE:
                organization_task = asyncio.create_task(organization_sync())
            yield {}
        finally:
            if organization_task is not None:
                organization_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await organization_task
            for session in sessions.values():
                if session.writer is not None:
                    session.writer.cancel()
                try:
                    await session.mesh.disconnect()
                except Exception as e:  # noqa: BLE001 - a teardown that carries a protocol fact is reported, not swallowed: the offline card is how a peer is told this agent left, and a failure here leaves it advertised online with nobody to retire it (SDD §9.2)
                    logger.error(
                        "a2a %s: the mesh would not leave the broker on "
                        "shutdown, so it may stay advertised: %s",
                        session.agent,
                        e,
                    )
            for session in sessions.values():
                if session.writer is not None:
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await session.writer
            sessions.clear()

    #  No `instructions`: each tool's own description says what a model cannot
    #  work out for itself — `house_server` says the same thing about the spec's
    #  own advice, and the other plugins here make the same choice.
    mcp: FastMCP = house_server(net.server_name, lifespan=lifespan)

    @mcp.tool(name=JOIN)
    async def join(agent: str, ctx: Context) -> None:
        """Put *agent* on the mesh, and keep it there for as long as this call.

        **Hold this call open for as long as a window is showing that agent.**
        It does not return: the mesh joins on entry and its cancellation is the
        departure, so a window that quits, is killed, or loses its stream takes
        its agent off the mesh with nothing to send — the offline card and the
        last will are then both honest about when it left.  That is the contract
        `slife2.plugins.tui.server`'s `attach` has on the same window's inbox, and it is
        the same lifetime for the same reason: what a peer is told about an agent
        should be decided by whether anyone is there, not by which process
        happened to be running.

        **This is the enrollment.**  The inbound task table is a fact about work
        this process is holding, not a claim about who is here — and it is
        in-memory (`slife2.plugins.a2a.inbound_store`), so it dies with the
        process that received the work.  A window is the only thing that is both
        true while somebody is present and untrue the moment they leave.  An A2A
        call still joins its agent lazily, for as long as the task it started
        may be answered.

        **Nobody is told that the agent itself arrived.**  A window showing *jack*
        is jack; a line reading `⚡ jack online` in it is the harness telling
        somebody what they already are — and the mesh's own discovery path has
        never announced it for the same reason (`_handle_discovery` skips our own
        topic).  What a window shows is its *peers* coming and going, which is
        the one thing it cannot otherwise know.

        Raises:
            ToolError: If the mesh refused the agent — the refusal, verbatim: the
                name already in use on this broker, or a broker that is not
                there.  A caller that retries should say so once rather than once
                per attempt: the reason does not change between them.
        """
        session = await connected(agent, WINDOW)
        try:
            # **The durable inbox ages out its decided rows here**, once per
            # window join.  The file is the only record of approvals across a
            # restart, and nothing else deletes a decided row — so it grew for
            # as long as the member lived.  A join is the natural life-cycle
            # point: it is the call that already reads the file for a re-offer.
            durable = session.mesh.durable
            if durable is not None:
                try:
                    await asyncio.to_thread(
                        durable.prune, _T.timeouts.pacing.a2a_task_ttl
                    )
                except Exception as exc:  # noqa: BLE001 - housekeeping must not refuse the join
                    logger.warning(
                        "a2a %s: its approval inbox could not be pruned: %s",
                        session.mesh.agent_name,
                        exc,
                    )
            # **A post already taken cannot be taken again.**  `--post` was
            # written into the claim before this process joined, so the check is
            # made here, once the roster has been subscribed: another online card
            # holding the same role refuses the join, and our own card is retracted
            # rather than left advertising a role two agents claim.
            if net is REMOTE:
                own_post, own_profile = post_of(agent)
                if own_post:
                    holder = await post_taken_by(
                        session,
                        own_post,
                        timeout=_T.timeouts.deliver.name_probe,
                        profile=own_profile,
                    )
                    if holder:
                        # **The refusal retracts the card now**, whatever other
                        # reasons are held: the mesh was built from this run's
                        # post, and leaving it online would advertise a role
                        # another agent already holds.  The hold itself is
                        # released by the `finally` either way.
                        with contextlib.suppress(Exception):
                            await session.mesh.disconnect()
                        raise ToolError(
                            f"the post {own_post!r} is already taken by {holder!r}; "
                            f"leave it there, or start this run without that post."
                        )
            # **The card is refreshed on the one call that says a window is here.**
            # A rejoin after the claim changed (attended <-> headless) or after the
            # charter was edited finds the session it built before, whose card is
            # stale; the mesh is not rebuilt for a payload, so the card is updated
            # and — when this mesh is live — republished.  A subagent and a classic
            # profile never reach this: their card is the one they always had.
            if net is REMOTE:
                live_config = live()
                post_name, post_profile = post_of(agent)
                if post_name:
                    post = post_for(live_config, post_name, post_profile)
                    description = (
                        post.description
                        if post is not None
                        else mesh.DEFAULT_CARD_DESCRIPTION
                    )
                    async with session.lock:
                        changed = session.mesh.refresh_card(
                            description=description,
                            staffing=staffing_of(agent),
                            post=post_name,
                            post_profile=post_profile,
                        )
                    if changed:
                        try:
                            await session.mesh.republish_card()
                        except Exception as e:  # noqa: BLE001 - the card is a hint; the roster read republishes the next time, and a peer seeing yesterday's staffing is reported rather than swallowed
                            logger.warning(
                                "a2a card refresh for %s could not be republished: %s",
                                agent,
                                e,
                            )
                    # **Every join answers the durable inbox, not a snapshot.**
                    # A signature that outlived the process and one this
                    # process parked are the same fact — a person has not
                    # answered — and the file is the one record both leave.
                    # Reading it here is what lets a live park be re-offered by
                    # the next join instead of waiting for a restart; the file
                    # keeps only records nobody decided, so a refusal is not
                    # asked twice.
                    if durable is not None:
                        try:
                            pending = await asyncio.to_thread(durable.pending_approvals)
                        except Exception as exc:  # noqa: BLE001 - a damaged file is named; the join still runs
                            logger.error(
                                "a2a_inbox_damaged path=%s: %s", durable.path, exc
                            )
                            pending = []
                        for record in pending:
                            await _reoffer(session, live_config, record, window_client)
            await _hold_open(ctx)
        finally:
            # **Under the lock `connected` takes**, so the departure and a call
            # arriving at the same moment cannot both be right about this mesh:
            # either that call holds its reason first and `release` below finds
            # the agent still wanted, or this takes the mesh down first and the
            # call finds it down and dials it again.  `_connected` is cleared
            # only at the end of `disconnect`, so a caller arriving mid-teardown
            # must not be handed a mesh whose reply topic is being unsubscribed.
            #
            # **Two departures, because a join ends for two reasons.**  If
            # nothing else is held this is the last reason and the mesh goes
            # now.  If a tool's `USED` is still held, the window may be retrying
            # its call (`slife2.tui.app._hold_mesh`) rather than gone — so the
            # teardown waits it out (`Session.leave_later`) instead of keeping
            # the agent online for ever on a call nobody can answer.  Another
            # *window* still holding the join is neither: that is a departure
            # that has not happened.  The reason itself was taken by
            # `connected`, which is where every caller says which one it is.
            async with session.lock:
                if session.release(WINDOW):
                    try:
                        await session.mesh.disconnect()
                    except Exception as e:  # noqa: BLE001 - a teardown that carries a protocol fact is reported, not swallowed: the offline card is how a peer is told this agent left, and a failure here leaves it advertised online with nobody to retire it (SDD §9.2)
                        logger.error(
                            "a2a %s: the mesh would not leave the broker as its "
                            "window left, so the agent may stay advertised: %s",
                            session.agent,
                            e,
                        )
                elif not session.reasons.get(WINDOW):
                    session.leave_later()

    # ═══════════════════════════════════════════════════════════════════════
    # The mesh tools (the standard A2A operations and the profile's task verbs)
    # ═══════════════════════════════════════════════════════════════════════
    #
    # The standard A2A-over-MQTT profile is async-native: a message/send is typed
    # — 'task_request' returns a task id immediately and the result delivers to
    # the conversation later (a [PeerAgent:…] marker of type 'task_response');
    # 'message' is a bare conversation.  Settling and continuing are their own
    # tools (`task_response`, `continue_task`); no waiting, no timeout parameter.

    @mcp.tool(name=FORGET)
    async def forget(agent: str, subagent: str = "") -> dict[str, Any]:
        """Give up this member's place on the mesh, and forget its session.

        **A member can stop existing while a process is serving it**, and this is
        how that process is told.  `subagent_remove` runs in the agent server: it
        stops the loop and deletes the directory, and neither of those reaches an
        MQTT connection this process is holding for a name that is gone — a
        responder still subscribed to a dead subagent's topic, answering whoever
        sends to it, keeping its card on the broker.

        **The counterpart of `join`, and not of a delivery.**  Nobody is owed
        anything by this call and it holds nothing open: it answers whether there
        was a session to forget, and a name that is used again afterwards gets a
        session built from scratch (`place_for`), which is the same road a member
        that was never woken takes.  A machine with nothing to forget — a member
        that never took its place, or a `subagent` this process never built —
        answers `forgotten: false` rather than refusing anything.

        **Nothing is asked of the member and nothing waits for it.**  Whether its
        conversation is mid-turn or idle, the removal it is part of has already
        been decided by the agent that owns it: the turn in flight dies with the
        session (`drop_session`), which is what a *forced* cleanup means and why
        this is not a message to the member.

        **The tasks around it are withdrawn with it, in both directions.**
        The ones sent *to* it live in the senders' sessions and the ones it
        *sent* live in the receivers' inbound tables; neither is the member's,
        so a teardown that only dropped its session would leave each one
        `pending` in `task_list` — a row saying work is still running whose
        member has just stopped existing.  `A2AMesh.withdraw_sends_to` and
        `A2AMesh.withdraw_inbound_from` record the one true status; the second
        also tells the surviving receiver's model, because its work has just
        lost the party that was waiting for it.

        Args:
            agent: Whose member it is — the conversation id's first half.
            subagent: The member's own name.  Empty is the agent itself, which
                only the remote network has a session for.
        """
        where = str(home())
        key = (home_key(where), agent, subagent)
        found = sessions.get(key)
        if net is LOCAL and subagent:
            # **Both directions, because neither lives in the member's session.**
            # The tasks sent *to* it are filed in the senders' sessions, and the
            # tasks it *sent* are filed in the receivers' inbound tables;
            # dropping the member's own session reaches neither.  Left open,
            # each is a `pending` row in `task_list` — a row claiming work whose
            # member no longer exists — and a sent task's live round would hold a
            # responder slot against a sender that can never answer.  The
            # sweep is the maker's own conversations (its session and its
            # siblings'), because that is the network the removed member was
            # on; the process also serves other agents and other homes.
            withdrawn = 0
            # **This maker's sessions, not every session in the process.**  The
            # table is keyed by `(home, agent, subagent)` because one process
            # serves every home and every agent — and a member name is only
            # unique *within* one maker's network.  Two agents may each have a
            # `tester`; sweeping the whole table withdrew jack's outstanding
            # task when jill removed hers, and cancelled the tasks jack's
            # tester had sent.  The home is part of the key for the same
            # reason: two homes may each run an agent called `jack`.
            for other_key, other in list(sessions.items()):
                if other_key[0] != key[0] or other_key[1] != agent:
                    continue
                withdrawn += await other.mesh.withdraw_sends_to(subagent)
                withdrawn += await other.mesh.withdraw_inbound_from(subagent)
            if withdrawn:
                logger.info(
                    "a2a_member_tasks_withdrawn agent=%s count=%d",
                    describe((agent, subagent)),
                    withdrawn,
                )
        if found is None:
            return {"agent": agent, "subagent": subagent, "forgotten": False}
        await drop_session(found, key)
        logger.info("a2a_member_forgotten agent=%s", describe((agent, subagent)))
        return {"agent": agent, "subagent": subagent, "forgotten": True}

    @mcp.tool(
        name=net.tool(SEND_MESSAGE),
        description=describe_tool(net, SEND_MESSAGE),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_send_message(
        ctx: Context,
        agent_name: str,
        message: str = "",
        message_type: Literal["message", "task_request"] = "task_request",
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Send a message to another agent on the A2A mesh.

        `message_type` decides what it is. 'task_request' (the default) asks for
        work and returns an id straight away — the peer answers later, and its
        answer arrives on its own as a `[PeerAgent:…]` of type 'task_response'.
        Never wait for it and never poll: there is nothing to poll. 'message' is
        a plain conversation — no task, no completion, and the reply arrives as
        a message.

        **Settling and continuing are their own tools.**  A task somebody sent
        you is settled with the response tool (completed, failed, rejected, or
        the interrupted states that keep it open); a task you sent that the peer
        paused is resumed with the continuation tool.  Neither is a message
        type here: the task id and the outcome are the arguments that matter,
        and a model choosing by intent beats a matrix of type and outcome.

        `agent_name` is a peer's name, which `peer_agent_list` gives you. A peer may
        be another agent on this machine or one somewhere else; the mesh does not
        tell you which, and nothing you send depends on it.

        **The answer says `status: unverified`, because the profile is async.**
        The first publish has left when this returns; whether the peer saw it is
        unknown until it answers, and a send that is never answered comes back
        as a notice in this conversation when the requester ladder runs out.
        The id is acceptance, not a receipt.

        **On the subagent network a name that is not a member is refused before
        anything is published.**  Membership there is the directory set
        (`membership`), so an unknown name is a typo or a removed member rather
        than a peer that may appear later; `place_for` cannot give it a place,
        and the ladder's only possible ending is a notice attributed to a name
        that never existed.  The peer network has no authoritative roster — a
        peer that has not published its card yet is still addressable — so there
        the send stays asynchronous and `status` carries the uncertainty.

        **The receiver's place is made here when the network is the local one.**
        Everything else that is on a network is on it because somebody is there —
        a window holding a `join`, a peer's own process — and a subagent is the
        one member nothing speaks for, so a send to it is also the thing that
        gives it a place to receive in (`place_for`).  Without that the message
        goes to a name nobody is subscribed to, and the sender is told the
        subagent was never reached.

        **`files` sends files with it.**  A local path (relative to your data
        directory) is read and sent as bytes; an `http(s)` URL is sent as a
        reference, not fetched.  The receiver stores each file under its own
        directory and gets the path in the message, so a `file_save`, a shell
        or `attach_image` can open it.  At most 8 files, 8 MB each and 16 MB
        together; a source that cannot be read is the call's refusal, not a
        message with half the batch.

        Args:
            agent_name: The peer to send to, by name from `peer_agent_list`.
            message: What to say, or the task to do.  May be empty when `files`
                is the whole message.
            message_type: `task_request` asks for work, `message` is a plain
                conversation.
            files: Local paths or `http(s)` URLs to send with the message.
        """
        if message_type not in ("message", "task_request"):
            raise ToolError(
                f"message_type must be 'message' or 'task_request', got "
                f"{message_type!r}. To settle or continue a task use the "
                f"task-response or continue tool."
            )
        if not message.strip() and not files:
            raise ToolError("a message needs some words or a file.")
        attachment = await outgoing_files(files)
        sender, mine = speaker(ctx)
        # **The subagent network's roster is complete, so an unknown name is a
        # refusal rather than a send that will time out.**  The peer network has
        # no authoritative roster (a peer may not have published its card yet),
        # so its sends stay asynchronous and say so in `status`.  A machine with
        # no section is left to `connected` for the refusal that names its own
        # switch; there is no roster to read on a network that is off.
        if net is LOCAL and mesh_settings().configured:
            refuse_unknown_member(sender, agent_name)
        session = await connected(sender, USED, mine)
        # Before the publish, and only for a message somebody has to receive in.
        await place_for(sender, agent_name)
        sent = await session.mesh.send_message(
            agent_name, message, message_type=message_type, files=attachment
        )
        # **The id is acceptance, not delivery.**  The standard profile is
        # async-native: the first publish completed, and whether the peer saw it
        # is unknown until it answers (or the requester ladder runs out and
        # sends the notice this task's completion callback owns).  Saying so is
        # the difference between a model that waits for an answer and one that
        # reads a task id as a receipt.
        answer: dict[str, Any] = {
            "peer": agent_name,
            "task_id": sent,
            "message_type": message_type,
            "status": "unverified",
            "note": (
                "Accepted for delivery, not delivered — the reply arrives as "
                "a message if the peer answers, and a notice arrives here if "
                "it is never reached."
                if message_type == "message"
                else "Accepted for delivery, not delivered — the result "
                "arrives in this conversation if the peer answers, and a "
                "notice arrives here if it is never reached."
            ),
        }
        if attachment:
            answer["files"] = [str(one.get("filename") or "") for one in attachment]
        return answer

    if net is REMOTE:

        @mcp.tool(
            name=net.tool(APPROVAL_REQUEST),
            description=(
                "Ask a post to approve one gated call.  Private: the `_approve` "
                "gate calls it, not the model."
            ),
        )
        async def peer_agent_approval_request(
            ctx: Context,
            post: str,
            call_id: str,
            tool: str,
            arguments: str,
            action_class: str = "",
            files: list[str] | None = None,
        ) -> dict[str, Any]:
            """Ask *post* to decide one call, and wait for its terminal.

            **The waiter is registered before the publish**, so a fast approver
            cannot answer a task whose future does not exist yet.  The task's
            completion resolves it (`_wire.on_task_completion`) and no ordinary
            line is rendered; a timeout leaves the task open and answers
            `deferred`, and a cancelled caller withdraws the task.
            """
            if not post or not is_member_name(post):
                raise ToolError(
                    f"{post!r} is not a post name — a name is letters, digits, "
                    f"`_`, `.` and `-`."
                )
            if not call_id:
                raise ToolError("call_id is required — it is the gated call.")
            if not tool:
                raise ToolError("tool is required — it is the call being approved.")
            # The files the gated call named travel with the question, so the
            # approver's model or the person signing it can open them.
            attachment = await outgoing_files(files)
            sender, mine = speaker(ctx)
            session = await connected(sender, USED, mine)
            # **The post resolves to the agent holding it.**  The waiter, the
            # durable record and the reason keep the role's name; only the
            # publish is addressed to the agent, which is the mesh's identity.
            target = await post_holder(session, post)
            if len(session.approvals) >= MAX_APPROVALS:
                raise ToolError(
                    f"too many approvals are already in flight "
                    f"({len(session.approvals)}); wait for one to answer."
                )
            text = str(arguments or "{}")
            if len(text) > APPROVAL_ARGUMENT_CHARS:
                text = text[:APPROVAL_ARGUMENT_CHARS] + " …(truncated)"
            task_id = str(uuid.uuid4())
            future: asyncio.Future[dict[str, Any]] = (
                asyncio.get_running_loop().create_future()
            )
            session.approvals[task_id] = ApprovalWait(
                future=future,
                post=post,
                action_class=action_class,
                call_id=call_id,
                task_id=task_id,
            )
            # **The outbound record is written before the publish.**  A restart
            # between the two would otherwise leave no trace of a question this
            # member asked; the record is what `task_list` shows as unknown.
            durable = session.mesh.durable
            if durable is not None:
                try:
                    await asyncio.to_thread(
                        durable.record_outbound,
                        task_id,
                        post,
                        call_id=call_id,
                        action_class=action_class,
                        tool=tool,
                    )
                except Exception as exc:  # noqa: BLE001 - nothing recorded, nothing sent
                    session.approvals.pop(task_id, None)
                    raise ToolError(
                        f"the approval could not be recorded, so nothing was "
                        f"sent: {exc}"
                    ) from exc
            info = ApprovalInfo(
                requester=session.mesh.agent_name,
                action_class=action_class,
                call_id=call_id,
                tool=tool,
                arguments_text=text,
            )
            try:
                await session.mesh.send_message(
                    target,
                    info.text(),
                    message_type="task_request",
                    task_id=task_id,
                    variables=info.to_variables(),
                    files=attachment,
                )
                verdict = await asyncio.wait_for(
                    future, timeout=_T.timeouts.deliver.approval
                )
                if durable is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            durable.update_outbound,
                            task_id,
                            "answered" if verdict.get("approved") else "refused",
                            str(verdict.get("reason") or ""),
                        )
                return verdict
            except TimeoutError:
                if durable is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            durable.update_outbound,
                            task_id,
                            "timed_out",
                            "the approver did not answer in time",
                        )
                return {
                    "approved": False,
                    "deferred": True,
                    "reason": (
                        f"{post!r} did not answer the approval in time; the "
                        f"call was not run."
                    ),
                    "task_id": task_id,
                    "post": post,
                }
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await session.mesh.cancel_task(target, task_id)
                raise
            except Exception as exc:  # noqa: BLE001 - the gate's refusal, not the turn's
                if durable is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(
                            durable.update_outbound,
                            task_id,
                            "failed",
                            str(exc),
                        )
                return {
                    "approved": False,
                    "deferred": False,
                    "reason": f"the approval request to {post!r} failed: {exc}",
                    "task_id": task_id,
                    "post": post,
                }
            finally:
                session.approvals.pop(task_id, None)

        @mcp.tool(
            name=ORGANIZATION_CREATE,
            description=(
                "Create or replace this mosquitto domain's organization. The "
                "profiles are written to this home's `slife2.yaml` as the "
                "publishing copy and published as the retained document every "
                "home in the `{org}/{unit}` namespace reads. `profiles` is the "
                "`organization.profiles` shape: "
                "`{profile: {mesh, posts}}` and "
                "`{post: {description, principal, approvals}}`. Omit it to "
                "publish the profiles this home already has. A run takes one "
                "with `--post post.profile`; `replace` is required to overwrite "
                "a document another home published."
            ),
            meta=FOR_THE_MODEL,
        )
        async def organization_create(
            ctx: Context,
            profiles: dict[str, Any] | None = None,
            replace: bool = False,
        ) -> dict[str, Any]:
            """Write a whole organization document and publish it.

            The bulk form: `organization_set` changes one post, and this
            replaces every profile at once.  The file is written before the
            broker is told, so a publish that fails leaves a durable copy the
            plugin can retry from.
            """
            config = live()
            organization = config.organization
            if profiles is None:
                if not organization.profiles:
                    raise ToolError(
                        "nothing to publish: pass `profiles`, or write them in "
                        "this home's `organization:` section first."
                    )
                profiles = organization_profiles_mapping(organization.profiles)
            return await put_organization(profiles, replace=replace)

        @mcp.tool(
            name=ORGANIZATION_LIST,
            description=(
                "List the organizations this home knows: one profile is one "
                "organization, with its mesh, its posts, and — for the "
                "organization this run holds — which posts are filled and by "
                "whom. The run picks one with `--post post.profile` or "
                "`peer_agent_take_post`."
            ),
            meta=FOR_THE_MODEL,
        )
        async def organization_list(ctx: Context) -> dict[str, Any]:
            config = live()
            organization = config.organization
            agent, _ = speaker(ctx)
            post_name, post_profile = post_of(agent)
            # **The roster is the taken organization's**, because a profile's
            # posts meet in that profile's mesh.  `status: unfilled` is the
            # catalog's answer, not a guess: the cards carry the post each
            # agent took, and a post no card names has no holder.
            holders: dict[str, dict[str, str]] = {}
            roster_note = ""
            if post_name:
                profile = organization.profiles.get(post_profile)
                if profile is not None:
                    session = session_of(agent)
                    async with session.lock:
                        # The roster is the mesh's, so a member built before an
                        # address edit must be moved first — the same rule
                        # `peer_agent_list` follows.
                        await rebind(session)
                    held = {
                        card.post: card
                        for card in session.mesh.list_agents()
                        if card.post and card.profile == post_profile
                    }
                    holders = {
                        name: (
                            {
                                "agent": safe_name(held[name].agent_name),
                                "status": safe_name(held[name].status),
                            }
                            if name in held
                            else {"agent": "", "status": "unfilled"}
                        )
                        for name in profile.posts
                    }
                    if not session.mesh.is_connected:
                        roster_note = (
                            "the mesh is not connected; holders are the last "
                            "cards this process cached, and an unfilled post "
                            "may still be held by an agent that has not "
                            "published its card."
                        )
            return {
                "source": organization.source,
                "publish": organization.publish,
                "publisher": organization.document_publisher,
                "document_org": organization.document_org,
                "document_unit": organization.document_unit,
                # **A profile is one organization**: its mesh is the namespace
                # it meets in, and its posts are the roles it offers.  `current`
                # marks the one this run took a post from, if any.
                "profiles": {
                    name: {
                        "mesh": {"org": profile.mesh.org, "unit": profile.mesh.unit},
                        "posts": sorted(profile.posts),
                        "current": name == post_profile,
                    }
                    for name, profile in organization.profiles.items()
                },
                "post": post_name,
                "profile": post_profile,
                "holders": holders,
                # **What a leader waits on.**  A post is staffed when its
                # holder's card is online; an offline holder is a role nobody
                # is doing.  `waiting_for` is the catalog minus the staffed
                # posts, in name order, so "can work be distributed?" is one
                # field rather than a diff the model has to do.
                "staffed": bool(holders)
                and all(one["status"] == "online" for one in holders.values()),
                "waiting_for": sorted(
                    name for name, one in holders.items() if one["status"] != "online"
                ),
                "roster_note": roster_note,
            }

        @mcp.tool(
            name=ORGANIZATION_GET,
            description=(
                "Read the domain's organization: all profiles and posts, one "
                "profile, or one post's charter (description, principal, "
                "approval rules)."
            ),
            meta=FOR_THE_MODEL,
        )
        async def organization_get(
            ctx: Context, profile: str = "", post: str = ""
        ) -> dict[str, Any]:
            organization = live().organization
            if post and not profile:
                raise ToolError("organization_get: a post is read with its profile.")
            if profile and post:
                found = organization.profiles.get(profile)
                if found is None:
                    raise ToolError(
                        f"organization profile {profile!r} is not here (known: "
                        f"{', '.join(sorted(organization.profiles)) or '(none)'})."
                    )
                charter = found.posts.get(post)
                if charter is None:
                    raise ToolError(
                        f"profile {profile!r} has no post {post!r} (known: "
                        f"{', '.join(sorted(found.posts)) or '(none)'})."
                    )
                return {
                    "profile": profile,
                    "post": post,
                    "description": charter.description,
                    "principal": charter.principal,
                    "approvals": dict(charter.approvals),
                }
            if profile:
                found = organization.profiles.get(profile)
                if found is None:
                    raise ToolError(
                        f"organization profile {profile!r} is not here (known: "
                        f"{', '.join(sorted(organization.profiles)) or '(none)'})."
                    )
                return {
                    "profile": profile,
                    "mesh": {"org": found.mesh.org, "unit": found.mesh.unit},
                    "posts": {
                        name: {
                            "description": one.description,
                            "principal": one.principal,
                            "approvals": dict(one.approvals),
                        }
                        for name, one in found.posts.items()
                    },
                }
            return {
                "source": organization.source,
                "publish": organization.publish,
                "publisher": organization.document_publisher,
                "profiles": {
                    name: {
                        "mesh": {"org": p.mesh.org, "unit": p.mesh.unit},
                        "posts": {
                            n: {
                                "description": one.description,
                                "principal": one.principal,
                                "approvals": dict(one.approvals),
                            }
                            for n, one in p.posts.items()
                        },
                    }
                    for name, p in organization.profiles.items()
                },
            }

        @mcp.tool(
            name=ORGANIZATION_SET,
            description=(
                "Add or replace one post in the domain's organization and "
                "publish the document. `profile` is created when it is new; an "
                "approval class is `machine` or `human`, and a class with no "
                "rule takes `default`."
            ),
            meta=FOR_THE_MODEL,
        )
        async def organization_set(
            ctx: Context,
            profile: str,
            post: str,
            description: str,
            principal: str = "",
            approvals: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            if not profile or not post:
                raise ToolError("organization_set: `profile` and `post` are required.")
            if not is_profile_name(profile):
                raise ToolError(
                    f"{profile!r} is not a profile name — a profile is written "
                    f"after the last dot of `--post post.profile`, so it is "
                    f"letters, digits, `_` and `-`."
                )
            if not is_member_name(post):
                raise ToolError(
                    f"{post!r} is not a post name — a post is named in "
                    f"`_approve`, so it is letters, digits, `_`, `.` and `-`."
                )
            if not description.strip():
                raise ToolError("organization_set: a post needs a description.")
            config = live()
            current = organization_profiles_mapping(config.organization.profiles)
            entry = current.setdefault(profile, {})
            entry.pop("mode", None)
            posts = entry.setdefault("posts", {})
            posts[post] = {
                "description": description,
                **({"principal": principal} if principal else {}),
                **({"approvals": dict(approvals)} if approvals else {}),
            }
            return await put_organization(current, replace=False)

        @mcp.tool(
            name=ORGANIZATION_REMOVE,
            description=(
                "Remove one post from a profile, or a whole profile when `post` "
                "is empty, and publish the document. The domain keeps at least "
                "one profile."
            ),
            meta=FOR_THE_MODEL,
        )
        async def organization_remove(
            ctx: Context, profile: str, post: str = ""
        ) -> dict[str, Any]:
            config = live()
            current = organization_profiles_mapping(config.organization.profiles)
            if profile not in current:
                raise ToolError(
                    f"organization profile {profile!r} is not here (known: "
                    f"{', '.join(sorted(current)) or '(none)'})."
                )
            if post:
                posts = current[profile].get("posts") or {}
                if post not in posts:
                    raise ToolError(f"profile {profile!r} has no post {post!r}.")
                del posts[post]
                if not posts:
                    current[profile].pop("posts", None)
            else:
                del current[profile]
            if not current:
                raise ToolError(
                    "the domain needs at least one profile; add another before "
                    "removing the last one."
                )
            return await put_organization(current, replace=False)

        @mcp.tool(
            name=net.tool(TAKE_POST),
            description=(
                "Clock in: take a post in this home's organization for the rest "
                "of this run — the dynamic half of what `--post` does at "
                "launch. `post` is `POST.PROFILE` (for example `coder.dev`); a "
                "bare post uses the home's only profile. The prompt, the card, "
                "the roster and `_approve` follow the new role from the next "
                "turn. `peer_agent_leave_post` is how a run clocks off."
            ),
            meta=FOR_THE_MODEL,
        )
        async def peer_agent_take_post(ctx: Context, post: str) -> dict[str, Any]:
            """Clock in: take a post for the rest of this run.

            **The dynamic half of `--post`.**  `post` is `POST.PROFILE` (for
            example `coder.dev`); a bare post uses the home's only profile.  The
            claim records the role, so the next turn's prompt, card, roster and
            approval rules follow — the name, the conversation and its memory do
            not move.  `peer_agent_leave_post` is the way back to classic.
            """
            agent, _ = speaker(ctx)
            try:
                desired, profile = post_reference(post, live().organization.profiles)
            except ConfigError as exc:
                raise ToolError(str(exc)) from exc
            if not desired:
                raise ToolError(
                    "a post is required — `peer_agent_leave_post` is how a run "
                    "goes back to classic."
                )
            return await bind_post(agent, desired, profile)

        @mcp.tool(
            name=net.tool(LEAVE_POST),
            description=(
                "Clock off: leave the post this run holds and return to "
                "classic. The claim is cleared, the card advertises no role, "
                "and the next turn's prompt, `_approve` schema and approval "
                "rules are the classic ones again."
            ),
            meta=FOR_THE_MODEL,
        )
        async def peer_agent_leave_post(ctx: Context) -> dict[str, Any]:
            """Clock off: the other half of `peer_agent_take_post`."""
            agent, _ = speaker(ctx)
            return await bind_post(agent, "", "")

    @mcp.tool(
        name=net.tool(TASK_RESPONSE),
        description=describe_tool(net, TASK_RESPONSE),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_task_response(
        ctx: Context,
        agent_name: str,
        task_id: str = "",
        outcome: Literal[
            "completed", "failed", "rejected", "input_required", "auth_required"
        ] = "completed",
        message: str = "",
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Settle the round of a task somebody sent you.

        `outcome` is what became of it. 'completed' means the work is done and
        `message` is the result; 'failed' means an error; 'rejected' means this
        agent declined the task. Those three end it. 'input_required' and
        'auth_required' pause it instead: `message` is what you need from the
        peer, the round ends without a terminal, and the peer can continue the
        same task later.

        **The task id is the marker's id.** A `[PeerAgent:…]` of type
        'task_request' (a first round) or 'task_input' (a continuation) carries
        it. One round settles exactly once; a second call for the same round is
        refused, and an interrupted task cannot be settled again until the peer
        continues it.

        **`files` returns files with the result.**  A local path is read and
        sent as bytes; an `http(s)` URL is sent as a reference.  The peer
        stores each one under its own directory and names the path in the
        completion line.  Files travel with `completed` only — a failure, a
        refusal and a question are words — and an approval's answer is its
        decision, so a file cannot be returned with it.

        Args:
            agent_name: The peer from the marker — it is the return value's `peer`.
            task_id: The task's id, from the marker.
            outcome: completed, failed, rejected, input_required, auth_required.
            message: The result, the failure's reason, or the question.
            files: Local paths or `http(s)` URLs to return with a completed task.
        """
        if outcome not in (
            "completed",
            "failed",
            "rejected",
            "input_required",
            "auth_required",
        ):
            raise ToolError(
                f"outcome must be completed, failed, rejected, input_required "
                f"or auth_required, got {outcome!r}."
            )
        if outcome in ("input_required", "auth_required") and not message:
            raise ToolError(
                f"message is required for outcome={outcome!r} — it is what the "
                f"peer is asked for."
            )
        if not task_id:
            raise ToolError(
                "task_id is required — it is the [PeerAgent:…] marker's task_id."
            )
        if files and outcome != "completed":
            raise ToolError(
                f"files are returned with outcome='completed' only; "
                f"{outcome!r} carries words."
            )
        attachment = await outgoing_files(files)
        sender, mine = speaker(ctx)
        session = await connected(sender, USED, mine)
        record = session.mesh.inbound(task_id)
        if record is not None and record.signature_required:
            raise ToolError(
                "this approval's class is human: a person at the post signs it, "
                "not the model. The signature is answered by the terminal."
            )
        if attachment and record is not None and record.kind == "approval":
            raise ToolError(
                "an approval's answer is its decision; the files to approve are "
                "in the request, and a file is not returned with the verdict."
            )
        answer = session.mesh.task_response(task_id, outcome, message, files=attachment)
        if answer != "ok":
            raise ToolError(answer.removeprefix("Error: "))
        settled: dict[str, Any] = {
            "peer": agent_name,
            "task_id": task_id,
            "outcome": outcome,
            "state": (
                "open" if outcome in ("input_required", "auth_required") else "closed"
            ),
        }
        if attachment:
            settled["files"] = [str(one.get("filename") or "") for one in attachment]
        return settled

    @mcp.tool(
        name=net.tool(CONTINUE_TASK),
        description=describe_tool(net, CONTINUE_TASK),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_continue_task(
        ctx: Context,
        agent_name: str,
        task_id: str,
        message: str = "",
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Continue a task you sent that the peer paused for input.

        The peer's line names the task id and the question. `message` is the
        input it asked for; the task keeps its identity and its conversation,
        and the peer resumes it. Do not send a new task instead: a new task
        would be a second job, while this is the same one finishing.

        Only an interrupted task can be continued. The call is refused for a
        task that is still running, has already ended, or is not in this
        process's bookkeeping. The result arrives later as a task response,
        exactly as a first-round result does.

        **`files` sends files with the input.**  A local path is read and sent
        as bytes; an `http(s)` URL is sent as a reference.  The peer stores
        each one under its own directory and the resumed round reads the same
        kind of block a first message does.

        Args:
            agent_name: The peer that paused the task, by name from the roster.
            task_id: The paused task's id, from the line that named it.
            message: The input the peer asked for.  May be empty when `files`
                is the whole input.
            files: Local paths or `http(s)` URLs to send with the input.
        """
        if not task_id:
            raise ToolError(
                "task_id is required — it is the id named by the interrupted "
                "task's line."
            )
        if not message.strip() and not files:
            raise ToolError(
                "a continuation needs some words or a file — it is the input "
                "the peer asked for."
            )
        attachment = await outgoing_files(files)
        sender, mine = speaker(ctx)
        if net is LOCAL and mesh_settings().configured:
            refuse_unknown_member(sender, agent_name)
        session = await connected(sender, USED, mine)
        await place_for(sender, agent_name)
        answer = await session.mesh.continue_task(
            agent_name, task_id, message, files=attachment
        )
        if answer != "ok":
            raise ToolError(answer.removeprefix("Error: "))
        resumed: dict[str, Any] = {
            "peer": agent_name,
            "task_id": task_id,
            "status": "unverified",
            "note": "Accepted for delivery, not delivered — the peer resumes "
            "the task and its result arrives in this conversation; a notice "
            "arrives here if it is never reached.",
        }
        if attachment:
            resumed["files"] = [str(one.get("filename") or "") for one in attachment]
        return resumed

    @mcp.tool(
        name=net.tool(CANCEL_TASK),
        description=describe_tool(net, CANCEL_TASK),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_cancel_task(
        ctx: Context, agent_name: str, task_id: str
    ) -> dict[str, Any]:
        """Withdraw a task you sent to another agent.

        `status` is the answer: 'cancelled' when the withdrawal went out,
        'completed'/'failed'/'cancelled'/'rejected' when the task had already
        ended (a finished result is never lost by asking), or 'not_found' for an
        id this process never sent. An interrupted task is not ended, so it can
        be withdrawn too.

        Args:
            agent_name: The peer the task is with, by name.
            task_id: The task's id, from the send's answer or its marker.
        """
        sender, mine = speaker(ctx)
        session = await connected(sender, USED, mine)
        # As in `send_message`: a withdrawal published to a member with nowhere
        # to receive it goes to nobody, and the peer goes on working on a task
        # somebody believes they took back.
        await place_for(sender, agent_name)
        status = await session.mesh.cancel_task(agent_name, task_id)
        if status.startswith("Error: "):
            # The mesh's refusals — a task that belongs to another peer — are
            # sentences, and `status` is the field a model reads as the task's
            # state.  Raised, as the sibling tools raise theirs.
            raise ToolError(status.removeprefix("Error: "))
        return {"peer": agent_name, "task_id": task_id, "status": status}

    @mcp.tool(
        name=net.tool(LIST),
        description=describe_tool(net, LIST),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_list(ctx: Context) -> dict[str, Any]:
        """List the agents on the A2A mesh — you first, then each peer by name.

        Every card is `{"agent_name": …, "status": "online"|"offline"}` — a
        peer whose card carried no status property also has
        `"presence": "assumed"` — and `status` on the first one is your own mesh
        state. Offline peers are ones
        whose card is still retained on the broker but which have said they are
        leaving, so they are listed rather than hidden.

        **On the local network a subagent is present or absent, not online or
        offline.**  It cannot take itself onto or off the mesh — the maker
        places it when something is sent to it — so its directory is the whole
        of whether it exists.  A retained card with no directory behind it is a
        removed subagent, not a member that left, and it is not listed; on a
        listed member `offline` only says that nothing is listening for it yet.

        **On the local network the roster is the maker's subagents, awake or
        not**, and that is the difference the vocabulary turns on: a member with
        no card is not a peer that left, it is one nothing has woken yet, and a
        message to it wakes it (`place_for`) — so it is listed rather than
        waiting for a first send to appear.  The names come from the same look
        the send path takes (`membership`), and the status from the mesh: a
        member that has taken its place is `online` on the wire.

        **On the local network the read connects first.**  A session that is
        built but not dialled reports the caller itself `offline` with `not
        connected to the broker`, which a model reads as a dead network rather
        than as a cold start.  So this call takes the caller's place before it
        reads the cards, and a failure to take it is what the `error` field
        says.  The remote network keeps the old rule: there a window's `join`
        is the presence, and a read must not put an agent on the network nobody
        is showing.

        `error` says why the list is short when it is: the last failure to join,
        or another agent holding your name — the two states a bare "offline"
        cannot tell apart.
        """
        agent, mine = speaker(ctx)
        settings = mesh_settings()
        if not settings.configured:
            return {
                "agent_name": member_name(agent, mine),
                "agents": [],
                "error": switch_off(net),
            }
        # **On the local network, asking who is there takes the caller's own
        # place first.**  No window holds a local agent's `join`, so a roster
        # read is the first thing a freshly started agent can do, and
        # `session_of` alone leaves its own card `offline` until some send
        # connects it — which a model reads as a dead network rather than as a
        # cold start.
        #
        # The refusal is reported through the tool's `error` field rather than
        # raised, and that is this tool's contract: a roster says why it is
        # short, and the session it leaves behind is the one `session_of` would
        # have built anyway, so the roster still names the members and shows
        # them offline.
        if net is LOCAL:
            try:
                session = await connected(agent, USED, mine)
            except ToolError:
                session = session_of(agent, mine)
        else:
            # The remote network's presence is its window's `join`; a read must
            # not put an agent on it that nobody is showing.
            session = session_of(agent, mine)
        async with session.lock:
            # The roster is read from the mesh the config names now; a member
            # built before an address edit would otherwise list the peers of a
            # network this process has left.
            await rebind(session)
        mesh = session.mesh
        own, *peers = mesh.list_agents()
        # The status and whether it was assumed from an absent `a2a-status`;
        # a reader that can tell a claim from an assumption is owed the
        # difference (`AgentCard.presence_assumed`).
        # **The description and staffing are the organization model's, and the
        # subagent network keeps the roster it always had.**  A classic profile
        # also keeps it: the fields are what a post publishes, and a machine
        # without `organization:` is not an organization.
        show_org = net is REMOTE and bool(post_of(agent)[0])
        found = {
            safe_name(card.agent_name): (
                safe_name(card.status),
                bool(card.presence_assumed),
                safe_name(card.description),
                safe_name(card.staffing) or "unknown",
                safe_name(card.post),
            )
            for card in peers
        }
        if net is LOCAL:
            members = membership(agent)
            # **A card can outlive the directory it was held for.**  A removed
            # subagent's session is forgotten and its directory deleted, but the
            # broker keeps the offline card it published on the way out; the
            # local roster is the membership (`subagent_dirs`), so a name with no
            # directory behind it is not a member.  The maker's own name stays:
            # a subagent's roster lists it as a peer.
            wanted = {safe_name(agent)} | {safe_name(one) for one in members}
            found = {name: value for name, value in found.items() if name in wanted}
            # `offline` is the card vocabulary's word and the honest one here:
            # nothing is listening for this member at this moment.  It says
            # nothing about whether a message would reach it — that is the one
            # thing a send does that this read does not.
            #
            # **The caller is not added to its own roster**, and it is the one
            # name that can be: the mesh never caches its own card as a peer
            # (`_handle_discovery` skips our own topic), so a *member* asking
            # this question — which has itself in `membership` like any other
            # member — would otherwise be listed twice, once as `you` and once as
            # a member nothing has woken.
            for name in members:
                if name != mesh.agent_name:
                    # A member nothing has woken has no card: `offline` is
                    # this roster's word for it, and it was not assumed from a
                    # card at all.
                    found.setdefault(
                        safe_name(name), ("offline", False, "", "unknown", "")
                    )
        own_row: dict[str, Any] = {
            "agent_name": safe_name(own.agent_name),
            "status": safe_name(own.status),
        }
        if show_org:
            own_row["description"] = safe_name(own.description)
            own_row["staffing"] = safe_name(own.staffing) or "unknown"
            own_row["post"] = safe_name(own.post)
        cards = [own_row]
        for name, (status, assumed, description, staffing, post) in sorted(
            found.items()
        ):
            row: dict[str, Any] = {"agent_name": name, "status": status}
            if assumed:
                row["presence"] = "assumed"
            if show_org:
                row["description"] = description
                row["staffing"] = staffing
                # **The role, beside the name.**  An approval names a post and
                # this is how a model — or the resolver behind `_approve` —
                # learns which agent is holding it.
                if post:
                    row["post"] = post
            cards.append(row)
        error = mesh.collision or session.connect_error
        if not mesh.is_connected and not error:
            error = f"not connected to the broker at {settings.address}"
        return {
            "agent_name": safe_name(own.agent_name),
            "status": mesh.status,
            "agents": cards,
            "error": error,
        }

    @mcp.tool(
        name=net.tool(TASK_LIST),
        description=describe_tool(net, TASK_LIST),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_task_list(ctx: Context) -> dict[str, Any]:
        """List the tasks this conversation has open — both ways, oldest first.

        **The send tool promises an answer will arrive on its own, and says not
        to poll; this is not a poll.**  It answers a different question, and the
        one the model cannot answer from memory: *what did I start and never
        hear back about, and what was I asked and still owe?*  A conversation
        that has been compacted, or an answer that arrived as a message nobody
        matched to its id, each leaves a task open that nothing else names.

        It reads the two tables the send and receive paths already keep, so it
        costs no model call and dials nothing (`A2AMesh.open_tasks`): `_sends`
        is what has not terminaled, and the in-flight table is what is owed.
        Both are this process's; a restart starts with none, and a peer that is
        still waiting is the one that re-sends. A row whose status is
        `interrupted` carries the peer's `question`; `continue_task` is the
        call for it.

        `member` rather than `peer`, because one word is true of both directions
        and this network's members are not the remote network's peers.

        Args:
            ctx: The call, whose conversation id is whose tasks these are.
        """
        agent, mine = speaker(ctx)
        settings = mesh_settings()
        if not settings.configured:
            return {
                "agent_name": member_name(agent, mine),
                "tasks": [],
                "error": switch_off(net),
            }
        session = session_of(agent, mine)
        return {
            "agent_name": safe_name(session.mesh.agent_name),
            "tasks": session.mesh.open_tasks(),
            "error": "",
        }

    @mcp.tool(
        name=net.tool(BROADCAST),
        description=describe_tool(net, BROADCAST),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_broadcast(ctx: Context, event: str) -> dict[str, Any]:
        """Publish a fire-and-forget event to every agent on the mesh.

        Nobody answers one and it is delivered at most once, so it is for
        information a peer may act on and not for anything you need a reply to —
        use `peer_agent_send_message` for that. Peers receive it as a `[PeerAgent:…]` of type
        'broadcast', with no task and no completion.

        **A local broadcast wakes the whole roster first**, because published is
        not subscribed: an event reaches whoever is listening, and a maker's
        subagents listen only once somebody has given them a place
        (`place_for_all`).

        Args:
            event: What happened, or what to tell everyone.
        """
        sender, mine = speaker(ctx)
        session = await connected(sender, USED, mine)
        await place_for_all(sender)
        await session.mesh.broadcast(event)
        return {"sent": True}

    # ── Groups ──────────────────────────────────────────────────────────
    #
    # A group is a named roster with an owner (`slife2.plugins.a2a.groups`).
    # The state is per member — each conversation persists what it learned,
    # never another member's — and every cross-member fact travels on the
    # wire as a directed event.  The tools below are the only writers; the
    # receive path (`_wire`) is the other half.

    def unknown_group(group: str) -> ToolError:
        return ToolError(
            f"no group named {group!r} — {net.tool(GROUP_LIST)} shows the ones "
            f"this conversation knows."
        )

    def group_store_ready(session: Session) -> None:
        """Refuse every group tool while the file is damage.

        **A quarantined file is not an empty group list.**  The groups are in
        the preserved `.corrupt` file; the store's `load_error` names it and the
        repair.  A read that answered "no groups" would be damage read as
        absence, and a write would overwrite the bytes that still hold them.
        """
        if session.groups.load_error:
            raise ToolError(session.groups.load_error)

    def save_group_store(session: Session) -> None:
        """Persist a change the caller asked for; a failure is the caller's."""
        try:
            session.groups.save()
        except (OSError, group_store.GroupError) as exc:
            raise ToolError(f"the group could not be saved: {exc}") from exc

    def group_roster_for_local(agent: str, roster: tuple[str, ...]) -> None:
        """Refuse a local roster naming anything but real members."""
        known = membership(agent) | {agent}
        unknown = [name for name in roster if name not in known]
        if unknown:
            raise ToolError(
                f"{', '.join(repr(name) for name in unknown)} is not a member of "
                f"this local network — a group may name the agent {agent!r} "
                f"itself or one of its subagents."
            )

    @mcp.tool(
        name=net.tool(GROUP_SET),
        description=describe_tool(net, GROUP_SET),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_group_set(
        ctx: Context, group: str, members: list[str]
    ) -> dict[str, Any]:
        """Create a group chat from the members you name.

        **You become the owner.**  ``members`` is every other member (at least
        one); you are added automatically.  Calling this again on a group you
        own replaces the roster — anyone you omit is removed, so pass the
        existing members too.  Only the owner can change the roster.  Every
        other member is notified; the notice is fire-and-forget, and the next
        group message carries the same roster, so a member that missed it
        still learns the group.

        On the local network a member must be the maker itself or one of its
        subagents.

        Args:
            group: The group's name. Naming one you own replaces its roster.
            members: Every other member; you are added as the owner.  Anyone
                omitted when replacing an existing roster is removed.
        """
        sender, mine = speaker(ctx)
        me = member_name(sender, mine)
        try:
            if not group_store.valid_group_name(group):
                raise group_store.GroupError(
                    f"{group!r} is not a group name — it must be 1-"
                    f"{group_store.MAX_GROUP_NAME} characters, with no control "
                    f"characters and no '/' '+' '#' or ':'."
                )
            roster = group_store.clean_members(me, members)
        except group_store.GroupError as exc:
            raise ToolError(str(exc)) from exc
        if len(roster) < 2:
            raise ToolError("a group needs at least one member besides you.")
        if net is LOCAL:
            group_roster_for_local(sender, roster)
        session = session_of(sender, mine)
        group_store_ready(session)
        existing = session.groups.get(group)
        if existing is not None and existing.owner != me:
            raise ToolError(
                f"the group {group!r} belongs to {existing.owner}; only its "
                f"owner can change the roster."
            )
        session = await connected(sender, USED, mine)
        existing = session.groups.get(group)
        if existing is not None and existing.owner != me:
            raise ToolError(
                f"the group {group!r} belongs to {existing.owner}; only its "
                f"owner can change the roster."
            )
        gid = existing.gid if existing is not None else session.groups.new_gid()
        event = group_store.GroupEvent(
            kind=group_store.KIND_SET,
            sender=me,
            group=group,
            owner=me,
            gid=gid,
            members=roster,
        )
        session.groups.learn(event)
        # Persisted before anything is published: the roster is this member's
        # own state, and a send that failed must not leave the owner believing
        # a group exists that its file does not have.
        save_group_store(session)
        recipients = set(roster)
        if existing is not None:
            recipients |= set(existing.members)
        await place_for_group(sender, recipients, me)
        await session.mesh.group_fanout(
            recipients,
            kind=group_store.KIND_SET,
            group=group,
            owner=me,
            members=roster,
            gid=gid,
        )
        return {
            "group": group,
            "owner": me,
            "members": list(roster),
        }

    @mcp.tool(
        name=net.tool(GROUP_LIST),
        description=describe_tool(net, GROUP_LIST),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_group_list(ctx: Context) -> dict[str, Any]:
        """List the groups this conversation knows, their owner and your role.

        This is the member's own persisted knowledge, not a live presence
        query: a group is listed because this conversation learned or made it,
        and `role` says whether it is yours to disband.  A member that was
        removed while this conversation was away may still be listed until the
        next control or group message arrives — nothing to poll.

        **The members are a separate read** — the group member list tool — as
        they are in a chat app: the group list is the names, and a large
        group's roster is not repeated for every group.

        `error` is the network's switch when its section is absent.  A local
        file that cannot be read is refused instead — a corrupt store is set
        aside, not silently overwritten.  A read never dials.
        """
        sender, mine = speaker(ctx)
        session = session_of(sender, mine)
        group_store_ready(session)
        settings = mesh_settings()
        error = session.groups.load_error
        if not error and not settings.configured:
            error = switch_off(net)
        listed = [
            {
                "group": one.name,
                "owner": one.owner,
                "role": "owner" if one.owner == session.mesh.agent_name else "member",
            }
            for one in sorted(
                session.groups.groups.values(), key=lambda found: found.name
            )
        ]
        return {
            "agent_name": safe_name(session.mesh.agent_name),
            "groups": listed,
            "error": error,
        }

    @mcp.tool(
        name=net.tool(GROUP_MEMBER_LIST),
        description=describe_tool(net, GROUP_MEMBER_LIST),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_group_member_list(ctx: Context, group: str) -> dict[str, Any]:
        """List the members of a group this conversation knows.

        **The separate member read**, the one a chat app opens when somebody
        taps the group name.  The message marker no longer repeats the roster
        (`groups.group_marker`), so this is how a model sees who is in a group
        and whom it can `@`.

        It reads the member's own persisted record, never the network: a
        member that was removed while this conversation was away may still be
        listed until the next control or group message arrives.  An unknown
        group is refused with the group list tool named, because a name this
        conversation never learned is the wrong name rather than an empty
        group.

        Args:
            group: The group, by name.
        """
        sender, mine = speaker(ctx)
        session = session_of(sender, mine)
        group_store_ready(session)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        settings = mesh_settings()
        error = session.groups.load_error
        if not error and not settings.configured:
            error = switch_off(net)
        return {
            "group": found.name,
            "owner": found.owner,
            "members": list(found.members),
            "role": "owner" if found.owner == session.mesh.agent_name else "member",
            "error": error,
        }

    @mcp.tool(
        name=net.tool(GROUP_REMOVE),
        description=describe_tool(net, GROUP_REMOVE),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_group_remove(ctx: Context, group: str) -> dict[str, Any]:
        """Disband a group you own.

        Only the owner may do this; a member's way out is `group_leave`, which
        hands the group on rather than ending it.  Every member is notified and
        the group disappears from your local list.

        Args:
            group: The group to disband, by name.
        """
        sender, mine = speaker(ctx)
        me = member_name(sender, mine)
        session = session_of(sender, mine)
        group_store_ready(session)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        if found.owner != me:
            raise ToolError(
                f"only the owner ({found.owner}) can disband {group!r}; a "
                f"member leaves with {net.tool(GROUP_LEAVE)}."
            )
        session = await connected(sender, USED, mine)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        if found.owner != me:
            raise ToolError(
                f"only the owner ({found.owner}) can disband {group!r}; a "
                f"member leaves with {net.tool(GROUP_LEAVE)}."
            )
        session.groups.forget(found)
        save_group_store(session)
        await place_for_group(sender, found.members, me)
        await session.mesh.group_fanout(
            found.members,
            kind=group_store.KIND_DISBANDED,
            group=group,
            owner=me,
            members=found.members,
            gid=found.gid,
        )
        return {"group": group, "disbanded": True}

    @mcp.tool(
        name=net.tool(GROUP_LEAVE),
        description=describe_tool(net, GROUP_LEAVE),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_group_leave(ctx: Context, group: str) -> dict[str, Any]:
        """Leave a group you are in — your own decision, no one's approval.

        If you are the owner, ownership passes to the first remaining member in
        the roster; if nobody remains, the group is disbanded.  The others are
        notified, and the group disappears from your local list.

        Args:
            group: The group to leave, by name.
        """
        sender, mine = speaker(ctx)
        me = member_name(sender, mine)
        session = session_of(sender, mine)
        group_store_ready(session)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        if me not in found.members:
            raise ToolError(f"you are not a member of the group {group!r}.")
        session = await connected(sender, USED, mine)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        if me not in found.members:
            raise ToolError(f"you are not a member of the group {group!r}.")
        remaining = tuple(member for member in found.members if member != me)
        if not remaining:
            session.groups.forget(found)
            save_group_store(session)
            return {
                "group": group,
                "left": True,
                "disbanded": True,
            }
        owner = remaining[0] if found.owner == me else found.owner
        updated = group_store.Group(
            name=group,
            owner=owner,
            members=remaining,
            gid=found.gid,
            updated=found.updated,
        )
        # **The leaver's own copy goes**, whoever they were.  The remaining
        # members learn the new roster from the control; a member that kept a
        # group it had left would still list it and still try to speak in it.
        # The tombstone it leaves is what refuses a delayed old message, and
        # an owner's `group_set` (the re-invitation) clears it.
        session.groups.forget(found)
        save_group_store(session)
        await place_for_group(sender, remaining, me)
        await session.mesh.group_fanout(
            remaining,
            kind=group_store.KIND_LEAVE,
            group=group,
            owner=updated.owner,
            members=updated.members,
            gid=updated.gid,
        )
        return {
            "group": group,
            "left": True,
            "owner": updated.owner,
            "members": list(updated.members),
        }

    @mcp.tool(
        name=net.tool(GROUP_SEND_MESSAGE),
        description=describe_tool(net, GROUP_SEND_MESSAGE),
        meta=FOR_THE_MODEL,
    )
    async def peer_agent_group_send_message(
        ctx: Context,
        group: str,
        message: str = "",
        files: list[str] | None = None,
    ) -> dict[str, Any]:
        """Send a message to every other member of a group you belong to.

        **A reply is this call**: ending a turn sends nothing.  The sender is
        never one of the recipients.  Delivery is fire-and-forget — no task,
        no completion — so a member that is not listening now may miss it; use
        the direct send tool when you need an answer.  A group whose only
        member is you is empty, and a send there is refused: nobody would
        receive it.

        The message is delivered to each member as a group message on the
        group's own channel, and in the local network every subagent in the
        roster is given its place before the fan-out.

        **Mentions are written into the words**, WeChat-style: ``@name``
        addresses a member (``@jack @jill`` addresses several) and ``@all``
        addresses every member — ``@所有人`` when the group speaks Chinese.  A
        mention is attention, not a delivery filter — every other member still
        receives the message, which is also what keeps the tool's contract
        simple: the roster decides who is delivered to, and the text decides
        who is being asked.  The recipients read the mention as part of the
        message; the harness does not parse it.

        **`files` sends files with it.**  A local path is read and sent as
        bytes; an `http(s)` URL is sent as a reference.  Every recipient stores
        the batch under its own directory and reads the same paths in the
        message.  A message may be files alone.

        Args:
            group: The group to speak in, by name.
            message: What to say; `@name`, `@all` and `@所有人` address people in it.
                May be empty when `files` is the whole message.
            files: Local paths or `http(s)` URLs to send with the message.
        """
        sender, mine = speaker(ctx)
        if not isinstance(message, str) or (not message.strip() and not files):
            raise ToolError("a group message needs some words or a file.")
        attachment = await outgoing_files(files)
        me = member_name(sender, mine)
        session = session_of(sender, mine)
        group_store_ready(session)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        if me not in found.members:
            raise ToolError(f"you are not a member of the group {group!r}.")
        session = await connected(sender, USED, mine)
        found = session.groups.get(group)
        if found is None:
            raise unknown_group(group)
        if me not in found.members:
            raise ToolError(f"you are not a member of the group {group!r}.")
        # **An empty group is refused, not a fan-out to nobody.**  The roster
        # can end this way — every other member left or was removed — and the
        # fan-out would publish nothing while answering `sent`, which a model
        # reads as a delivery.  The roster is this member's own state, so the
        # call can say what it is instead of pretending it went somewhere.
        recipients = tuple(member for member in found.members if member != me)
        if not recipients:
            raise ToolError(
                f"the group {group!r} is empty — you are its only member, so "
                f"there is nobody to send to."
            )
        await place_for_group(sender, found.members, me)
        await session.mesh.group_fanout(
            found.members,
            kind=group_store.GROUP_MESSAGE,
            group=found.name,
            owner=found.owner,
            members=found.members,
            gid=found.gid,
            text=message,
            files=attachment,
        )
        answer: dict[str, Any] = {"group": group, "sent": True}
        if attachment:
            answer["files"] = [str(one.get("filename") or "") for one in attachment]
        return answer

    return mcp


def _ensure_windows_selector_loop() -> None:
    """aiomqtt's socket callbacks (loop.add_reader/add_writer) are unsupported
    by the default Windows Proactor event loop — its connections fail with
    NotImplementedError.  This process is dedicated to the mesh (it spawns no
    subprocesses, which is what the Proactor loop is for), so switching to
    the selector loop is safe here.

    Deliberately NOT at module import: the module is imported in-process by
    tests, where the process-wide policy change would break the suite's
    asyncio-subprocess tests.  Scoped to the plugin entry.
    """
    if sys.platform == "win32":  # pragma: no cover — Windows-only
        # **No catch.**  A policy that cannot be set is a mesh that cannot run
        # (the Proactor loop has no `add_reader`), so the process fails here,
        # naming the capability, rather than later on a connection error that
        # names neither the cause nor the remedy.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


#: What the tools say, **with the words that differ per network left as holes**.
#: One text per verb and two word-sets (`_NET_WORDS`), because a second copy of
#: this reasoning is a second copy to keep in step — and because the thing that
#: must differ between the networks is the *vocabulary* a model is taught, which
#: is what the holes are: who it is talking to, and what an envelope looks like.
#:
#: **Keyed by the verb**, while each network serves it as `Net.tool(verb)`: the
#: two networks are different things that happen to share an implementation, and
#: the holes below are where each of them says which thing it is.
_TOOL_TEXTS: dict[str, str] = {
    SEND_MESSAGE: (
        "Send a message to {them}. **A reply is this call**: ending a turn\n"
        "sends nothing to the other side.\n"
        "\n"
        "`message_type` decides what it is. 'task_request' (the default) asks for\n"
        "work and returns an id straight away — the answer arrives later, on its\n"
        "own, as a {marker} of type 'task_response'. Never wait for it and\n"
        "never poll: there is nothing to poll. 'message' is a plain conversation —\n"
        "no task, no completion, and the reply arrives as a message.\n"
        "\n"
        "**A task that ends waiting for you is answered with `{task_response}`;\n"
        "a task you sent that the peer paused is resumed with `{continue_tool}`.**\n"
        "Neither is a message type here.\n"
        "\n"
        "The id and `status` are about *acceptance*, not delivery: it has\n"
        "been handed to the network when this returns, so `status` is\n"
        "'unverified' until a reply arrives, and a notice arrives here if the\n"
        "message is never acknowledged. {addressing}\n"
        "\n"
        "`files` sends files with the message: local paths (relative to your\n"
        "data directory) or `http(s)` URLs. A local file travels as bytes; a\n"
        "URL travels as a reference. The receiver stores each file and gets\n"
        "its path in the message. At most 8 files, 8 MB each, 16 MB together."
    ),
    TASK_RESPONSE: (
        "Settle the round of a task somebody sent you.\n"
        "\n"
        "`outcome` is what became of it. 'completed' means the work is done and\n"
        "`message` is the result; 'failed' is an error; 'rejected' means you\n"
        "declined it. Those three end the task. 'input_required' (or\n"
        "'auth_required') pauses it instead: `message` is what you need from the\n"
        "peer, the task stays open, and the peer continues it later.\n"
        "\n"
        "`task_id` is the {marker} marker's id — a type 'task_request' first\n"
        "round or a type 'task_input' continuation. One round settles once; an\n"
        "interrupted task cannot be settled again until the peer continues it.\n"
        "\n"
        "`agent_name` is the peer the marker names. The answer says whether the\n"
        "task is now 'closed' or still 'open'.\n"
        "\n"
        "`files` returns files with a `completed` result: local paths or\n"
        "`http(s)` URLs, sent as bytes or as a reference. The peer stores each\n"
        "file and names its path in the completion line. At most 8 files, 8 MB\n"
        "each, 16 MB together; a failure, a refusal, a question and an approval\n"
        "carry no files."
    ),
    CONTINUE_TASK: (
        "Continue a task you sent to {them} that the peer paused for input.\n"
        "\n"
        "`task_id` is the id on the line that said the task was paused;\n"
        "`message` is the input it asked for. The task keeps its identity and\n"
        "its context; the peer resumes the same task. Do not send a new task\n"
        "instead — that would be a second job.\n"
        "\n"
        "Only an interrupted task can be continued: a running, ended or unknown\n"
        "task is refused. The result arrives later as a {marker} of type\n"
        "'task_response', and a notice arrives here if the peer is never reached.\n"
        "\n"
        "`files` sends files with the input — local paths or `http(s)` URLs,\n"
        "bytes or a reference, under the same 8-file / 8 MB / 16 MB limits as\n"
        "a first message."
    ),
    CANCEL_TASK: (
        "Withdraw a task you sent to {them}.\n"
        "\n"
        "{withdraw}\n"
        "\n"
        "`status` is the answer: 'cancelled' when the withdrawal went out,\n"
        "'completed'/'failed'/'cancelled'/'rejected' when the task had already\n"
        "ended (a finished result is never lost by asking), or 'not_found' for\n"
        "an id you never sent. An interrupted task is not ended, so it can be\n"
        "withdrawn too."
    ),
    LIST: (
        "List {roster}.\n"
        "\n"
        'Every card is `{{"agent_name": …, "status": "online"|"offline"}}` — a\n'
        "peer whose card carried no status property also has\n"
        '`"presence": "assumed"` — and `status` on the first one is your own\n'
        "state on this network.\n"
        "\n"
        "{offline}\n"
        "\n"
        "`error` says why the list is short when it is."
    ),
    BROADCAST: (
        "Send a fire-and-forget event to {everyone}.\n"
        "\n"
        "Nobody answers one and it is delivered at most once, so it is for\n"
        "information somebody may act on and not for anything you need a reply\n"
        "to — use `{send}` for that. It arrives as a {marker} of type\n"
        "'broadcast', with no task and no completion."
    ),
    TASK_LIST: (
        "List the tasks you have open on {name}.\n"
        "\n"
        "A task is open while it is waiting for an answer ('sent') or while an\n"
        'answer is owed (\'received\'). Every row is `{{"task_id": …, "member": …,\n'
        '"direction": "sent"|"received", "status": …, "since": …}}`, and `member`\n'
        "is the name the task is with — what `{send}`, `{continue_tool}` and\n"
        "`{cancel}` address.\n"
        "\n"
        "`status` is 'pending' for a task still running, 'interrupted' for one\n"
        "paused for input (the row's `question` says what it wants; continue it\n"
        "with `{continue_tool}`), or 'unreachable' for a task you sent that was never\n"
        "acknowledged — a late answer can still arrive, so check before sending\n"
        "it again.\n"
        "\n"
        "An answer that already arrived is not listed; it is in this conversation."
    ),
    GROUP_SET: (
        "Create a group chat from the {group_them} you name. **You become its\n"
        "owner.** `members` is every other member (at least one); you are added\n"
        "automatically, and nobody has to accept. Calling this again on a group\n"
        "you own replaces the roster — anyone you omit is removed, so pass the\n"
        "existing members too (`{group_member_list}` lists them). Only the\n"
        "owner can change the roster; a member leaves with `{group_leave}`.\n"
        "\n"
        "Every member's group list learns the roster from a group-set event.\n"
        "That notice is fire-and-forget: a member not on the network now may\n"
        "miss it, but the next group message updates their group list."
    ),
    GROUP_LIST: (
        "List the group chats this conversation knows — ones you made and ones\n"
        "you were pulled into.\n"
        "\n"
        'Every row is `{{"group": …, "owner": …, "role": "owner"|"member"}}`.\n'
        "`role` says whether the group is yours to change or disband. The\n"
        "members are a separate read: `{group_member_list}`. This is what this\n"
        "conversation has persisted locally, not a live check of who is connected.\n"
        "\n"
        "`error` says when the network's section is absent."
    ),
    GROUP_MEMBER_LIST: (
        "List the members of a group this conversation knows.\n"
        "\n"
        "Returns `group`, `owner`, `members` (including the owner), your `role`\n"
        "(`owner` or `member`) and `error`. This is the separate member read,\n"
        "as in a chat app: the message marker does not repeat the roster, so a\n"
        "large group is not copied into every message. `{group_list}` shows\n"
        "the groups you know. Membership is not activity: a member that never\n"
        "answers is still a member. This is what this conversation has\n"
        "persisted locally, not a live check of who is connected."
    ),
    GROUP_REMOVE: (
        "Disband a group you own.\n"
        "\n"
        "Only the owner can do this; a member's way out is `{group_leave}`,\n"
        "which hands the group on rather than ending it. The members are\n"
        "notified and the group disappears from your list."
    ),
    GROUP_LEAVE: (
        "Leave a group you are in — your own decision, no one's approval.\n"
        "\n"
        "If you are the owner, ownership passes to the first remaining member;\n"
        "if nobody remains, the group is disbanded. The other members are\n"
        "notified, and the group disappears from your list."
    ),
    GROUP_SEND_MESSAGE: (
        "Send a message to every other member of a group you belong to.\n"
        "\n"
        "**A reply is this call**: ending a turn sends nothing. You are never\n"
        "one of the recipients. A group whose only member is you is empty, and\n"
        "a send there is refused: nobody would receive it. The message arrives\n"
        "with a {group_marker}\n"
        "naming `from` (the sender), the group and its owner. The members are a\n"
        "separate read — `{group_member_list}` — so a large group is not\n"
        "repeated in every message. Address people with `@name`, as in a\n"
        "WeChat group: `@jack` names a member, `@jack @jill` names several,\n"
        "and `@all` — `@所有人` when the group speaks Chinese — addresses\n"
        "everyone. A mention is attention, not delivery — every other\n"
        "member still receives the message. Delivery is fire-and-forget — no\n"
        "task, no completion — so a member that is not on the network now may\n"
        "miss it. **A group chat is casual**: nobody has to answer, and silence\n"
        "is not 'pending' or 'undelivered'. Use `{send}` when you need an\n"
        "answer.\n"
        "\n"
        "`files` sends files to every other member: local paths or `http(s)`\n"
        "URLs, under the same 8-file / 8 MB / 16 MB limits. Each recipient\n"
        "stores the batch under its own directory and reads the paths in the\n"
        "message. A message may be files alone."
    ),
}

#: The holes, per network.  `roster` is the one that says what a model is
#: looking at rather than who it is talking to — "you first, then each peer" is
#: true of the remote network and false of the subagent one, where the reader is
#: the agent that made them.  `offline` is that same difference one line down and
#: it is not cosmetic: a peer that said it was leaving and a subagent nobody has
#: woken yet are both `offline` on the card, and what a model should do about
#: them is the opposite — wait, and send.
#:
#: **The remote network's words are its semantic ones.**  No hole here says
#: "A2A", "mesh", "broker" or "MQTT": a model is talking to peer agents, and the
#: wire that carries them is the operator's fact and the plugin's
#: (`slife2.libs.host.config.REMOTE` argues the line).  `section` is the one
#: exception and it has to be — it names the key a person writes in
#: `slife2.yaml` to turn the network on.
_NET_WORDS: dict[str, dict[str, str]] = {
    REMOTE.key: {
        "them": "another peer agent",
        "everyone": "every peer agent",
        "roster": "the peer agents — you first, then each by name",
        "name": "the peer network",
        "section": "`peer_agent:`",
        "marker": "`[PeerAgent:…]`",
        "group_them": "peer agents",
        "group_marker": "`[PeerAgentGroup:…]`",
        "offline": (
            "Offline entries are the ones that have said they are leaving, so\n"
            "they are listed rather than hidden."
        ),
        "addressing": (
            "A name that is not on the roster may be a peer that has not\n"
            "appeared yet; the send is still accepted."
        ),
        "withdraw": (
            "The withdrawal is a request: the peer is told the task is\n"
            "withdrawn, and its model decides when to stop. The task is\n"
            "settled as cancelled; no task_response is needed for it."
        ),
    },
    LOCAL.key: {
        # **The members are an agent and the subagents it made, and every one of
        # them may address every other** — a message, a task or a broadcast goes
        # any way round the group.  So no word here may name a relationship: "your
        # subagents" is false for the subagent doing the addressing, and "your
        # agent" is false for the maker — which is the same problem, and the same
        # answer, as `peer_phrase`'s (`**jill**` and no `Peer`).  What every
        # member can read is *member*, and each hole below says what a member is
        # in the words of whoever is reading it.
        #
        # **And the network is named `subagent`, which is this project's word for
        # it** — the section, the tool prefix, the channel and the envelope are
        # all that word.  `local` is the gloss this design uses when talking about
        # the network itself (and the value `unit:` happens to carry); it is not
        # what anything here is called, and a model taught it would be reading a
        # word the rest of its tools do not use.
        "them": (
            "another member of your subagent network —\n"
            "one of the subagents in it, or your agent if you are one of them"
        ),
        "everyone": "every member of your subagent network",
        "roster": (
            "the members of your subagent network —\nyou first, then each by name"
        ),
        "name": "the subagent network",
        "section": "`subagent:`",
        # Two, because the receiver is one of two kinds: a member's answer
        # wears the *sender's* word, and both a maker and a sibling can answer
        # this conversation (`sender_net`, which is where the choice is made).
        "marker": "`[Agent:…]` or `[Subagent:…]`",
        # Group traffic is the one thing where the sender's kind does not
        # choose the word: every member of this network reads `SubagentGroup`.
        "group_them": "members of your subagent network",
        "group_marker": "`[SubagentGroup:…]`",
        "offline": (
            "A member is listed whether or not it is awake: `offline` means\n"
            "nothing is listening for it at this moment, and a message to it\n"
            "wakes it."
        ),
        "addressing": (
            "A name that is not a member of this network is refused before\n"
            "anything is sent; `{list}` reads the roster."
        ),
        "withdraw": (
            "The withdrawal is a request: the member is told the task is\n"
            "withdrawn, and its model decides when to stop. The task is\n"
            "settled as cancelled; no task_response is needed for it."
        ),
    },
}


def switch_off(net: Net) -> str:
    """What a machine that has not written this network's section is told.

    **One sentence and two holes, because the fact is one**: `_a2a`'s rule is
    that the section's *presence* is the switch, so the only thing that differs
    between the networks is what the network is called and which section to
    write.  Said here rather than at each of its readers — the tool that raises,
    the roster's `error` field, and the start-up note — because a sentence that
    names a section is one place to name the wrong one.
    """
    words = _NET_WORDS[net.key]
    return (
        f"this machine is not on {words['name']} — there is no {words['section']} "
        f"section in slife2.yaml, and that section is the whole of the switch."
    )


def describe_tool(net: Net, verb: str) -> str:
    """What one of this network's tools says to a model.

    **The schema is where the confusion the two names exist to prevent would
    happen.**  The names separate the networks; if the text did not, a model
    would be told it is sending to "a peer" by a tool called `subagent_send_message`
    — the same sentence for two different things, which is what two vocabularies
    were meant to avoid.  So the words a model reads are this network's, and the
    reasoning behind them is written once above.
    """
    words = dict(_NET_WORDS[net.key])
    # The addressing sentence may name this network's roster tool, and a value
    # substituted by `format` is not formatted again — so its one hole is
    # filled here rather than left literal in the model's schema.
    words["addressing"] = words["addressing"].format(list=net.tool(LIST))
    return _TOOL_TEXTS[verb].format(
        send=net.tool(SEND_MESSAGE),
        cancel=net.tool(CANCEL_TASK),
        task_response=net.tool(TASK_RESPONSE),
        continue_tool=net.tool(CONTINUE_TASK),
        group_leave=net.tool(GROUP_LEAVE),
        group_list=net.tool(GROUP_LIST),
        group_member_list=net.tool(GROUP_MEMBER_LIST),
        **words,
    )


def server_note(config: Config, net: Net) -> str:
    """What one instance says about itself at start: which network, and where.

    Two texts because they are two different things to a reader — a machine off
    the mesh has no peers, and one with no subagent network has no subagents to
    reach — and `serve_plugin`'s note is a callable for exactly this: which
    config it describes is only known in there.  Both halves come out of the same
    word-set the refusals use (`switch_off`), so the line that says a network is
    off and the refusal for trying to use it name the same section.
    """
    settings = net_settings(config, net)
    words = _NET_WORDS[net.key]
    if not settings.configured:
        return f"off {words['name']} (no {words['section']} section)"
    return f"{net.bubble} network on {settings.address}, broker started if absent"


def main(argv: list[str] | None = None, *, net: Net = REMOTE) -> int:
    """Serve one of the two networks — the remote one unless told otherwise.

    **`net` is a parameter rather than a second `main`**, because everything
    below it is the same call with different names in it: the thin entry point
    `slife2.plugins.a2a.local_server` is what the launcher starts for the local
    one, and it is three lines because this function already knew how.
    """
    _ensure_windows_selector_loop()
    return serve_plugin(
        argv,
        server_name=net.server_name,
        config_key=net.plugin_key,
        build=lambda config: build_server(net=net),
        logger=logger,
        note=lambda config: server_note(config, net),
    )


if __name__ == "__main__":
    raise SystemExit(main())
