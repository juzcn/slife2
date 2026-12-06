"""A2A mesh — standard A2A-over-MQTT transport on the official EMQX SDK.

The wire's vocabulary is the ``a2a-over-mqtt`` SDK's: topic scheme
(``$a2a/v1/{discovery|request|reply|event}/{org}/{unit}/{agent_id}``),
JSON-RPC 2.0 over MQTT v5 ``ResponseTopic``/``CorrelationData`` properties,
Agent Cards with ``a2a-status`` presence, and the protocol's classification
helpers.  The responder lifecycle is a local derivation
(``slife2.plugins.a2a.responder``): the profile's interrupted-task
continuation (``input-required``/``auth-required``, resumed with the same
``Task.id`` and ``context_id``), terminal-task rejection and ``GetTask`` are
not in SDK 0.1.0 and cannot be expressed through its dedup.  This module adds
slife's harness glue:

* **Inbound** — a :class:`MeshResponder` (local ``Responder`` subclass) whose
  ``on_request`` enqueues one round for the harness and blocks until the model
  settles it out-of-band (:meth:`A2AMesh.task_response`); the responder then
  publishes the round's status/artifact, or keeps the task open while
  interrupted.
* **Outbound** — a thin persistent driver (the SDK's ``Requester`` is
  connection-per-call, which would break our async-push / late-result model):
  sends, continuation, reply listening, discovery/presence, cancellation and
  one ``GetTask`` after a stalled stream.  All wire building/parsing uses SDK
  primitives directly.
* **Presence** — discovery wildcard → peer cache + transition events; the
  local responder owns the retained card / LWT for our own identity.
* **Identity** — the agent name is the MQTT client id *and* the request
  topic's last segment, so two instances sharing one would take each other
  over and duplicate every task.  The name is therefore checked against the
  broker's retained card BEFORE joining (:meth:`A2AMesh._probe_own_name`),
  and a claim seen afterwards takes the mesh down rather than letting it
  fight for the name.  The profile's identifier alphabet is checked before
  any dial (:meth:`A2AMesh._validate_identity`).

Two connections, distinct client ids: the local responder connects on its own
(presence publishing stays there); the outbound client (identifier
``{org}/{unit}/{agent}-out``) subscribes discovery, our reply sessions and the
two event topics, and publishes requests and events — never presence.  The
responder's connection is the agent's exact profile identity; the auxiliary one
is the requester role.

**One mesh per member, in a process that serves several.**  The plugin holds one
per member it serves, and everything below follows from that — the collision
check, the two client ids and the topic namespace are all keyed by the name this
object was built with.  What the name *is* comes from the caller's conversation
id rather than from the config, which is why it is a constructor argument.  **A
member is either the agent or one of its subagents**: the second is a peer on
the *local* network and only there, so it is a conversation id's second half —
the two arguments below — and the name it answers as is the one it is addressed
by.

**What puts an agent on the mesh is somebody being there.**  One of these is
connected because a window is showing that agent — `slife2.tui.client.MeshClient`
holds the call that says so, and cancelling it is the departure, so the card and
the last will are both honest about when the agent left — or because an A2A
call needed the mesh and kept it for as long as the task it started may still be
answered.  A shared process has to decide, and `slife2.plugins.a2a.server`'s
`join` is where it is decided.

**A subagent's place is the third case, and it is the plugin's own.**  Nobody is
watching a subagent and nothing of its own ever reaches for the mesh, so the
place is held for it by the one party that knows it is wanted: the maker's next
message, which cannot be delivered to a name nobody is listening for.  So
`slife2.plugins.a2a.server.place_for` gives the receiver its place before it
publishes — once, for the rest of the process — and this object is what it holds
(SDD §4.5, "the road").
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NewType

import aiomqtt
from a2a_over_mqtt import (
    TERMINAL_KINDS,
    A2ARequest,
    MqttConfig,
    TopicSpace,
    build_card,
    classify_reply,
    get_correlation_data,
    make_properties,
)
from a2a_over_mqtt.protocol import (
    REPLY_ARTIFACT,
    REPLY_ERROR,
    REPLY_SUBMITTED,
    REPLY_TEXT,
)
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.properties import Properties
from paho.mqtt.subscribeoptions import SubscribeOptions

import slife2.helpers.timeouts as _T
from slife2.libs.harness import notes
from slife2.libs.host.config import IDENTIFIER_RE, A2ASettings
from slife2.libs.host.paths import home
from slife2.plugins.a2a import groups
from slife2.plugins.a2a import parts as wire
from slife2.plugins.a2a.inbound_store import InboundStore, InboundTask, iso_now
from slife2.plugins.a2a.responder import (
    AUTH_REQUIRED,
    INPUT_REQUIRED,
    PARKED,
    Responder,
    RoundOutcome,
)
from slife2.plugins.a2a.states import (
    CANCELLED,
    COMPLETED,
    CONTROL_RE,
    FAILED,
    INTERRUPTED,
    PENDING,
    REJECTED,
    TERMINAL_STATUSES,
    user_property,
)
from slife2.plugins.a2a.task_store import get_store

logger = logging.getLogger(__name__)

_MAX_INFLIGHT = 16
#: The card extension key holding a mesh instance's id — our only way to tell
#: our own card from a same-named twin's (see ``A2AMesh.__init__``).  The SDK's
#: ``build_card`` nests extensions under ``capabilities.extensions``.
_INSTANCE_EXT = "instance"
#: The card extension key holding whether a person is at this post.  It rides
#: in the retained card payload, not a PUBLISH user property: a retained user
#: property is not what a broker is obliged to replay, and the card is.
_STAFFING_EXT = "slife2/staffing"
#: The card extension key holding **which post this agent took** — a role, not
#: the agent's name.  An approval names a post; the requester resolves it to the
#: agent advertising it here, so the two can be different words.
_POST_EXT = "slife2/post"
#: The card extension key naming the **organization** the taken post belongs
#: to.  The post name alone is not unique across profiles that meet in one
#: mesh namespace, and a staffing change is only the organization's members'
#: news — this is what lets a receiver tell "our coder" from another
#: profile's.
_PROFILE_EXT = "slife2/profile"
#: What a card says when its post has no charter — the word every card carried
#: before `organization:` existed, kept for the classic profile and for peers
#: from another implementation.
DEFAULT_CARD_DESCRIPTION = "slife agent — A2A mesh peer"


class _PersistentMqttConfig(MqttConfig):
    """The MQTT config that asks the broker to keep this member's session.

    **The broker is the only party that can hold a request for an absent
    post.**  The application inbox stores what was received; a request the
    broker never delivered to a subscription that was down is the broker's to
    queue, and `clean_start=False` plus a session expiry is what tells it to.
    The probe keeps the plain config: a throwaway client id must not leave a
    session behind for every name check.
    """

    def client_kwargs(self, **overrides: Any) -> dict[str, Any]:
        kwargs = super().client_kwargs(**overrides)
        kwargs["clean_start"] = False
        props = Properties(PacketTypes.CONNECT)
        props.SessionExpiryInterval = int(_T.timeouts.retain.a2a_session)
        kwargs["properties"] = props
        return kwargs


# A2A-over-MQTT requester retry profile (the profile's standard defaults,
# implemented by the SDK's Requester — mirrored here for the push model):
# first reply within 15 s, at most 3 attempts, with the pause between them
# 1000/2000/4000 ms ± 20 % jitter.  The schedule itself is one retry policy in
# the registry (`timeouts.pacing.requester_retry`); what stays here is the
# profile's attempt count, a wire shape rather than a cadence.  Retries reuse
# the same Task.id + context_id (same payload) and generate a fresh
# Correlation Data.
_MAX_ATTEMPTS = 3
_MAX_TRACKED_SENDS = 500  # delivery-tracking cap (mirrors the task store)
#: Cap on correlation→task routing entries.  Every correlation a task was
#: published under stays routed until its TERMINAL reply lands (the peer may
#: answer on any of them — see ``_deliver``), then all of them are dropped
#: together.  **``_MAX_ATTEMPTS`` per send plus one control route** (a
#: withdrawal/GetTask carries its own correlation), and the cap is sized for
#: that: ``_MAX_TRACKED_SENDS`` unanswered sends fit without evicting a route
#: the peer may still answer on.  The cap is a safety valve, not a budget.
_MAX_CORR_ENTRIES = (_MAX_ATTEMPTS + 1) * _MAX_TRACKED_SENDS


class _NotConnected(RuntimeError):
    """The outbound client is gone — the publish was refused before it left.

    Distinct from every other way a publish can fail on purpose: this one is
    raised before the client is touched, so a correlation registered for the
    attempt can never be answered and is dropped with the attempt.  A paho
    error after the client accepted the message is the other case and its
    route is kept — the peer may still answer on it.
    """


def member_name(agent: str, subagent: str = "") -> str:
    """What a member answers as, from the conversation id it is one member of.

    `subagent or agent`, and it is a function because it is *one* rule with more
    than one reader: the mesh's identity, the card it publishes and the topic it
    is addressed on are all this (`A2AMesh.__init__`), and a caller deciding what
    to call somebody — `peer_agent_list`' first row — has to answer the same word
    without building a mesh to get it (a machine off the mesh has no session and
    still gets an answer).
    """
    return subagent or agent


class FIFOCache(dict):
    """A dict that forgets its oldest entry past a cap.

    This project does not declare a dependency for a dict and a cut-off
    (`slife2.plugins.wechat.server`'s `Window` makes the same call about
    `TTLCache`).  A `dict` is insertion-ordered, so the oldest key is
    always `next(iter(self))` and the eviction is one line — and the API the mesh
    uses (`[]=`, `get`, `pop`, `values`, `clear`, `len`) is `dict`'s own, so the
    code below needs no adapter.
    """

    def __init__(self, maxsize: int) -> None:
        super().__init__()
        self.maxsize = maxsize

    def __setitem__(self, key: Any, value: object) -> None:
        super().__setitem__(key, value)
        while len(self) > self.maxsize:
            del self[next(iter(self))]


# ── Card: who a peer is, and what may be printed about it ───────────────
#
# The card sits beside the mesh rather than in a module of its own, because no
# reader needs it apart from the mesh — the TUI draws a `PeerAgent(<peer>)> `
# bubble from the channel, and a presence *change* reaches the window as a note
# — so the two things this project actually uses, the record and the scrubber,
# are here beside the code that produces them.

AgentName = NewType("AgentName", str)
"""Identifies an agent by its name — the mesh identity, and the MQTT client id."""


def safe_name(value: object) -> str:
    """Display-safe form of a remote, untrusted peer value.

    Presence fields (``agent_name``, ``status``) come from the MQTT wire with no
    validation.  Strip control characters — which would otherwise let a peer
    inject instructions into the message handed to the model — and cap the length
    so a name cannot bloat a context.
    """
    s = CONTROL_RE.sub(" ", str(value))
    return " ".join(s.split())[:128]


@dataclass
class AgentCard:
    """Who is this agent and is it alive right now?

    ``status`` is one of ``"online"`` / ``"offline"`` on the wire (the standard
    ``a2a-status`` presence, mapped by the mesh).  The dataclass default is
    ``"idle"`` for constructed-but-unset cards.

    ``presence_assumed`` is true when the card carried no ``a2a-status``
    property and ``online`` was read from that omission.  The result is still
    the roster's answer — an implementation that does not publish presence is
    treated as present while its card exists — but it is an assumption, and a
    reader that can tell it from a claim is owed the difference.
    """

    agent_name: AgentName
    status: str = "idle"  # "online" or "offline"
    presence_assumed: bool = False
    #: What the post is, from its charter; empty when it has none and the
    #: default description is what the card carried.
    description: str = ""
    #: **Which post the agent took**, as the card advertises it.  A role, not
    #: the agent's name: an approval names a post and the roster is what turns
    #: it into the agent holding it.  Empty for a classic run and for a peer
    #: that does not publish the extension.
    post: str = ""
    #: The organization (profile) the post belongs to.  A post name is not
    #: unique across profiles sharing one mesh, and a staffing change is only
    #: the organization's members' news.
    profile: str = ""
    #: "attended" or "unattended" when the card says; empty when it does not.
    #: This is the fact a requester reads to know whether the post can sign.
    staffing: str = ""


def format_presence_line(card: AgentCard, event: str) -> str | None:
    """Render a presence event as the one line it is worth telling anybody.

    Returns ``None`` for events that are not visible transitions
    (``"status_change"`` — a heartbeat from an already-known peer) so callers can
    filter them out.

    **The words are for a window, and the trailing status is left out.**  The
    line's only reader is a window, so the wire's status verbatim would put
    ``online`` twice in one line — a fact the first word already carries.  What
    a peer *is* on the wire is still in the card and still decides whether this
    is a transition at all (`_handle_discovery`); it is not shown.

    The sentence itself is `slife2.libs.harness.notes`' — the same two functions a
    channel's own link line goes through (`slife2.plugins.wechat.server`) — and what this adds
    is the one thing the mesh knows: the peer's name, scrubbed by `safe_name`
    because it came off the wire from somebody else's process.

    The reader is the window the mesh has draw it (`slife2.plugins.tui.server`'s
    `note`), and it is called for a peer's transitions only: our own card is
    skipped before this (`_handle_discovery`), because a window showing jack is
    jack and `⚡ jack online` in it would be the harness telling somebody what
    they already are.
    """
    name = safe_name(card.agent_name)
    if event == "online":
        return notes.online(name)
    if event == "offline":
        return notes.offline(name)
    if event == "post":
        # **A post is domain-shared information.**  The card already carries
        # it; the line is how a peer that was not reading the roster learns
        # whom to name in `_approve`.
        return notes.post(name, safe_name(card.post))
    return None


def _with_file_parts(payload: str, files: Sequence[Mapping[str, Any]]) -> str:
    """*payload* with *files* appended to its Message parts, or unchanged.

    The SDK's `A2ARequest` knows text alone.  Adding the parts to the JSON it
    built keeps one envelope builder rather than a second spelling of the
    request; the same payload is republished by the retry ladder, so a file
    rides every attempt exactly as the words do.
    """
    if not files:
        return payload
    data = json.loads(payload)
    params = data.setdefault("params", {})
    message = params.setdefault("message", {})
    parts = message.setdefault("parts", [])
    if isinstance(parts, list):
        parts.extend(dict(one) for one in files)
    return json.dumps(data, ensure_ascii=False)


def _decode_payload(msg) -> dict | None:
    """Decode an MQTT payload to JSON; ``None`` when there is nothing to read.

    **An empty payload and a corrupt one are not the same answer**
    (SDD Appendix C).  An empty body is how a publisher retires a card
    (``_handle_discovery``), so it is ``None`` without a word.  A body that is
    not JSON is somebody else's process sending this build something it cannot
    read, and the caller drops it either way — so a silent ``None`` left the
    topic with no evidence at all of the message that was thrown away.  It is
    named here, at warning, with the topic it came off; the payload itself is
    not quoted, because it is a peer's bytes and may be anything.

    Both still answer ``None``, because dropping is each caller's answer —
    what changes is that only one of them is a fact nobody needs to hear.
    ``utf-8 replace`` keeps a binary or mis-encoded body from raising.
    """
    raw = msg.payload.decode("utf-8", "replace") if msg.payload else ""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError) as e:
        topic = getattr(getattr(msg, "topic", None), "value", "?")
        logger.warning("a2a_payload_undecodable topic=%s err=%s", topic, e)
        return None


@dataclass(frozen=True)
class _Route:
    """What one correlation addresses: the task, its round, and who it is with.

    **`agent` and `kind` live on the route because the route outlives both the
    send cache and the task store's record cap.**  The corr table is sized for
    every round of every tracked send (four times the send cap), so a terminal
    can arrive when the send and the row are both gone; without its peer and
    kind the conversation cannot be told which task the answer is about, and
    the reply was dropped with only a log line.
    """

    task_id: str
    round: int
    agent: str = ""
    kind: str = "task"


@dataclass(frozen=True)
class _HeldReply:
    """A reply's artifact held until its terminal arrives.

    The profile sends the artifact before the terminal status, and the terminal
    carries no message of its own; so the artifact's text *and what it stored*
    wait here under the task's round.  The files are written as the artifact
    arrives and only their paths are held — a byte copy that lived until the
    terminal would make a slow peer's artifact an 8 MB/500-send memory cost.
    """

    text: str
    files: tuple[wire.ReceivedFile, ...] = ()


class _OutboundSend:
    """One outbound message being delivered with the requester retry profile."""

    __slots__ = (
        "task_id",
        "agent",
        "session",
        "payload",
        "context_id",
        "round",
        "interrupt",
        "question",
        "prev_interrupt",
        "updated",
        "watchdog",
        "attempts",
        "delivered",
        "cancelled",
        "first_landed",
        "loops",
        "record",
        "sent_at",
    )

    def __init__(
        self,
        task_id: str,
        agent: str,
        session: str,
        payload: str,
        *,
        record: bool = True,
        context_id: str = "",
    ) -> None:
        self.task_id = task_id
        self.agent = agent
        self.session = session
        self.payload = payload
        #: The profile's conversation key.  A continuation reuses it with the
        #: same task id; a new task gets a fresh one.
        self.context_id = context_id
        #: Which SendMessage this send is on (1 for the first, +1 per
        #: continuation).  Correlation routes carry it so a late terminal from
        #: an old round cannot forget the live one.
        self.round = 1
        #: The peer's interrupted state and its question, while paused.
        self.interrupt = ""
        self.question = ""
        #: What an interrupted continuation replaces, kept so a failed
        #: continuation can put the task back rather than lose it.
        self.prev_interrupt: tuple[str, str] = ("", "")
        self.updated = time.monotonic()
        #: One GetTask after a stream stalls past `deliver.stream_idle`.
        self.watchdog: asyncio.Task | None = None
        self.attempts = 1
        self.delivered = False
        #: Set by `cancel_task` when the caller withdraws the task.  The ladder
        #: stops: a rung waking after the withdrawal would publish the request
        #: again and start work on a peer this conversation has already told
        #: the task was cancelled.
        self.cancelled = False
        #: Set by `send_message` once its first publish has returned; `_deliver`
        #: waits on it before its first rung.  The ladder exists (and is in
        #: ``loops``) while that publish is in flight so a teardown can see the
        #: send, but it must not retry ahead of an attempt whose own fate the
        #: caller has not been told yet.
        self.first_landed = asyncio.Event()
        self.loops: set[asyncio.Task] = set()
        #: Whether this send created a task (TASK_REQUEST) or is a bare
        #: conversation (MESSAGE) — the reply is pushed as a completion or as a
        #: message accordingly.
        self.record = record
        #: When it was sent, in the same shape an inbound task's `since` is
        #: (`inbound_store.iso_now`), so one list reads as one list.
        self.sent_at = iso_now()


class _InboundWait:
    """One round's completion bridge: resolved out of band, once."""

    __slots__ = ("outcome", "_event", "serial")

    def __init__(self) -> None:
        self.outcome: RoundOutcome | None = None
        self._event = asyncio.Event()
        #: Which round of its task this bridge serves.  Assigned by
        #: `MeshResponder.on_request`; it is what tells this round's answer
        #: from a retry of the answer to the round before it.
        self.serial = 0

    def resolve(self, outcome: RoundOutcome) -> bool:
        if self.outcome is not None:
            return False
        self.outcome = outcome
        self._event.set()
        return True

    async def wait(self) -> RoundOutcome:
        await self._event.wait()
        assert self.outcome is not None
        return self.outcome


class MeshResponder(Responder):
    """The plugin's responder, bridged to the harness's out-of-band completion.

    The local :class:`Responder` owns the protocol state machine (rounds,
    continuation, terminal policy) and the LWT/card lifecycle.  slife completes
    a round from OUTSIDE the request scope: the plugin hands the task to the
    agent's conversation and the model answers, possibly many turns later or
    after the peer has continued an interrupted task.  So ``on_request``
    enqueues one round and blocks on its outcome; the responder publishes what
    the outcome says.
    """

    def __init__(self, *args, mesh: A2AMesh, inbound: InboundStore, **kwargs) -> None:
        super().__init__(*args, inbound=inbound, max_concurrent=_MAX_INFLIGHT, **kwargs)
        self._mesh = mesh
        self._completion: dict[str, _InboundWait] = {}
        #: The last answer applied to each task, as
        #: `(round serial, outcome state, text)`.  **A client-level retry of an
        #: old `task_response` is the same call re-sent** — same task id, same
        #: outcome, same words — and the bridge it originally settled may have
        #: been replaced by a continuation's round since.  A second settlement
        #: that matches this record exactly is that retry, not a new answer:
        #: settling the live round with it would end a task the peer is still
        #: working through with the previous round's answer.  A fresh answer of
        #: the same words for a genuinely new round is indistinguishable from a
        #: retry, so it is refused as well and the model is told to say what it
        #: means in words rather than silently lose the round.
        self._settled: FIFOCache = FIFOCache(maxsize=_MAX_TRACKED_SENDS)
        #: How many rounds this process has served per task id.  The serial is
        #: what tells an old settlement's bridge from the live one.
        self._serial: FIFOCache = FIFOCache(maxsize=_MAX_TRACKED_SENDS)

    def _next_serial(self, task_id: str) -> int:
        serial = int(self._serial.get(task_id, 0)) + 1
        self._serial[task_id] = serial
        return serial

    async def store_files(
        self, task_id: str, file_parts: Sequence[Mapping[str, Any]]
    ) -> list[wire.ReceivedFile]:
        """The member's own store, off the event loop while it writes bytes."""
        return await asyncio.to_thread(self._mesh.store_files, task_id, file_parts)

    async def _round(
        self,
        client,
        req: A2ARequest,
        reply_topic: str,
        correlation: str,
        record: InboundTask,
        continuation: bool,
        content: str = "",
    ) -> None:
        """Persist an approval **before** the `submitted` acknowledgement.

        **The ordering is the durability.**  The base publishes `submitted`
        first, and a requester that hears it stops its ladder — so a process
        that died between that ack and a write would leave a signature nobody
        could ever answer.  The record is written here, before `super()._round`,
        and a write that fails publishes `failed` instead of an ack.
        """
        from slife2.plugins.a2a.approval import ApprovalInfo

        approval = ApprovalInfo.from_variables(req.variables, record.peer)
        if approval is not None:
            self._inbound.mark_approval(record.task_id, approval)
            durable = self._mesh.durable
            if durable is not None:
                try:
                    await asyncio.to_thread(
                        durable.record_inbound,
                        record,
                        response_topic=reply_topic,
                        correlation=correlation,
                        request_id=req.request_id,
                        # The rendered form: the durable re-offer names the
                        # files exactly as the live delivery did.
                        text=content or req.text,
                        variables=dict(req.variables),
                    )
                except Exception as exc:  # noqa: BLE001 - no ack for work nothing recorded
                    logger.error(
                        "a2a_inbox_record_failed task=%s path=%s: %s",
                        record.task_id,
                        durable.path,
                        exc,
                    )
                    await self._publish_status(
                        client,
                        reply_topic,
                        correlation,
                        req.request_id,
                        record.task_id,
                        FAILED,
                        f"this member's approval inbox could not record the "
                        f"task, so it was not accepted: {exc}",
                        record.context_id,
                    )
                    return
        await super()._round(
            client, req, reply_topic, correlation, record, continuation, content
        )

    async def on_request(
        self,
        request: A2ARequest,
        stream,
        *,
        continuation: bool = False,
        content: str = "",
    ) -> RoundOutcome:
        task_id = str(request.task_id)
        peer = request.sender or "unknown"
        body = content or request.text
        waiter = _InboundWait()
        waiter.serial = self._next_serial(task_id)
        self._completion[task_id] = waiter

        # TASK_RESPONSE continuity: keep the standard stream alive while the
        # agent works on the turn.  Stops the moment the outcome resolves; a
        # dead connection just ends the pings.
        async def _keepalive() -> None:
            try:
                while waiter.outcome is None:
                    await asyncio.sleep(_T.timeouts.deliver.keepalive)
                    if waiter.outcome is not None:
                        return
                    try:
                        await stream("task acknowledged — working on it")
                    except Exception:  # noqa: BLE001 - any failure here is the stream, and the stream is the thing this exists to keep
                        return  # connection is gone; stop pinging
            except asyncio.CancelledError:
                pass

        pinger = asyncio.create_task(_keepalive())
        try:
            message_type = request.variables.get("message_type", "task_request")
            if message_type == "task_response":
                # **A response-typed frame cannot start a round.**
                # `Responder._on_send_message` answers one before a record or a
                # round exists, so this path is closed by that call rather than
                # by a branch here.  If a caller ever reaches it, the round fails
                # loudly: an invented `completed` would settle a task nobody
                # answered, and its requester would forget every routing entry
                # for the real artifact.
                raise RuntimeError(
                    "a2a: a task_response frame reached the request path; "
                    "`Responder._on_send_message` must answer one before a round"
                )
            # **An approval is a task with a decision for a result.**  Its
            # variables say so; the writer resolves the class against the
            # approver's charter and either signs it, refuses it, or runs the
            # ordinary turn a machine class gets.  The local import keeps the
            # wire module (which reads `mesh.UNREACHABLE`) out of this module's
            # import cycle.
            from slife2.plugins.a2a.approval import ApprovalInfo

            approval = ApprovalInfo.from_variables(request.variables, peer)
            if approval is not None:
                self._inbound.mark_approval(task_id, approval)
                self._mesh.on_inbound_task(
                    peer,
                    body,
                    task_id,
                    kind="approval",
                    approval=approval,
                )
                return await waiter.wait()
            if message_type == "message":
                # MESSAGE: a conversational message — not a task.  Enqueue it
                # and finish once the agent's conversation has taken it: the
                # writer settles this round from the delivery's own outcome
                # (`Session.settle`), so a message no window took ends
                # `rejected` rather than being acknowledged as delivered.  The
                # peer's real reply arrives as a NEW inbound message of its
                # own.
                self._mesh.on_inbound_task(peer, body, task_id, kind="message")
                return await waiter.wait()
            self._mesh.on_inbound_task(
                peer,
                body,
                task_id,
                kind="task_input" if continuation else "task",
            )
            try:
                outcome = await waiter.wait()
            except BaseException:
                if self._rounds.get(task_id) is not asyncio.current_task():
                    raise
                # **A cancellation this responder caused is not a withdrawal.**
                # A retry that replaced this round cancels it (`Responder.
                # _start_round`), and the new round has already taken the id in
                # `_rounds` by the time this handler runs.  Reading that as the
                # peer withdrawing told the agent to abandon work the peer had
                # actually retried, and `_note_withdrawn` then made a later
                # `task_response` read as "withdrawn by …".  Only a round that
                # is still the registered one can have been cancelled by the
                # peer path; anything else is the machinery's own ending.
                # The responder cancelled this round.  Surface the peer's
                # withdrawal to the agent — as an inbound MESSAGE, never a
                # control signal — only when it can actually have been one:
                # not our own completion, not shutdown, and on a LIVE link.
                if (
                    waiter.outcome is None
                    and not self._stopping
                    and not self._mesh._closing
                    and self._mesh.is_connected
                ):
                    self._mesh._note_withdrawn(task_id, peer)
                    self._mesh.on_peer_cancel(task_id, peer)
                raise
            return outcome
        finally:
            pinger.cancel()
            # A continuation may have registered its own waiter before this
            # round's finally runs; pop only our own.
            if self._completion.get(task_id) is waiter:
                self._completion.pop(task_id, None)

    async def on_cancel(self, task_id: str, peer: str) -> None:
        """A peer withdrew an interrupted task; there is no round to cancel."""
        if self._stopping or not self._mesh.is_connected:
            return
        self._mesh._note_withdrawn(task_id, peer)
        self._mesh.on_peer_cancel(task_id, peer)

    def resolve(self, task_id: str, outcome: RoundOutcome) -> str:
        """Resolve a round's completion bridge.

        Returns ``"ok"``, or an error string.  Refuses unknown or
        already-settled task ids — each round settles exactly once.

        **An answer that already settled an earlier round is not an answer for
        this one.**  A client-level retry re-sends the same call; if the peer
        has continued the task in the meantime, the bridge now waiting is the
        continuation's, and applying the old words to it ends a task that is
        still being worked through.  The record is per task id and written on
        every settlement, so the comparison is exact for a retry — and a new
        answer that happens to repeat the old words is refused too, which is the
        safe side: the error says what to do instead of silently losing a round.
        """
        waiter = self._completion.get(task_id)
        if waiter is None:
            return self._mesh._unresolvable(task_id)
        settled = self._settled.get(task_id)
        if (
            settled is not None
            and settled[0] != waiter.serial
            and settled[1] == outcome.state
            and settled[2] == outcome.text
        ):
            return (
                f"Error: task_id {task_id!r} already settled an earlier round "
                f"of this task with this exact answer — a retried task_response "
                f"is not an answer to the peer's continuation. If you mean to "
                f"settle the new round, answer the continuation in its own words."
            )
        if not waiter.resolve(outcome):
            return f"Error: task_id {task_id!r} already completed."
        self._settled[task_id] = (waiter.serial, outcome.state, outcome.text)
        return "ok"


class _PresencePeer:
    __slots__ = (
        "name",
        "status",
        "presence_assumed",
        "description",
        "staffing",
        "post",
        "profile",
    )

    def __init__(
        self,
        name: str,
        status: str,
        presence_assumed: bool = False,
        description: str = "",
        staffing: str = "",
        post: str = "",
        profile: str = "",
    ) -> None:
        self.name = name
        self.status = status  # "online" | "offline"
        #: Whether `status` came from an absent `a2a-status` property.
        self.presence_assumed = presence_assumed
        self.description = description
        self.staffing = staffing
        self.post = post
        self.profile = profile


def _presence_status(props) -> tuple[str, bool]:
    """Map the standard ``a2a-status`` property to `(online/offline, assumed)`.

    **Absent defaults to "online", and that is a decision rather than an
    oversight** — it is what a card stamped by an implementation that does not
    set presence means, and what our own readiness gate rests on
    (``_handle_discovery``).  The second value is *whether that default was
    taken*: the roster still answers, but a reader can tell a claim from an
    assumption.  What it costs is that a *deleted* card, which carries no
    property either, would read as an announcement: every caller that can be
    handed one therefore refuses the empty payload *before* asking this, and
    that ordering is load-bearing rather than tidy.
    """
    status = user_property(props, "a2a-status")
    if not status:
        return "online", True
    return ("offline" if status == "offline" else "online"), False


def _card_instance(data: dict | None) -> str:
    """The mesh instance id a card advertises — ``""`` when it carries none.

    Read from ``capabilities.extensions`` (where the SDK's ``build_card``
    nests them).  A card from another implementation, or from an older Slife,
    simply has none: not ours, but also not evidence of a twin.
    """
    caps = (data or {}).get("capabilities")
    if not isinstance(caps, dict):
        return ""
    for ext in caps.get("extensions") or []:
        if isinstance(ext, dict) and ext.get(_INSTANCE_EXT):
            return str(ext[_INSTANCE_EXT])
    return ""


def _card_staffing(data: dict | None) -> str:
    """The staffing extension a card carries — ``""`` when it carries none.

    An absent value is not ``unattended``: a peer from another implementation
    never writes the extension, and reading its silence as "no person" would
    turn a fact this build publishes into a verdict about somebody else's.
    """
    caps = (data or {}).get("capabilities")
    if not isinstance(caps, dict):
        return ""
    for ext in caps.get("extensions") or []:
        if isinstance(ext, dict) and _STAFFING_EXT in ext:
            return str(ext[_STAFFING_EXT] or "")
    return ""


def _card_post(data: dict | None) -> str:
    """The post extension a card carries — ``""`` when it carries none."""
    caps = (data or {}).get("capabilities")
    if not isinstance(caps, dict):
        return ""
    for ext in caps.get("extensions") or []:
        if isinstance(ext, dict) and _POST_EXT in ext:
            return str(ext[_POST_EXT] or "")
    return ""


def _card_profile(data: dict | None) -> str:
    """The organization (profile) extension a card carries, or ``""``."""
    caps = (data or {}).get("capabilities")
    if not isinstance(caps, dict):
        return ""
    for ext in caps.get("extensions") or []:
        if isinstance(ext, dict) and _PROFILE_EXT in ext:
            return str(ext[_PROFILE_EXT] or "")
    return ""


#: The outcome of a send, as the one word the plugin renders and the store
#: records.  `UNREACHABLE` is the odd one: it is not a wire state at all but the
#: requester's own failure — the retry ladder ran out with no reply — and it is
#: named beside the others so that a renderer can switch on one value rather
#: than on a set of flags that can disagree.  `CANCELLED`/`COMPLETED`/`FAILED`/
#: `REJECTED` come from the store's terminal vocabulary (one word, one place);
#: `INPUT_REQUIRED`/`AUTH_REQUIRED` are the profile's interrupted states, which
#: keep the task open for a continuation.
UNREACHABLE = "unreachable"

#: The four statuses a task row can end in.
_ENDED = TERMINAL_STATUSES


def _reply_state(data: dict) -> str:
    """Outcome word implied by a reply's raw wire state.

    **The SDK's `TERMINAL_KINDS` is wider than the task's terminal set.**  It
    also covers `input_required`/`auth_required` (stream-final, but the task is
    not terminal) and the transport error kinds.  `classify_reply` collapses
    `rejected` into `REPLY_FAILED` and both interrupted states into one kind, so
    this reads the raw state and keeps the distinction the continuation needs.
    """
    result = data.get("result") or {}
    if not isinstance(result, dict):
        return FAILED
    status = result.get("statusUpdate", {}).get("status", {})
    if not status:
        status = result.get("task", {}).get("status", {})
    state = (status.get("state") or "").upper() if isinstance(status, dict) else ""
    if state == "TASK_STATE_COMPLETED":
        return COMPLETED
    if state == "TASK_STATE_CANCELED":
        return CANCELLED
    if state == "TASK_STATE_REJECTED":
        return REJECTED
    if state == "TASK_STATE_INPUT_REQUIRED":
        return INPUT_REQUIRED
    if state == "TASK_STATE_AUTH_REQUIRED":
        return AUTH_REQUIRED
    return FAILED


#: The profile's binding error names, and what a requester may do.  -32003 and
#: -32004 are retry-eligible at *application* policy level (a new send), not
#: auto-retried by the transport ladder; -32005 is not retryable as-is.
_ERROR_HINTS = {
    -32001: "the peer has no such task — start a new task if it still matters",
    -32003: "the request expired before the peer processed it; it may be sent again",
    -32004: "the peer was temporarily unavailable; it may be sent again",
    -32005: "the request's transport metadata was invalid; it is not retryable as-is",
}


def _error_summary(data: dict, fallback: str) -> str:
    """A JSON-RPC error reply, with the profile's retry guidance attached."""
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return fallback
    code = error.get("code")
    reason = error.get("message") or fallback
    hint = _ERROR_HINTS.get(code) if isinstance(code, int) else None
    if hint:
        return f"{reason} ({hint})"
    if code is None:
        return str(reason)
    return f"{reason} (error {code})"


async def _no_group_message(data: dict[str, Any]) -> None:
    """The no-op behind a mesh no plugin has wired a group handler onto."""
    return None


class A2AMesh:
    """Standard A2A mesh driver — inbound responder + thin outbound client.

    The plugin sets its callbacks, then :meth:`connect` /
    :meth:`disconnect`.  Tools call :meth:`send_message`, :meth:`cancel_task`,
    :meth:`list_agents`, :meth:`task_response`.
    """

    def __init__(
        self,
        config: A2ASettings,
        agent: str,
        *,
        subagent: str = "",
        description: str = DEFAULT_CARD_DESCRIPTION,
        staffing: str = "",
        post: str = "",
        post_profile: str = "",
        durable: Any | None = None,
        persistent: bool = False,
        root: Path | None = None,
    ) -> None:
        """*agent* and *subagent* are the conversation id this mesh is one member of.

        **The whole id, because a member is the second half of one.**  The name
        it answers as is `subagent or agent` — that is the MQTT client id, the
        request topic's last segment and our card's name — and the pair is what
        its in-flight table belongs to: a member's bridges are its own, so two
        subagents (or a subagent and its maker) never share one.  Empty for an
        agent's own mesh, which is every caller but the local network's.

        **`description` and `staffing` are the post's, and only the remote
        network passes them.**  A subagent is not a post and keeps the card it
        always had: the default description and no staffing extension.
        """
        self._config = config
        self._topics = TopicSpace(
            org=config.org or "default",
            unit=config.unit or "default",
        )
        #: The member's conversation id and home, kept because a received file
        #: has to land under *this* member's directory — the mesh callbacks run
        #: on a reader loop that has no call's home around it.
        self._agent = agent
        self._subagent = subagent
        self._root = Path(root) if root else home()
        self.agent_name = member_name(agent, subagent)
        self._mqtt_cfg = MqttConfig(
            host=config.broker_host,
            port=config.broker_port,
        )
        #: **The member's session, not the probe's.**  The responder and the
        #: outbound client ask the broker to keep their subscriptions while the
        #: window is away; the name probe deliberately does not.
        self._persistent = persistent
        self._session_cfg = (
            _PersistentMqttConfig(host=config.broker_host, port=config.broker_port)
            if persistent
            else self._mqtt_cfg
        )
        #: This process's A2A instance id, carried in our own card.  The card
        #: schema has no field for "which process", and the agent name cannot
        #: serve — telling our own card from a same-named twin's is exactly
        #: what it must not do.  A fresh id per mesh, so a predecessor's
        #: retained card is never mistaken for our own.
        self._instance = uuid.uuid4().hex
        extensions = [{_INSTANCE_EXT: self._instance}]
        if staffing:
            extensions.append({_STAFFING_EXT: staffing})
        if post:
            extensions.append({_POST_EXT: post})
            if post_profile:
                extensions.append({_PROFILE_EXT: post_profile})
        self._card = build_card(
            name=self.agent_name,
            description=description,
            url=f"mqtt://{config.broker_host}:{config.broker_port}",
            input_modes=["text/plain"],
            output_modes=["text/plain"],
            extensions=extensions,
        )
        #: The approval inbox this mesh mirrors, when this member has one.
        #: Only approvals are written through: their wait may outlive the
        #: process, while an ordinary task's bridge dies with it.
        self._durable = durable
        #: Inbound tasks awaiting a result — in memory, per mesh.  A restart
        #: starts empty: the bridge died with the process, so there is nothing
        #: left to complete and nothing to carry forward — except the approvals
        #: the durable file holds.
        self._inbound = InboundStore(durable)
        self._responder = MeshResponder(
            agent_id=self.agent_name,
            mqtt=self._session_cfg,
            topics=self._topics,
            card=self._card,
            inbound=self._inbound,
            mesh=self,
        )

        self._outbound: aiomqtt.Client | None = None
        #: **The roster's writer, when the plugin has one.**  The mesh owns the
        #: cards and the agent server renders the prompt; the callback is how
        #: the staffing snapshot reaches that other process.  A no-op keeps
        #: the mesh usable in tests that never wire a server.
        self.on_roster: Callable[[], None] = lambda: None
        self._connected = False
        self._closing = False
        #: Whether the teardown in force is the first half of a rebuild
        #: (:meth:`disconnect`).  It is what tells a send's retry ladder apart
        #: from one this process is abandoning, since both set `_closing` while
        #: the connection goes down.
        self._reviving = False
        #: Set when another agent turns out to hold our name — the mesh then
        #: leaves the broker (see :meth:`_note_collision`).
        self._collision = ""
        self._ready = asyncio.Event()  # outbound connected + subscribed
        self._responder_ready = asyncio.Event()  # inbound responder subscribed
        self._tasks: list[asyncio.Task] = []
        self._peers: dict[str, _PresencePeer] = {}
        # task_id → last artifact text.  A FIFOCache like the ones below, and for
        # the same reason: an artifact that never reaches a terminal must not
        # accumulate strings for the session, and the oldest is the one least
        # likely to ever be answered.  The cap is stated once, in the class.
        self._pending: FIFOCache = FIFOCache(maxsize=_MAX_TRACKED_SENDS)
        # task_id → the peer that withdrew it.  A note, not a recovery path:
        # the completion bridge died with the withdrawal, so this exists only
        # so a late ``task_response`` for that id gets the truthful answer
        # instead of the typo-flavoured "unknown id" (:meth:`_unresolvable`).
        # FIFO-bounded like the other per-session caches.
        self._withdrawn: FIFOCache = FIFOCache(maxsize=_MAX_TRACKED_SENDS)
        # FIFO-capacity: evicts the oldest tracked send past _MAX_TRACKED_SENDS.
        self._sends: FIFOCache = FIFOCache(maxsize=_MAX_TRACKED_SENDS)
        # correlation → task_id.  Capped at ``_MAX_ATTEMPTS`` routes per tracked
        # send because every correlation a task was published under stays routed
        # until its TERMINAL reply lands (see ``_deliver``), so the first
        # publish and each retry each cost a route.
        self._corr_to_task: FIFOCache = FIFOCache(maxsize=_MAX_CORR_ENTRIES)

        # Agent-side callbacks — replaced by the plugin before connect().
        self.on_inbound_task = (
            lambda source, content, task_id, kind="task", approval=None: None
        )
        self.on_task_completion = (
            lambda corr_id, result, outcome, peer, kind="task", acknowledged=False: None
        )
        self.on_agent_change = lambda card, event: None
        # A peer's CancelTask, delivered to the agent: the model is told and
        # decides, because whether the running turn is working on that task is
        # known only to the model.  Never a control signal.
        self.on_peer_cancel = lambda task_id, peer: None
        self.on_broadcast_event = lambda sender, text: None
        # Group traffic: a message for the conversation, and a control that
        # only changes what this member knows.  Both carry the validated wire
        # payload as one dict — the plugin owns the group semantics
        # (`slife2.plugins.a2a.groups`), the mesh owns the transport.  A
        # message is awaited because storing its files is disk work and that
        # must hop off this loop's thread; a control has no files and stays a
        # plain call.
        self.on_group_message = _no_group_message
        self.on_group_control = lambda data: None

    # ── Connection ──────────────────────────────────────────────────────

    @property
    def is_connected(self) -> bool:
        """Whether the outbound connection is live (health probe trivium)."""
        return self._connected

    @property
    def status(self) -> str:
        return "online" if self._connected else "offline"

    @property
    def broker_address(self) -> str:
        return f"{self._config.broker_host}:{self._config.broker_port}"

    @property
    def settings(self) -> A2ASettings:
        """The address and namespace this mesh was built with.

        Kept so a member can tell whether the config it was built from still
        describes the network it is on: the section is read per call, and an
        edited broker or namespace is a different mesh rather than a value this
        one can be pointed at (`slife2.plugins.a2a.server.mesh_for`).
        """
        return self._config

    @property
    def collision(self) -> str:
        """Why this mesh refused the name — empty when it holds it.

        Non-empty means another agent is using our name on the broker: either
        the pre-join check saw it and :meth:`connect` raised, or it announced
        itself afterwards and the mesh left (see :meth:`_note_collision`).
        """
        return self._collision

    async def connect(self) -> None:
        """Start the inbound responder and the outbound driver.

        Returns once the outbound connection is established — the caller has
        already decided this machine is on the mesh, so a failure here is a
        genuine error surfaced to the caller.  Raises on connect timeout, and
        raises *before* connecting at all when another agent already holds our
        name on the broker (see :meth:`_probe_own_name`) — joining would take
        that agent's session over and duplicate every task sent to the name.
        The same check raises when it cannot run at all, rather than letting a
        probe that failed pass for a name that is free.

        **The teardown it begins with is a *reviving* one** (`disconnect`):
        whatever the last attempt left behind is being replaced rather than
        abandoned, so a send still on its retry ladder keeps its place — its
        loop, its correlation routes and the row the conversation is waiting on
        — and carries on over the rebuilt connection.
        """
        self._validate_identity()
        await self.disconnect(reviving=True)
        self._closing = False
        self._collision = ""
        self._ready = asyncio.Event()
        self._responder_ready = asyncio.Event()
        claim = await self._probe_own_name()
        if claim:
            raise RuntimeError(claim)
        self._tasks.append(asyncio.create_task(self._run_responder()))
        self._tasks.append(asyncio.create_task(self._run_outbound()))
        try:
            await asyncio.wait_for(
                self._ready.wait(), timeout=_T.timeouts.deliver.mqtt_connect
            )
            # The SDK responder subscribes its request topic BEFORE publishing
            # the retained online card — so our own online card sighted on the
            # discovery wildcard means inbound delivery is live.  Without this
            # gate, a send issued right after connect() could be dropped before
            # the responder subscribed (recovered only by the 15 s delivery
            # retry).
            await asyncio.wait_for(
                self._responder_ready.wait(),
                timeout=_T.timeouts.deliver.mqtt_connect,
            )
            # The own card is published by the responder above; write the
            # staffing snapshot now, before any peer card arrives, so a
            # prompt rendered right after the join sees this post staffed.
            self.on_roster()
        except TimeoutError:
            await self.disconnect()
            raise RuntimeError(
                f"A2A mesh connect timeout — is the broker {self.broker_address} up?"
            ) from None

    async def _probe_own_name(self) -> str | None:
        """Whether another agent already holds our name on this broker.

        The name is the MQTT client id *and* the request topic's last segment,
        and a broker's answer to a duplicate client id is to disconnect the
        incumbent — so two instances sharing a name kick each other in a loop
        and every task sent to the name is executed by both (each subscribes
        to the same request topic).  Nothing on the wire arbitrates it, so the
        check is made here, BEFORE joining: a throwaway connection — its own
        unique client id, so it can never take a session over — reads the
        retained card on our own discovery topic.

        Returns a description of the claim, or ``None`` when the name is free.

        **A probe that failed is not a probe that found nothing** (SDD Appendix
        C).  Answering ``None`` reads as "the name is free" — the one verdict
        this check exists to give, and the one it must never guess: a duplicated
        name means every task sent to it runs twice.  The failure is the
        connect's, raised naming the broker the probe could not ask.
        """
        kwargs = self._mqtt_cfg.client_kwargs(
            identifier=(
                f"{self._topics.org}/{self._topics.unit}/{self.agent_name}"
                f"-probe-{uuid.uuid4().hex[:8]}"
            ),
        )
        # **The CONNACK wait has a bound of its own.**  paho's blocking connect
        # runs in an executor and bounds its socket connect (five seconds in
        # paho 2.2); aiomqtt's wait for CONNACK has no default timeout in 2.5
        # (`Client(timeout=None)`), and the `name_probe` window below starts
        # only once the connection is up.  Without passing one, a broker that
        # accepts TCP but never answers would hold this call — and the session
        # lock around it — without a deadline.
        kwargs["timeout"] = _T.timeouts.deliver.mqtt_connect
        try:
            async with aiomqtt.Client(**kwargs) as client:
                await client.subscribe(
                    self._topics.discovery(self.agent_name),
                    qos=1,
                )
                try:
                    async with asyncio.timeout(_T.timeouts.deliver.name_probe):
                        async for msg in client.messages:
                            claim = self._foreign_claim(msg)
                            if claim is not None:
                                return claim
                except TimeoutError:
                    return None
        except (aiomqtt.MqttError, OSError, ValueError) as e:
            raise RuntimeError(
                f"the name probe against {self.broker_address} failed, so it is "
                f"not known whether {self.agent_name!r} is already in use there: {e}"
            ) from e

    def _foreign_claim(self, msg) -> str | None:
        """Whether *msg* is another agent holding our name — and how it looks.

        A card on our own discovery topic claims the name unless it is our own
        instance's or a *retirement*: ``a2a-status: offline`` is what a
        departing agent and a last will both publish, so a predecessor's
        retained card is a card nobody holds.  A deleted card (empty payload)
        is the absence of a claim, not one.
        """
        try:
            agent_id = msg.topic.value.rsplit("/", 1)[-1]
        except (AttributeError, IndexError):
            return None
        if agent_id != self.agent_name or not msg.payload:
            return None
        instance = _card_instance(_decode_payload(msg))
        if instance and instance == self._instance:
            return None  # our own card, echoed back
        if _presence_status(msg.properties)[0] == "offline":
            return None  # retired — nobody is holding the name
        who = (
            f"another A2A instance ({instance[:8]})"
            if instance
            else "an agent that carries no instance id"
        )
        return (
            f"agent name {self.agent_name!r} is already in use on "
            f"{self._topics.org}/{self._topics.unit} — {who} announced it "
            f"online"
        )

    def _validate_identity(self) -> None:
        """The profile's identifier alphabet, checked before any dial."""
        for label, value in (
            ("org", self._topics.org),
            ("unit", self._topics.unit),
            ("agent", self.agent_name),
        ):
            if not IDENTIFIER_RE.fullmatch(value or ""):
                raise RuntimeError(
                    f"A2A identity {label} {value!r} is not a valid profile "
                    f"identifier — it must match {IDENTIFIER_RE.pattern}."
                )

    def _note_collision(self, claim: str) -> None:
        """Record that another agent holds our name; the outbound loop leaves
        the broker on the message that carried it (:meth:`_run_outbound`)."""
        if self._collision:
            return
        self._collision = claim
        logger.error("a2a_name_collision %s", claim)

    async def disconnect(self, *, reviving: bool = False) -> None:
        """Stop both connections; the local responder's ``run`` cancels the
        rounds it holds, and its ``_stopping``/``_closing`` guards keep that
        teardown from being reported as a peer withdrawal.

        Never cancels its own caller: a mesh task tearing the mesh down (the
        outbound loop, on a name collision) must be skipped, or it would
        cancel itself mid-teardown.

        **`reviving` says this teardown is the first half of the next
        `connect()`**, which is the only caller that passes it: the mesh is
        being rebuilt, not abandoned, so the sends still on the retry ladder
        ride over the gap.  Their loops keep running and their correlation
        routes are kept, and the ladder carries on the moment the link is back —
        which is what the requester profile is *for*.

        **Every other teardown ends the ladders, and tells the conversation**
        (`_end_send`).  `_deliver`'s contract is that the ladder's ending reaches
        the conversation and not just the log; a cancellation was the one exit
        that reached nobody, leaving the task row `pending` for ever over a
        message `peer_agent_send_message` had promised a result for.
        """
        self._closing = True
        self._reviving = reviving
        current = asyncio.current_task()
        tasks, self._tasks = self._tasks, []
        # The ladders this teardown is about to end.  Taken before the cancel,
        # and only the ones still running: a send whose reply arrived, or whose
        # ladder already reported itself exhausted, has had its ending and
        # `_deliver`'s `finally` has taken it out of `send.loops`.
        ending = (
            []
            if reviving
            else [
                send
                for send in self._sends.values()
                if any(not loop.done() for loop in send.loops)
            ]
        )
        loops = (
            []
            if reviving
            else [loop for send in self._sends.values() for loop in send.loops]
        )
        mine = [t for t in tasks + loops if t is not current]
        for task in mine:
            if not task.done():
                task.cancel()
        if mine:
            await asyncio.gather(*mine, return_exceptions=True)
        if not reviving:
            for send in self._sends.values():
                self._disarm_watchdog(send)
            self._sends.clear()
            self._corr_to_task.clear()
            self._pending.clear()  # artifact texts for tasks that never completed
            for send in ending:
                self._end_send(send)
        self._connected = False
        self._outbound = None

    @property
    def _ladder_over(self) -> bool:
        """Whether a send's retry ladder is to stop with this mesh.

        ``_closing`` is set by *every* teardown, and that is exactly what a
        ladder must not read: a teardown that is the first half of a rebuild
        (`disconnect`'s ``reviving``) leaves the connection down for a second or
        two and the ladder has rungs left, so stopping there is the silent loss
        this property exists to tell apart from the real one.  An abandoned mesh
        — shutdown, a deliberate departure, a connect that failed — is the only
        one where the ladder is over.
        """
        return self._closing and not self._reviving

    def _end_send(self, send: _OutboundSend) -> None:
        """Tell the conversation that *send*'s ladder ended with the mesh.

        `UNREACHABLE` and not one of the three peer verdicts, because no peer
        verdict arrived: this is the requester's failure, and rendering it as an
        answer is the confident negative `slife2.libs.turn.loop` would act on
        instead of re-sending (SDD Appendix C).

        **An acknowledged send is told as one.**  `delivered` says a reply
        arrived — the peer has the request — so the notice says that and says
        not to send it again; the old words ("not known whether the peer
        received it… send it again") invited a second copy of work the peer was
        already doing.  The *outcome* stays `UNREACHABLE` because the result
        will not arrive: the teardown drops the routes a terminal would use.

        **The record is left alone, and that is `_deliver`'s rule rather than an
        omission.**  No terminal arrived, so the peer's real ending is unknown,
        and a row marked `failed` would be a verdict this process has no
        business giving (SDD Appendix C).
        """
        if send.delivered:
            result = (
                "the A2A mesh went down after the peer acknowledged this, so the "
                "peer has it and may still be working on it — but its result "
                "cannot arrive here. Do not send it again."
            )
        else:
            result = (
                "the A2A mesh went down while this was still being sent, so it "
                "is not known whether the peer received it. Send it again if it "
                "still matters."
            )
        self.on_task_completion(
            send.task_id,
            result,
            UNREACHABLE,
            send.agent,
            "task" if send.record else "message",
            send.delivered,
        )

    async def _run_responder(self) -> None:
        """The SDK responder: own connection, presence, inbound lifecycle.

        run() ends when the connection drops (the SDK has no reconnect) — loop
        until shutdown so a broker hiccup re-advertises presence + requests.
        """
        while not self._closing:
            try:
                await self._responder.run()
            except asyncio.CancelledError:
                raise
            # The SDK's `run()` ends however the connection ends — a broker
            # restart, a network blip, a protocol error — and it has no
            # reconnect of its own, so every one of them is this loop's to
            # answer.  Narrowing it would mean listing the MQTT library's
            # exception classes here, and a class it grows tomorrow would take
            # the responder down for the life of the process.
            except Exception as e:  # noqa: BLE001 - see above
                if self._closing:
                    break
                logger.warning(
                    "a2a_responder_disconnected err=%s retry=%.1fs",
                    e,
                    _T.timeouts.pacing.mesh_retry_delay,
                )
                try:
                    await asyncio.sleep(_T.timeouts.pacing.mesh_retry_delay)
                except asyncio.CancelledError:
                    raise

    async def _run_outbound(self) -> None:
        """Persistent outbound client: sends, reply listening, discovery.

        Subscribes discovery, our reply sessions and the event topics; reconnects
        on drop until shutdown.  Publishes requests and events — the responder
        owns presence.

        **Only the MQTT library's own errors are read as a dropped connection.**
        ``AttributeError`` and ``ValueError`` are exactly what a bug in
        ``_handle_reply``/``_handle_event`` raises, so catching them here would
        reconnect the client for ever over a handler that returned the wrong
        shape, clear the roster on every reconnect, and say nothing anywhere.  A
        dropped connection is the library's to declare; everything else reaches
        the clause that logs it.
        """
        kwargs = self._session_cfg.client_kwargs(
            identifier=(
                f"{self._topics.org}/{self._topics.unit}/{self.agent_name}-out"
            ),
            # **The CONNACK wait has a bound, as it does on the probe.**  A
            # broker that accepts TCP and never answers would otherwise block
            # this reconnect loop for ever, so the member never resubscribes
            # its request/reply/event topics and cannot heal on its own.
            timeout=_T.timeouts.deliver.mqtt_connect,
        )
        while not self._closing:
            try:
                async with aiomqtt.Client(**kwargs) as client:
                    await client.subscribe(
                        self._topics.discovery_wildcard(),
                        qos=1,
                    )
                    await client.subscribe(
                        self._topics.reply(self.agent_name, "+"),
                        qos=1,
                    )
                    # **No Local, so a member's own event is not delivered
                    # back to it.**  This client is both the publisher of our
                    # events and the subscriber of the topics they land on, and
                    # MQTT v5 otherwise forwards a client its own publications.
                    # The option is the broker's promise not to, which is the
                    # layer that can keep it: the event never crosses the wire
                    # into a handler, a queue, a channel or a turn.  The
                    # payload's `sender` check in `_handle_event` stays as the
                    # receiver's own guard: it is what refuses an event that
                    # *names* us without this client having published it —
                    # somebody else's claim about who spoke, which No Local
                    # cannot see.
                    #
                    # **Two exact topics, not a wildcard.**  `broadcast` is
                    # everyone's; `member:<our name>` is ours alone.  A group
                    # event is published to one recipient's member topic, so a
                    # non-member never receives it — a wildcard would deliver
                    # every group's traffic to every member of the namespace.
                    # Nothing else publishes an event id in this build.
                    #
                    # The other two subscriptions are deliberately not No Local:
                    # the card `_responder_ready` waits for is published by the
                    # *responder's* connection, a different client id, and
                    # replies come from a peer.
                    await client.subscribe(
                        self._topics.event("broadcast"),
                        options=SubscribeOptions(qos=1, noLocal=True),
                    )
                    await client.subscribe(
                        self._topics.event(f"member:{self.agent_name}"),
                        options=SubscribeOptions(qos=1, noLocal=True),
                    )
                    self._outbound = client
                    self._connected = True
                    self._ready.set()
                    # **A fresh subscription, so the roster is read fresh.**  The
                    # broker re-sends every retained card on subscribe, and each
                    # one is news to whoever is listening *now* — a window that
                    # has just opened wants to be told who is already here, not
                    # to be told the delta against a window that has since
                    # closed, and a peer that was cached by the previous
                    # membership would otherwise be silently unchanged.  It is
                    # also what a reconnect needs: the connection is new, and
                    # everything re-delivered on it is a fact this client has to
                    # read again.  `_handle_discovery` still refuses to announce
                    # a *cold offline* card, so this cannot resurrect a peer that
                    # is gone (`prev is None and offline`).
                    self._peers.clear()
                    logger.info(
                        "a2a_outbound_connected id=%s broker=%s",
                        kwargs["identifier"],
                        self.broker_address,
                    )
                    try:
                        async for msg in client.messages:
                            await self._handle_message(msg)
                            if self._collision:
                                # A twin announced our name while we were live.
                                # Leave rather than fight it for the client id
                                # — reconnecting would take its session over and
                                # the two of us would trade the name forever.
                                break
                    except asyncio.CancelledError:
                        raise
                    except aiomqtt.MqttError:
                        pass  # connection dropped → reconnect below
                    except Exception:  # noqa: BLE001 - a handler bug must not be read as a disconnect, and naming the handlers' exceptions would be naming every one a future handler might raise
                        # A handler or parse bug — an AttributeError off a body
                        # whose shape changed, a ValueError off a value nothing
                        # checked — is logged with its traceback rather than
                        # swallowed as a drop, so the reconnect below is not the
                        # only trace it leaves.
                        logger.exception("a2a_outbound_loop_error")
            except asyncio.CancelledError:
                raise
            # Same as the responder's: a dropped connection is reconnected
            # however it dropped.
            except Exception as e:  # noqa: BLE001 - see above
                if self._closing:
                    break
                logger.debug(
                    "a2a_outbound_disconnected err=%s retry=%.1fs",
                    e,
                    _T.timeouts.pacing.mesh_retry_delay,
                )
            finally:
                self._connected = False
                self._outbound = None
            if self._collision:
                await self.disconnect()  # also takes the responder down
                return
            if not self._closing:
                try:
                    await asyncio.sleep(_T.timeouts.pacing.mesh_retry_delay)
                except asyncio.CancelledError:
                    raise

    # ── Inbound routing ─────────────────────────────────────────────────

    async def _handle_message(self, msg) -> None:
        """Route one inbound message, awaiting what has to leave the loop.

        A group message's files are decoded and fsynced on their own thread
        (`on_group_message`), so this is a coroutine: the reader yields while
        the bytes land instead of holding the loop every reply and artifact on
        it also runs on (SDD §9.2, rule 23).
        """
        try:
            category = msg.topic.value.split("/")[2]
        except IndexError:
            return
        if category == "discovery":
            self._handle_discovery(msg)
        elif category == "reply":
            self._handle_reply(msg)
        elif category == "event":
            await self._handle_event(msg)

    async def _handle_event(self, msg) -> None:
        """One fire-and-forget event: a broadcast, or group traffic to us.

        **The topic's final segment is the address.**  ``broadcast`` is
        everyone's; ``member:<our name>`` is ours alone, and that is where
        group traffic is published.  The payload's ``kind`` then says whether
        a directed event is a group message or a control.  The full shape is
        the plugin's to validate (``groups.parse_event``); this only refuses
        what must never reach a callback.

        The sender check is not an echo filter — No Local keeps our own
        publications off this subscription (`_run_outbound`) — but the
        receiver's guard against somebody else naming us as the sender.
        """
        data = _decode_payload(msg)
        if not isinstance(data, dict):
            return
        sender = data.get("sender", "")
        if not isinstance(sender, str) or not sender or sender == self.agent_name:
            return
        try:
            tail = msg.topic.value.rsplit("/", 1)[-1]
        except (AttributeError, IndexError):
            return
        if tail == "broadcast":
            text = data.get("text", "")
            if isinstance(text, str) and text:
                self.on_broadcast_event(sender, text)
            return
        if tail != f"member:{self.agent_name}":
            return
        kind = data.get("kind")
        if kind == groups.GROUP_MESSAGE:
            text = data.get("text")
            parts = data.get("parts")
            if (isinstance(text, str) and text) or (isinstance(parts, list) and parts):
                await self.on_group_message(data)
        elif kind in groups.GROUP_KINDS:
            self.on_group_control(data)

    def _handle_discovery(self, msg) -> None:
        topic = msg.topic.value
        try:
            agent_id = topic.rsplit("/", 1)[1]
        except IndexError:
            return
        if agent_id == self.agent_name:
            # A card on OUR OWN topic: either our own (the SDK responder
            # publishes it AFTER subscribing its request topic, so an ONLINE
            # sighting of it is the deterministic "inbound subscription live"
            # signal connect() gates on) or a second instance holding our
            # name.  Never cached/announced as a peer either way.
            claim = self._foreign_claim(msg)
            if claim is not None:
                self._note_collision(claim)
                return
            # Only a real card announces: a deleted one (empty payload) is how
            # a publisher retires its card, and its absent status property
            # would otherwise read as "online" — arming the readiness gate on
            # the absence of a card.
            if msg.payload and _presence_status(msg.properties)[0] == "online":
                self._responder_ready.set()
            return
        if not msg.payload:
            # An EMPTY retained publish is how a publisher retires its card
            # (MQTT has no "card removed" event, so the deletion arrives as an
            # ordinary message).  It carries no `a2a-status` property, and the
            # absent-property default is "online" — so without this the
            # deletion would RESURRECT the peer it just retired.  Dropping the
            # card means dropping the peer: a session that watched one vanish
            # must not keep it in the roster.
            prev = self._peers.pop(agent_id, None)
            if prev is not None and prev.status == "online":
                self.on_agent_change(
                    AgentCard(agent_name=AgentName(agent_id), status="offline"),
                    "offline",
                )
            logger.debug("a2a_presence_card_deleted agent=%s", agent_id)
            return
        data = _decode_payload(msg)
        description = str((data or {}).get("description") or "")
        staffing = _card_staffing(data)
        post = _card_post(data)
        profile = _card_profile(data)
        status, assumed = _presence_status(msg.properties)
        prev = self._peers.get(agent_id)
        # **A card refresh is not a presence transition.**  The description,
        # staffing and post can change while the status does not (a charter
        # edit, a window handing the same name to a headless instance, a new
        # run taking another post); the cache takes them, but a line saying
        # "online" again would be a heartbeat dressed as news.
        changed = (
            prev is None or prev.status != status or prev.presence_assumed != assumed
        )
        # **A post change is shared news even when presence is not.**  Who
        # holds which role is the domain's fact — an approval names a post and
        # this is where a peer learns which agent now answers to it — so the
        # line is drawn beside a presence transition, not instead of one.
        post_changed = prev is not None and (
            prev.post != post or prev.profile != profile
        )
        self._peers[agent_id] = _PresencePeer(
            agent_id, status, assumed, description, staffing, post, profile
        )
        # **The roster is written on every card, not only transitions.**  A
        # cold retained offline card is cached and never announced, but it is
        # still a post somebody holds (or held); the prompt's staffing
        # sentence reads the cache, so the file follows the cache.
        self.on_roster()
        if post_changed:
            # **A clock-off leaves the organization's own card without a
            # profile**, because the extensions are one binding: `post` and
            # `profile` are gone together.  The change is still news to the
            # organization the agent *was* in, so the event carries that
            # profile while the card (the fact) carries none.  Without it the
            # member filter in `on_agent_change` reads the leave as another
            # organization's business and drops it.
            event_profile = profile or (prev.profile if prev is not None else "")
            self.on_agent_change(
                AgentCard(
                    agent_name=AgentName(agent_id),
                    status=status,
                    presence_assumed=assumed,
                    description=description,
                    staffing=staffing,
                    post=post,
                    profile=event_profile,
                ),
                "post",
            )
        if not changed:
            return
        if prev is None and status == "offline":
            # A cold retained offline card — the peer was already gone BEFORE
            # we subscribed (mosquitto re-sends every retained card on
            # subscribe) — is not a transition: cache it so the roster knows,
            # but don't announce a fake "went offline" (dead cards from past
            # sessions would otherwise fire endless ✗ offline lines).  The
            # peer's first ONLINE card IS a transition and will announce.
            logger.debug("a2a_presence_cold_offline agent=%s", agent_id)
            return
        event = "online" if status == "online" else "offline"
        self.on_agent_change(
            AgentCard(
                agent_name=AgentName(agent_id),
                status=status,
                presence_assumed=assumed,
                description=description,
                staffing=staffing,
                post=post,
            ),
            event,
        )

    def _handle_reply(self, msg) -> None:
        corr = get_correlation_data(msg)
        if not corr:
            return
        route = self._corr_to_task.get(corr)
        if route is None:
            # A reply for an unknown/expired send — nothing to route.
            logger.debug("a2a_reply_unknown_corr corr=%s", corr)
            return
        task_id, round_no = route.task_id, route.round
        send = self._sends.get(task_id)
        if send is not None and send.round != round_no:
            # A late reply from an interrupted round; the continuation that
            # replaced it owns the task now.  Drop only this route.
            self._corr_to_task.pop(corr, None)
            logger.debug("a2a_reply_stale_round task=%s round=%s", task_id, round_no)
            return
        data = _decode_payload(msg)
        if data is None:
            return
        try:
            kind, content = classify_reply(data)
        except (AttributeError, TypeError, ValueError):
            # **The SDK's classifier reads shapes, not JSON types.**  A
            # `result` that is a list, a `statusUpdate` that is a number, an
            # `error` that is a string — each is `.get` on a non-dict, and the
            # raise would escape to `_run_outbound`, whose loop leaves the
            # client on any handler exception: one malformed reply would cost
            # a live connection, the roster and a resubscribe.  A reply this
            # build cannot read is the unclassified path below — the task's
            # ending, not the transport's (SDD Appendix C: a value that cannot
            # be read is not read as success).
            kind, content = "", ""
        if send is not None:
            # **A reply arrived, but "arrived" is not "classified".**  Setting
            # `delivered` before `classify_reply` made an unreadable answer
            # indistinguishable from an acknowledged one: the ladder stopped,
            # nothing was settled, and `task_list` reported the task `pending`
            # for ever.  `delivered` still stops the ladder — republishing would
            # ask again for work that was answered — and the unreadable answer
            # becomes the task's ending, which is the one fact this process can
            # state about it (SDD Appendix C: a value that cannot be read is not
            # read as success).
            send.delivered = True
            send.updated = time.monotonic()
        if not kind:
            logger.warning(
                "a2a_reply_unclassified task=%s peer=%s payload=%r",
                task_id,
                send.agent if send is not None else "?",
                data,
            )
            self._settle_terminal(
                send,
                task_id,
                FAILED,
                "the peer answered with a reply this build cannot read",
                route,
            )
            self._forget_send(task_id)
            return

        # **Files are read from the raw shape, not the classifier.**  The
        # SDK's text rendering turns a raw part into `[binary: name]`; this
        # side stores the bytes and names their path, so the parts are taken
        # here and the text parts are joined without them.
        incoming = wire.reply_files(data)
        reply = wire.reply_text(data)

        # A direct Message reply is a valid answer to a SendMessage in core
        # A2A.  `classify_reply` reports it as REPLY_TEXT, the same word a
        # working status update gets, so the raw shape is what tells them apart.
        result_obj = data.get("result") if isinstance(data, dict) else None
        if isinstance(result_obj, dict) and isinstance(result_obj.get("message"), dict):
            received = self.received_files(task_id, incoming)
            text = wire.with_files(
                reply or ("" if received else str(content)),
                received,
            )
            self._settle_direct_message(send, task_id, text, route)
            self._forget_send(task_id)
            return

        # A correlated reply is progress: the profile asks for one GetTask if
        # the stream then stalls past `stream_idle`.  Every reply re-arms the
        # one-shot watchdog, so a live keepalive never trips it.
        if send is not None:
            self._arm_watchdog(send, task_id, round_no)

        if kind in (REPLY_SUBMITTED, REPLY_TEXT):
            return
        key = (task_id, round_no)
        if kind == REPLY_ARTIFACT:
            # The final artifact precedes the terminal status event; hold its
            # text and what it stored so the terminal (which carries no message)
            # has a result.  `reply_text` skips file parts, so the artifact's
            # text is not polluted by `[binary: …]` placeholders; when there are
            # files, an empty text stays empty and the file block is the result.
            received = self.received_files(task_id, incoming)
            self._pending[key] = _HeldReply(
                reply or ("" if received else content), tuple(received)
            )
            return
        if kind not in TERMINAL_KINDS:
            return
        received = self.received_files(task_id, incoming)
        held = self._pending.pop(key, None)
        if isinstance(held, _HeldReply):
            result = held.text
            files = list(held.files) + received
            if not result and not files:
                result = content
        else:
            result = content
            files = received
        # **The wire's own ending, carried through as one word.**  A failure
        # must not collapse into "completed"; an interrupted task must not
        # collapse into "failed".
        state = _reply_state(data)
        if kind == REPLY_ERROR:
            result = _error_summary(data, result)
        result = wire.with_files(result, files)
        if state in (INPUT_REQUIRED, AUTH_REQUIRED):
            self._interrupted(send, task_id, round_no, state, result, route)
            return
        self._settle_terminal(send, task_id, state, result, route)
        # Terminal reply → the send is finished; drop its delivery tracking and
        # every routing entry for every round of this task.
        self._forget_send(task_id)

    def _answer_target(
        self,
        send: _OutboundSend | None,
        record: Any,
        route: _Route | None,
    ) -> tuple[str, str] | None:
        """Whose answer one reply is, and which kind of line it wears.

        **Three caches, one order.**  The send knows the peer; a pruned send
        leaves the store's record; both pruned leaves the correlation route,
        which carries the peer and kind for exactly this case.  The three
        settle paths each wrote the order out — and `_interrupted` had drifted,
        hardcoding `"task"` where the route says `"message"`, so a bare message
        that paused was reported as a task line.
        """
        if send is not None:
            return send.agent, "message" if not send.record else "task"
        if record is not None:
            return record.agent_name, "task"
        if route is not None and route.agent:
            return route.agent, route.kind
        return None

    def _settle_direct_message(
        self,
        send: _OutboundSend | None,
        task_id: str,
        text: str,
        route: _Route | None = None,
    ) -> None:
        """A standalone Message settled a send that expected a task."""
        self._disarm_watchdog(send)
        record = get_store().get(task_id)
        if record is not None:
            if record.status in TERMINAL_STATUSES:
                # The conversation already has a verdict for this task; a late
                # message would contradict the one it was told.
                logger.info(
                    "a2a_message_after_terminal task=%s status=%s",
                    task_id,
                    record.status,
                )
                return
            get_store().record_result(task_id)
        target = self._answer_target(send, record, route)
        if target is not None:
            agent, kind = target
            if send is None and record is None:
                logger.warning(
                    "a2a_message_without_send_or_record task=%s peer=%s",
                    task_id,
                    agent,
                )
            self.on_task_completion(task_id, text, COMPLETED, agent, kind)

    def _settle_terminal(
        self,
        send: _OutboundSend | None,
        task_id: str,
        state: str,
        result: str,
        route: _Route | None = None,
    ) -> None:
        self._disarm_watchdog(send)
        record = get_store().get(task_id)
        if record is not None and record.status in TERMINAL_STATUSES:
            # **A terminal reply that arrives after a terminal is not news.**
            # A local cancel is recorded before the peer's in-flight answer
            # lands; the tool already told the model "cancelled", so pushing
            # "the peer completed it" would contradict the answer it has.  The
            # store's refusal to flip the row and the callback are one rule.
            logger.info(
                "a2a_terminal_after_terminal task=%s recorded=%s arrived=%s",
                task_id,
                record.status,
                state,
            )
            return
        if record is not None:
            if state == CANCELLED:
                get_store().record_cancel(task_id)
            elif state == COMPLETED:
                get_store().record_result(task_id)
            elif state == REJECTED:
                get_store().record_reject(task_id)
            else:
                get_store().record_error(task_id)
        target = self._answer_target(send, record, route)
        if target is None:
            logger.warning("a2a_reply_without_record task=%s", task_id)
            return
        agent, kind = target
        if send is None and record is None:
            # **Both caches pruned, and the route outlived them.**  The agent and
            # kind ride the correlation for exactly this: the conversation still
            # gets the line, addressed by what the route kept.
            logger.warning(
                "a2a_reply_without_send_or_record task=%s peer=%s", task_id, agent
            )
        self.on_task_completion(task_id, result, state, agent, kind)

    def _interrupted(
        self,
        send: _OutboundSend | None,
        task_id: str,
        round_no: int,
        state: str,
        question: str,
        route: _Route | None = None,
    ) -> None:
        """The peer paused the task: keep the send, drop the round's routes."""
        self._disarm_watchdog(send)
        record = get_store().get(task_id)
        if record is not None and record.status in TERMINAL_STATUSES:
            # The same rule as a terminal: a pause arriving after the caller was
            # told the task ended must not be pushed as "paused".
            logger.info(
                "a2a_interrupt_after_terminal task=%s status=%s",
                task_id,
                record.status,
            )
            return
        get_store().record_interrupt(task_id)
        if send is not None:
            send.interrupt = state
            send.question = question
            send.updated = time.monotonic()
            agent = send.agent
            self._forget_round(task_id, round_no)
        else:
            record = get_store().get(task_id)
            target = self._answer_target(None, record, route)
            # **A pause is a task state**, whatever the answered message was:
            # the line says the task was paused, and the route's kind is the
            # only name left when both caches are gone.
            agent = target[0] if target is not None else "the peer"
        self.on_task_completion(task_id, question, state, agent, "task")

    def _forget_round(self, task_id: str, round_no: int) -> None:
        """Drop one round's routes; the send and its context stay."""
        for c in [
            c
            for c, route in self._corr_to_task.items()
            if route.task_id == task_id and route.round == round_no
        ]:
            self._corr_to_task.pop(c, None)
        self._pending.pop((task_id, round_no), None)

    def _forget_rounds_before(self, task_id: str, round_no: int) -> None:
        for c in [
            c
            for c, route in self._corr_to_task.items()
            if route.task_id == task_id and route.round < round_no
        ]:
            self._corr_to_task.pop(c, None)
        for key in [
            k for k in list(self._pending) if k[0] == task_id and k[1] < round_no
        ]:
            self._pending.pop(key, None)

    def _arm_watchdog(self, send: _OutboundSend, task_id: str, round_no: int) -> None:
        """One GetTask if this round's stream stalls past `stream_idle`."""
        self._disarm_watchdog(send)
        send.watchdog = asyncio.create_task(self._stall_watch(send, task_id, round_no))

    def _disarm_watchdog(self, send: _OutboundSend | None) -> None:
        if send is not None and send.watchdog is not None:
            send.watchdog.cancel()
            send.watchdog = None

    async def _stall_watch(
        self, send: _OutboundSend, task_id: str, round_no: int
    ) -> None:
        try:
            await asyncio.sleep(_T.timeouts.deliver.stream_idle)
            if not send.delivered or send.interrupt or send.round != round_no:
                return
            await self._get_task(send, task_id, round_no)
        except asyncio.CancelledError:
            pass

    async def _get_task(self, send: _OutboundSend, task_id: str, round_no: int) -> None:
        """The profile's follow-up when a stream stalls: ask, do not re-send."""
        correlation = uuid.uuid4().hex
        self._corr_to_task[correlation] = _Route(
            task_id,
            round_no,
            send.agent,
            "message" if not send.record else "task",
        )
        props = make_properties(
            response_topic=self._topics.reply(self.agent_name, send.session),
            correlation_data=correlation,
        )
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": str(uuid.uuid4()),
                "method": "GetTask",
                "params": {"id": task_id},
            }
        )
        try:
            await self._publish_props(self._topics.request(send.agent), payload, props)
        except Exception:  # noqa: BLE001 - a stalled stream stays stalled; the next reply re-arms it
            self._corr_to_task.pop(correlation, None)
            return
        logger.info("a2a_get_task task=%s round=%s", task_id, round_no)

    def _forget_send(self, task_id: str) -> None:
        """Drop a send and every route published under it, every round.

        One ending, one cleanup: the terminal-reply path and the failed
        first-publish path both have to leave nothing behind, and the retries
        spread a task's routes over more than the primary correlation.
        """
        self._disarm_watchdog(self._sends.get(task_id))
        self._sends.pop(task_id, None)
        for c in [
            c for c, route in self._corr_to_task.items() if route.task_id == task_id
        ]:
            self._corr_to_task.pop(c, None)
        for key in [k for k in list(self._pending) if k[0] == task_id]:
            self._pending.pop(key, None)

    # ── Outbound operations (LLM-facing, via the plugin) ────────────────

    async def _publish_props(
        self,
        topic: str,
        payload: str,
        props,
        *,
        qos: int = 1,
    ) -> None:
        """Publish with MQTT v5 ResponseTopic + CorrelationData properties —
        required: the receiving ``validate_a2a_request`` rejects requests
        without them."""
        client = self._outbound
        if client is None or not self._connected:
            # `_NotConnected`, not a bare RuntimeError: the refusal happens
            # before the client is touched, which is what lets a caller drop
            # the correlation it registered for this attempt (`_publish_attempt`).
            raise _NotConnected("A2A mesh is not connected.")
        await client.publish(topic, payload, qos=qos, properties=props)

    async def _publish_attempt(self, send: _OutboundSend, corr: str) -> None:
        """One requester-profile attempt — fresh Correlation Data, same
        payload + session response topic."""
        # FIFOCache evicts the oldest routing entry past the cap (see
        # `__init__`) — a send whose reply may never come, or one already
        # evicted from the capped `_sends` cache, no longer grows the table.
        # The round rides the route: a late terminal from an interrupted round
        # must not settle the continuation that replaced it.
        self._corr_to_task[corr] = _Route(
            send.task_id,
            send.round,
            send.agent,
            "message" if not send.record else "task",
        )
        props = make_properties(
            response_topic=self._topics.reply(self.agent_name, send.session),
            correlation_data=corr,
        )
        # The profile's optional transport-level context visibility; the JSON
        # Message.contextId stays authoritative.
        if send.context_id:
            props.UserProperty = [("a2a-context-id", send.context_id)]
        try:
            await self._publish_props(
                self._topics.request(send.agent),
                send.payload,
                props,
            )
        except _NotConnected:
            # Nothing was handed to the client, so no peer can ever answer on
            # this correlation.  Left in the table it would be a dead route
            # that FIFO-evicts a live one — and a ladder retries every few
            # seconds while the link is down, so the dead routes accumulate.
            self._corr_to_task.pop(corr, None)
            raise

    async def _deliver(self, send: _OutboundSend, *, after_first: bool = False) -> None:
        """Requester retry profile for one outbound task.

        Re-publish the same payload (same Task.id + context_id) with a fresh
        Correlation Data until a first reply arrives or the attempts are
        exhausted.  A peer that already received (and deduped) the request
        answers a retry with a ``working`` replay — which counts as the first
        reply, confirming delivery while the task keeps running.

        **Exhaustion is told to the conversation, not just to the log.**  A
        warning here left the send dead and the conversation waiting for an
        arrival ``peer_agent_send_message`` had promised it ("The result will arrive in
        this conversation"), with the task row ``pending`` for ever.  So the
        ladder's last word takes the same callback a terminal reply does
        (:attr:`on_task_completion`) with the failure's own words, and the
        envelope is told it is a failure so it is not rendered as an answer.
        The store record is deliberately left alone: no reply arrived, so the
        peer's real ending is unknown, and marking the row `failed` would be a
        verdict this process has no business giving (SDD Appendix C).  Left
        `pending`, a late terminal still routes — the ``finally`` below keeps
        every correlation for exactly that — and records the true outcome.

        **A publish that never left is still an attempt.**  The profile's
        retry-eligible conditions include "publish not accepted by the client
        or broker path", counted until ``max_attempts``.  ``_publish_props``
        raises exactly that way whenever the outbound client is mid-reconnect
        (``_run_outbound`` clears ``_connected`` in its ``finally``).  A
        publish that landed but brought no first reply is a failed attempt of
        the same kind: both earn the next step of `pacing.requester_retry`, and
        neither resets the run — the success the ladder waits for is the reply,
        which ends it.  A mesh that is only being rebuilt is not a new ladder:
        the teardown `connect` makes is reviving, and the send rides over it.

        **A cancellation ends the ladder**, and that is the caller's act rather
        than a reply: `cancel_task` sets `send.cancelled` and stops the loops
        (see its docstring for why), so a rung already asleep here wakes to a
        send that is no longer being delivered.  It does not touch `delivered`:
        "a reply arrived" and "the caller withdrew it" are different facts, and
        the row says the second one.

        **The ladder waits for the first publish.**  ``after_first`` is how
        `send_message` starts it: its task is created before the send's own
        publish so that a teardown can see the send (``send.loops``), but no
        rung may overtake that attempt — aiomqtt's publish has no timeout of its
        own, so the first publish can outlast the reply window, and a retry that
        landed while it was still in flight would run work `send_message` was
        about to report as never sent.  ``send.first_landed`` is set only when
        that publish returns.  A direct caller has no first publish of its own
        to wait for, which is the default.
        """
        try:
            try:
                if after_first:
                    await send.first_landed.wait()
                await asyncio.sleep(_T.timeouts.deliver.reply_first)
            except asyncio.CancelledError:
                raise
            retry = _T.Backoff(_T.timeouts.pacing.requester_retry)
            while not (self._ladder_over or send.delivered or send.cancelled):
                if send.attempts >= _MAX_ATTEMPTS:
                    if send.prev_interrupt[0]:
                        # A continuation that never landed leaves the task
                        # where it was: paused, with its question, so the model
                        # can try again instead of losing it.
                        send.interrupt, send.question = send.prev_interrupt
                        send.prev_interrupt = ("", "")
                        get_store().record_interrupt(send.task_id)
                    logger.warning(
                        "a2a_delivery_exhausted task=%s peer=%s attempts=%d",
                        send.task_id,
                        send.agent,
                        send.attempts,
                    )
                    self.on_task_completion(
                        send.task_id,
                        f"it was sent {send.attempts} times over the requester "
                        f"retry ladder and never acknowledged. Send it again if "
                        f"it still matters.",
                        # The one outcome no reply can produce: nobody answered
                        # at all, so this is the *requester's* failure and the
                        # reader is told it that way rather than as a peer's.
                        UNREACHABLE,
                        send.agent,
                        "task" if send.record else "message",
                    )
                    return
                await asyncio.sleep(retry.failed())
                if self._ladder_over or send.delivered or send.cancelled:
                    return
                try:
                    await self._publish_attempt(send, uuid.uuid4().hex)
                except Exception as e:  # noqa: BLE001 - a failed publish is retried, not raised: every client error means the same thing here, and the attempt is still spent
                    # The profile counts a publish the client or broker did
                    # not accept as a retry-eligible attempt.
                    send.attempts += 1
                    logger.warning(
                        "a2a_delivery_retry_failed task=%s attempt=%d err=%s",
                        send.task_id,
                        send.attempts,
                        e,
                    )
                    continue  # the link may be back before the next attempt
                send.attempts += 1
                logger.info(
                    "a2a_delivery_retry task=%s attempt=%d",
                    send.task_id,
                    send.attempts,
                )
                try:
                    await asyncio.sleep(_T.timeouts.deliver.reply_first)
                except asyncio.CancelledError:
                    raise
        except asyncio.CancelledError:
            raise
        finally:
            # Routing entries are deliberately LEFT in place here.  The peer
            # answers each retry on the correlation it first saw — usually a
            # retry correlation, not the primary one — so the terminal reply
            # must still route after `delivered` flips.  Dropping retry
            # correlations on `delivered` would lose the result
            # (a2a_reply_unknown_corr).  The map stays bounded by
            # _MAX_CORR_ENTRIES, and every entry for a task is removed together
            # when its terminal reply routes (:meth:`_handle_reply`).
            # Bookkeeping must also survive GC of an unawaited coroutine when
            # the loop is already closed: asyncio.current_task() then raises
            # RuntimeError ("no running event loop"), which would turn the
            # GeneratorExit into an unraisable-exception warning.
            try:
                task = asyncio.current_task()
            except RuntimeError:
                task = None
            if task is not None:
                send.loops.discard(task)

    async def send_message(
        self,
        agent: str,
        message: str,
        *,
        message_type: str = "task_request",
        task_id: str = "",
        variables: Mapping[str, str] | None = None,
        files: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Standard ``SendMessage`` — returns the task_id immediately.

        ``message_type`` rides the request's ``metadata.variables`` so a peer
        can classify the message: only ``"task_request"`` creates a task
        (recorded + result pushed); ``"message"`` is a bare conversation (not
        recorded, replies pushed as messages).  A completion is the reply to a
        task, not a message of its own.  Delivery follows the
        requester retry profile; the result is pushed back later
        (:meth:`_handle_reply` terminal → :attr:`on_task_completion`).

        **`task_id` and `variables` are the approval path's two additions.**
        An approval request registers its waiter before it publishes, so the
        id has to be known before the send; the extra variables classify the
        task as an approval and carry its class and call id.  A caller that
        supplies neither gets exactly the send this method always made.
        """
        task_id = task_id or str(uuid.uuid4())
        session = uuid.uuid4().hex[:12]
        context_id = str(uuid.uuid4())
        merged = {"message_type": message_type}
        if variables:
            merged.update(variables)
        request = A2ARequest(
            text=message,
            request_id=task_id,
            task_id=task_id,
            context_id=context_id,
            sender=self.agent_name,
            variables=merged,
        )
        record = message_type == "task_request"
        if record:
            get_store().record_send(task_id, agent)
        send = _OutboundSend(
            task_id,
            agent,
            session,
            _with_file_parts(request.to_json(), files or ()),
            record=record,
            context_id=context_id,
        )
        self._sends[task_id] = send  # FIFOCache evicts the oldest past the cap
        await self._begin_send(send)
        return task_id

    async def continue_task(
        self,
        agent: str,
        task_id: str,
        message: str,
        *,
        files: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Resume an interrupted task with the same Task.id and context_id.

        The profile's continuation is a new ``SendMessage``: same task and
        context, a fresh ``messageId`` and ``Correlation Data``.  The send's
        round advances, so a late reply from the interrupted round is dropped
        instead of settling this one.
        """
        send = self._sends.get(task_id)
        if send is None:
            return (
                f"Error: unknown task_id {task_id!r} — no send with that id "
                f"is open in this process."
            )
        if send.agent != agent:
            return f"Error: task_id {task_id!r} is with {send.agent!r}, not {agent!r}."
        record = get_store().get(task_id)
        if not send.interrupt or (record is not None and record.status != INTERRUPTED):
            return (
                f"Error: task_id {task_id!r} is not interrupted — only a task "
                f"the peer paused can be continued."
            )
        restore = (send.interrupt, send.question)
        self._disarm_watchdog(send)
        # End the previous round's ladder before resetting the shared send.  A
        # ladder still asleep in its reply window would wake to the reset
        # `delivered=False` and retry alongside the new one, spending one shared
        # attempt budget and reporting exhaustion twice for a single send.
        prior = [loop for loop in send.loops if not loop.done()]
        for loop in prior:
            loop.cancel()
        if prior:
            await asyncio.gather(*prior, return_exceptions=True)
        send.round += 1
        send.prev_interrupt = restore
        send.interrupt = ""
        send.question = ""
        send.attempts = 1
        send.delivered = False
        send.first_landed = asyncio.Event()
        send.updated = time.monotonic()
        request = A2ARequest(
            text=message,
            request_id=str(uuid.uuid4()),
            task_id=task_id,
            context_id=send.context_id,
            sender=self.agent_name,
            variables={"message_type": "task_input"},
        )
        send.payload = _with_file_parts(request.to_json(), files or ())
        self._forget_rounds_before(task_id, send.round)
        get_store().record_resume(task_id)
        await self._begin_send(send, restore=restore)
        return "ok"

    async def _begin_send(
        self,
        send: _OutboundSend,
        *,
        restore: tuple[str, str] | None = None,
    ) -> None:
        """First publish + ladder registration, shared by send and continue.

        **The ladder exists, and is registered, before the first publish.**
        `disconnect` ends the sends it can see on a ladder (`send.loops`): a
        send created only after this await is invisible to a teardown that
        lands during it.  The ladder cannot publish ahead of this attempt:
        `_deliver` waits on `send.first_landed`, which is set only below.

        ``restore`` is a continuation's previous interrupted state: a first
        publish that fails puts the task back there instead of forgetting it,
        so the model can try again rather than losing the task.
        """
        loop = asyncio.create_task(self._deliver(send, after_first=True))
        send.loops.add(loop)
        correlation = uuid.uuid4().hex
        try:
            await self._publish_attempt(send, correlation)
        except asyncio.CancelledError:
            # **The caller was cancelled, not told "not sent".**  The publish
            # may have landed, so its route is kept: a late reply still records
            # the true outcome.
            loop.cancel()
            raise
        except _NotConnected:
            # `_publish_attempt` popped the correlation: the client was never
            # touched, so no peer can answer on it and the send is forgotten.
            loop.cancel()
            if restore is not None:
                send.interrupt, send.question = restore
                send.delivered = False
                get_store().record_interrupt(send.task_id)
            else:
                self._forget_send(send.task_id)
                # The row is only ours to close while it is still open: a
                # terminal reply that landed during the publish has already
                # recorded the truth.
                current = get_store().get(send.task_id)
                if send.record and current is not None and current.status == PENDING:
                    get_store().record_error(send.task_id)
            raise
        except Exception as exc:  # noqa: BLE001 - ambiguous by construction
            # **A publish that raised after the client was touched is not
            # "never left".**  aiomqtt waits for the packet (and a qos=1
            # PUBACK), so a timeout or a client error there means the broker
            # may hold the request — and the ladder is safe to retry it under
            # the same task id, because the peer dedups one id.  So the send,
            # its route and the row stay; the ladder runs; the caller gets the
            # id and reports `unverified`, which is the async profile's own
            # answer.  What must not happen is forgetting the send and failing
            # the row while the peer may already be working.
            logger.warning(
                "a2a_first_publish_unverified task=%s peer=%s err=%s",
                send.task_id,
                send.agent,
                exc,
            )
            send.first_landed.set()
            return
        send.first_landed.set()

    async def _stop_ladder(self, send: _OutboundSend) -> None:
        """End a send's requester ladder, and wait for it to stop publishing.

        **`cancelled` first, then the cancel** — a rung that has already passed
        its sleep's wake check must find the flag before its publish, and a
        rung inside a publish is cancelled at the await.  The wait is what makes
        "no rung publishes after this returns" true for every rung that had not
        reached the client yet; one already handed to the client is the
        unavoidable remainder, which the withdrawal published next answers.

        The flag is not `delivered`: that word means a reply confirmed the send,
        and this one means the caller took it back.  `_deliver` reads both for
        the same reason — either ends the ladder — and `delivered` is left alone
        so the arrival bookkeeping still records what actually came back.
        """
        send.cancelled = True
        running = [loop for loop in send.loops if not loop.done()]
        for loop in running:
            loop.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)

    async def withdraw_sends_to(self, member: str) -> int:
        """End every send this mesh still has open with `member`.

        **A removed member cannot still be running a task.**  Removal is a
        forced cleanup (SDD §4.5.4): the work ends with the member, so its row
        must end too — `task_list` reports `pending` as "still running", and a
        row naming a member that no longer exists is a fact nobody can act on.
        A bare message has no row to record, but its ladder stops all the same.
        Nothing is published: the member's topic has no listener left, and the
        ledger this writes is this process's own.

        The ladder stops first, for `cancel_task`'s reason — a rung already
        asleep would otherwise publish the request after the member was gone.

        Returns:
            How many task rows were recorded as withdrawn.
        """
        withdrawn = 0
        for send in list(self._sends.values()):
            if send.agent != member:
                continue
            record = get_store().get(send.task_id)
            if record is not None and record.status in TERMINAL_STATUSES:
                continue
            await self._stop_ladder(send)
            if send.record:
                get_store().record_cancel(send.task_id)
                withdrawn += 1
        return withdrawn

    async def withdraw_inbound_from(self, member: str) -> int:
        """Settle every task this mesh still holds that `member` sent it.

        **The other direction of a removal.**  `withdraw_sends_to` ends the
        tasks the removed member was *sent* — rows in the senders' sessions.
        The ones it *sent* are rows here, in a surviving member's inbound
        table, and dropping the member's own session cannot reach them: its
        reply topic is gone, so no answer can ever be published, and a live
        round would hold a responder slot for the rest of the process.

        Each ends as `cancelled`, and its work is told through the responder's
        `on_cancel` hook — the same withdrawal message a cancel delivers,
        because from the receiver's side the task's sender no longer exists.

        Returns:
            How many inbound tasks were settled.
        """
        withdrawn = 0
        for task in list(self._inbound.pending()):
            if task.peer != member:
                continue
            if await self._responder.withdraw_inbound(task.task_id):
                withdrawn += 1
        return withdrawn

    async def cancel_task(self, agent: str, task_id: str) -> str:
        """Standard ``CancelTask``; returns the resulting status string.

        **The withdrawal is recorded here, not only published.**  A peer that
        finishes anyway — or answers the cancel with a failure — sends a
        terminal reply, and `_handle_reply` records it against this task: with
        the row left `pending`, the caller who was told "cancelled" would then
        be pushed "Peer X completed async task" about the very task they
        withdrew.  `TaskStore.record_result`/`record_error` are what refuse to
        contradict a withdrawal, and they can only do it if the row says so —
        recording it is what makes that guard reachable from this path at all.

        **And the requester ladder is stopped first** (`_stop_ladder`): a rung
        already scheduled would otherwise publish the same request after the
        cancellation and start work on a peer the caller has withdrawn it from.
        """
        record = get_store().get(task_id)
        if record is None:
            return "not_found"
        if record.status in _ENDED:
            return record.status
        send = self._sends.get(task_id)
        owner = send.agent if send is not None else record.agent_name
        if owner != agent:
            # **The task belongs to the peer it was sent to.**  Publishing a
            # withdrawal to a caller-supplied name without this check told the
            # wrong peer, recorded the row cancelled, and let the real peer run
            # on — the sibling `continue_task` refuses the same mistake.
            # **The record is the owner when the send is gone.**  The store is
            # process-wide and its rows outlive `_sends`: a non-reviving
            # teardown clears the sends, the FIFO cap evicts the oldest, and
            # another agent's mesh never held this send at all.  The row still
            # names the peer the task went to, so the guard reads it there.
            return f"Error: task_id {task_id!r} is with {owner!r}, not {agent!r}."
        # **The ladder stops before the withdrawal is published.**  A rung is
        # asleep between attempts; waking after the cancel, it would publish the
        # request again and start work on a peer that may just have been revived
        # — while this row says `cancelled`, so the peer's ending is discarded.
        # Stopping first is also why a failed withdrawal does not resume
        # retrying: the caller asked the task to stop, and a request this
        # process has already decided against is not one to repeat.
        if send is not None:
            await self._stop_ladder(send)
        session = uuid.uuid4().hex[:12]
        # A fresh correlation per request: the profile requires uniqueness
        # across concurrently in-flight requests on one reply topic, and the
        # original send may still be waiting on its own.
        correlation = uuid.uuid4().hex
        self._corr_to_task[correlation] = _Route(
            task_id,
            send.round if send is not None else 0,
            owner,
            # `cancel_task` only reaches a recorded task (`record` was read
            # above), and the recorded kind is a task.
            "task",
        )
        props = make_properties(
            response_topic=self._topics.reply(self.agent_name, session),
            correlation_data=correlation,
        )
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": task_id,
                "method": "CancelTask",
                "params": {"id": task_id},
            }
        )
        # **The withdrawal is published before the row says it happened.**  A
        # row written first would make a failed publish a task that every later
        # cancel answers "cancelled" without ever telling the peer — the caller
        # told work was withdrawn that was still running.  A reply that lands
        # during this await is recorded by `_handle_reply` first, and the re-read
        # below leaves that terminal status alone.
        try:
            await self._publish_props(self._topics.request(agent), payload, props)
        except Exception:
            self._corr_to_task.pop(correlation, None)
            raise
        current = get_store().get(task_id)
        if current is not None and current.status in _ENDED:
            return current.status
        get_store().record_cancel(task_id)
        if send is not None:
            send.interrupt = ""
            send.question = ""
            send.updated = time.monotonic()
        return "cancelled"

    async def broadcast(self, event: str) -> None:
        """Publish a fire-and-forget event (QoS 0) on the unit's event topic.

        Subscribers receive it as an inbound ``[PeerAgent:…]`` event without a
        task_id — no reply is expected.  **The sender is not one of them**: the
        event topic is subscribed with MQTT v5's No Local option
        (`_run_outbound`), so the broker does not forward this publication back
        to the client that made it.  The payload's ``sender`` is therefore the
        receiver's attribution, and `_handle_event` keeps it as a guard against
        an event naming us that somebody else published.
        """
        payload = json.dumps(
            {"sender": self.agent_name, "text": event},
            ensure_ascii=False,
        )
        await self._publish_plain(self._topics.event("broadcast"), payload, qos=0)

    async def group_fanout(
        self,
        recipients: Iterable[str],
        *,
        kind: str,
        group: str,
        owner: str,
        members: Sequence[str],
        gid: str,
        text: str = "",
        files: Sequence[Mapping[str, Any]] | None = None,
    ) -> int:
        """Publish one group event to each recipient — never to the sender.

        **One topic per recipient**, ``event("member:<name>")``, which is the
        subscription every member has and nobody else does.  That is what makes
        a group members-only without a per-group subscription: a non-member's
        broker session never matches the topic at all.

        **Every name is validated before the first publish.**  A bad name is a
        topic that cannot be published; discovering that halfway through a
        roster would leave a partial fan-out behind, which is the one shape a
        fire-and-forget fan-out must not have.  The sender is injected here
        rather than taken from the caller, so a member cannot forge ``from``.

        QoS 0 and no correlation: this is a conversation, not a task.  A member
        that is offline or whose outbound connection drops simply misses it,
        which the tool's description says.  Returns how many were published.
        """
        targets: list[str] = []
        seen: set[str] = set()
        for raw in recipients:
            if not isinstance(raw, str):
                raise groups.GroupError("a group member name must be a string.")
            if not raw or raw == self.agent_name or raw in seen:
                continue
            if not groups.valid_member_name(raw):
                raise groups.unaddressable(raw)
            seen.add(raw)
            targets.append(raw)
        payload: dict[str, Any] = {
            "sender": self.agent_name,
            "kind": kind,
            "group": group,
            "owner": owner,
            "gid": gid,
            "members": list(members),
            "text": text,
        }
        if files:
            # **An event id names the batch once for every recipient.**  A
            # group message has no task id, so without one each member would
            # invent a different directory for the same files; the sender
            # names it and all of them agree.
            payload["parts"] = [dict(one) for one in files]
            payload["event_id"] = uuid.uuid4().hex
        body = json.dumps(payload, ensure_ascii=False)
        for name in targets:
            await self._publish_plain(
                self._topics.event(f"member:{name}"),
                body,
                qos=0,
            )
        return len(targets)

    async def _publish_plain(
        self,
        topic: str,
        payload: str,
        *,
        qos: int = 0,
    ) -> None:
        """Publish without MQTT v5 request/response properties."""
        client = self._outbound
        if client is None or not self._connected:
            raise RuntimeError("A2A mesh is not connected.")
        await client.publish(topic, payload, qos=qos)

    def list_agents(self) -> list[AgentCard]:
        """Own card first, then each discovered peer (by name).  Pure cache
        read — never side-effects a connection (health-probe requirement)."""
        cards = [
            AgentCard(
                agent_name=AgentName(self.agent_name),
                status=self.status,
                description=str(self._card.get("description") or ""),
                staffing=_card_staffing(self._card),
                post=_card_post(self._card),
                profile=_card_profile(self._card),
            )
        ]
        for peer in sorted(self._peers.values(), key=lambda p: p.name):
            cards.append(
                AgentCard(
                    agent_name=AgentName(peer.name),
                    status=peer.status,
                    presence_assumed=peer.presence_assumed,
                    description=peer.description,
                    staffing=peer.staffing,
                    post=peer.post,
                    profile=peer.profile,
                )
            )
        return cards

    def refresh_card(
        self,
        *,
        description: str,
        staffing: str,
        post: str,
        post_profile: str = "",
    ) -> bool:
        """Update the card's post facts; True when anything changed.

        **The card is a payload, not a connection setting.**  A charter edit or
        a window handing the same name to a headless instance changes neither
        the broker nor the namespace, so the mesh is not rebuilt: the card the
        responder publishes on its next connect is updated here, and a live
        connection republishes it (`republish_card`).  `post` and its
        organization ride beside the description because they are what a peer
        resolves an approval name to and what scopes the staffing news.
        """
        before = (
            str(self._card.get("description") or ""),
            _card_staffing(self._card),
            _card_post(self._card),
            _card_profile(self._card),
        )
        caps = self._card.setdefault("capabilities", {})
        extensions = [
            ext
            for ext in caps.get("extensions") or []
            if not (
                isinstance(ext, dict)
                and (_STAFFING_EXT in ext or _POST_EXT in ext or _PROFILE_EXT in ext)
            )
        ]
        if staffing:
            extensions.append({_STAFFING_EXT: staffing})
        if post:
            extensions.append({_POST_EXT: post})
            if post_profile:
                extensions.append({_PROFILE_EXT: post_profile})
        self._card["description"] = description
        caps["extensions"] = extensions
        # The SDK responder holds this same dict; keeping its reference in step
        # is what makes a reconnect publish the new card.
        self._responder._card = self._card
        self.on_roster()
        return before != (description, staffing, post, post_profile)

    async def republish_card(self) -> None:
        """Publish the current card online, if this mesh is connected.

        The LWT was fixed at connect and cannot be rewritten, so a departing
        card may still carry the staffing of the moment it joined.  Presence —
        offline — is the authoritative fact; the card's staffing is a hint
        while the post is online.
        """
        if self._outbound is None or not self._connected:
            return
        props = Properties(PacketTypes.PUBLISH)
        props.UserProperty = [
            ("a2a-status", "online"),
            ("a2a-status-source", "agent"),
        ]
        await self._outbound.publish(
            self._topics.discovery(self.agent_name),
            json.dumps(self._card),
            qos=1,
            retain=True,
            properties=props,
        )

    def inbound(self, task_id: str):
        """One inbound task's record, or None — the approval fields are here."""
        return self._inbound.get(task_id)

    def store_files(
        self, batch: str, file_parts: Sequence[Mapping[str, Any]]
    ) -> list[wire.ReceivedFile]:
        """Write one message's files under this member's own directory.

        The batch is named by a digest of the task (or event) id rather than by
        the id itself: a Task.id comes off the wire and is not a directory
        name.  One file's failure is an entry with its reason, never an
        exception — the words the peer sent still have to be delivered.
        """
        return wire.receive_files(
            self._root, self._agent, self._subagent, batch, file_parts
        )

    def received_files(
        self,
        task_id: str,
        file_parts: Sequence[Mapping[str, Any]],
    ) -> list[wire.ReceivedFile]:
        """Store a reply's files now, naming any that could not be saved.

        Called as the reply arrives rather than at its terminal: an artifact's
        bytes may be the largest thing this process holds, and only the path
        needs to outlive the wait for the terminal.
        """
        if not file_parts:
            return []
        try:
            return self.store_files(task_id, file_parts)
        except Exception as exc:  # noqa: BLE001 - a reply's words are still the answer; the file is the part that failed
            logger.error("a2a_reply_files_unstored task=%s: %s", task_id, exc)
            return [
                wire.ReceivedFile(
                    wire.safe_name(part.get("filename"), f"file-{index + 1}"),
                    error=f"could not be saved ({exc})",
                )
                for index, part in enumerate(file_parts)
            ]

    def set_approval_level(self, task_id: str, level: str) -> None:
        """Record who may answer this approval; the writer sets it under the home."""
        self._inbound.set_approval_level(task_id, level)

    @property
    def durable(self) -> Any | None:
        """The approval inbox this mesh writes through, or None in classic."""
        return self._durable

    @property
    def session_persistent(self) -> bool:
        """Whether the broker holds this member's subscriptions while it is away."""
        return self._persistent

    async def settle_persisted(
        self, record: InboundTask, outcome: str, text: str = ""
    ) -> None:
        """Finish a restored approval and publish on its persisted properties.

        **The live responder has no round for this task** — the process that
        received it is gone — so the terminal is published on the reply topic
        and correlation the file kept.  A requester that also restarted has no
        route for it; its own `task_list` shows the approval as unknown, which
        is the honest record on that side.
        """
        if self._durable is not None:
            try:
                await asyncio.to_thread(
                    self._durable.finish_inbound, record.task_id, outcome, text
                )
            except Exception as exc:  # noqa: BLE001 - the decision still stands; the file is a mirror
                logger.error("a2a_inbox_finish_failed task=%s: %s", record.task_id, exc)
        # **A parked record's live copy ends here too.**  Its round is gone but
        # the in-memory task is still listed as open; the person has now decided
        # it, so the table says what the file says.
        live = self._inbound.get(record.task_id)
        if live is not None and live.state not in TERMINAL_STATUSES:
            self._inbound.terminal(record.task_id, outcome, text)
        client = self._outbound
        if client is None or not self._connected or not record.response_topic:
            return
        try:
            await self._responder._publish_status(
                client,
                record.response_topic,
                record.correlation,
                record.request_id or record.task_id,
                record.task_id,
                outcome,
                text,
                record.context_id,
            )
        except Exception as exc:  # noqa: BLE001 - a terminal that could not publish is reported
            logger.warning(
                "a2a_inbox_terminal_unpublished task=%s: %s", record.task_id, exc
            )

    def open_tasks(self) -> list[dict]:
        """**Everything this conversation still has open**, both ways, oldest first.

        A task is open while this mesh is waiting for its answer (outbound) or
        owes one (inbound) — which is the pair of tables this reads, and they
        are the two the send and receive paths already maintain:
        `_sends` loses a task the moment its terminal reply routes
        (`_handle_reply`), and `_inbound` loses it when it leaves the responder.
        So an answer that arrived is not here; it is in the conversation, where
        the model already read it.

        **Three statuses, and each is a different thing to do.**  `pending` is
        a task still running.  `interrupted` is one the peer paused for input:
        its `question` says what it wants, and `continue_task` resumes it — a
        new task would be a second job.  `unreachable` is an outbound one whose
        requester ladder ran out with no acknowledgement — a late answer can
        still arrive, so re-sending without checking is the mistake
        (`_deliver`).

        **A restart has no open tasks of its own.**  The inbound bridges died
        with the previous process, so this process starts with none; a peer
        still waiting is visible on *its* side, where `task_list` names what it
        sent and never heard back about, and where it can cancel or re-send.

        `member` rather than the marker's `from`: a sent task's counterpart is
        the one it went to and a received one's is the one it came from, and
        this is the one word true of both — which is also why it is not `peer`,
        the remote network's word for the other end.  A bare message
        (`send.record` false) is a conversation and not a task, so it is not
        listed.

        Pure state read: nothing here dials and nothing is written down.
        """
        rows: list[dict] = []
        for task_id, send in self._sends.items():
            if not send.record:
                continue
            record = get_store().get(task_id)
            if record is not None and record.status in TERMINAL_STATUSES:
                continue  # a cancelled/ended send is no longer open
            if send.interrupt:
                # **An interrupted task stays open until it is answered.**  It
                # used to disappear from this listing after
                # `pacing.a2a_task_ttl`, while `continue_task` still accepted
                # the id and the peer still held the question — so the one read
                # a model has for "what is waiting on me" stopped naming a task
                # that was."
                rows.append(
                    {
                        "task_id": task_id,
                        "member": safe_name(send.agent),
                        "direction": "sent",
                        "status": "interrupted",
                        "question": send.question,
                        "interrupt": send.interrupt,
                        "since": send.sent_at,
                    }
                )
                continue
            rows.append(
                {
                    "task_id": task_id,
                    "member": safe_name(send.agent),
                    "direction": "sent",
                    "status": (
                        "unreachable"
                        if not send.delivered and send.attempts >= _MAX_ATTEMPTS
                        else "pending"
                    ),
                    "since": send.sent_at,
                }
            )
        for task in self._inbound.pending():
            row = {
                "task_id": task.task_id,
                "member": safe_name(task.peer),
                "direction": "received",
                "status": "pending",
                "since": task.since,
            }
            if task.state == INTERRUPTED:
                row["status"] = "interrupted"
                row["question"] = task.question
                row["interrupt"] = task.interrupt
            rows.append(row)
        # **A restored approval is this process's record of it.**  The live
        # `_sends` table died with the previous process; the file remembered
        # that this member asked, so the model can re-send or cancel instead of
        # believing the request never existed.
        if self._durable is not None:
            live = {row["task_id"] for row in rows if row["direction"] == "sent"}
            for record in self._durable.open_outbound_approvals():
                if record.task_id in live:
                    continue
                rows.append(
                    {
                        "task_id": record.task_id,
                        "member": safe_name(record.peer),
                        "direction": "sent",
                        "status": "unknown",
                        "kind": "approval",
                        "since": record.since,
                    }
                )
        return sorted(rows, key=lambda row: row["since"] or "")

    def task_response(
        self,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Settle an inbound round with the model's chosen outcome."""
        if outcome not in (
            COMPLETED,
            FAILED,
            REJECTED,
            CANCELLED,
            INPUT_REQUIRED,
            AUTH_REQUIRED,
        ):
            return f"Error: unknown outcome {outcome!r}."
        return self._responder.resolve(
            task_id,
            RoundOutcome(outcome, text, tuple(dict(one) for one in (files or ()))),
        )

    def park(self, task_id: str) -> str:
        """Release a round waiting on a person without ending its task.

        **A signature is a person's, and a person is not a round.**  The request
        stays `working` and pending in the durable inbox; this only stops the
        round from holding a responder slot while the person takes their time.
        The next attended join re-offers it, and that verdict is the terminal.
        """
        return self._responder.resolve(task_id, RoundOutcome(PARKED))

    # ── Inbound task bookkeeping ────────────────────────────────────────

    def _note_withdrawn(self, task_id: str, peer: str) -> None:
        """The peer withdrew this task — remember who, for the late attempt.

        The agent learns of the withdrawal only as a delivered message, so the
        model may still try a ``task_response`` for the id it was handed;
        :meth:`_unresolvable` uses this note to answer truthfully instead of
        blaming the marker.
        """
        self._withdrawn[task_id] = peer

    def _unresolvable(self, task_id: str) -> str:
        """Why a completion attempt found no live round to settle.

        Four ids this process can tell apart.  A *typo* means re-read the
        marker.  A task **withdrawn by its sender** is the id the model was
        handed, so "check the marker" would send it re-reading a correct marker.
        An **interrupted** task is waiting for the peer's continuation, not for
        another response.  A **terminal** task has already settled and accepts
        nothing.  A task a *previous* process held is deliberately not a case —
        a restart carries nothing forward, so the id is simply one this process
        never saw (the peer's own `task_list` is where the loss is visible, and
        where it can cancel or re-send).
        """
        withdrawn_by = self._withdrawn.get(task_id)
        if withdrawn_by is not None:
            return (
                f"Error: task_id {task_id!r} was withdrawn by {withdrawn_by} "
                f"— its completion bridge is gone, so a task_response can no "
                f"longer complete it."
            )
        record = self._inbound.get(task_id)
        if record is not None:
            if record.state == INTERRUPTED:
                return (
                    f"Error: task_id {task_id!r} is interrupted — the peer must "
                    f"continue it with more input before another task_response "
                    f"can settle it. Wait for the peer's continuation, or let "
                    f"the peer withdraw it."
                )
            if record.state in TERMINAL_STATUSES:
                return (
                    f"Error: task_id {task_id!r} already ended "
                    f"({record.state}); it accepts no further response."
                )
        return (
            f"Error: unknown task_id {task_id!r} — no inbound task with that "
            f"id is awaiting a result. Check the [PeerAgent:...] marker's task_id."
        )
