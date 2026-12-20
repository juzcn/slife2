"""The A2A mesh: the envelope, the two stores, the broker policy, and delivery.

Everything here runs without a broker, and that is a statement about where the
seams are rather than a compromise.  `A2AMesh.__init__` builds topics, a card and
the in-flight table and dials nothing — `connect()` is the only thing that touches
the network — so a real mesh object can be wired to its callbacks and driven by
calling those callbacks, which is exactly what the MQTT reader would do with a
message in hand.  The wire itself is the SDK's and is not re-tested here; what
this file tests is the harness glue around it, which is the part this project
wrote.

The window and the agent server are recorders, as they are in `test_schedule.py`:
what is under test is *what this plugin hands over* — the marker, the channel, and
which of `slife2.libs.harness.handover`'s three answers it was handed.

**The inbound side is in memory, and that is the restart rule.**  A bridge dies
with the process that held it, so a fresh mesh starts with none; a peer that is
still waiting re-sends, and the re-send is a fresh request with a fresh bridge.
Nothing is written down and nothing is announced.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from a2a_over_mqtt import make_properties
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

import slife2.helpers.timeouts as _T
from slife2.libs.harness.handover import DeliveryFailed
from slife2.libs.host.config import (
    APPROVAL_REQUEST,
    BROADCAST,
    CANCEL_TASK,
    CONTINUE_TASK,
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
    Net,
    default_config,
    net_settings,
)
from slife2.libs.host.paths import (
    in_home,
    subagent_file,
)
from slife2.libs.host.runtime import read_record
from slife2.libs.plugin.audience import conversation_meta, for_the_model
from slife2.libs.plugin.protocol import UnreadableAnswer
from slife2.plugins.a2a import broker
from slife2.plugins.a2a import groups as group_store
from slife2.plugins.a2a import server as a2a_server
from slife2.plugins.a2a.inbound_store import InboundStore
from slife2.plugins.a2a.mesh import (
    _MAX_ATTEMPTS,
    _MAX_CORR_ENTRIES,
    _MAX_TRACKED_SENDS,
    AUTH_REQUIRED,
    CANCELLED,
    COMPLETED,
    FAILED,
    INPUT_REQUIRED,
    REJECTED,
    UNREACHABLE,
    A2AMesh,
    AgentCard,
    AgentName,
    FIFOCache,
    _card_instance,
    _decode_payload,
    _NotConnected,
    _OutboundSend,
    _presence_status,
    _reply_state,
    _Route,
    format_presence_line,
    safe_name,
)
from slife2.plugins.a2a.server import (
    FORGET,
    JOIN,
    MAX_QUEUED,
    USED,
    WINDOW,
    Session,
    _drain,
    _wire,
    build_server,
    channel_for,
    marker,
)
from slife2.plugins.a2a.states import WORKING
from slife2.plugins.a2a.task_store import TaskStore, get_store
from slife2.tui.client import MCPMeshClient

pytestmark = pytest.mark.unit

#: The remote network's names, derived the way every registration derives them
#: (`Net.tool`).  They are the tests' aliases rather than production constants:
#: a second spelling in the server was one more list to keep in step.
CHANNEL = REMOTE.channel
PEER_SEND_MESSAGE = REMOTE.tool(SEND_MESSAGE)
PEER_CANCEL_TASK = REMOTE.tool(CANCEL_TASK)
PEER_TASK_RESPONSE = REMOTE.tool(TASK_RESPONSE)
PEER_CONTINUE_TASK = REMOTE.tool(CONTINUE_TASK)
PEER_LIST = REMOTE.tool(LIST)
PEER_BROADCAST = REMOTE.tool(BROADCAST)
PEER_TASK_LIST = REMOTE.tool(TASK_LIST)
PEER_GROUP_SET = REMOTE.tool(GROUP_SET)
PEER_GROUP_LIST = REMOTE.tool(GROUP_LIST)
PEER_GROUP_MEMBER_LIST = REMOTE.tool(GROUP_MEMBER_LIST)
PEER_GROUP_REMOVE = REMOTE.tool(GROUP_REMOVE)
PEER_GROUP_LEAVE = REMOTE.tool(GROUP_LEAVE)
PEER_GROUP_SEND_MESSAGE = REMOTE.tool(GROUP_SEND_MESSAGE)
PEER_APPROVAL_REQUEST = REMOTE.tool(APPROVAL_REQUEST)
PEER_TAKE_POST = REMOTE.tool(TAKE_POST)
PEER_LEAVE_POST = REMOTE.tool(LEAVE_POST)

AGENT = "jack"
PEER = "jill"
TASK = "b1946ac92492d2347c6235b4d2611184"


def settings(**overrides: Any) -> A2ASettings:
    """A configured `peer_agent:` section, which is what puts a machine on the network."""
    base: dict[str, Any] = {"configured": True}
    base.update(overrides)
    return A2ASettings(**base)


#: The marker's `type` vocabulary.  It lived in the server beside a reader no
#: shipped code called; the writer still writes these words, so the tests keep
#: the list and the reader.
A2A_TYPES = (
    "task_request",
    "task_input",
    "task_response",
    "cancel_task",
    "message",
    "broadcast",
    "group_message",
)


def a2a_marker(text: str, net: Net) -> dict[str, Any] | None:
    """The marker payload, as the envelope defines it."""
    prefix = net.marker
    if not text.startswith(prefix):
        return None
    end = text.find("]", len(prefix))
    if end == -1:
        return None
    try:
        payload = json.loads(text[len(prefix) : end])
    except (json.JSONDecodeError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def a2a_message_type(text: str, net: Net) -> str | None:
    """The wire `type` of an inbound message, read from its marker."""
    payload = a2a_marker(text, net)
    if payload is None:
        return None
    mtype = payload.get("type")
    return mtype if mtype in A2A_TYPES else None


def quick_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the requester ladder without its pauses — the schedule has its own test."""
    monkeypatch.setattr(
        _T.timeouts.pacing,
        "requester_retry",
        _T.Retry(base=0.0, factor=1.0, cap=0.0),
    )


# ── the marker: one envelope, written and read ──────────────────────────────


def test_the_marker_carries_from_and_not_agent_name() -> None:
    """`from`, not `agent_name`: the latter is the receiver's *own* identity,
    so a marker carrying it had receivers misreading the sender as themselves.
    The *keys* are unchanged for the reason `[Wechat:{…}]`'s are: a habit is a
    thing that does not have to be relearned.

    **The spelling does not.**  Capitals are this build's convention for the
    other kind of bracket — the one that says "this is what the process knows,
    not what was said" (`[TURN:{…}]`).  This marker is content, so it is
    word-shaped like every other one a row carries, and the case now says the
    same thing the marker's life does.

    **And it says `Peer`, not `Agent`.**  The name is read on the line that says
    who spoke, and "an agent" is the one thing it must not leave open: the
    receiver is an agent too, and the failure to design against is a receiver
    taking the sender for itself — which the `from` key prevents inside the
    payload and the prefix must not undo in front of it.
    """
    assert (
        marker(REMOTE, PEER) == '[PeerAgent:{"from": "jill", "type": "task_request"}] '
    )
    assert marker(REMOTE, PEER, TASK) == (
        f'[PeerAgent:{{"from": "jill", "type": "task_request", "task_id": "{TASK}"}}] '
    )
    assert (
        marker(REMOTE, PEER, None, "message")
        == '[PeerAgent:{"from": "jill", "type": "message"}] '
    )


def test_the_channel_names_the_peer() -> None:
    """The window draws a bubble from the channel alone, so the peer is in it."""
    assert channel_for(REMOTE, PEER) == "peer_agent:jill"
    assert CHANNEL == "peer_agent"


def test_the_two_networks_say_the_same_things_in_their_own_words() -> None:
    """A vocabulary each, and **neither one is the protocol's**.

    The remote network's envelope says `PeerAgent` and the local one's says
    `Subagent`: one word each, and the window's bubble is the same word as the
    envelope's on both, because each names the network the message came over.

    **Every name is the semantic one** — `peer_agent_list` and `subagent_list`
    are one verb under two prefixes, and the prefix is what the model is taught.
    A2A is what carries both networks; it is the plugin's and the operator's word
    (`a2a:` in the config, `slife2-a2a` in `status`), and it appears in no name a
    model calls — the same line the local network has always drawn.
    """
    assert channel_for(LOCAL, PEER) == "subagent:jill"
    assert marker(LOCAL, PEER) == '[Subagent:{"from": "jill", "type": "task_request"}] '
    assert channel_for(REMOTE, PEER) == "peer_agent:jill"
    assert marker(REMOTE, PEER) == (
        '[PeerAgent:{"from": "jill", "type": "task_request"}] '
    )
    assert LOCAL.tool("send_message") == "subagent_send_message"
    assert REMOTE.tool("send_message") == "peer_agent_send_message"
    assert LOCAL.tool(LIST) == "subagent_list"
    assert REMOTE.tool(LIST) == "peer_agent_list"
    # The two families are named by their relationship, not by a wire: the two
    # names differ in the prefix and agree in the verb, on every one of them —
    # the original five and the group six.
    for verb in (
        SEND_MESSAGE,
        CANCEL_TASK,
        LIST,
        BROADCAST,
        TASK_LIST,
        GROUP_SET,
        GROUP_LIST,
        GROUP_MEMBER_LIST,
        GROUP_REMOVE,
        GROUP_LEAVE,
        GROUP_SEND_MESSAGE,
    ):
        assert LOCAL.tool(verb).removeprefix("subagent_") == verb
        assert REMOTE.tool(verb).removeprefix("peer_agent_") == verb
    assert "a2a" not in REMOTE.tool(SEND_MESSAGE), "the wire is not the model's word"


# ── the scrubber, on values that come off the wire ──────────────────────────


def test_a_peer_cannot_write_a_newline_into_a_message() -> None:
    """A presence field is untrusted input on its way into a model's context."""
    assert safe_name("ji\nll") == "ji ll"
    assert safe_name("jill\x1b[31m") == "jill [31m"
    assert safe_name("  spaced   out  ") == "spaced out"
    assert len(safe_name("x" * 500)) == 128


def test_a_presence_line_is_only_for_real_transitions() -> None:
    """The line reads `⚡ jill online`, without a trailing `[status]`.

    The one reader is a window (`slife2.plugins.tui.server`'s `note`), not a
    model handed the wire's status verbatim, and `online` twice in one line is
    a fact the first word carries.
    """
    online = AgentCard(agent_name=AgentName(PEER), status="online")
    assert format_presence_line(online, "online") == "⚡ jill online"
    assert format_presence_line(online, "offline") == "✗ jill offline"
    # A heartbeat from an already-known peer is not worth anybody's turn.
    assert format_presence_line(online, "status_change") is None


def test_a_post_change_is_drawn_as_a_role_line() -> None:
    """**Who holds a post is domain-shared news**, not only a roster field.

    An approval names a post; the line is how a peer learns which agent now
    answers to it, and a leave says so without naming the role it left.
    """
    taken = AgentCard(agent_name=AgentName(PEER), status="online", post="coder")
    left = AgentCard(agent_name=AgentName(PEER), status="online")
    assert format_presence_line(taken, "post") == "⚑ jill takes the post coder"
    assert format_presence_line(left, "post") == "⚑ jill leaves its post"


@pytest.mark.asyncio
async def test_a_classic_agent_ignores_a_peer_post_change(window) -> None:
    """**A role change belongs to the organization, not every peer.**  A
    classic run has no posts and no delegated approvals, so it is not woken;
    the card is still cached for the roster."""
    session = wired(window=window)
    session.mesh.on_agent_change(
        AgentCard(agent_name=AgentName(PEER), status="online", post="coder"),
        "post",
    )
    await drain_until_idle(session, window=window)
    assert window.handed == []
    assert window.noted == []


@pytest.mark.asyncio
async def test_a_member_is_not_woken_by_another_organizations_post_change(
    window,
) -> None:
    """**Two profiles can share one mesh namespace**, and a role change in one
    is not the other's news.  The card's profile is the filter."""
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now(AGENT, post="reviewer", post_profile="dev"))
    session = wired(window=window)
    session.mesh.on_agent_change(
        AgentCard(
            agent_name=AgentName(PEER),
            status="online",
            post="coder",
            profile="ops",
        ),
        "post",
    )
    await drain_until_idle(session, window=window)
    assert window.handed == []
    assert window.noted == []


@pytest.mark.asyncio
async def test_an_org_agent_is_woken_by_a_peer_post_change(window) -> None:
    """**A turn, not a note.**  The prompt's staffing sentence is re-rendered
    at a turn boundary, so a member is handed a message — the next turn is
    where it reads the new roster."""
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now(AGENT, post="reviewer", post_profile="dev"))
    session = wired(window=window)
    session.mesh.on_agent_change(
        AgentCard(
            agent_name=AgentName(PEER),
            status="online",
            post="coder",
            profile="dev",
        ),
        "post",
    )
    await drain_until_idle(session, window=window)
    assert window.noted == []
    assert window.handed
    assert "takes the post coder" in window.handed[-1]["text"]


# ── the small readers the driver is built out of ────────────────────────────


class FakeMessage:
    """The three fields the handlers read off an `aiomqtt` message."""

    def __init__(
        self, topic: str, payload: bytes, status: str = "", corr: str = ""
    ) -> None:
        self.topic = type("Topic", (), {"value": topic})()
        self.payload = payload
        if status:
            self.properties = type(
                "Props", (), {"UserProperty": [("a2a-status", status)]}
            )()
        elif corr:
            # The routing a reply carries: the correlation data its request went
            # out with is the only way back to the send it answers.
            self.properties = make_properties(correlation_data=corr)
        else:
            self.properties = None


def test_an_empty_payload_decodes_to_nothing_rather_than_raising() -> None:
    assert _decode_payload(FakeMessage("t", b"")) is None
    assert _decode_payload(FakeMessage("t", b"not json")) is None
    assert _decode_payload(FakeMessage("t", b'{"a": 1}')) == {"a": 1}
    # A mis-encoded body is replaced rather than fatal — callers drop it.
    assert _decode_payload(FakeMessage("t", b"\xff\xfe")) is None


def test_a_corrupt_payload_is_named_where_an_empty_one_is_not(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """**An empty body is normal; a body that is not JSON is somebody's bug.**

    Both used to answer `None` in silence, so a peer sending a body this build
    cannot read — a different profile, a different version — was dropped with
    nothing anywhere saying which topic it came off.  The empty case stays
    quiet, because a deleted card is exactly that and it is ordinary; the
    corrupt one is a warning naming the topic.
    """
    topic = "a2a/v1/event/org/unit/broadcast"
    with caplog.at_level(logging.WARNING, logger="slife2.plugins.a2a.mesh"):
        assert _decode_payload(FakeMessage(topic, b"")) is None
        assert _decode_payload(FakeMessage(topic, b"not json")) is None

    named = [
        record.getMessage()
        for record in caplog.records
        if "a2a_payload_undecodable" in record.getMessage()
    ]
    assert len(named) == 1, "an empty body is not evidence of anything"
    assert topic in named[0], "the warning does not say where it came from"


def test_presence_defaults_to_online_when_the_card_carries_none() -> None:
    """Absent means online, which is the property the whole readiness gate rests
    on — and the reason a *deleted* card is handled before this is ever asked.

    The second half of the pair says **the default was taken**: the roster still
    answers, but a reader can tell a claim from an assumption.
    """
    assert _presence_status(FakeMessage("t", b"{}").properties) == ("online", True)
    assert _presence_status(FakeMessage("t", b"{}", "offline").properties) == (
        "offline",
        False,
    )
    assert _presence_status(FakeMessage("t", b"{}", "online").properties) == (
        "online",
        False,
    )


def test_a_card_carries_the_post_description_and_staffing() -> None:
    """The card is where a peer reads what a post is and whether a person is there."""
    from slife2.plugins.a2a.mesh import A2AMesh

    mesh = A2AMesh(
        settings(),
        AGENT,
        description="the release post",
        staffing="attended",
    )

    own = mesh.list_agents()[0]
    assert own.description == "the release post"
    assert own.staffing == "attended"
    assert {"slife2/staffing": "attended"} in mesh._card["capabilities"]["extensions"]


def test_a_peer_card_is_read_for_description_and_staffing() -> None:
    from slife2.plugins.a2a.mesh import A2AMesh

    mesh = A2AMesh(settings(), AGENT)
    payload = json.dumps(
        {
            "name": PEER,
            "description": "the approval post",
            "capabilities": {"extensions": [{"slife2/staffing": "attended"}]},
        }
    ).encode()
    topic = f"$a2a/v1/discovery/{mesh._topics.org}/{mesh._topics.unit}/{PEER}"

    mesh._handle_discovery(FakeMessage(topic, payload, "online"))

    peer = [card for card in mesh.list_agents() if card.agent_name == PEER][0]
    assert peer.description == "the approval post"
    assert peer.staffing == "attended"


def test_a_peer_clocking_off_keeps_the_organization_on_the_event() -> None:
    """**The leave is the organization's news too.**

    A leave drops `slife2/post` and `slife2/profile` together — they are one
    binding — so the card no longer says which organization lost a holder.
    The event carries the profile the agent *was* in; without it the member
    filter in `on_agent_change` reads the leave as another organization's
    business and drops it.
    """
    from slife2.plugins.a2a.mesh import A2AMesh

    mesh = A2AMesh(settings(), AGENT)
    events: list[tuple[AgentCard, str]] = []
    mesh.on_agent_change = lambda card, event: events.append((card, event))
    topic = f"$a2a/v1/discovery/{mesh._topics.org}/{mesh._topics.unit}/{PEER}"

    def card(post: str, profile: str) -> bytes:
        extensions = []
        if post:
            extensions.append({"slife2/post": post})
        if profile:
            extensions.append({"slife2/profile": profile})
        return json.dumps(
            {
                "name": PEER,
                "description": "the coder post",
                "capabilities": {"extensions": extensions},
            }
        ).encode()

    mesh._handle_discovery(FakeMessage(topic, card("coder", "dev"), "online"))
    events.clear()  # the first card is a presence transition, not a role change
    mesh._handle_discovery(FakeMessage(topic, card("", ""), "online"))

    role_events = [(one, event) for one, event in events if event == "post"]
    assert len(role_events) == 1
    carried, _ = role_events[0]
    assert carried.post == ""
    assert carried.profile == "dev"


def test_a_persistent_session_keeps_subscriptions_and_the_probe_does_not() -> None:
    """**The broker holds the member's topics while the window is away.**

    The name probe deliberately keeps the plain config: a throwaway client id
    must not leave a session behind for every collision check.
    """
    from slife2.helpers import timeouts as _T
    from slife2.plugins.a2a.mesh import A2AMesh

    mesh = A2AMesh(settings(), AGENT, persistent=True)
    assert mesh.session_persistent
    kwargs = mesh._session_cfg.client_kwargs(identifier="x")
    assert kwargs["clean_start"] is False
    assert kwargs["properties"].SessionExpiryInterval == int(
        _T.timeouts.retain.a2a_session
    )

    plain = A2AMesh(settings(), AGENT)
    assert not plain.session_persistent
    assert plain._session_cfg is plain._mqtt_cfg


def test_the_local_broker_queues_while_a_member_is_away() -> None:
    from slife2.plugins.a2a import broker

    text = broker._CONFIG.format(port=1883, host="127.0.0.1", persistence="C:/state")
    assert "max_queued_messages 1000" in text
    # **The retained organization document outlives the broker process.**  The
    # queue is one restart's patience; the domain's profiles are facts a broker
    # restart must not erase until a publisher returns.
    assert "persistence true" in text
    assert 'persistence_location "C:/state/"' in text


def test_a_card_refresh_updates_the_roster_and_says_when_it_changed() -> None:
    from slife2.plugins.a2a.mesh import A2AMesh

    mesh = A2AMesh(settings(), AGENT, staffing="unattended", post="coder")

    assert (
        mesh.refresh_card(description="the post", staffing="attended", post="coder")
        is True
    )
    assert (
        mesh.refresh_card(description="the post", staffing="attended", post="coder")
        is False
    )
    own = mesh.list_agents()[0]
    assert (own.description, own.staffing, own.post) == (
        "the post",
        "attended",
        "coder",
    )


def test_the_instance_id_is_read_out_of_the_nested_card() -> None:
    card = {"capabilities": {"extensions": [{"instance": "abc123"}]}}
    assert _card_instance(card) == "abc123"
    assert _card_instance({"capabilities": {}}) == ""
    assert _card_instance(None) == ""
    # Somebody else's card, or an older Slife's: no instance, but no twin either.
    assert _card_instance({"capabilities": {"extensions": ["nonsense"]}}) == ""


def test_the_shared_wire_readers_are_the_packages_one_copy() -> None:
    """**One rule, one place**: the control-character pattern and the
    user-property reader are `states`' — the mesh scrubs and the group gates
    refuse with the same pattern, and the mesh's presence and the responder's
    context check read properties through one function.  A copy in either
    module is the drift coming back.
    """
    from types import SimpleNamespace

    from slife2.plugins.a2a import groups, mesh, responder, states

    assert mesh.CONTROL_RE is states.CONTROL_RE
    assert groups.CONTROL_RE is states.CONTROL_RE
    assert mesh.user_property is states.user_property
    assert responder.user_property is states.user_property

    props = SimpleNamespace(
        UserProperty=[("a2a-status", "offline"), ("a2a-status", "online")]
    )
    assert states.user_property(props, "a2a-status") == "offline", "the first pair wins"
    assert states.user_property(props, "absent") == ""
    assert states.user_property(None, "a2a-status") == ""
    assert states.user_property(SimpleNamespace(), "a2a-status") == ""


def test_a_reply_says_which_ending_it_was() -> None:
    def wire(state: str) -> dict:
        return {"result": {"statusUpdate": {"status": {"state": state}}}}

    assert _reply_state(wire("TASK_STATE_COMPLETED")) == COMPLETED
    assert _reply_state(wire("TASK_STATE_CANCELED")) == CANCELLED
    assert _reply_state(wire("TASK_STATE_FAILED")) == FAILED
    assert _reply_state(wire("TASK_STATE_REJECTED")) == REJECTED
    assert _reply_state(wire("TASK_STATE_INPUT_REQUIRED")) == INPUT_REQUIRED
    assert _reply_state(wire("TASK_STATE_AUTH_REQUIRED")) == AUTH_REQUIRED
    assert _reply_state({}) == FAILED


@pytest.mark.asyncio
async def test_a_reply_for_a_pruned_task_is_delivered_rather_than_dropped() -> None:
    """**The store evicts; the peer answers anyway.**

    The task store is process-local and drops the oldest *pending* record once
    it is past its cap, so a peer slow enough to answer finishes a task this
    process no longer holds.  The routing table still had the send, and with it
    the agent the completion belongs to — the reply was dropped there in
    silence, which loses a peer's result and leaves the conversation that asked
    waiting for an answer that had already arrived.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    corr = "corr-pruned"
    send = _OutboundSend(TASK, PEER, "session", "{}")
    mesh._corr_to_task[corr] = _Route(TASK, send.round, send.agent, "task")
    mesh._sends[TASK] = send
    assert get_store().get(TASK) is None, "the state this test is about"

    done: list[tuple[Any, ...]] = []
    mesh.on_task_completion = lambda *args: done.append(args)

    mesh._handle_reply(
        FakeMessage(
            "a2a/v1/agents/jack",
            json.dumps(
                {
                    "result": {
                        "statusUpdate": {"status": {"state": "TASK_STATE_COMPLETED"}}
                    }
                }
            ).encode(),
            corr=corr,
        )
    )

    assert done, "the reply reached nobody"
    task_id, _result, outcome, agent, kind = done[0]
    assert (task_id, outcome, agent, kind) == (TASK, COMPLETED, PEER, "task")
    assert TASK not in mesh._sends, "and the send is finished either way"


@pytest.mark.asyncio
async def test_a_terminal_reply_outliving_both_caches_is_still_delivered() -> None:
    """**The route outlives the send cache and the record store, and carries
    the peer with it.**

    The correlation table is sized for every round of every tracked send, so a
    terminal can arrive after both the 500-send cache and the 500-record store
    have pruned its task.  The branch used to log and drop it; the agent and
    kind now ride the route, so the conversation still gets the line and knows
    whose answer it is.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    corr = "corr-outlived"
    mesh._corr_to_task[corr] = _Route(TASK, 1, PEER, "task")
    assert mesh._sends.get(TASK) is None
    assert get_store().get(TASK) is None

    done: list[tuple[Any, ...]] = []
    mesh.on_task_completion = lambda *args: done.append(args)
    mesh._handle_reply(
        FakeMessage(
            "a2a/v1/agents/jack",
            json.dumps(
                {
                    "result": {
                        "statusUpdate": {"status": {"state": "TASK_STATE_COMPLETED"}}
                    }
                }
            ).encode(),
            corr=corr,
        )
    )

    assert done, "the peer's terminal reached nobody"
    task_id, _result, outcome, agent, kind = done[0]
    assert (task_id, outcome, agent, kind) == (TASK, COMPLETED, PEER, "task")


@pytest.mark.asyncio
async def test_a_reply_with_a_file_stores_it_and_names_its_path(
    tmp_path: Path,
) -> None:
    """A result's file is stored under the sender's own home and read by path."""
    mesh = A2AMesh(default_config().peer_agent, AGENT, root=tmp_path)
    task = "file-reply-task"
    corr = "corr-file"
    mesh._corr_to_task[corr] = _Route(task, 1, PEER, "task")

    done: list[tuple[Any, ...]] = []
    mesh.on_task_completion = lambda *args: done.append(args)
    artifact = {
        "result": {
            "artifactUpdate": {
                "artifact": {
                    "artifactId": "a1",
                    "parts": [
                        {"text": "here it is"},
                        {
                            "raw": base64.b64encode(b"payload").decode("ascii"),
                            "filename": "result.txt",
                            "mediaType": "text/plain",
                        },
                    ],
                }
            }
        }
    }
    mesh._handle_reply(
        FakeMessage("a2a/v1/reply/jack/s1", json.dumps(artifact).encode(), corr=corr)
    )
    terminal = {
        "result": {
            "statusUpdate": {
                "taskId": task,
                "contextId": "ctx-file",
                "status": {"state": "TASK_STATE_COMPLETED"},
            }
        }
    }
    mesh._handle_reply(
        FakeMessage("a2a/v1/reply/jack/s1", json.dumps(terminal).encode(), corr=corr)
    )

    assert done, "the completion reached nobody"
    _task_id, result, outcome, _agent, _kind = done[0]
    assert outcome == COMPLETED
    assert result.startswith("here it is")
    assert "Files received" in result
    assert "result.txt (text/plain, 7 B) — agents/jack/a2a-files/" in result
    relative = result.split("— ")[-1].strip()
    assert (tmp_path / relative).read_bytes() == b"payload"


def test_the_retry_ladder_is_the_profiles_own_numbers() -> None:
    """1000/2000/4000 ms ± 20 %, and the last rung is the one that repeats."""
    policy = _T.timeouts.pacing.requester_retry
    for failures in range(1, 7):
        delay = policy.delay(failures)
        base = [1.0, 2.0, 4.0][min(failures - 1, 2)]
        assert base * 0.8 <= delay <= base * 1.2


def test_a_fifo_cache_forgets_the_oldest_past_its_cap() -> None:
    """A dict and a cut-off is a dict and a cut-off — no `cachetools` needed."""
    cache = FIFOCache(maxsize=2)
    cache["a"], cache["b"], cache["c"] = 1, 2, 3
    assert dict(cache) == {"b": 2, "c": 3}
    assert cache.get("a") is None


def test_the_correlation_cap_holds_a_route_for_every_ladder_rung() -> None:
    """One send publishes under the primary correlation and each retry's own.

    Sizing the table at two routes per send evicted the oldest primary entries
    before the peers could answer on them, and the result was dropped as an
    unknown correlation while the send still looked open.
    """
    assert _MAX_CORR_ENTRIES >= _MAX_ATTEMPTS * _MAX_TRACKED_SENDS


@pytest.mark.asyncio
async def test_an_attempt_that_never_left_keeps_no_route() -> None:
    """A refusal before the client is touched cannot ever be answered on.

    The route is registered before the publish so a fast reply can find it;
    the one failure known to have left nothing is the `not connected` refusal,
    and its route must go with it.  Left behind, a ladder retrying every few
    seconds during an outage would fill the capped table with dead routes and
    evict the live ones other sends still depend on.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    send = _OutboundSend("task-the-link-was-down", PEER, "session", "{}")

    with pytest.raises(RuntimeError, match="not connected"):
        await mesh._publish_attempt(send, "corr-the-link-was-down")

    assert "corr-the-link-was-down" not in mesh._corr_to_task


@pytest.mark.asyncio
async def test_the_artifact_and_routing_caches_are_capped_by_the_cache_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both attributes grew a hand-rolled `pop(next(iter(...)))` a few lines from
    the `FIFOCache` that already does exactly that — and that `_sends` and
    `_withdrawn` beside them use.  The class is where the cap is stated now, so
    the assertion is on the class: a plain dict here is the drift coming back.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    assert isinstance(mesh._pending, FIFOCache)
    assert isinstance(mesh._corr_to_task, FIFOCache)

    monkeypatch.setattr(mesh._pending, "maxsize", 2)
    for index in range(3):
        mesh._pending[f"task{index}"] = str(index)
    assert list(mesh._pending) == ["task1", "task2"]  # the oldest went

    async def no_publish(topic: str, payload: str, props: Any, *, qos: int = 1) -> None:
        return None

    monkeypatch.setattr(mesh, "_publish_props", no_publish)
    monkeypatch.setattr(mesh._corr_to_task, "maxsize", 2)
    send = _OutboundSend(TASK, PEER, "session", "{}")
    for corr in ("c1", "c2", "c3"):
        await mesh._publish_attempt(send, corr)
    assert list(mesh._corr_to_task) == ["c2", "c3"]


# ── the in-flight table ─────────────────────────────────────────────────────


def test_an_inbound_task_is_tracked_until_it_leaves_the_responder() -> None:
    store = InboundStore()
    store.add(TASK, PEER)
    assert [t.task_id for t in store.pending()] == [TASK]
    assert store.pending()[0].peer == PEER

    store.drop(TASK)
    assert store.pending() == []


def test_a_restart_starts_with_no_inbound_tasks() -> None:
    """**The restart rule is the map, not a file.**  A bridge died with the
    process that held it, so a fresh process holds nothing and announces
    nothing; a peer that is still waiting re-sends, and the re-send arrives as
    a fresh request with a fresh bridge.
    """
    InboundStore().add(TASK, PEER)  # the predecessor's instance
    assert InboundStore().pending() == []


def test_open_tasks_lists_both_directions_and_skips_a_message(tmp_path: Path) -> None:
    """**The two questions no other tool can answer**, off the two tables that
    already know: what this conversation started and never heard back about, and
    what it owes an answer to.

    A plain message is a conversation and not a task, so it is not listed; an
    answer that arrived is in the conversation, so it is not listed either — the
    send table drops a task the moment its terminal reply routes.
    """
    session = local_member(tmp_path, subagent="tester")
    mesh = session.mesh
    mesh._sends["sent-1"] = _OutboundSend("sent-1", PEER, "session", "{}")
    mesh._sends["message-1"] = _OutboundSend(
        "message-1", PEER, "session", "{}", record=False
    )
    mesh._inbound.add("owed-1", PEER)

    rows = mesh.open_tasks()

    assert [(r["task_id"], r["direction"], r["status"]) for r in rows] == [
        ("sent-1", "sent", "pending"),
        ("owed-1", "received", "pending"),
    ]
    assert {r["member"] for r in rows} == {PEER}
    assert "message-1" not in {r["task_id"] for r in rows}, "a message is not a task"


def test_a_paused_send_is_listed_however_long_ago_it_paused(tmp_path: Path) -> None:
    """**A task waiting for a person stays open until it is answered.**  The
    listing hid an interrupted send after `pacing.a2a_task_ttl`, while
    `continue_task` still accepted it and the peer still held the question — so
    the one read for "what is waiting on me" stopped naming it."""
    import time

    import slife2.helpers.timeouts as _T

    session = local_member(tmp_path, subagent="tester")
    send = _OutboundSend("paused-1", PEER, "session", "{}")
    send.interrupt = "input_required"
    send.question = "which one?"
    send.updated = time.monotonic() - _T.timeouts.pacing.a2a_task_ttl - 1
    session.mesh._sends["paused-1"] = send

    (row,) = session.mesh.open_tasks()

    assert (row["task_id"], row["status"]) == ("paused-1", "interrupted")
    assert row["question"] == "which one?"


def test_completing_an_unknown_id_is_refused_with_the_sentence_that_fits() -> None:
    """A withdrawal is a real id the model was handed, so "check the marker"
    would send it re-reading a correct marker; a typo means re-read it.  A task
    a *previous* process held is deliberately not a third case — this process
    never saw it, and the peer's own `task_list` is where that loss is visible.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    mesh._note_withdrawn("withdrawn-id", PEER)
    assert "was withdrawn by jill" in mesh.task_response(
        "withdrawn-id", "completed", "x"
    )
    assert "unknown task_id" in mesh.task_response("never-seen", "completed", "x")


# ── the outbound task store ─────────────────────────────────────────────────


def test_a_terminal_task_is_not_un_set_by_a_late_result() -> None:
    """A caller told "cancelled" must not be contradicted by a peer's reply."""
    store = TaskStore()
    store.record_send(TASK, PEER)
    assert store.get(TASK).status == "pending"  # type: ignore[union-attr]
    store.record_cancel(TASK)
    store.record_result(TASK)
    assert store.get(TASK).status == "cancelled"  # type: ignore[union-attr]
    assert store.get("never-sent") is None


def test_the_task_store_forgets_terminal_records_first() -> None:
    """**A finished task is the one nothing is waiting on**, so the prune spends
    it before it spends a pending one — which is the record a late result still
    has to be routed to.

    The test that claimed to check this never did.  It filled the store with
    *pending* records and marked its own record completed after the last prune,
    so the sort's terminal-first clause was never consulted — every record the
    prune could see was pending — and its final assertion was unfailable besides
    (the record it looked for was the newest, and a prune takes the oldest).
    The finished record is seeded before the prune that has to choose, and it is
    the *newest* record in the store: only the terminal-first clause can pick it.
    """
    store = TaskStore()
    for index in range(TaskStore.MAX_RECORDS - 1):
        store.record_send(f"pending{index}", PEER)
    finished = store.record_send("finished", PEER)
    store.record_result("finished")
    assert finished.status == "completed"
    assert len(store._records) == TaskStore.MAX_RECORDS, "the cap has not been reached"

    # One more send is what pushes the store over the cap, and therefore what
    # prunes it.
    store.record_send("last", PEER)

    assert len(store._records) <= TaskStore.MAX_RECORDS
    assert store.get("finished") is None, "a finished task outlived a pending one"
    assert store.get("last") is not None, "the record just written was pruned"
    # And the pending records went in age order after it: the oldest first.
    assert store.get("pending0") is None
    assert store.get("pending50") is not None


def test_the_task_store_evicts_a_paused_task_after_live_work() -> None:
    """**The cap's order is one policy for both A2A tables.**

    The inbound table already put an interrupted task after a live round,
    because its peer is waiting on an answer somebody has to give.  The outbound
    store's own copy of the order put every non-terminal record in one class, so
    the oldest paused task went before a newer send still waiting for its first
    reply.  Both now read `capacity.prune_to_cap`.
    """
    store = TaskStore()
    for index in range(TaskStore.MAX_RECORDS - 1):
        store.record_send(f"pending{index}", PEER)
    store.record_send("paused", PEER)
    store.record_interrupt("paused")
    assert len(store._records) == TaskStore.MAX_RECORDS

    store.record_send("last", PEER)

    assert store.get("paused") is not None, "the paused task went first"
    assert store.get("pending0") is None, "and the oldest live work went"
    assert len(store._records) <= TaskStore.MAX_RECORDS


# ── the broker: probed, started, or fatal ───────────────────────────────────


def test_a_broker_that_is_already_there_is_left_alone() -> None:
    started: list[list[str]] = []
    said = broker.ensure(
        settings(),
        listening=lambda host, port: True,
        which=lambda name: "/usr/bin/mosquitto",
        start=lambda argv, url: started.append(argv),
    )
    assert "already listening" in said
    assert started == []


def test_a_missing_broker_on_this_machine_is_started() -> None:
    """The one liberty this build takes: it spawns mosquitto rather than leaving
    it to the operator, because a config that says `peer_agent:` has said it
    wants the mesh."""
    answers = iter([False, True])
    started: list[dict[str, Any]] = []

    class Child:
        returncode = None
        #: `ensure` records what it spawned, so a stand-in for `Popen` needs the
        #: one field that record is made of.
        pid = os.getpid()

        def poll(self) -> None:
            return None

    def start(argv: list[str], *, url: str) -> Any:
        started.append({"argv": argv, "url": url})
        return Child()

    said = broker.ensure(
        settings(),
        listening=lambda host, port: next(answers),
        which=lambda name: "/usr/bin/mosquitto",
        start=start,
    )
    assert "started" in said
    assert started[0]["argv"][0] == "/usr/bin/mosquitto"
    # `-c`, not `-p`: on mosquitto 2.x a bare `-p` version binds and then refuses
    # every anonymous client, which is a connect timeout naming nothing.
    assert started[0]["argv"][1] == "-c"
    config = Path(started[0]["argv"][2]).read_text(encoding="utf-8")
    assert "listener 1883 localhost" in config
    assert "allow_anonymous true" in config


def test_two_servers_starting_together_spawn_one_broker() -> None:
    """**The two a2a servers start in one wave, and the broker must be one too.**

    `peer_agent:` and `subagent:` are separate processes.  Without the start
    lock both probed an absent broker and both spawned a mosquitto; the one
    that lost the bind exited 1 — "Address already in use" — and its server
    failed the whole start.  The fake keeps the winner inside `start` long
    enough for the loser to have probed if the lock were absent.
    """
    started: list[str] = []
    ready = threading.Event()

    class Child:
        returncode = None
        pid = os.getpid()

        def poll(self) -> None:
            return None

    def start(argv: list[str], *, url: str) -> Any:
        started.append(url)
        time.sleep(0.15)
        ready.set()
        return Child()

    def listening(host: str, port: int) -> bool:
        return ready.is_set()

    results: list[str] = []

    def run() -> None:
        results.append(
            broker.ensure(
                settings(),
                listening=listening,
                which=lambda name: "/usr/bin/mosquitto",
                start=start,
            )
        )

    first = threading.Thread(target=run)
    second = threading.Thread(target=run)
    first.start()
    second.start()
    first.join(timeout=10)
    second.join(timeout=10)

    assert len(results) == 2, "both servers answered"
    assert len(started) == 1, "one mosquitto, not a race to bind"
    assert sum("started" in said for said in results) == 1
    assert sum("already listening" in said for said in results) == 1


def test_a_missing_mosquitto_fails_and_says_what_to_install() -> None:
    with pytest.raises(broker.BrokerUnavailable, match="not\n?.*on PATH|on PATH"):
        broker.ensure(
            settings(),
            listening=lambda host, port: False,
            which=lambda name: None,
        )


def test_a_remote_broker_is_never_started_locally() -> None:
    """There is no listener to create on somebody else's host."""
    started: list[list[str]] = []
    with pytest.raises(broker.BrokerUnavailable, match="not this machine"):
        broker.ensure(
            settings(broker_host="mq.example.test"),
            listening=lambda host, port: False,
            which=lambda name: "/usr/bin/mosquitto",
            start=lambda argv, url: started.append(argv),
        )
    assert started == []


@pytest.mark.parametrize("host", sorted(broker.WILDCARD_HOSTS))
def test_a_wildcard_is_not_a_local_host(host: str) -> None:
    """`0.0.0.0` is *this* machine's every interface, which is not the same
    question as "may I start an anonymous broker here" — so it is neither local
    nor remote, and it gets its own answer."""
    assert broker.is_wildcard(host) is True
    assert broker.is_local(host) is False


@pytest.mark.parametrize("host", sorted(broker.WILDCARD_HOSTS))
def test_a_wildcard_host_is_refused_rather_than_started_open(host: str) -> None:
    """A broker started for a wildcard binds every interface with
    `allow_anonymous true`, so every `$a2a/v1/...` topic would be published to
    the LAN and any host could impersonate a peer.

    That is the one edit that reads as "make it reachable" and silently makes
    the mesh reachable by everybody, so nothing is spawned: the start fails
    with the reason instead.
    """
    started: list[list[str]] = []
    with pytest.raises(broker.BrokerUnavailable, match="every interface"):
        broker.ensure(
            settings(broker_host=host),
            listening=lambda h, p: False,
            which=lambda name: "/usr/bin/mosquitto",
            start=lambda argv, url: started.append(argv),
        )
    assert started == []


def test_a_broker_that_exits_at_once_is_reported_with_its_own_log() -> None:
    """Checked on every poll, not only at the deadline: a broker that dies at
    once says so in fifty milliseconds instead of costing the whole budget."""

    class Dead:
        returncode = 1
        pid = os.getpid()

        def poll(self) -> int:
            return 1

    with pytest.raises(broker.BrokerUnavailable, match="exited with code 1"):
        broker.ensure(
            settings(),
            listening=lambda host, port: False,
            which=lambda name: "/usr/bin/mosquitto",
            start=lambda argv, *, url: Dead(),
        )


def test_a_broker_that_never_answers_is_given_a_deadline() -> None:
    class Alive:
        returncode = None
        pid = os.getpid()

        def poll(self) -> None:
            return None

    with pytest.raises(broker.BrokerUnavailable, match="did not serve"):
        broker.ensure(
            settings(),
            listening=lambda host, port: False,
            which=lambda name: "/usr/bin/mosquitto",
            start=lambda argv, *, url: Alive(),
            ready_seconds=0.0,
        )


# ── and stopped, which is the other half of the same record ─────────────────


def test_the_broker_a_start_brought_up_is_stopped_by_the_record_it_wrote() -> None:
    """`ensure` writes what it started, and `stop` reads exactly that.

    The record is the *permission*: it is written when — and only when — this
    machine's slife2 starts a broker, so a take-down can tell the one it owns
    from a system service at the same address, and from a pid that now belongs to
    somebody else.
    """
    killed: list[int] = []
    answers = iter([False, True])

    class Child:
        returncode = None
        #: *This* process, because the record has to be provable: `same_process`
        #: refuses a pid whose start token cannot be read, which is exactly what
        #: a made-up number is — and that refusal is the rule this test's
        #: `stop` is checking the other half of.
        pid = os.getpid()

        def poll(self) -> None:
            return None

    broker.ensure(
        settings(),
        listening=lambda host, port: next(answers),
        which=lambda name: "/usr/bin/mosquitto",
        start=lambda argv, *, url: Child(),
    )
    wrote = read_record(broker.log_url(settings()))

    said = broker.stop(settings(), kill=lambda pid: killed.append(pid) or True)

    assert wrote is not None and wrote.pid == os.getpid()
    assert wrote.name == broker.BROKER_NAME
    assert said == "stopped mosquitto on localhost:1883"
    assert killed == [os.getpid()]
    # And the record goes with it, so a second take-down has nothing to act on.
    assert read_record(broker.log_url(settings())) is None


def test_a_broker_that_did_not_exit_keeps_the_record_that_finds_it() -> None:
    """**A record cleared too early is a live broker nothing can find again.**

    `stop` cleared the record and *then* read `kill`'s answer, so the one case
    that most needs the record — a mosquitto that would not exit — was the case
    that lost it.  The next `slife2 down` reads no record, probes the port and
    answers "not started by slife2; left alone": a sentence about somebody
    else's daemon, about a process this one started and could not stop.  The
    launcher's own stop keeps the record for exactly this reason, and the answer
    says so, because the operator reading it is the one who has to go and look.
    """
    answers = iter([False, True])

    class Child:
        returncode = None
        pid = os.getpid()

        def poll(self) -> None:
            return None

    broker.ensure(
        settings(),
        listening=lambda host, port: next(answers),
        which=lambda name: "/usr/bin/mosquitto",
        start=lambda argv, *, url: Child(),
    )
    assert read_record(broker.log_url(settings())) is not None

    said = broker.stop(settings(), kill=lambda pid: False)

    assert "did not exit" in said and "the record is kept" in said
    kept = read_record(broker.log_url(settings()))
    assert kept is not None and kept.pid == os.getpid(), (
        "the surviving pid is the one the next take-down has to signal"
    )


def test_a_broker_that_was_not_ours_is_never_stopped() -> None:
    """No record, and something *is* listening: somebody else's broker.

    Which is the case this rule exists for — a system mosquitto, one an operator
    ran, one belonging to another data directory — and the answer is to say so
    and signal nothing.  The probe is stubbed because what is at that address on
    the machine running this test is none of the test's business: with the real
    one it passed on a machine that happened to have a broker up and failed on
    one that did not, which is the definition of a test that proves nothing.
    """
    killed: list[int] = []
    said = broker.stop(
        settings(),
        kill=lambda pid: killed.append(pid) or True,
        listening=lambda host, port: True,
    )

    assert said == "not started by slife2; left alone"
    assert killed == []


def test_a_machine_with_no_broker_has_nothing_to_report() -> None:
    """`""`, so the take-down says nothing about a daemon nobody asked for.

    The probe is stubbed because this machine *does* have mosquitto installed
    and a test that depended on that would be a test of the machine.
    """
    said = broker.stop(
        settings(),
        kill=lambda pid: False,
        listening=lambda host, port: False,
    )
    assert said == ""


# ── the peers, as recorders ─────────────────────────────────────────────────


@dataclass
class Window:
    """A recorder standing in for `slife2-tui`, and what it was handed.

    Two tools, because the window has two kinds of arrival (`slife2.plugins.tui.server`):
    a `submit` becomes a turn, and a `note` is drawn as a line and goes no
    further.  They are recorded apart so a test can say which one a thing was —
    which is the whole of what presence's delivery is now decided by.
    """

    client: Client | None = None
    #: Refuse, the way a terminal not showing that conversation does — the one
    #: failure that *proves* nothing was written.
    refuse: bool = False
    #: Die the way a stream that broke does — the answer that proves *nothing*,
    #: and therefore the one no caller may act on by trying again.
    broken: bool = False
    handed: list[dict[str, Any]] = field(default_factory=list)
    #: The lines drawn, in the order they arrived: `{"agent", "text"}`.
    noted: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mcp: FastMCP = FastMCP("window")

        @self.mcp.tool
        async def submit(agent: str, text: str, channel: str) -> None:
            if self.broken:
                raise RuntimeError("the stream died")
            if self.refuse:
                raise ToolError(f"no window is showing {agent}'s conversation")
            self.handed.append({"agent": agent, "text": text, "channel": channel})

        @self.mcp.tool
        async def note(agent: str, text: str) -> None:
            if self.broken:
                raise RuntimeError("the stream died")
            if self.refuse:
                raise ToolError(f"no window is showing {agent}'s conversation")
            self.noted.append({"agent": agent, "text": text})


@pytest_asyncio.fixture(loop_scope="function")
async def window() -> AsyncIterator[Window]:
    node = Window()
    async with Client(node.mcp) as client:
        node.client = client
        yield node


# ── what the mesh delivers, and where it goes ───────────────────────────────
#
#  A real `A2AMesh` is constructed and never connected — its constructor dials
#  nothing — so what runs here is the genuine callback wiring, driven the way the
#  MQTT reader would drive it.


def wired(window: Window | None = None) -> Session:
    """A real mesh, never connected, with the plugin's callbacks on it.

    `A2AMesh.__init__` builds topics, a card and the agent's ledger and dials
    nothing, so this is the genuine object and the genuine wiring — what a test
    replaces is the *messenger* on the far end, never the mesh and never
    `slife2.libs.harness.handover`'s policy.
    """
    from slife2.plugins.a2a.mesh import A2AMesh

    session = Session(
        agent=AGENT,
        net=REMOTE,
        mesh=A2AMesh(default_config().peer_agent, AGENT),
    )
    _wire(session)
    return session


async def drain_until_idle(
    session: Session,
    *,
    window: Window | None = None,
    agent: AgentServer | None = None,
) -> None:
    """Run the writer until it has delivered everything queued.

    The real `_drain`, on the real roads out of it — `hand_over` for an agent's
    conversation and `run_turn` for a member's — started, given a moment to
    finish, and cancelled the way the lifespan cancels it.  The two peers are
    injected separately because which one a delivery takes is what these tests
    are about.
    """
    task = asyncio.create_task(
        _drain(
            session,
            default_config(),
            window.client if window else None,
            agent.client if agent else None,
        )
    )
    deadline = (  # timeouts: the value this test is built around, not a budget
        asyncio.get_running_loop().time() + 5.0
    )  # timeouts: the value this test is built around, not a budget
    while not session.queue.empty():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("the writer never drained its queue")
        await asyncio.sleep(0.01)
    # One more pass, so the last message's hand-over has been awaited rather
    # than merely started.
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_an_inbound_task_arrives_marked_and_on_the_peers_channel(
    window: Window,
) -> None:
    session = wired(window=window)
    session.mesh.on_inbound_task(PEER, "write me a poem", TASK)
    await drain_until_idle(session, window=window)

    handed = window.handed[-1]
    assert handed["agent"] == AGENT
    assert handed["channel"] == f"peer_agent:{PEER}"
    assert handed["text"] == f"{marker(REMOTE, PEER, TASK)}write me a poem"
    # The type is readable back off it, which is what a receiver needs to know
    # whether it owes a completion.
    assert a2a_message_type(handed["text"], REMOTE) == "task_request"


@pytest.mark.asyncio
async def test_a_bare_message_is_marked_task_less(window: Window) -> None:
    """Only a task_request creates a task, so only it carries an id."""
    session = wired(window=window)
    session.mesh.on_inbound_task(PEER, "hello", "", kind="message")
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "message"
    assert '"task_id"' not in text


@pytest.mark.asyncio
async def test_a_peer_withdrawal_is_a_message_and_not_a_control_signal(
    window: Window,
) -> None:
    """Only the model knows whether it is still working on that task.

    **The id rides the marker**, as it does on every task-shaped envelope: the
    model reading the line has to be able to tell which of its tasks the
    withdrawal names, or "stop working on it" has nothing to stop.
    """
    session = wired(window=window)
    session.mesh.on_peer_cancel(TASK, PEER)
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "cancel_task"
    assert f'"task_id": "{TASK}"' in text, "the withdrawal did not name its task"
    assert "withdrew this task" in text
    assert window.handed[-1]["channel"] == f"peer_agent:{PEER}"


@pytest.mark.asyncio
async def test_a_broadcast_arrives_as_an_event(window: Window) -> None:
    session = wired(window=window)
    session.mesh.on_broadcast_event(PEER, "the build is green")
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "broadcast"
    assert text.endswith("the build is green")


#: What a peer calls itself when it wants to be mistaken for a line of the
#: window's own drawing: a name that ends the bubble it is the prefix of, opens
#: one of somebody else's, and carries an ESC.
FORGED_PEER = "jill\n✗ offline\x1b[31m"


@pytest.mark.asyncio
async def test_no_wire_peer_can_forge_a_line_in_the_channel_a_message_arrives_on(
    window: Window,
) -> None:
    """**The peer's name *becomes* the channel**, and the channel is drawn.

    `safe_name`'s own docstring gives the reason — these fields come off the
    wire with nothing having validated them, and a control character in one lets
    a peer "break out of a single display line in a handed-over message, the
    TUI, or logs" — and only one of the four callbacks applied it.  The other
    three pass their peer into `session.post` untouched, and that string is the
    second half of `channel_for`: what the window renders verbatim as the bubble
    prefix (`slife2.tui.widgets.channel_prefix`), what the turn row stores, and
    what the writer's log lines name.  So a peer calling itself `jill` plus a
    newline and `✗ offline` forged an arrival line and a departure line in every
    window showing the agent's conversation.  The marker itself is safe —
    `json.dumps` escapes the control characters — which is why this asserts on
    the channel, the stored peer and the log rather than on the text.

    Three callbacks in one test because they are one rule: the fourth
    (`on_agent_change`) already scrubs, and a rule applied by three of four
    callers is the bug.
    """
    session = wired(window=window)
    session.mesh.on_inbound_task(FORGED_PEER, "hello", TASK)
    session.mesh.on_peer_cancel(TASK, FORGED_PEER)
    session.mesh.on_broadcast_event(FORGED_PEER, "the build is green")
    await drain_until_idle(session, window=window)

    assert len(window.handed) == 3, "the three arrivals, and nothing else"
    safe = safe_name(FORGED_PEER)
    assert safe != FORGED_PEER, "the fixture is not a name that needed scrubbing"
    for handed in window.handed:
        assert handed["channel"] == f"{CHANNEL}:{safe}"
        assert "\n" not in handed["channel"] and "\x1b" not in handed["channel"], (
            "a peer's name opened a line of its own in the window"
        )


@pytest.mark.asyncio
async def test_the_log_line_for_an_arrival_names_the_scrubbed_peer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The channel is not the only reader: `what` is the writer's own line.

    A delivery that reaches no conversation is logged with the peer it was for
    (`a2a_delivery_unreachable`), and that line is read in a terminal — so the
    name in it has to be the same scrubbed one the window was given, not the
    name off the wire.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "reconnect", 0.01)
    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    refusing = Window(refuse=True)
    async with Client(refusing.mcp) as refusing_client:
        refusing.client = refusing_client
        session = wired(window=refusing)
        session.mesh.on_broadcast_event(FORGED_PEER, "hello")
        await writer_until(
            session,
            lambda: any(
                "a2a_delivery_unreachable" in record.getMessage()
                for record in caplog.records
            ),
            window=refusing,
        )

    said = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("a2a_delivery_unreachable")
    ]
    assert said, "a refused delivery left no line naming the peer"
    for line in said:
        assert f"peer={safe_name(FORGED_PEER)} " in line
        assert "\n" not in line and "\x1b" not in line, "the log line was forged too"


@pytest.mark.asyncio
async def test_the_line_a_presence_note_logs_is_scrubbed_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The fourth callback, and the one whose `what` is a sentence rather than a name.

    `on_agent_change` scrubbed the peer it *stores* and left the raw
    `card.agent_name` in the delivery's own description — which reaches a log
    line on the one path a presence note has when nobody is looking
    (`a2a_note_no_window … line=<what>`).  A name carrying a newline forged that
    line, which is the third reader `safe_name`'s docstring names and the same
    defect the three arrival callbacks were fixed for.

    The window is not the exposure here: `format_presence_line` renders the
    scrubbed name, so what is asserted is the log alone.
    """
    from slife2.plugins.a2a.mesh import AgentCard

    caplog.set_level(logging.DEBUG, logger="slife2.plugins.a2a.server")
    session = wired()  # no window: the note is drawn nowhere and said to the log
    session.mesh.on_agent_change(
        AgentCard(agent_name=AgentName(FORGED_PEER), status="online"), "online"
    )
    await drain_until_idle(session)

    said = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("a2a_note_no_window")
    ]
    assert said, "the note reached no window and left no line saying so"
    for line in said:
        assert f"line={safe_name(FORGED_PEER)} is online" in line
        assert "\n" not in line and "\x1b" not in line, "the log line was forged too"


@pytest.mark.asyncio
async def test_an_outbound_result_is_pushed_back_wearing_its_task_id(
    window: Window,
) -> None:
    session = wired(window=window)
    session.mesh.on_task_completion(TASK, "the poem", COMPLETED, PEER, "task")
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "task_response"
    assert f'"task_id": "{TASK}"' in text
    assert "completed async task" in text
    assert "the poem" in text


@pytest.mark.asyncio
async def test_a_peer_that_answered_with_a_failure_does_not_read_as_completed(
    window: Window,
) -> None:
    """**The peer's own word, and it is not the happy one.**

    `_reply_state` distinguishes three endings, and the callback carried one of
    them (`cancelled`) as a flag — so `TASK_STATE_FAILED`, which is what the SDK
    publishes when a peer's handler raises, arrived at the renderer as
    "not cancelled" and went into the conversation as "Peer X **completed**
    async task", in the same delivery that recorded `failed` on the task's row.
    The model was told the opposite of what happened, about a task it had asked
    for and would now not re-send.  The store and the sentence are one verdict
    or the sentence is a lie.
    """
    session = wired(window=window)
    session.mesh.on_task_completion(TASK, "the handler raised", FAILED, PEER, "task")
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert "failed async task" in text
    assert "completed" not in text
    assert "the handler raised" in text


@pytest.mark.asyncio
async def test_a_send_the_requester_ladder_gave_up_on_tells_the_conversation(
    window: Window, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The promise `peer_agent_send_message` makes is the one this keeps.**

    The tool promises that a result will arrive in this conversation, so a send
    that dies on the retry ladder with one `warning` leaves the model waiting
    for an arrival nothing will bring — and the task row `pending` for ever.
    The ladder's last word now takes the completion callback a terminal reply
    takes, wearing the failure's own words and marked `failed` so the envelope
    does not call it an answer.  The record is left `pending` on purpose: no
    reply arrived, so the peer's real ending is unknown, and a late terminal
    still routes and records `completed` over it (SDD Appendix C).
    """
    session = wired(window=window)
    # An id of this test's own: the store is the process's singleton, and a row
    # left behind under a shared id would be another test's surprise.
    unacked = "task-nobody-acknowledged"
    send = _OutboundSend(unacked, PEER, "session", "{}")
    send.attempts = _MAX_ATTEMPTS  # the ladder is spent before it starts
    get_store().record_send(unacked, PEER)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.0)

    await session.mesh._deliver(send)
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "task_response"
    assert f'"task_id": "{unacked}"' in text, "the id the model was given is here"
    assert "never reached" in text
    assert "never acknowledged" in text
    assert "completed async task" not in text, "nothing may be read as an answer"
    assert get_store().get(unacked).status == "pending", "a failure is not a verdict"


@pytest.mark.asyncio
async def test_a_first_publish_that_fails_does_not_start_the_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A send the caller was told failed must not be retried behind their back.

    `send_message` created the ladder before awaiting the first publish, so a
    dropped link raised "not connected" while the ladder published the same
    task a moment later — the peer executed work the model had been told was
    never sent.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    published: list[tuple] = []
    failures = [_NotConnected("A2A mesh is not connected.")]

    async def publish(*args, **kwargs) -> None:
        published.append(args)
        if failures:
            raise failures.pop()

    monkeypatch.setattr(mesh, "_publish_props", publish)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.01)

    with pytest.raises(_NotConnected, match="not connected"):
        await mesh.send_message(PEER, "hi")

    await asyncio.sleep(0.05)
    assert len(published) == 1, "the failed send was retried in the background"


@pytest.mark.asyncio
async def test_a_publish_that_may_have_left_hands_the_id_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A publish that raised after the client was touched is not "never sent".**

    aiomqtt waits for the packet (and a qos=1 PUBACK), so a timeout or a client
    error there means the broker may hold the request.  The ladder retries it
    under the same task id — the peer dedups one id — so the caller gets the id
    and reports `unverified`, the row stays pending, and the route stays open
    for the peer's real terminal.  Forgetting the send here would lose that
    answer and invite a second execution under a new id.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    published: list[tuple] = []

    async def publish(*args, **kwargs) -> None:
        published.append(args)
        if len(published) == 1:
            raise RuntimeError("PUBACK not received")

    monkeypatch.setattr(mesh, "_publish_props", publish)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.01)
    quick_retry(monkeypatch)

    task_id = await mesh.send_message(PEER, "hi")

    assert task_id, "an ambiguous first publish still names the task"
    assert get_store().get(task_id) is not None
    assert get_store().get(task_id).status == "pending"
    await asyncio.sleep(0.05)
    assert len(published) >= 2, "the ladder retried under the same task id"
    assert mesh._sends.get(task_id) is not None, "the route is still open"
    await mesh.disconnect()


@pytest.mark.asyncio
async def test_a_retry_cannot_overtake_the_first_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ladder exists early, but its first rung waits for the first publish.

    The task is created before the first publish so `disconnect` can see the
    send; without the gate, a first publish still awaiting PUBACK (aiomqtt's
    publish has no deadline of its own) would be overtaken by a retry — work
    left the process while the caller was about to be told it had not.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    published: list[tuple] = []
    gate = asyncio.Event()

    async def publish(*args, **kwargs) -> None:
        published.append(args)
        if len(published) == 1:
            await gate.wait()

    monkeypatch.setattr(mesh, "_publish_props", publish)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.001)
    quick_retry(monkeypatch)

    sending = asyncio.create_task(mesh.send_message(PEER, "hi"))
    await asyncio.sleep(0.05)
    assert len(published) == 1, "a retry overtook the first publish"

    gate.set()
    assert await sending  # the first publish landed
    await mesh.disconnect()


@pytest.mark.asyncio
async def test_a_cancelled_first_publish_keeps_the_route_for_a_late_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation is not "not sent": the publish may have reached the peer.

    The caller was cancelled, so no verdict is recorded; the correlation is
    kept so the peer's answer still routes, and the ladder — whose gate will
    never be set — is cancelled rather than left waiting for ever.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    gate = asyncio.Event()

    async def publish(*args, **kwargs) -> None:
        await gate.wait()

    monkeypatch.setattr(mesh, "_publish_props", publish)

    sending = asyncio.create_task(mesh.send_message(PEER, "hi"))
    await asyncio.sleep(0.01)
    sending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sending
    await asyncio.sleep(0)

    ((task_id, send),) = list(mesh._sends.items())
    assert get_store().get(task_id).status == "pending"
    assert any(
        route.task_id == task_id and route.round == send.round
        for route in mesh._corr_to_task.values()
    )
    await until(lambda: not send.loops, "the ladder was left waiting")
    await mesh.disconnect()


@pytest.mark.asyncio
async def test_a_name_probe_that_failed_is_not_a_free_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A probe that could not run is not a probe that found nothing**
    (SDD Appendix C).

    `_probe_own_name` answers the one verdict nothing else on the wire can:
    whether another agent already holds this name.  Answering `None` when its
    own connection failed read as "the name is free", and a name held in
    duplicate is exactly the case the check exists for — every task sent to it
    would be executed twice.  The failure is the connect's now, named for the
    broker the probe could not ask.
    """

    class Refusing:
        def __init__(self, **kwargs: Any) -> None:
            raise OSError("the broker refused the probe connection")

    mesh = A2AMesh(default_config().peer_agent, AGENT)
    monkeypatch.setattr("slife2.plugins.a2a.mesh.aiomqtt.Client", Refusing)

    with pytest.raises(RuntimeError, match="name probe"):
        await mesh.connect()


@pytest.mark.asyncio
async def test_the_name_probe_bounds_its_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CONNACK wait runs outside the probe's own read window.

    aiomqtt 2.5 has no default timeout (`Client(timeout=None)`), so a broker
    that accepts TCP but never answers would hold the probe — and the session
    lock around it — without a deadline.  The timeout passed to the client is
    the mesh's own connect budget.
    """
    captured: dict[str, Any] = {}

    class Capturing:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        async def __aenter__(self) -> None:
            raise OSError("stop before connecting")

        async def __aexit__(self, *exc: object) -> None:
            return None

    mesh = A2AMesh(default_config().peer_agent, AGENT)
    monkeypatch.setattr("slife2.plugins.a2a.mesh.aiomqtt.Client", Capturing)

    with pytest.raises(RuntimeError, match="name probe"):
        await mesh._probe_own_name()

    assert captured["timeout"] == _T.timeouts.deliver.mqtt_connect


@pytest.mark.asyncio
async def test_a_failed_retry_publish_is_a_warning_naming_the_task_and_attempt(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """**An attempt that failed is not an attempt that has not run.**

    Each failed rung of the retry ladder was a `debug` line with a `continue`,
    so the attempt's failure was invisible until the whole budget ran out — and
    the two failures tell an operator different things: one peer that never
    hears, against a broker this process cannot publish to at all.  The warning
    names the task and which rung it was on.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    send = _OutboundSend("task-a-retry-that-failed", PEER, "session", "{}")

    async def lands(topic: str, payload: str, props: Any, *, qos: int = 1) -> None:
        return None

    real = mesh._publish_attempt
    rungs = 0

    async def refuse_the_first(send_: _OutboundSend, corr: str) -> None:
        """One rung that cannot be published, and then a link that works.

        Only the first, because a failed publish does not spend the ladder
        (`_deliver`): a fake that refused every publish would leave the loop
        retrying this rung for ever, which is the *point* of that fix and not
        something this test is about.
        """
        nonlocal rungs
        rungs += 1
        if rungs == 1:
            raise RuntimeError("the broker refused the publish")
        await real(send_, corr)

    monkeypatch.setattr(mesh, "_publish_props", lands)
    monkeypatch.setattr(mesh, "_publish_attempt", refuse_the_first)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.0)
    quick_retry(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="slife2.plugins.a2a.mesh"):
        await mesh._deliver(send)

    failed = [
        record.getMessage()
        for record in caplog.records
        if "a2a_delivery_retry_failed" in record.getMessage()
    ]
    assert failed, "a failed retry left no trace beyond the exhausted ladder"
    assert all(send.task_id in line for line in failed), "the task is not named"
    assert any("attempt=2" in line for line in failed), "the rung is not named"


@pytest.mark.asyncio
async def test_a_publish_that_never_left_still_spends_an_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The profile counts what the broker did not accept.**

    `_publish_props` answers ``A2A mesh is not connected.`` while the outbound
    client is mid-reconnect, and the retry profile's retry-eligible conditions
    include "publish not accepted by the client/broker path" until
    ``max_attempts``.  The budget therefore moves, and the ladder's last word
    reaches the conversation instead of retrying a dead link for ever.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    send = _OutboundSend("task-the-link-was-down-for", PEER, "session", "{}")

    async def a_link_that_drops(send_: _OutboundSend, corr: str) -> None:
        raise RuntimeError("A2A mesh is not connected.")

    done: list[tuple[Any, ...]] = []
    mesh.on_task_completion = lambda *args: done.append(args)
    monkeypatch.setattr(mesh, "_publish_attempt", a_link_that_drops)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.0)
    quick_retry(monkeypatch)

    await mesh._deliver(send)

    assert send.attempts == _MAX_ATTEMPTS, "the failed publishes were not counted"
    assert done and done[0][2] == UNREACHABLE, "and the ladder ended in words"


@pytest.mark.asyncio
async def test_a_reconnect_does_not_destroy_a_send_still_on_the_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A broker blip must not eat a message the conversation was promised.**

    A connect attempt on a mesh whose link had just dropped began with
    `disconnect()`, which cancelled every `_deliver` task and cleared the
    correlation routes — so a send that was between two rungs of its ladder
    (with both `peer_agent_send_message`'s promise that the result will arrive
    in this conversation and the retry profile still standing) died there: no terminal
    reply could route afterwards (`a2a_reply_unknown_corr`, its correlation
    gone), no `UNREACHABLE` notice came out of the ladder, and the task row
    stayed `pending` for ever.  The teardown a *reconnect* makes is a revival —
    the mesh is being rebuilt, not abandoned — so the ladder rides over it and
    the message goes out when the link is back.

    The connect is driven to its teardown and no further: the name probe is what
    runs next, and a name held elsewhere is a `RuntimeError` with no broker to
    dial.
    """

    async def the_name_is_taken() -> str:
        return "another A2A instance holds the name"

    mesh = A2AMesh(default_config().peer_agent, AGENT)
    monkeypatch.setattr(mesh, "_probe_own_name", the_name_is_taken)
    send = _OutboundSend("task-in-flight-over-a-reconnect", PEER, "session", "{}")
    # A working frame arrived; the terminal is still owed, so this is a send
    # a reconnect must not forget.
    send.delivered = True
    mesh._sends[send.task_id] = send
    mesh._corr_to_task["corr-over-reconnect"] = _Route(
        send.task_id, send.round, send.agent, "task"
    )

    with pytest.raises(RuntimeError, match="holds the name"):
        await mesh.connect()

    assert send.task_id in mesh._sends, "the reviving teardown dropped the send"
    assert mesh._corr_to_task.get("corr-over-reconnect") == _Route(
        send.task_id, send.round, send.agent, "task"
    ), "and its reply can no longer route"


@pytest.mark.asyncio
async def test_a_teardown_that_ends_a_send_tells_the_conversation(
    window: Window,
) -> None:
    """**A cancellation was the one exit that reached nobody.**

    `_deliver`'s contract is that the ladder's ending is told to the
    conversation and not only to the log — a task row stays `pending` for ever
    otherwise, over a message `peer_agent_send_message` promised a result for.  A
    teardown that ends a ladder takes the same callback a terminal reply takes,
    wearing `UNREACHABLE`: no peer said anything, and whether the peer has the
    message is exactly what is unknown once the mesh has gone.
    """
    session = wired(window=window)
    send = _OutboundSend(TASK, PEER, "session", "{}")
    session.mesh._sends[send.task_id] = send
    loop = asyncio.create_task(session.mesh._deliver(send))
    send.loops.add(loop)
    await asyncio.sleep(0)  # on the ladder, waiting out its first interval

    await session.mesh.disconnect()
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "task_response"
    assert f'"task_id": "{TASK}"' in text, "the id the model was given is here"
    assert "never reached" in text, "it must not read as a peer's answer"
    assert "mesh went down while this was still being sent" in text


@pytest.mark.asyncio
async def test_a_teardown_after_an_acknowledgement_does_not_say_never_reached(
    window: Window,
) -> None:
    """**The peer already has the task; the notice must not invite a resend.**

    A reply arrived before the teardown (a `working` frame sets `delivered`), so
    whether the peer received the request is not unknown — it is known.  The
    result is still lost with the routes the teardown drops, and that part is
    said; what must not be said is "never reached… send it again", which
    duplicates work the peer is already doing.
    """
    session = wired(window=window)
    send = _OutboundSend(TASK, PEER, "session", "{}")
    session.mesh._sends[send.task_id] = send
    loop = asyncio.create_task(session.mesh._deliver(send))
    send.loops.add(loop)
    await asyncio.sleep(0)  # on the ladder, waiting out its first interval
    send.delivered = True  # the acknowledgement that arrived while it waited

    await session.mesh.disconnect()
    await drain_until_idle(session, window=window)

    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "task_response"
    assert f'"task_id": "{TASK}"' in text
    assert "never reached" not in text, "the peer answered before the mesh went"
    assert "acknowledged this task" in text
    assert "Do not send it again" in text


class _OneMessageBroker:
    """An `aiomqtt.Client` that hands over one message and then closes.

    The outbound loop's reconnect cycle is not worth reproducing; what it needs
    is a client whose reader ends for a reason the loop can answer, which is
    `__aexit__` setting `_closing` on the mesh it belongs to.
    """

    def __init__(self, msg: Any, mesh: A2AMesh) -> None:
        self._msg = msg
        self._mesh = mesh
        self.entries = 0
        #: What the loop asked to be subscribed to: `(topic, qos, options)`.
        self.subscriptions: list[tuple[str, int, Any]] = []

    async def __aenter__(self) -> _OneMessageBroker:
        self.entries += 1
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        self._mesh._closing = True
        return False

    async def subscribe(
        self,
        topic: str,
        qos: int = 0,
        options: Any = None,
    ) -> None:
        self.subscriptions.append((topic, qos, options))

    @property
    def messages(self) -> AsyncIterator[Any]:
        async def reading() -> AsyncIterator[Any]:
            yield self._msg

        return reading()


@pytest.mark.asyncio
async def test_a_handler_bug_in_the_outbound_loop_is_logged_not_read_as_a_drop(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """**A bug in a reply handler used to look exactly like a dropped line.**

    `AttributeError` and `ValueError` were caught beside `MqttError` and thrown
    away as transport noise — which is what a handler reading a key a body no
    longer carries raises.  So the client reconnected with nobody the wiser, and
    the clause below, written to log exactly this class of failure, could never
    see one.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)

    async def bug(_msg: Any) -> None:
        raise AttributeError("a body with no 'result' at all")

    monkeypatch.setattr(mesh, "_handle_message", bug)
    broker = _OneMessageBroker(
        FakeMessage("a2a/v1/reply/org/unit/jack/s1", b"{}"), mesh
    )
    monkeypatch.setattr(
        "slife2.plugins.a2a.mesh.aiomqtt.Client", lambda **kwargs: broker
    )

    with caplog.at_level(logging.ERROR, logger="slife2.plugins.a2a.mesh"):
        await mesh._run_outbound()

    assert broker.entries == 1
    assert any(
        "a2a_outbound_loop_error" in record.getMessage() and record.exc_info is not None
        for record in caplog.records
    ), "the handler bug left no trace anywhere"


@pytest.mark.asyncio
async def test_a_reply_the_classifier_cannot_read_is_the_tasks_ending() -> None:
    """**A shape the SDK's classifier raises on is the unclassified path.**

    `classify_reply` reads `.get` off whatever `result`, `statusUpdate` or
    `error` holds, so a list, a number or a string there raises
    `AttributeError` — which used to escape to the outbound loop and cost a
    live connection, the roster and a resubscribe for one malformed reply.
    The raise is caught beside the call and routed where an unclassifiable
    reply already goes: the task ends `failed` with the sentence that says
    this build cannot read it, and the send is forgotten (SDD Appendix C).
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    done: list[tuple[Any, ...]] = []
    mesh.on_task_completion = lambda *args: done.append(args)

    shapes = (
        {"result": []},
        {"result": {"statusUpdate": 42}},
        {"error": "boom"},
    )
    for index, shape in enumerate(shapes):
        task_id = f"task-unreadable-{index}"
        corr = f"corr-unreadable-{index}"
        send = _OutboundSend(task_id, PEER, "session", "{}")
        mesh._sends[task_id] = send
        mesh._corr_to_task[corr] = _Route(task_id, send.round, send.agent, "task")
        get_store().record_send(task_id, PEER)

        mesh._handle_reply(
            FakeMessage(
                "a2a/v1/reply/org/unit/jack/s1",
                json.dumps(shape).encode(),
                corr=corr,
            )
        )

        assert get_store().get(task_id).status == "failed"
        assert task_id not in mesh._sends, "the unreadable answer is still an ending"
        assert done[-1][0] == task_id
        assert done[-1][2] == FAILED
        assert "cannot read" in done[-1][1]


@pytest.mark.asyncio
async def test_a_malformed_reply_does_not_reconnect_the_outbound_client(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """**One malformed reply is one task's ending, not one reconnect.**

    The classifier's raise used to reach `_run_outbound`'s handler clause,
    which logs it and then leaves the client — so the loop dialled again,
    cleared the roster and resubscribed over a reply it could have settled.
    The reply is settled here instead, and the client the loop opened is the
    only one it needed.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    task_id = "task-malformed-on-the-loop"
    corr = "corr-malformed-on-the-loop"
    send = _OutboundSend(task_id, PEER, "session", "{}")
    mesh._sends[task_id] = send
    mesh._corr_to_task[corr] = _Route(task_id, send.round, send.agent, "task")
    get_store().record_send(task_id, PEER)
    done: list[tuple[Any, ...]] = []
    mesh.on_task_completion = lambda *args: done.append(args)

    broker = _OneMessageBroker(
        FakeMessage(
            "a2a/v1/reply/org/unit/jack/s1",
            json.dumps({"result": {"statusUpdate": 42}}).encode(),
            corr=corr,
        ),
        mesh,
    )
    monkeypatch.setattr(
        "slife2.plugins.a2a.mesh.aiomqtt.Client", lambda **kwargs: broker
    )

    with caplog.at_level(logging.ERROR, logger="slife2.plugins.a2a.mesh"):
        await mesh._run_outbound()

    assert broker.entries == 1, "the malformed reply cost a reconnect"
    assert not any(
        "a2a_outbound_loop_error" in record.getMessage() for record in caplog.records
    ), "the reply was read as a handler bug rather than settled"
    assert done and done[0][2] == FAILED
    assert get_store().get(task_id).status == "failed"


@pytest.mark.parametrize("subagent", ["", "child"])
@pytest.mark.asyncio
async def test_a_member_does_not_receive_its_own_broadcast(
    monkeypatch: pytest.MonkeyPatch, subagent: str
) -> None:
    """**No Local keeps an event off its publisher's own subscription.**

    The outbound client publishes broadcasts and group events and subscribes
    their topics on the same connection, so without the MQTT v5 subscription
    option the broker hands the member back its own publication — a handler
    call, a queue entry, a channel and only then the `sender` comparison that
    throws it away.  No Local is the promise that it never arrives.

    **Two exact topics, not the old wildcard.**  `broadcast` is everyone's and
    `member:<own>` is this member's alone; the wildcard would have delivered
    every group's traffic to every member of the namespace.  The readiness
    card comes from the responder's *other* connection, and replies come from a
    peer, so neither of those subscriptions is No Local.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT, subagent=subagent)
    broker = _OneMessageBroker(
        FakeMessage("a2a/v1/event/org/unit/broadcast", b"{}"), mesh
    )
    monkeypatch.setattr(
        "slife2.plugins.a2a.mesh.aiomqtt.Client", lambda **kwargs: broker
    )

    await mesh._run_outbound()

    broadcast = mesh._topics.event("broadcast")
    directed = mesh._topics.event(f"member:{mesh.agent_name}")
    events = [sub for sub in broker.subscriptions if sub[0] in (broadcast, directed)]
    assert sorted(sub[0] for sub in events) == sorted([broadcast, directed])
    assert not any(sub[0] == mesh._topics.event("+") for sub in broker.subscriptions), (
        "the wildcard would deliver every group's traffic to every member"
    )
    for _, qos, options in events:
        assert qos == 0, "qos and options cannot be combined; the QoS rides options"
        assert options is not None, "the event subscription carries no options"
        assert options.noLocal is True, "the broker would echo our own publication"
        assert options.QoS == 1, "the subscription's QoS moved into the options"


@pytest.mark.asyncio
async def test_a_presence_change_is_drawn_and_a_heartbeat_is_not(
    window: Window,
) -> None:
    """A note, and not a message: no turn, no channel, and nothing for the model.

    This is where presence stopped being something the conversation is told.  A
    peer coming online asks the model for nothing — the peer that wants to be
    answered sends a task, and the roster is `peer_agent_list`' answer — so the
    line goes to the window that is showing the agent and stops there.
    """
    session = wired(window=window)
    card = AgentCard(agent_name=AgentName(PEER), status="online")
    session.mesh.on_agent_change(card, "status_change")
    session.mesh.on_agent_change(card, "online")
    await drain_until_idle(session, window=window)

    assert window.handed == [], "presence is not a turn, and wears no channel"
    # Addressed to the agent whose window it is — the peer is in the words, as
    # it is for every line: `Session.post`'s `peer` is who the line is *about*,
    # and only a message needs a channel name (`channel_for`).
    assert window.noted == [{"agent": AGENT, "text": "⚡ jill online"}]


@pytest.mark.asyncio
async def test_a_presence_line_with_no_window_to_draw_it_goes_nowhere() -> None:
    """A line is not a message, and is not retried or carried anywhere.

    A message that reached no conversation is a hard failure, because a message
    *is* work for the conversation.  A line about a moment is not: running a
    model turn for one costs a call to tell somebody a fact they cannot act on,
    so it is dropped and the log says so (`a2a_note_no_window`).
    """
    session = wired()
    session.mesh.on_agent_change(
        AgentCard(agent_name=AgentName(PEER), status="online"), "online"
    )
    await drain_until_idle(session)

    assert session.queue.empty(), "and nothing was left behind for a retry"


@pytest.mark.asyncio
async def test_an_empty_result_pushes_nothing(window: Window) -> None:
    session = wired(window=window)
    session.mesh.on_task_completion(TASK, "", COMPLETED, PEER, "task")
    await drain_until_idle(session, window=window)
    assert window.handed == []


@pytest.mark.asyncio
async def test_a_message_is_handed_to_the_window(window: Window) -> None:
    """SDD §5.4's policy, and there is one road in it: the window is where a message
    becomes a turn somebody sees, and a conversation with no window is not a
    conversation with fewer readers — it is one nobody is running."""
    session = wired(window=window)
    session.mesh.on_inbound_task(PEER, "hello", TASK)
    await drain_until_idle(session, window=window)

    assert len(window.handed) == 1


@pytest.mark.asyncio
async def test_a_refusing_window_is_a_failure_and_nothing_else_is_tried(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The fallback is gone, so a refusal is the end of that message.

    It used to be handed to the agent server — a turn nobody was watching, run
    because the window was not there — which is the one outcome a channel whose
    whole point is the terminal must not have.  What a caller gets now is a
    failure it cannot mistake for success, logged where the peer it belongs to is
    named, and **settled as rejected**: the peer already has the `submitted`
    acknowledgment, so its retry ladder has stopped and nothing but this terminal
    would tell it the message never landed.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "reconnect", 0.01)
    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    settled: list[tuple[str, str, str]] = []

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        settled.append((task_id, outcome, text))
        return "ok"

    monkeypatch.setattr(A2AMesh, "task_response", task_response)
    refusing = Window(refuse=True)
    async with Client(refusing.mcp) as window_client:
        refusing.client = window_client
        session = wired(window=refusing)
        session.mesh.on_inbound_task(PEER, "hello", TASK)
        await writer_until(
            session,
            lambda: any(
                "a2a_delivery_unreachable" in record.getMessage()
                for record in caplog.records
            ),
            window=refusing,
        )

    assert refusing.handed == []
    assert session.queue.empty(), "a peer's message is not this plugin's to retry"
    assert any(
        "a2a_delivery_unreachable" in record.getMessage()
        and PEER in record.getMessage()
        for record in caplog.records
    )
    assert settled and settled[0][:2] == (TASK, REJECTED)
    assert "window" in settled[0][2]


@pytest.mark.asyncio
async def test_a_bare_message_is_completed_only_when_the_window_takes_it(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """**`completed` means the conversation has it**, not that the process did.

    A bare message has no answer to wait for, so its round used to end at the
    enqueue — before any window was asked.  It now ends where its delivery does,
    and the writer is the one that says so.
    """
    settled: list[tuple[str, str, str]] = []

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        settled.append((task_id, outcome, text))
        return "ok"

    monkeypatch.setattr(A2AMesh, "task_response", task_response)
    session = wired(window=window)
    session.mesh.on_inbound_task(PEER, "hello", TASK, kind="message")
    await drain_until_idle(session, window=window)

    assert window.handed and window.handed[-1]["text"] == (
        f"{marker(REMOTE, PEER, None, 'message')}hello"
    )
    assert settled == [(TASK, COMPLETED, "")]


@pytest.mark.asyncio
async def test_a_bare_message_no_window_takes_is_rejected(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The same ending a task gets, for the same reason: the peer is owed it."""
    monkeypatch.setattr(_T.timeouts.pacing, "reconnect", 0.01)
    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    settled: list[tuple[str, str, str]] = []

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        settled.append((task_id, outcome, text))
        return "ok"

    monkeypatch.setattr(A2AMesh, "task_response", task_response)
    refusing = Window(refuse=True)
    async with Client(refusing.mcp) as window_client:
        refusing.client = window_client
        session = wired(window=refusing)
        session.mesh.on_inbound_task(PEER, "hello", TASK, kind="message")
        await writer_until(
            session,
            lambda: any(
                "a2a_delivery_unreachable" in record.getMessage()
                for record in caplog.records
            ),
            window=refusing,
        )

    assert refusing.handed == []
    assert settled and settled[0][:2] == (TASK, REJECTED)
    assert "window" in settled[0][2]


@pytest.mark.asyncio
async def test_one_bad_message_does_not_end_the_writer(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    window: Window,
) -> None:
    """The writer is one task per agent and nothing watches it until shutdown,
    so a raise escaping the loop used to kill it *silently*: the mesh still
    looked connected, and every later arrival queued behind a writer that no
    longer existed.  One undeliverable message is dropped, logged, and the loop
    goes on to the next."""
    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    real_hand_over = a2a_server.hand_over
    calls = {"n": 0}

    async def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("the mesh callback blew up")
        return await real_hand_over(*args, **kwargs)

    monkeypatch.setattr(a2a_server, "hand_over", flaky)

    session = wired()
    session.post("first", PEER, "a message from jill")
    session.post("second", PEER, "a message from jill")
    # `drain_until_idle` cancels the writer at the end, so a writer that died on
    # the first message would fail this call rather than reaching the asserts.
    await drain_until_idle(session, window=window)

    assert window.handed == [
        {"agent": AGENT, "text": "second", "channel": f"peer_agent:{PEER}"}
    ]
    assert any(
        "a2a_delivery_failed" in record.getMessage() for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_hand_over_that_did_not_come_back_leaves_the_task_round_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """**An unverified delivery is not a rejection.**

    A hand-over whose call did not come back may already have put the message
    in the conversation (`DeliveryFailed.unknown`).  Settling that as `rejected`
    told the peer a task it was working on was dead, and the model's later
    `task_response` was then refused because the task was terminal.  A task
    round therefore stays open — the model's own answer is what settles it —
    while a bare message, which has no later answer, is still settled so the
    peer knows whether to re-send.
    """
    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    settled: list[tuple[str, str, str]] = []

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        settled.append((task_id, outcome, text))
        return "ok"

    async def did_not_come_back(*args: Any, **kwargs: Any) -> None:
        raise DeliveryFailed(
            AGENT,
            "the hand-over did not come back, so it was not repeated",
            unknown=True,
        )

    monkeypatch.setattr(a2a_server, "hand_over", did_not_come_back)
    monkeypatch.setattr(A2AMesh, "task_response", task_response)

    session = wired()
    session.mesh.on_inbound_task(PEER, "hello", TASK)
    await writer_until(
        session,
        lambda: any(
            "a2a_delivery_unverified" in record.getMessage()
            for record in caplog.records
        ),
    )

    assert settled == [], "an unverified task round was settled as an outcome"
    assert any(
        "a2a_delivery_unverified" in record.getMessage()
        and f"task={TASK}" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_persistent_task_waits_for_its_window_instead_of_rejecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**An absent window is not a decided task.**  The broker holds the
    session; the writer holds the arrival, ahead of the queue, until a window
    takes it — and it is the same words, not a second delivery."""
    calls: list[str] = []

    async def flaky(
        _config: Any,
        _agent: str,
        text: str,
        _channel: str,
        *,
        what: str = "",
        window_client: Any = None,
    ) -> None:
        calls.append(text)
        if len(calls) == 1:
            raise DeliveryFailed(AGENT, "no window is showing it", unknown=False)

    monkeypatch.setattr(a2a_server, "hand_over", flaky)
    monkeypatch.setattr(_T.timeouts.pacing, "reconnect", 0.01)
    session = wired()
    session.mesh._persistent = True
    session.mesh.on_inbound_task(PEER, "hello", TASK)

    await writer_until(session, lambda: len(calls) >= 2)

    assert len(calls) == 2
    assert calls[0] == calls[1], "the held arrival was re-queued as new words"


@pytest.mark.asyncio
async def test_a_message_whose_hand_over_did_not_come_back_is_still_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message has no later answer, so its round is where the truth ends.

    The task case waits because the model's own `task_response` can still
    settle it.  A bare message is owed only "the conversation has it", and no
    `task_response` will come for one — so leaving it open would be a round
    nobody ends, and `rejected` is the answer that tells its sender to re-send.
    """
    settled: list[tuple[str, str, str]] = []

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        settled.append((task_id, outcome, text))
        return "ok"

    async def did_not_come_back(*args: Any, **kwargs: Any) -> None:
        raise DeliveryFailed(AGENT, "the hand-over did not come back", unknown=True)

    monkeypatch.setattr(a2a_server, "hand_over", did_not_come_back)
    monkeypatch.setattr(A2AMesh, "task_response", task_response)

    session = wired()
    session.mesh.on_inbound_task(PEER, "hello", TASK, kind="message")
    await drain_until_idle(session)

    assert settled and settled[0][:2] == (TASK, REJECTED)


# ── the orphan notice, which is nobody's but this plugin's ──────────────────
#
#  The one message here that no peer will ever re-send, and the one the plugin
#  says unprompted.  What it must not do is wait for the peers a *turn* needs at
#  the moment it is found: the hub waits for every plugin, so it is up after
#  this one, and a hand-over awaited from the lifespan would be either lost or
#  running a 600-second turn inside a 90-second readiness deadline.


async def writer_until(
    session: Session,
    done: Callable[[], bool],
    *,
    window: Window | None = None,
    agent: AgentServer | None = None,
) -> None:
    """Run the writer until *done*, and cancel it the way the lifespan does.

    `drain_until_idle` is the wrong tool for a retry: a notice that came back
    "nothing was written" leaves the queue while it waits, so an empty queue is
    not the end of the story — which is the whole point of the retry.  It is
    also the wrong tool for a turn whose side effect is what the test waits
    for: the queue is empty as soon as the item is dequeued, and the turn runs
    after that.  Waiting on the effect is what makes the assertion about the
    turn rather than about how loaded the machine was.

    `agent` is the peer a member's turn needs; `window` is the peer an agent's
    delivery needs.  A test that needs neither passes neither.
    """
    task = asyncio.create_task(
        _drain(
            session,
            default_config(),
            window.client if window else None,
            agent.client if agent else None,
        )
    )
    deadline = (  # timeouts: the value this test is built around, not a budget
        asyncio.get_running_loop().time() + 10.0
    )  # timeouts: the value this test is built around, not a budget
    while not done():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("the writer never did what the test waited for")
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_the_queue_is_bounded_so_a_peer_cannot_grow_this_process() -> None:
    session = wired()
    for index in range(MAX_QUEUED + 5):
        session.mesh.on_inbound_task(PEER, f"message {index}", "")
    assert session.queue.qsize() == MAX_QUEUED
    # The oldest went, which is the one whose moment has most likely passed.
    first = session.queue.get_nowait()
    assert first[0] != f"{marker(REMOTE, PEER, None, 'message')}message 0"


# ── the plugin: what it offers, and to whom ─────────────────────────────────


def build(**overrides: Any) -> FastMCP:
    """The plugin with no broker to dial and no peers to reach."""
    config = default_config()
    if overrides.pop("on_the_mesh", False):
        object.__setattr__(config, "peer_agent", settings(**overrides))
    return build_server(source=lambda: config, connecting=False)


@pytest.mark.asyncio
async def test_the_mesh_tools_are_the_models_and_nothing_else_is() -> None:
    """The model-facing tools: the peer verbs, the groups, and the organization.

    There is no `system_health` tool: `peer_agent_list` reports the mesh's
    state.

    `join` is here and is deliberately not one of them: it crosses a process
    boundary for a *window* (it is held open, and holding it is what keeps the
    agent on the mesh), so it carries no audience and the hub leaves it out of
    the tool set — the arrangement `slife2.plugins.tui.server`'s `attach` has.
    """
    tools = await build().list_tools()
    by_name = {t.name: t for t in tools}
    model_names = [
        ORGANIZATION_CREATE,
        ORGANIZATION_GET,
        ORGANIZATION_LIST,
        ORGANIZATION_REMOVE,
        ORGANIZATION_SET,
        PEER_BROADCAST,
        PEER_CANCEL_TASK,
        PEER_TAKE_POST,
        PEER_LEAVE_POST,
        PEER_CONTINUE_TASK,
        PEER_GROUP_LEAVE,
        PEER_GROUP_LIST,
        PEER_GROUP_MEMBER_LIST,
        PEER_GROUP_REMOVE,
        PEER_GROUP_SEND_MESSAGE,
        PEER_GROUP_SET,
        PEER_LIST,
        PEER_SEND_MESSAGE,
        PEER_TASK_LIST,
        PEER_TASK_RESPONSE,
    ]
    # The approval verb is private: the `_approve` gate calls it, the model
    # never does, so it is listed beside `join`/`forget` rather than among the
    # model's tools.
    assert sorted(by_name) == sorted(
        [FORGET, JOIN, PEER_APPROVAL_REQUEST, *model_names]
    )

    model_tools = [name for name, tool in by_name.items() if for_the_model(tool.meta)]
    assert sorted(model_tools) == sorted(model_names)
    assert not for_the_model(by_name[JOIN].meta), "a window's call, not the model's"
    assert not for_the_model(by_name[FORGET].meta), (
        "and a removal's is the agent server's"
    )
    # **Schema over prompt**: the prompt says what the conversation is; the one
    # thing no conversation can state about itself is that ending a turn sends
    # nothing, so the tool that *is* the reply says so.
    assert "A reply is this call" in by_name[PEER_SEND_MESSAGE].description
    # The remote roster is not authoritative, so its schema says the id is
    # acceptance: `status` stays unverified until a reply arrives.
    assert "'unverified'" in by_name[PEER_SEND_MESSAGE].description
    assert "not on the roster" in by_name[PEER_SEND_MESSAGE].description


@pytest.mark.asyncio
async def test_the_local_instance_serves_the_local_network() -> None:
    """One module, two networks, and the second one's vocabulary is its own.

    **This is the whole of what "two instances" means**, and the tool names are
    where it is visible: a model that has a maker's four `a2a_*` tools in front of
    it must be handed `subagent_*` for the network its own subagents are on, or
    the names it leans on to tell the two apart are the same names.

    The *descriptions* move with them, which is the half that is easy to leave
    behind: a tool called `subagent_send_message` that says it sends to "a peer
    on the A2A mesh" teaches a model the opposite of what its name says.

    **And the subagent network's words are a *member's*, not only its maker's.**
    A subagent reads this description in the very turn a message is run for it —
    its answer to a task is a call to this tool — so "one of your subagents"
    would be false for half its readers: a subagent has none, and what it
    addresses is its maker and its siblings.  What is said is *member*, and the
    network is named `subagent`, which is this project's word for it rather than
    the gloss the design talks about it with.
    """
    tools = await build_server(net=LOCAL, connecting=False).list_tools()
    by_name = {t.name: t for t in tools}

    local_tools = [
        LOCAL.tool(verb)
        for verb in (
            SEND_MESSAGE,
            CANCEL_TASK,
            CONTINUE_TASK,
            LIST,
            BROADCAST,
            TASK_LIST,
            TASK_RESPONSE,
            GROUP_SET,
            GROUP_LIST,
            GROUP_MEMBER_LIST,
            GROUP_REMOVE,
            GROUP_LEAVE,
            GROUP_SEND_MESSAGE,
        )
    ]
    assert sorted(by_name) == sorted([FORGET, JOIN, *local_tools])
    assert PEER_SEND_MESSAGE not in by_name, "and not the remote network's names"

    send = by_name[LOCAL.tool(SEND_MESSAGE)]
    assert send.description.startswith(
        "Send a message to another member of your subagent network —"
    )
    assert "A reply is this call" in send.description, (
        "the fact a subagent cannot learn from its prompt: a turn's text is not sent"
    )
    # The addressee is named for both readers, because both of them send: the
    # maker's subagents, and — for a subagent — the agent that made it.
    assert "your agent if you are one of them" in send.description
    assert LOCAL.marker in send.description, "its own envelope, in its own text"
    assert LOCAL_AGENT.marker in send.description, (
        "and the maker's, because both answer this conversation"
    )
    assert REMOTE.marker not in send.description
    assert "on the A2A mesh" not in send.description, "not the remote network's words"
    assert "agent on your subagent" not in send.description, (
        "nor the wrong word for them"
    )
    # **The refusal and the async truth are in the schema**, because a model can
    # only learn them from the tool it is about to call: a name outside the
    # roster is refused, and the id is acceptance rather than delivery.
    assert "refused before" in send.description
    assert LOCAL.tool(LIST) in send.description
    assert "'unverified'" in send.description
    assert LOCAL.tool(SEND_MESSAGE) in by_name[LOCAL.tool(BROADCAST)].description
    # The other two say *member* for the same reason, and one of them is the
    # question a model asks before it has a name to use at all.
    roster = by_name[LOCAL.tool(LIST)]
    assert roster.description.startswith("List the members of your subagent network")
    assert "the agents on your" not in roster.description
    assert (
        "every member of your subagent network"
        in by_name[LOCAL.tool(BROADCAST)].description
    )
    # The group tools keep the same vocabulary, and their envelope is the
    # network's group marker — never the remote one.
    group_set = by_name[LOCAL.tool(GROUP_SET)]
    assert "members of your subagent network" in group_set.description
    assert "group list learns the roster" in group_set.description
    group_send = by_name[LOCAL.tool(GROUP_SEND_MESSAGE)]
    assert "@name" in group_send.description
    assert "@all" in group_send.description
    assert "@所有人" in group_send.description
    assert "every other member" in group_send.description
    assert LOCAL.group_marker in group_send.description
    assert REMOTE.group_marker not in group_send.description
    assert "`from` (the sender), the group and its owner" in group_send.description
    assert "members are a" in group_send.description
    assert "separate read" in group_send.description
    assert LOCAL.tool(GROUP_MEMBER_LIST) in group_send.description
    assert LOCAL.tool(GROUP_MEMBER_LIST) in by_name[LOCAL.tool(GROUP_LIST)].description
    assert "members" in by_name[LOCAL.tool(GROUP_MEMBER_LIST)].description


@pytest.mark.asyncio
async def test_a_call_that_does_not_say_whose_mesh_it_is_is_refused() -> None:
    """A shared process cannot guess the agent, and the name *is* the identity."""
    async with Client(build()) as client:
        with pytest.raises(ToolError, match="did not say which conversation"):
            await client.call_tool(PEER_LIST, {})


@pytest.mark.asyncio
async def test_a_machine_with_no_section_is_told_so_rather_than_dialled() -> None:
    async with Client(build()) as client:
        answer = await client.call_tool(PEER_LIST, {}, meta=conversation_meta(AGENT))
    assert answer.data["agents"] == []
    assert "no `peer_agent:` section" in answer.data["error"]


@pytest.mark.asyncio
async def test_an_invented_message_type_is_refused() -> None:
    """The schema says which three words are allowed, so the refusal names them."""
    async with Client(build(on_the_mesh=True)) as client:
        with pytest.raises(ToolError, match="Input should be 'message'"):
            await client.call_tool(
                PEER_SEND_MESSAGE,
                {"agent_name": PEER, "message": "hi", "message_type": "invented"},
                meta=conversation_meta(AGENT),
            )


@pytest.mark.asyncio
async def test_a_task_response_without_a_task_id_is_refused() -> None:
    async with Client(build(on_the_mesh=True)) as client:
        with pytest.raises(ToolError, match="task_id is required"):
            await client.call_tool(
                PEER_TASK_RESPONSE,
                {"agent_name": PEER, "outcome": "completed", "message": "done"},
                meta=conversation_meta(AGENT),
            )


@pytest.mark.asyncio
async def test_a_task_response_settles_the_task_in_the_same_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The response call is the settlement, and there is no second step.**

    A model that decides to answer a task it was given calls
    `peer_agent_task_response`; the tool resolves that round's bridge
    (`A2AMesh.task_response`) before it returns, so the peer's status leaves in
    the same call.  The harness only ever delivered the inbound message — it
    has no part in settling a task (`_drain` no longer speaks for a turn).
    """
    settled: list[tuple[str, str, str]] = []

    async def connect(self: Any) -> None:
        self._connected = True

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        settled.append((task_id, outcome, text))
        return "ok"

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "task_response", task_response)

    async with Client(build(on_the_mesh=True)) as client:
        answer = await client.call_tool(
            PEER_TASK_RESPONSE,
            {
                "agent_name": PEER,
                "task_id": TASK,
                "outcome": "completed",
                "message": "the answer",
            },
            meta=conversation_meta(AGENT),
        )

    assert settled == [(TASK, "completed", "the answer")], (
        "the tool did not settle the task it answered"
    )
    assert answer.data == {
        "peer": PEER,
        "task_id": TASK,
        "outcome": "completed",
        "state": "closed",
    }


@pytest.mark.asyncio
async def test_a_human_approval_cannot_be_settled_by_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The class's floor is the harness's, not the model's.**  A person at the
    post signs it; a `task_response` for that task is refused."""
    from types import SimpleNamespace

    from slife2.plugins.a2a.mesh import A2AMesh

    async def connect(self: Any) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(
        A2AMesh,
        "inbound",
        lambda _self, _task_id: SimpleNamespace(signature_required=True),
    )

    async with Client(build(on_the_mesh=True)) as client:
        with pytest.raises(ToolError, match="human"):
            await client.call_tool(
                PEER_TASK_RESPONSE,
                {
                    "agent_name": PEER,
                    "task_id": TASK,
                    "outcome": "completed",
                    "message": "approved",
                },
                meta=conversation_meta(AGENT),
            )


@pytest.mark.asyncio
async def test_an_interrupted_response_needs_a_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def connect(self: Any) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)
    async with Client(build(on_the_mesh=True)) as client:
        with pytest.raises(ToolError, match="message is required"):
            await client.call_tool(
                PEER_TASK_RESPONSE,
                {"agent_name": PEER, "task_id": TASK, "outcome": "input_required"},
                meta=conversation_meta(AGENT),
            )


@pytest.mark.asyncio
async def test_the_roster_says_why_it_is_short_when_it_is() -> None:
    """The state a bare "offline" cannot tell apart from another agent holding
    this one's name — reported in the roster's `error`, here rather than in a
    tool of its own."""
    async with Client(build(on_the_mesh=True)) as client:
        answer = await client.call_tool(PEER_LIST, {}, meta=conversation_meta(AGENT))
    data = answer.data
    assert data["agent_name"] == AGENT
    assert data["status"] == "offline"
    assert "not connected to the broker" in data["error"]
    # The address it could not reach is in that sentence; the roster itself is
    # the names and their states, and a broker address is not something the
    # model can act on.
    assert "broker" not in data
    # Its own card is always first, from the cache and never by dialling.
    assert data["agents"] == [{"agent_name": AGENT, "status": "offline"}]


@pytest.mark.asyncio
async def test_a_post_already_taken_cannot_be_taken_again(monkeypatch) -> None:
    """**One role, one holder.**  The roster is the domain's shared view: a peer
    whose online card names the post refuses `peer_agent_take_post`, and the
    same check refuses a `join` that was launched with `--post`."""
    from slife2.libs.host.config import (
        OrganizationSettings,
        PostSettings,
        ProfileSettings,
    )
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now(AGENT))
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={"coder": PostSettings(description="the coder post")}
                )
            }
        ),
    )
    real = A2AMesh.list_agents

    def list_agents(self):
        cards = real(self)
        cards.append(
            AgentCard(agent_name="jill", status="online", post="coder", profile="acme")
        )
        return cards

    async def connect(self) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "list_agents", list_agents)
    # A take is a domain act now: the tool connects (or confirms) the member
    # so the roster it checks is a live one.  This test's transport is the
    # monkeypatched roster, so connect is the no-dial version too.
    monkeypatch.setattr(A2AMesh, "connect", connect)

    server = build_server(source=lambda: config, connecting=False)
    async with Client(server) as client:
        # The session has to exist for the tool to see a roster; a listing
        # builds it without dialling.
        await client.call_tool(PEER_LIST, {}, meta=conversation_meta(AGENT))
        with pytest.raises(ToolError, match="already taken by 'jill'"):
            await client.call_tool(
                PEER_TAKE_POST,
                {"post": "coder.acme"},
                meta=conversation_meta(AGENT),
            )


@pytest.mark.asyncio
async def test_the_roster_carries_post_facts_only_when_a_post_was_taken() -> None:
    """**A classic run's roster is the shape it always had.**

    The post description, staffing and post name are the organization model's;
    a run that took no post — and a machine without `organization:` — must keep
    the row a model already knows.  The binding is the claim, not the config:
    a post is a role an agent took for this run.
    """
    from slife2.libs.host.config import (
        OrganizationSettings,
        PostSettings,
        ProfileSettings,
    )
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(
        AgentClaim.now(AGENT, headless=True, post="release", post_profile="acme")
    )
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={"release": PostSettings(description="the release post")}
                )
            },
        ),
    )

    async with Client(build_server(source=lambda: config, connecting=False)) as client:
        answer = await client.call_tool(PEER_LIST, {}, meta=conversation_meta(AGENT))

    own = answer.data["agents"][0]
    assert own["agent_name"] == AGENT
    assert own["description"] == "the release post"
    assert own["post"] == "release"
    assert own["staffing"] == "unattended"


@pytest.mark.asyncio
async def test_a_rebind_is_built_from_the_claim_not_a_bare_mesh() -> None:
    """**A config edit must not turn an org run classic.**

    The mesh is rebuilt when the address moves, and the replacement has to be
    built by the same reader the first one was: the card's description,
    staffing and post come from the claim.  A bare `A2AMesh(wanted, …)` lost
    all three (and the persistent session and durable inbox with them) until
    the next join.
    """
    from slife2.libs.host.config import (
        OrganizationSettings,
        PostSettings,
        ProfileSettings,
    )
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now(AGENT, post="release", post_profile="acme"))
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={"release": PostSettings(description="the release post")}
                )
            },
        ),
    )
    source = {"config": config}
    server = build_server(source=lambda: source["config"], connecting=False)
    async with Client(server) as client:
        first = (
            await client.call_tool(PEER_LIST, {}, meta=conversation_meta(AGENT))
        ).data
        # Another namespace: the session's mesh is replaced on this read.
        source["config"] = replace(
            config, peer_agent=replace(config.peer_agent, unit="moved")
        )
        second = (
            await client.call_tool(PEER_LIST, {}, meta=conversation_meta(AGENT))
        ).data

    assert first["agents"][0]["post"] == "release"
    assert second["agents"][0]["post"] == "release"
    assert second["agents"][0]["description"] == "the release post"
    assert second["agents"][0]["staffing"] == "attended"


# ── the window's call, which is what puts an agent on the mesh ──────────────


@contextlib.asynccontextmanager
async def served(mcp: FastMCP) -> AsyncIterator[str]:
    """Serve a built server on a real port, and yield its URL.

    `tests/plugins/tui/test_tui_control.py` has its own, and this is
    deliberately a second copy rather than a shared one: what each needs it
    *for* is different — that
    file proves a hand-over reaches a stream, this one proves a stream that ends
    takes the mesh with it — and a helper shared between two modules for two
    reasons is the shape that grows a parameter per caller.
    """
    import socket

    import uvicorn

    app = mcp.http_app(path="/mcp", json_response=False, stateless_http=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    uv = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    serve_task = asyncio.create_task(uv.serve(sockets=[sock]))
    try:
        for _ in range(500):
            if uv.started:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("the server never came up")
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        uv.should_exit = True
        await asyncio.wait_for(
            serve_task,
            timeout=5,  # timeouts: the value this test is built around, not a budget
        )  # timeouts: the value this test is built around, not a budget
        sock.close()


async def until(
    predicate: Callable[[], bool], what: str, *, seconds: float = 5.0
) -> None:
    """Wait for *predicate*, or fail saying what never happened.

    `seconds` is the caller's because the budgets here are not the same kind of
    number.  Waiting for the plugin to *draw* something is waiting for a call
    this process just made, so it is prompt; waiting for it to notice a window
    that has gone is waiting for the transport to surface a failed write, which
    is the socket's timing and not the plugin's — see the one caller that asks
    for more.
    """
    deadline = (  # timeouts: the value this test is built around, not a budget
        asyncio.get_running_loop().time() + seconds
    )  # timeouts: the value this test is built around, not a budget
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(what)
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_join_puts_the_agent_on_the_mesh_and_says_nothing_about_it(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """Joined on entry and held — and **not** announced to the agent's own window.

    Two halves of one decision.  The call *is* the membership: it returns only
    when the window goes away, so nothing in this test ends it, and the mesh
    stays up throughout.  And nobody is *told* about it: a window showing jack is
    jack, so `⚡ jack online` in it would be the harness telling somebody what
    they already are — the same reason the mesh's own discovery path has never
    announced our own card.  What a window shows is its peers.

    The real connect is replaced — a unit test has no broker — and what is under
    test is the lifetime, not MQTT.
    """
    joined, left = _a_mesh_that_records_its_ends(monkeypatch)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        holding = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: joined == [AGENT], "the join never reached the mesh")
        assert left == [], "the mesh went down while the window was still holding it"
        holding.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await holding

    assert window.noted == [], "the agent's own arrival is not news to itself"
    assert window.handed == []


@pytest.mark.asyncio
async def test_a_connect_that_failed_and_cannot_be_torn_down_is_named(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """**A connect that failed is not a mesh that can be left half-up.**

    A responder that advertised before the outbound connect timed out is still
    on the broker, so the teardown after a failed `connect` is what retires it
    (SDD §9.2).  `suppress(Exception)` made a teardown that raised
    indistinguishable from one that worked: the agent stayed advertised with
    nobody to retire it, and nothing said why.
    """

    async def connect(self: Any) -> None:
        raise RuntimeError("the outbound connect timed out")

    async def disconnect(self: Any) -> None:
        raise RuntimeError("the responder would not let go")

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(source=lambda: config, connecting=False)

    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    async with Client(mcp) as client:
        with pytest.raises(ToolError, match="could not join the mesh"):
            await client.call_tool(
                PEER_BROADCAST,
                {"event": "the build is green"},
                meta=conversation_meta(AGENT),
            )

    assert any(
        AGENT in record.getMessage() and "would not be torn down" in record.getMessage()
        for record in caplog.records
    ), "the failed teardown left no trace naming the agent it left advertised"


@pytest.mark.asyncio
async def test_a_mesh_that_will_not_disconnect_is_named_rather_than_swallowed(
    monkeypatch: pytest.MonkeyPatch, window: Window, caplog: pytest.LogCaptureFixture
) -> None:
    """**A teardown that carries a protocol fact is not silent.**

    The offline card is how a peer that watched an agent arrive watches it leave
    (SDD §9.2), so a `disconnect` that raises as the window closes leaves
    the agent advertised with nobody to retire it.  `suppress(Exception)` made
    that failure indistinguishable from success — the roster said `online` and
    nothing said why.
    """
    joined: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        joined.append(self.agent_name)

    async def disconnect(self: Any) -> None:
        raise RuntimeError("the broker went away mid-teardown")

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    caplog.set_level(logging.ERROR, logger="slife2.plugins.a2a.server")
    async with Client(mcp) as client:
        holding = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: joined == [AGENT], "the join never reached the mesh")
        holding.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await holding
        await until(
            lambda: any(
                "would not leave the broker as its window left" in record.getMessage()
                for record in caplog.records
            ),
            "a teardown that could not retire the agent left no trace",
        )

    assert any(AGENT in record.getMessage() for record in caplog.records), (
        "the failure does not name the agent it left advertised"
    )


@pytest.mark.asyncio
async def test_hold_open_progress_values_increase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The keepalive's progress value increases on every notification.

    MCP requires a progress value to increase with each notification; a
    constant zero would break that rule even though the caller ignores the
    number.
    """
    monkeypatch.setattr(_T.timeouts.deliver, "keepalive", 0.001)
    seen: list[float] = []

    class Ctx:
        async def report_progress(
            self, progress: float, total: float | None, message: str | None
        ) -> None:
            seen.append(progress)
            if len(seen) == 3:
                raise RuntimeError("window gone")

    with pytest.raises(RuntimeError, match="window gone"):
        await a2a_server._hold_open(Ctx())  # type: ignore[arg-type]

    assert seen == [1, 2, 3]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_a_window_that_goes_away_takes_the_agent_off_the_mesh(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """A departure with nothing sent: the window closes, the mesh goes down.

    This is a property of the *wire* and cannot be shown in process — the end of
    the call the window was holding is what ends the membership, and there is no
    `leave` for it to send — so it is served on a real port, like
    `tests/plugins/tui/test_tui_control.py`'s proof for the window's own inbox.

    **And it is driven through the real client** (`MCPMeshClient`, the three
    lines `SlifeApp._hold_mesh` runs), because that is the half that has to be
    right: a hand-rolled `call_tool` was tried first and its teardown left the
    stream open, which made this test assert a departure that had not happened
    yet.  A test of a held call has to hold it the way the caller does.

    What is asserted is the effect, *while the server is still up*: the teardown
    below would disconnect every mesh anyway, so a check made after it would pass
    for the wrong reason.
    """
    joined, left = _a_mesh_that_records_its_ends(monkeypatch)
    # The cadence, not the rule: the plugin's keepalive is what makes a closed
    # stream noticeable at all (`_hold_open`), and the real twenty-five seconds
    # would be a test that waits for them.
    monkeypatch.setattr(_T.timeouts.deliver, "keepalive", 0.01)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with served(mcp) as url:
        mesh = MCPMeshClient(url, agent=AGENT)
        await mesh.connect()
        holding = asyncio.create_task(mesh.hold())
        try:
            await until(lambda: joined == [AGENT], "the join never reached the mesh")
            assert left == [], "offline before the window went anywhere"

            # The window goes away: the call it was holding is cancelled, and the
            # client that held it is closed — which is `SlifeApp.on_unmount`'s
            # two lines, and the whole of what a departure is.
            holding.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await holding
            await mesh.close()

            await until(
                lambda: left == [AGENT],
                "the agent stayed on the mesh — a window that closed was never "
                "noticed, which is the departure this test exists to prove",
                # Not five seconds: the plugin's promise is *one keepalive*
                # (mocked to nothing above, from twenty-five seconds), and the
                # slack is for the machine running the whole suite at once.
                seconds=30.0,
            )
        finally:
            with contextlib.suppress(asyncio.CancelledError):
                holding.cancel()
                await holding
            with contextlib.suppress(Exception):
                await mesh.close()


@pytest.mark.asyncio
async def test_a_call_does_not_keep_a_card_up_after_its_window_has_gone(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """**Presence follows a window, not the last thing a call did.**

    `USED` is a tool's reason and the call does not release it, on the argument
    that a reply may still be on its way.  But a reply is delivered to a
    *window*, and once the last `join` has ended there is no window to deliver
    to: after any peer call at all — `peer_agent_group_remove` was enough — the
    agent stayed `online` for the life of the plugin, and every peer saw a card
    with nobody behind it.

    So the teardown waits the window's own retry (`pacing.mesh_departure`) and
    then leaves even though `USED` is held.  The test below is the other half:
    a `join` that comes back inside that wait keeps the mesh.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "mesh_departure", 0.05)
    joined, left = _a_mesh_that_records_its_ends(monkeypatch)
    holds = _joins_that_wait(monkeypatch)
    sessions = _sessions_that_hold_a_window(monkeypatch)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        holding = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: holds != [], "the join never reached its hold")
        # A tool used the mesh before the window went — the real tools take
        # this with `connected(agent, USED, ...)`.
        sessions[0].hold(USED)

        holding.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await holding

        await until(
            lambda: left == [AGENT],
            "a tool's reason kept the agent online after its window left",
        )


@pytest.mark.asyncio
async def test_a_call_accepted_during_the_departure_gets_its_own_window(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """**A send taken during the wait is not cancelled under its own ladder.**

    The departure timer removed `USED` without asking when it was taken, so a
    call that arrived after the window went — one whose caller had already been
    told the message was sent — had its connection closed at the next deadline.
    A holder that arrives during the wait restarts it; the mesh still leaves
    once that send has had its window.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "mesh_departure", 0.2)
    joined, left = _a_mesh_that_records_its_ends(monkeypatch)
    holds = _joins_that_wait(monkeypatch)
    sessions = _sessions_that_hold_a_window(monkeypatch)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        holding = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: holds != [], "the join never reached its hold")
        sessions[0].hold(USED)  # a send before the window went: still dropped
        holding.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await holding

        # The wait is running.  A call accepted inside it is a send whose
        # caller was just told it went out.
        await asyncio.sleep(0.1)
        sessions[0].hold(USED)

        # Past the first deadline: the restarted wait has not run out yet.
        await asyncio.sleep(0.25)
        assert left == [], "the mesh left under a send accepted during the wait"

        await until(lambda: left == [AGENT], "the restarted wait never left")


@pytest.mark.asyncio
async def test_a_window_that_comes_back_inside_the_departure_keeps_the_mesh(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """The half the wait exists for: a dropped stream is not a departure.

    `SlifeApp._hold_mesh` retries a `join` after `pacing.reconnect`, so the card
    must not go offline in the gap between the old call ending and the new one
    starting: the mesh is still the same agent's, and a reply published in the
    gap is still receivable.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "mesh_departure", 0.4)
    joined, left = _a_mesh_that_records_its_ends(monkeypatch)
    holds = _joins_that_wait(monkeypatch)
    sessions = _sessions_that_hold_a_window(monkeypatch)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        first = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 1, "the join never reached its hold")
        sessions[0].hold(USED)
        first.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await first

        second = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 2, "the retried join never arrived")
        # Past the first departure's deadline: the second join holds WINDOW, so
        # the timer must find it and leave the mesh alone.
        await asyncio.sleep(0.6)
        assert left == [], "the mesh left between two windows of one agent"

        second.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await second
        await until(lambda: left == [AGENT], "the second departure never came")


@pytest.mark.asyncio
async def test_an_edited_mesh_address_reaches_a_member_that_already_exists(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """**The address is read per call, and an existing member moves with it.**

    `mesh_for` runs when a session is first built, so an edited `peer_agent:`
    used to reach only members built afterwards; an existing one kept its old
    broker and namespace until a restart, and two members of one network could
    not hear each other.  The member is rebuilt on the address the config names
    at its next call, and the abandoned mesh is torn down rather than left
    answering on a network this process has left.
    """
    joined: list[tuple[str, str]] = []
    left: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        joined.append((self.agent_name, self.settings.address))

    async def disconnect(self: Any) -> None:
        left.append(self.agent_name)

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    holds = _joins_that_wait(monkeypatch)
    sessions = _sessions_that_hold_a_window(monkeypatch)

    old = settings(broker_host="old.test", broker_port=1883)
    new = replace(old, broker_host="new.test", broker_port=1884)
    config = default_config()
    object.__setattr__(config, "peer_agent", old)
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        first = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 1, "the join never reached its hold")
        assert sessions[0].mesh.settings.address == old.address
        assert joined == [(AGENT, old.address)]

        # The operator edits the section while that member is on the old broker.
        object.__setattr__(config, "peer_agent", new)
        second = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 2, "the second join never arrived")

        assert sessions[0].mesh.settings.address == new.address
        assert joined[-1] == (AGENT, new.address), "the call dialled the new broker"
        assert left == [AGENT], "the mesh on the old address was abandoned"

        for task in (first, second):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await until(lambda: left.count(AGENT) >= 2, "the new mesh never left")


def _a_mesh_that_records_its_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str]]:
    """Replace the mesh's two connection ends, and report who joined and left.

    `A2AMesh`'s own lifetime is not what any of this tests: what is under test is
    *when* the plugin decides to put an agent on the mesh and take it off, which
    is the same decision with a broker and without one.

    `joined` is the only signal these tests have that a `join` call got as far as
    the mesh, and it is the honest one: nothing is *drawn* for the agent's own
    arrival (a window showing jack is jack), so there is no line to wait on.
    """
    joined: list[str] = []
    left: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        joined.append(self.agent_name)

    async def disconnect(self: Any) -> None:
        left.append(self.agent_name)

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    return joined, left


def _sessions_that_hold_a_window(monkeypatch: pytest.MonkeyPatch) -> list[Session]:
    """The session a `join` holds, captured when it takes `WINDOW`.

    The session table lives inside `build_server`, so this is the seam a test
    has: the hold is the call the tool makes, and the object that holds it is
    the one a tool's `USED` belongs to.
    """
    found: list[Session] = []
    real = Session.hold

    def hold(self: Session, reason: str) -> None:
        real(self, reason)
        if reason == WINDOW and all(one is not self for one in found):
            found.append(self)

    monkeypatch.setattr(Session, "hold", hold)
    return found


def _joins_that_wait(monkeypatch: pytest.MonkeyPatch) -> list[asyncio.Event]:
    """Hold every `join` where its own call would, and hand back each hold.

    **A held `join` says nothing of its own** — writing nothing is what it is
    defined by, and the keepalive is the only thing that ever happens on it —
    so there is no state to poll and no line to wait for.  Being the wait is
    what makes two of them drivable in a known order: each call is at the mesh
    the moment it appears here.
    """
    holds: list[asyncio.Event] = []

    async def held(_ctx: Any) -> None:
        event = asyncio.Event()
        holds.append(event)
        await event.wait()

    monkeypatch.setattr(a2a_server, "_hold_open", held)
    return holds


def test_a_window_leaving_is_not_the_last_word_when_a_tool_is_still_waiting() -> None:
    """Two reasons to be on the mesh, and the mesh outlives either one alone.

    This is why the reasons are a set rather than a flag, and it is the rule the
    window's departure test above depends on being *wrong* about: a `join` that
    counted as having used the mesh would leave the agent online for the life of
    the process, and a `join` that ignored a tool's reason would take it offline
    while an answer was still on its way.

    `USED` is not released by the call that took it — a task's result may come
    many turns later, and nothing inside this process knows when the last one
    has arrived — so it is the caller's to add and the window's departure to
    end (`Session.leave_later`), never `release`'s here.
    """
    session = Session(
        agent=AGENT,
        net=REMOTE,
        mesh=A2AMesh(default_config().peer_agent, AGENT),
    )

    session.hold(WINDOW)
    assert session.release(WINDOW), "a window alone: its departure is the departure"

    session.hold(WINDOW)
    session.hold(USED)
    assert not session.release(WINDOW), "a tool is still waiting to be answered"
    assert session.release(USED), "the last reason is the one that ends it"


@pytest.mark.asyncio
async def test_two_windows_showing_one_agent_are_two_holds(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """**Two holders of one reason are two reasons to stay** (`Session.hold`).

    This is the case the set could not express, and the one the reason table had
    to become a count for: the *second* `join` for an agent used to be a no-op,
    so whichever of the two calls finished first was answered "that was the last
    reason" — and the mesh went down underneath a window that was still showing
    the agent.  Nothing brings it back: the survivor is parked in `_hold_open`,
    which only pings, and `join` never re-checks the connection.  The agent then
    reads `✗ offline` on the broker for the life of that window and every task a
    peer sends to it is lost.

    Two windows are the plain way in (both call `MCPMeshClient.hold`), and one
    window gets there alone — a dropped stream is retried by
    `slife2.tui.app._hold_mesh` after `pacing.reconnect`, and the stale call is
    not cancelled until its next `report_progress` fails, up to a
    `deliver.keepalive` later.

    Driven through the real tool call and the real release, because *when the
    mesh ends* is the plugin's own decision and not the fake's.
    """
    joined, left = _a_mesh_that_records_its_ends(monkeypatch)
    holds = _joins_that_wait(monkeypatch)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        first = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 1, "the first join never reached the mesh")
        second = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 2, "the second join never reached the mesh")
        assert joined == [AGENT], "the second window dialled a mesh of its own"

        # One of the two windows goes, and the other is still showing that agent.
        holds[0].set()
        await first
        assert left == [], (
            "a window leaving took the agent off the mesh while a second one "
            "was still holding it — nothing reconnects that survivor"
        )

        holds[1].set()
        await second
        # Asserted with the server still up: the teardown below acknowledges
        # every mesh anyway, so a check made after it would pass for free.
        assert left == [AGENT], "the last window to leave did not take it off"


@pytest.mark.asyncio
async def test_a_window_arriving_as_the_mesh_is_torn_down_gets_a_live_one(
    monkeypatch: pytest.MonkeyPatch, window: Window
) -> None:
    """**One lock, both halves of the decision** (`connected`, `join`).

    `disconnect` clears `_connected` only at its very end — the cancelled
    outbound task has to reach its client context first — and the release was
    awaited outside the session's lock while `connected`'s already-connected
    fast path was taken outside it as well.  So a call arriving inside that
    window was handed a mesh on its way out: it held its reason on a client
    whose reply subscription (`reply/<agent>/+`) was being dropped, so the
    peer's answer reached a topic nobody was listening on and the conversation
    waited for a result that could never arrive — the reason held for ever on a
    mesh that was already offline.

    Held under one lock the two ends cannot interleave: either the arrival takes
    its hold first and the release finds the agent still wanted, or the teardown
    finishes first and the arrival finds a mesh that is genuinely down.  This is
    the second of those, which is the one that has to dial again.
    """
    joined: list[str] = []
    left: list[str] = []
    tearing_down = asyncio.Event()

    async def connect(self: Any) -> None:
        self._connected = True
        joined.append(self.agent_name)

    async def disconnect(self: Any) -> None:
        """Tear down the way the real one does: `_connected` last."""
        left.append(self.agent_name)
        await tearing_down.wait()
        self._connected = False

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    holds = _joins_that_wait(monkeypatch)
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    mcp = build_server(
        source=lambda: config, window_client=window.client, connecting=False
    )

    async with Client(mcp) as client:
        leaving = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        await until(lambda: len(holds) == 1, "the first join never reached the mesh")
        holds[0].set()
        await until(lambda: left == [AGENT], "the window's departure never began")

        arriving = asyncio.create_task(client.call_tool(JOIN, {"agent": AGENT}))
        # The teardown is still in flight, so this call has to be waiting rather
        # than holding a mesh that is going away — measured here, where the
        # difference is: the fast path answered in the same tick, with
        # `_connected` still true because `disconnect` had not finished.
        await asyncio.sleep(0.05)
        assert len(holds) == 1, (
            "a window arriving mid-teardown was handed the mesh that was "
            "leaving — its reply topic is being unsubscribed under it"
        )

        tearing_down.set()
        await until(lambda: len(holds) == 2, "the arriving window never joined")
        assert joined == [AGENT, AGENT], (
            "the arriving window was not given a mesh of its own: it is riding "
            "the one that went down, and it never reconnects"
        )
        holds[1].set()
        await leaving
        await arriving
        assert left == [AGENT, AGENT], "each departure takes its own mesh down"


@pytest.mark.asyncio
async def test_a_withdrawal_that_could_not_be_published_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row is the caller's evidence, so it may only follow a real publish.

    Writing `cancelled` first meant a dropped mesh raised to the caller while the
    row said the task was withdrawn; every retry then took the early return and
    never published at all.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    published: list[tuple] = []
    failures = [RuntimeError("A2A mesh is not connected.")]

    async def publish(*args, **kwargs) -> None:
        published.append(args)
        if failures:
            raise failures.pop()

    monkeypatch.setattr(mesh, "_publish_props", publish)
    get_store().record_send(TASK, PEER)

    with pytest.raises(RuntimeError, match="not connected"):
        await mesh.cancel_task(PEER, TASK)
    assert get_store().get(TASK).status == "pending"

    assert await mesh.cancel_task(PEER, TASK) == "cancelled"
    assert get_store().get(TASK).status == "cancelled"
    assert len(published) == 2, "the retry published the withdrawal"


@pytest.mark.asyncio
async def test_a_cancel_stops_the_requester_retry_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A rung asleep between attempts is still a rung.**

    `cancel_task` recorded the row and published the withdrawal, but the
    requester ladder kept its own schedule: the next rung published the same
    request after the cancellation and started work on a peer that had just
    come back — while the row said `cancelled`, so the peer's ending was
    discarded.  The ladder is stopped before the withdrawal is published, and
    the wait for its loops is what makes "nothing publishes after this" true.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    published: list[tuple[str, str]] = []

    async def publish(topic: str, payload: str, props: Any, *, qos: int = 1) -> None:
        published.append((topic, payload))

    monkeypatch.setattr(mesh, "_publish_props", publish)
    monkeypatch.setattr(_T.timeouts.deliver, "reply_first", 0.01)
    monkeypatch.setattr(
        _T.timeouts.pacing,
        "requester_retry",
        _T.Retry(base=0.01, factor=1.0, cap=0.01),
    )

    task_id = await mesh.send_message(PEER, "do it")
    await until(lambda: len(published) >= 3, "the ladder's retries")
    assert await mesh.cancel_task(PEER, task_id) == "cancelled"

    after = len(published)
    await asyncio.sleep(0.1)  # timeouts: long enough for several rungs to have fired
    assert len(published) == after, "a rung published after the withdrawal"


@pytest.mark.asyncio
async def test_a_withdrawal_is_recorded_so_a_late_answer_cannot_undo_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**Cancelling published the withdrawal and told nobody's record.**

    `cancel_task` answered "cancelled" without recording it, so the row stayed
    `pending` — which made `TaskStore.record_result`'s guard ("a result arriving
    after the caller was told about a cancel must not flip the record back")
    unreachable from the tool path, and a peer that finished anyway pushed "Peer
    X completed async task" over the cancellation the model had already been
    given.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)

    async def no_publish(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(mesh, "_publish_props", no_publish)
    get_store().record_send(TASK, PEER)

    assert await mesh.cancel_task(PEER, TASK) == "cancelled"
    assert get_store().get(TASK).status == "cancelled"

    # A late answer from the peer does not rewrite it, on either ending.
    get_store().record_result(TASK)
    assert get_store().get(TASK).status == "cancelled"
    get_store().record_error(TASK)
    assert get_store().get(TASK).status == "cancelled"


@pytest.mark.asyncio
async def test_a_cancel_reads_the_owner_off_the_row_when_the_send_is_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The row outlives the send, and still names the peer.**

    The ownership guard fired only while the send was in `_sends` — but the
    store is process-wide: a non-reviving teardown clears the sends, the FIFO
    cap evicts the oldest, and another agent's mesh never held the send at
    all.  With the send gone, a cancel naming the wrong peer published the
    withdrawal to that peer and recorded the row cancelled while the real
    peer kept working.  The record's agent is the owner when the send is
    gone, and the refusal is the same sentence.
    """
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    published: list[tuple] = []

    async def publish(*args, **kwargs) -> None:
        published.append(args)

    monkeypatch.setattr(mesh, "_publish_props", publish)
    task_id = "task-row-without-a-send"
    get_store().record_send(task_id, PEER)
    assert mesh._sends.get(task_id) is None, "the state this test is about"

    refused = await mesh.cancel_task("someone-else", task_id)
    assert refused == (
        f"Error: task_id {task_id!r} is with {PEER!r}, not 'someone-else'."
    )
    assert published == [], "the withdrawal went to the caller-named peer"
    assert get_store().get(task_id).status == "pending"

    # The peer the row names can still withdraw it, and the withdrawal is
    # published to that peer's topic.
    assert await mesh.cancel_task(PEER, task_id) == "cancelled"
    assert get_store().get(task_id).status == "cancelled"
    assert len(published) == 1
    assert published[0][0] == mesh._topics.request(PEER)


# ── the local network: a member takes its place ─────────────────────────────
#
#  A subagent has no process and no window, so nothing of its own ever reaches
#  for the mesh: what puts it on the network is the maker's next message, which
#  cannot be delivered to a name nobody is listening for.  These are the three
#  halves of that — the place (`place_for`), the road a message to it takes
#  (`run_turn`), and the roster a maker reads (`peer_agent_list`) — and the one
#  thing deliberately absent is the wire itself: a real broker is what
#  `test_a_window_that_goes_away_takes_the_agent_off_the_mesh` needs, and what
#  these replace with a mesh whose `connect` is a recorder.


@dataclass
class AgentServer:
    """A recorder standing in for `slife2-agent`, and the turns it was handed.

    One tool, because a turn is one tool on that server (`send_message`), and
    what a member's delivery has to be right about is *which conversation* it
    asked for and what it said.  The answer is not relayed anywhere
    (`run_turn`), so nothing here needs to be more than an answer.
    """

    client: Client | None = None
    #: The model failed, or the store refused — the server answering and saying
    #: no, which is not the same thing as the server not being there.
    refuse: bool = False
    turns: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.mcp: FastMCP = FastMCP("agent")

        @self.mcp.tool
        async def send_message(
            agent: str,
            prompt: str = "",
            subagent: str = "",
            channel: str = "",
        ) -> dict[str, Any]:
            self.turns.append(
                {
                    "agent": agent,
                    "subagent": subagent,
                    "prompt": prompt,
                    "channel": channel,
                }
            )
            if self.refuse:
                raise ToolError("the provider answered 500")
            return {"text": f"{agent}/{subagent} did it"}


@pytest_asyncio.fixture(loop_scope="function")
async def agent_server() -> AsyncIterator[AgentServer]:
    node = AgentServer()
    async with Client(node.mcp) as client:
        node.client = client
        yield node


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [{"answer": "hi"}, "hi"])
async def test_a_turn_answer_this_build_cannot_read_is_a_failure(answer: Any) -> None:
    """**Unreadable evidence is not a silent turn.**

    The TUI's own `send_message` reader refuses a payload without `text`; this
    road reads the same answer for its log line, and `""` would report a member
    that answered nothing.  The peer is checked when the client is opened
    (`open_server` compares the build), so a same-build server always spells
    this shape; anything else is damage or a server this build did not open.
    """
    mcp: FastMCP = FastMCP("agent")

    @mcp.tool
    async def send_message(
        agent: str, prompt: str = "", subagent: str = "", channel: str = ""
    ) -> Any:
        return answer

    async with Client(mcp) as client:
        with pytest.raises(UnreadableAnswer, match="did not answer"):
            await a2a_server.run_turn(
                default_config(),
                "jack",
                "researcher",
                "hello",
                "subagent:alice",
                client=client,
            )


def write_subagent(maker: str, name: str) -> Path:
    """A directory that *is* a subagent: one carrying `subagent.yaml`.

    `subagent_dirs` is the whole of what membership means, so this is what the
    send path's look finds — written the way the agent server writes it
    (`subagent_create`), because the two have to agree about what makes a member.
    """
    path = subagent_file(maker, name)
    # A read does not make the directory; `subagent_create` (and this fixture) do.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"name: {name}\nrole: test\n", encoding="utf-8")
    return path


def local_member(
    home_root: Path, subagent: str = "tester", maker: str = AGENT
) -> Session:
    """A real member session on the local network — the genuine wiring, no broker.

    Built the way `build_server`'s `session_of` builds one, because what is under
    test is the delivery and the identity: the mesh is real, the pair is real, and
    only the connection is left out.
    """
    member = net_settings(default_config(), LOCAL)
    org, unit = LOCAL.namespace(member, maker)
    with in_home(home_root):
        session = Session(
            agent=maker,
            net=LOCAL,
            mesh=A2AMesh(
                replace(member, org=org, unit=unit),
                maker,
                subagent=subagent,
            ),
            subagent=subagent,
        )
    _wire(session)
    return session


def local_build(**overrides: Any) -> FastMCP:
    """The **local** instance: on a network, and with no broker to dial.

    `build`'s sibling, and the second one exists because the two networks are
    read from different places: `a2a` is a section of its own, and the local
    network is the other half of `subagent`
    (`slife2.libs.host.config.SubagentSettings.network`) — which is also why one
    agent may be on one of them and not the other.
    """
    config = default_config()
    object.__setattr__(
        config, "subagent", replace(config.subagent, network=settings(**overrides))
    )
    return build_server(net=LOCAL, source=lambda: config, connecting=False)


@pytest.mark.asyncio
async def test_a_task_to_a_subagent_is_a_turn_in_the_subagents_own_conversation(
    tmp_path: Path, agent_server: AgentServer, window: Window
) -> None:
    """**The road, and the bug it fixes.**  `subagent_send_message` promised a
    result in the conversation for every message and never delivered one: the
    request was published to the member's request topic and *nobody was
    subscribed to it*, so the requester ladder ran out and the sender was told
    the subagent had never been reached.

    A subagent has no window and never gets one, so the turn is run here, on the
    agent server, addressed by the conversation id the message named.  The pair is what
    matters: `subagent` is the *member*, and the prompt arrives wearing the
    **agent's** envelope — `[Agent:…]` and `agent:<maker>` — because a subagent
    has to be able to tell its maker from a sibling.
    """
    session = local_member(tmp_path)
    session.mesh.on_inbound_task(AGENT, "add one and one", TASK)
    await drain_until_idle(session, agent=agent_server)

    assert agent_server.turns == [
        {
            "agent": AGENT,
            "subagent": "tester",
            "prompt": f"{marker(LOCAL_AGENT, AGENT, TASK)}add one and one",
            "channel": channel_for(LOCAL_AGENT, AGENT),
        }
    ], "the turn did not reach the member's own conversation"
    assert window.handed == [], "a subagent's message is not a window's"


@pytest.mark.asyncio
async def test_a_withdrawal_reaches_a_working_member_as_a_message(
    tmp_path: Path,
) -> None:
    """**A turn is not a task, so a withdrawal is told, not executed.**

    The responder settles the task as cancelled when it accepts the withdrawal;
    what reaches the work is the same marker a peer's model gets, and the model
    owes no response.  Nothing here cancels the member's call: one turn can fold
    in several tasks' messages, a task can outlive the turn that started it, and
    a call carrying a task's message is not that task's work.  The peer network
    has always worked this way; the local one now says the same thing.
    """
    started = asyncio.Event()
    note_seen = asyncio.Event()
    cancelled = asyncio.Event()
    prompts: list[str] = []
    mcp: FastMCP = FastMCP("agent")

    @mcp.tool
    async def send_message(
        agent: str, prompt: str = "", subagent: str = "", channel: str = ""
    ) -> dict[str, Any]:
        prompts.append(prompt)
        if len(prompts) > 1:
            note_seen.set()
            return {"text": "done"}
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async with Client(mcp) as client:
        session = local_member(tmp_path)
        writer = asyncio.create_task(_drain(session, default_config(), None, client))
        try:
            session.mesh.on_inbound_task(AGENT, "do it", TASK)
            await asyncio.wait_for(started.wait(), 2)  # timeouts: the test's own wait

            session.mesh.on_peer_cancel(TASK, AGENT)

            await asyncio.wait_for(note_seen.wait(), 2)  # timeouts: the test's own wait
            note = prompts[1]
            assert a2a_message_type(note, LOCAL_AGENT) == "cancel_task"
            assert f'"task_id": "{TASK}"' in note, (
                "the withdrawal did not name its task"
            )
            assert "withdrew this task" in note
            assert not cancelled.is_set(), "the withdrawal cancelled the member's turn"
        finally:
            writer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await writer


@pytest.mark.asyncio
async def test_a_subagent_can_tell_its_agent_from_a_sibling(
    tmp_path: Path, agent_server: AgentServer
) -> None:
    """**The sender's kind is in the word, which is why the local network has two.**

    A subagent's conversation is entered by its maker and by a sibling.
    `[Agent:…]`/`agent:<maker>` and `[Subagent:…]`/`subagent:<sibling>` are what
    a model and a person reading the same turn use to tell them apart — the
    question a single `Subagent` word could not answer.  The maker is the mesh's
    unit (`Net.namespace`), so `source == session.agent` is the identity and not
    a naming convention.
    """
    session = local_member(tmp_path)
    session.mesh.on_inbound_task(AGENT, "from your agent", TASK)
    session.mesh.on_inbound_task("researcher", "from a sibling", "", kind="message")
    await drain_until_idle(session, agent=agent_server)

    assert [(turn["prompt"], turn["channel"]) for turn in agent_server.turns] == [
        (
            f"{marker(LOCAL_AGENT, AGENT, TASK)}from your agent",
            channel_for(LOCAL_AGENT, AGENT),
        ),
        (
            f"{marker(LOCAL, 'researcher', None, type='message')}from a sibling",
            channel_for(LOCAL, "researcher"),
        ),
    ], "the two senders did not wear different words"


@pytest.mark.asyncio
async def test_a_prose_answer_to_a_task_does_not_complete_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agent_server: AgentServer
) -> None:
    """**The harness injects the message; it does not answer for the member.**

    A task is completed by the member's own `subagent_send_message` or
    `task_response` call.  A turn that ends in prose has said nothing to the
    peer, so the task stays `pending` — the model's failure made visible
    rather than a fallback that speaks for it.

    The fallback this replaced completed the sender's bridge with the turn's
    final text.  On 2026-10-17 that made silence impossible between two
    members: every "received / I will not send any more messages" became the
    peer's next message, and the two ran ~2,200 turns over 3h13m.
    """
    completed: list[tuple[str, str, str]] = []

    def task_response(
        self: A2AMesh,
        task_id: str,
        outcome: str,
        text: str = "",
        files: Any = None,
    ) -> str:
        completed.append((task_id, outcome, text))
        return "ok"

    monkeypatch.setattr(A2AMesh, "task_response", task_response)
    session = local_member(tmp_path)
    session.mesh.on_inbound_task(AGENT, "add one and one", TASK)
    await drain_until_idle(session, agent=agent_server)

    assert [turn["prompt"] for turn in agent_server.turns] == [
        f"{marker(LOCAL_AGENT, AGENT, TASK)}add one and one"
    ], "the turn did not reach the member's conversation"
    assert completed == [], "the harness answered the task with the turn's text"


@pytest.mark.asyncio
async def test_a_task_less_message_is_not_answered_by_the_harness(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, agent_server: AgentServer
) -> None:
    """A bare message's turn ends where it ends; the harness sends nothing.

    The model's own `subagent_send_message` is the reply road.  Echoing the
    turn's text back instead is what let two members acknowledge each other
    for ever: a turn could not decline to answer, because any final text
    became the next message.
    """
    sent: list[tuple[str, str, dict[str, Any]]] = []

    async def send_message(
        self: A2AMesh, agent: str, message: str, **kwargs: Any
    ) -> str:
        sent.append((agent, message, kwargs))
        return TASK

    monkeypatch.setattr(A2AMesh, "send_message", send_message)
    session = local_member(tmp_path)
    session.mesh.on_inbound_task(AGENT, "hello", "", kind="message")
    await drain_until_idle(session, agent=agent_server)

    assert [turn["prompt"] for turn in agent_server.turns] == [
        f"{marker(LOCAL_AGENT, AGENT, None, type='message')}hello"
    ], "the message did not reach the member's conversation"
    assert sent == [], "the harness sent the turn's text back to the sender"


@pytest.mark.asyncio
async def test_a_members_turn_that_failed_is_logged_and_not_carried_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A member's turn that failed has *not* happened, and nothing claims it did.

    The message was received — the responder acked it — and the turn did not run:
    a provider that answered 500, a store that refused.  So the peer is owed an
    answer this process no longer holds a turn for, and the line names the
    conversation it was for.
    """
    failed = AgentServer(refuse=True)
    async with Client(failed.mcp) as client:
        failed.client = client
        session = local_member(tmp_path)
        session.mesh.on_inbound_task(AGENT, "this one fails", TASK)

        def said() -> bool:
            return any(
                "a2a_delivery_failed" in record.getMessage()
                and f"{AGENT}/tester" in record.getMessage()
                for record in caplog.records
            )

        with caplog.at_level(logging.ERROR, logger="slife2.plugins.a2a.server"):
            # The turn's failure is the thing waited for; an empty queue only
            # says the item was dequeued, and the fake agent server's round trip
            # can outlast `drain_until_idle`'s one-pass grace under load.
            await writer_until(session, said, agent=failed)

    assert len(failed.turns) == 1, "the turn was not attempted"
    assert said(), "a member's turn that failed left no trace naming its conversation"


@pytest.mark.asyncio
async def test_no_presence_line_is_drawn_for_a_member(
    tmp_path: Path, window: Window
) -> None:
    """**A subagent coming and going is not drawn anywhere yet.**

    On the remote network a peer's transition is a line in the window showing the
    agent, and it is worth one: nothing else ever says a peer arrived.  Here the
    card is the maker's own subagent — the one *it* has just woken by sending to
    it — so the line would tell the sender what it had already done.  What a
    member's coming and going should look like on a terminal is not designed yet,
    so nothing is drawn rather than something invented; the card is still cached,
    which is what the roster reads.
    """
    session = local_member(tmp_path)
    card = AgentCard(agent_name=AgentName("tester"), status="online")
    session.mesh.on_agent_change(card, "online")
    await drain_until_idle(session, window=window)

    assert window.noted == []
    assert session.queue.empty(), "nothing was even queued for a window"


@pytest.mark.asyncio
async def test_a_members_own_session_hands_a_note_to_no_window(
    tmp_path: Path, window: Window
) -> None:
    """The reader's half of that rule, which the network's silence does not cover.

    `note_to_window` addresses the *agent* — `session.agent` — and a member's
    session has its maker's name in that field, so a note that ever did reach one
    would be drawn in its maker's window, as though the maker's own presence had
    changed.  A note has no second road, and a member has no window: dropped.
    """
    session = local_member(tmp_path)
    session.post("⚡ jill online", PEER, "jill is online", note=True)
    await drain_until_idle(session, window=window)

    assert window.noted == []


@pytest.mark.asyncio
async def test_a_send_to_a_subagent_gives_it_its_place_before_publishing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**The other half of the road: a name nobody is listening for.**

    A message published to a member whose responder is not subscribed goes to
    nobody and reports nothing, so the send path gives the receiver its place
    first — and the order is the point rather than a detail: the request has to
    go out onto a broker the peer is already subscribed to, or the peer's own ack
    is what is missed.  The sender's place is taken too, and by the same rule,
    because a reply comes back to *its* topic.
    """
    places: list[str] = []
    published: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        places.append(self.agent_name)

    async def send_message(self: Any, agent: str, message: str, **kwargs: Any) -> str:
        published.append(f"{self.agent_name}->{agent}")
        return TASK

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            answer = await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": "tester", "message": "please do this"},
                meta=conversation_meta(AGENT),
            )

    assert places == [AGENT, "tester"], "the receiver's place was not taken first"
    assert published == [f"{AGENT}->tester"], "the send did not go out as the maker"
    # The id is acceptance, not receipt: the profile is async-native, and a
    # model that reads the id as "delivered" waits for a result that may never
    # come while the ladder is still retrying.
    assert answer.data["status"] == "unverified"
    assert "Accepted for delivery, not delivered" in answer.data["note"]


@pytest.mark.asyncio
async def test_a_local_send_to_a_name_that_is_not_a_member_is_refused_before_publishing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**On the subagent network the roster is complete, so a typo is a refusal.**

    `membership` is the directory set: a name outside it is not a peer that may
    appear later, it is a typo or a removed member.  Publishing anyway could
    only spend the requester ladder and end in a notice attributed to a member
    that never existed — the fake-success failure Jack's black-box run found
    (2026-10-20).  The refusal happens before the mesh is dialled, so it costs
    no broker traffic and names the members the model can address.
    """
    places: list[str] = []
    published: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        places.append(self.agent_name)

    async def send_message(self: Any, agent: str, message: str, **kwargs: Any) -> str:
        published.append(f"{self.agent_name}->{agent}")
        return TASK

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            with pytest.raises(
                ToolError, match="not a member of this subagent network"
            ):
                await client.call_tool(
                    LOCAL.tool(SEND_MESSAGE),
                    {"agent_name": "xiaoyou", "message": "hello"},
                    meta=conversation_meta(AGENT),
                )

    assert places == [], "the broker was dialled for a name that cannot exist"
    assert published == [], "a name that is not a member was published to"


@pytest.mark.asyncio
async def test_a_remote_send_to_an_unlisted_name_is_accepted_but_says_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The peer network's roster is not authoritative, so its send is honest
    about the uncertainty.**  A peer may not have published its card yet; the
    profile is async-native, so the id means the first publish left this
    process.  `status: unverified` is what stops that from reading as a receipt.
    """
    published: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True

    async def send_message(self: Any, agent: str, message: str, **kwargs: Any) -> str:
        published.append(f"{self.agent_name}->{agent}")
        return TASK

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)

    async with Client(build(on_the_mesh=True)) as client:
        answer = await client.call_tool(
            PEER_SEND_MESSAGE,
            {"agent_name": "ghost-agent-xyz-not-exist", "message": "hello"},
            meta=conversation_meta(AGENT),
        )

    assert published == [f"{AGENT}->ghost-agent-xyz-not-exist"]
    assert answer.data["status"] == "unverified"
    assert "Accepted for delivery, not delivered" in answer.data["note"]


@pytest.mark.asyncio
async def test_a_subagent_answers_as_itself_rather_than_as_its_maker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**A member's reply is published by the member.**

    It arrives as a call from the member's own conversation, so the conversation id
    already says who is speaking — and it has to be used.  Published under the
    maker's name the reply would be the maker talking to itself, and it would
    complete nothing: the bridge it is answering is on *the member's* responder,
    and `task_response` against the wrong mesh answers "unknown task_id" to the
    very peer that sent it.
    """
    places: list[str] = []
    published: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        places.append(self.agent_name)

    async def send_message(self: Any, agent: str, message: str, **kwargs: Any) -> str:
        published.append(f"{self.agent_name}->{agent}")
        return TASK

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": AGENT, "message": "done", "message_type": "message"},
                meta=conversation_meta(AGENT, "tester"),
            )

    # Only the member's own place: the maker is not one of its own subagents, and
    # what carries its side of the conversation is the window that sent the task.
    assert places == ["tester"], "the reply was not published as the member"
    assert published == ["tester->jack"]


@pytest.mark.asyncio
async def test_a_broadcast_wakes_every_member_before_it_is_published(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Published is not subscribed: a broadcast reaches whoever is listening.

    A maker with two subagents has two responders, and only the ones some earlier
    message happened to wake are up — so "every subagent you have" is a promise
    the send path has to make true, once per member.
    """
    places: list[str] = []
    published: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        places.append(self.agent_name)

    async def broadcast(self: Any, event: str) -> None:
        published.append(f"{self.agent_name}: {event}")

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "broadcast", broadcast)

    with in_home(tmp_path):
        for name in ("tester", "tester2"):
            write_subagent(AGENT, name)
        server = local_build(configured=True)
        async with Client(server) as client:
            await client.call_tool(
                LOCAL.tool(BROADCAST),
                {"event": "stand up"},
                meta=conversation_meta(AGENT),
            )

    assert places == [AGENT, "tester", "tester2"]
    assert published == [f"{AGENT}: stand up"]


@pytest.mark.asyncio
async def test_the_local_roster_takes_its_own_place_and_lists_the_members(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**The roster is the membership, not the cache — and the caller is on it.**

    `subagent_list` answered with the broker's retained cards, so a
    subagent that had been made and not yet messaged was simply absent from the
    list of "your subagents" — the one question the tool is for.  A card is a
    *presence*, and the absence of one here means "nothing is listening yet",
    which is a thing a model can act on: a message to it wakes it.  The names
    come from the same look the send path takes, so the two agree by
    construction.

    **And the first read connects.**  On a cold start nothing holds a local
    agent's place, so a read that only built the session reported the caller
    itself `offline` with `not connected to the broker`; that is the cold-start
    lie this test pins.  The caller is online after the read, and an unwoken
    member is still offline — the two facts the roster is made of.
    """

    async def connect(self: Any) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            answer = await client.call_tool(
                LOCAL.tool(LIST), {}, meta=conversation_meta(AGENT)
            )

    data = answer.data
    assert data["agents"] == [
        {"agent_name": AGENT, "status": "online"},
        {"agent_name": "tester", "status": "offline"},
    ]
    # The mesh address and namespace are the transport's; the roster is the
    # names and their states, which is what a model addresses and acts on.
    assert "broker" not in data and "org" not in data and "unit" not in data


@pytest.mark.asyncio
async def test_a_removed_subagents_retained_card_is_not_listed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**A subagent is present or absent, not online or offline.**

    It cannot take itself onto or off the mesh — its maker places it when a
    message is sent — so its directory is the whole of whether it exists.
    `subagent_remove` forgets the session and deletes the directory, but the
    broker keeps the offline card published on the way out; the roster used to
    list that card as a member that had left.  It is not a member any more.
    """

    async def connect(self: Any) -> None:
        self._connected = True

    def list_agents(self: Any) -> list[AgentCard]:
        return [
            AgentCard(agent_name=AgentName(AGENT), status="online"),
            AgentCard(agent_name=AgentName("tester"), status="offline"),
            AgentCard(agent_name=AgentName("probe"), status="offline"),
        ]

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "list_agents", list_agents)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            answer = await client.call_tool(
                LOCAL.tool(LIST), {}, meta=conversation_meta(AGENT)
            )

    assert answer.data["agents"] == [
        {"agent_name": AGENT, "status": "online"},
        # Existing, not yet placed: present, and nothing is listening yet.
        {"agent_name": "tester", "status": "offline"},
    ], "a card with no directory behind it is not a member"


@pytest.mark.asyncio
async def test_a_local_roster_that_cannot_connect_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**A roster read reports a refused connect; it does not raise.**

    The tool's contract is a roster that says why it is short, and the broker
    being down is exactly that fact.  The send path still raises — a call that
    cannot leave has not happened — but a read that could not take its place
    still answers with the members and the reason.
    """

    async def connect(self: Any) -> None:
        raise ConnectionError("the broker refused the connection")

    async def disconnect(self: Any) -> None:
        return None

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            answer = await client.call_tool(
                LOCAL.tool(LIST), {}, meta=conversation_meta(AGENT)
            )

    data = answer.data
    assert "the broker refused the connection" in data["error"]
    assert data["agents"][0] == {"agent_name": AGENT, "status": "offline"}
    assert ("tester", "offline") in [
        (card["agent_name"], card["status"]) for card in data["agents"]
    ]


@pytest.mark.asyncio
async def test_the_remote_network_places_nothing_and_lists_only_cards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The same two reads on the other network, where neither rule applies.

    A remote peer is somebody else's process, and its own window is holding its
    `join` — so there is nothing here to place; and a peer's absence from the
    roster is a fact about that peer rather than a member waiting to be woken.
    """
    places: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        places.append(self.agent_name)

    async def send_message(self: Any, agent: str, message: str, **kwargs: Any) -> str:
        return TASK

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)

    with in_home(tmp_path):
        # A directory that would be a *member* on the local network, and is
        # nothing at all here.
        write_subagent(AGENT, PEER)
        config = default_config()
        object.__setattr__(config, "peer_agent", settings(configured=True))
        server = build_server(source=lambda: config, connecting=False)
        async with Client(server) as client:
            await client.call_tool(
                PEER_SEND_MESSAGE,
                {"agent_name": PEER, "message": "hello"},
                meta=conversation_meta(AGENT),
            )
            answer = await client.call_tool(
                PEER_LIST, {}, meta=conversation_meta(AGENT)
            )

    assert places == [AGENT], "a peer on the remote network is not this process's"
    # The cards and nothing else: `jill` is a directory that would be a member on
    # the local network, and here it is not a peer of any kind.  `online` is the
    # sender itself, which the send above put on the mesh.
    assert answer.data["agents"] == [{"agent_name": AGENT, "status": "online"}]


@pytest.mark.asyncio
async def test_a_members_own_roster_lists_it_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**`you first` is one row, and a member is in two of the lists.**

    A subagent asking this question is a member of the roster it is asking
    about — so the membership look finds its own name, under which it would be
    listed a second time, as a member nothing has woken, beside the row that is
    the asker.  The fake connect keeps this test off a broker; with no cards
    cached, the only names are the membership's, and the asker is excluded from
    the added ones.  On a real broker the maker's card is in the same unit and
    is listed like any other peer.
    """

    async def connect(self: Any) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        write_subagent(AGENT, "tester2")
        server = local_build(configured=True)
        async with Client(server) as client:
            answer = await client.call_tool(
                LOCAL.tool(LIST), {}, meta=conversation_meta(AGENT, "tester")
            )

    names = [card["agent_name"] for card in answer.data["agents"]]
    assert names == ["tester", "tester2"], "the asker is its own first row, once"
    assert answer.data["agent_name"] == "tester"


@pytest.mark.asyncio
async def test_a_machine_with_no_subagent_network_is_told_its_own_section() -> None:
    """**The refusal names the section that would turn this network on.**

    One module serves both, and the sentence naming the switch was the remote
    network's: a machine with a `subagent:` section and no mesh was told there is
    no `peer_agent:` section — a key it does not have — and taught the word `A2A` for
    the network the rest of its tools call `subagent`.
    """
    server = build_server(net=LOCAL, connecting=False)
    async with Client(server) as client:
        with pytest.raises(ToolError) as refused:
            await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": "tester", "message": "hello"},
                meta=conversation_meta(AGENT),
            )
        answer = await client.call_tool(
            LOCAL.tool(LIST), {}, meta=conversation_meta(AGENT)
        )

    said = str(refused.value)
    assert "`subagent:` section" in said, "the refusal names the wrong section"
    assert "a2a" not in said.lower()
    assert "`subagent:` section" in answer.data["error"]
    assert "a2a" not in answer.data["error"].lower()


@pytest.mark.asyncio
async def test_the_task_list_is_the_send_tools_own_bookkeeping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**`*_task_list` answers what the send tool started**, without a model call.

    The promise `*_send_message` makes is that the answer arrives on its own and
    there is nothing to poll; what is left unsaid is where the ids go when the
    conversation has moved on.  They go to the mesh's send table, and this tool
    is the read of it — no wire, no poll, no cost beyond the loopback.

    A message and a task are both sends, and only the task has a row: the plain
    conversation's reply arrives as a message, and asking what became of "a
    message" is what its reply in the conversation already answers.
    """

    async def connect(self: Any) -> None:
        self._connected = True

    async def send(
        self: Any,
        agent: str,
        message: str,
        *,
        message_type: str = "task_request",
        files: Any = None,
    ) -> str:
        self._sends["task-1"] = _OutboundSend("task-1", agent, "session", "{}")
        self._sends["message-1"] = _OutboundSend(
            "message-1", agent, "session", "{}", record=False
        )
        return "task-1"

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "send_message", send)

    with in_home(tmp_path):
        server = local_build(configured=True)
        async with Client(server) as client:
            await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": AGENT, "message": "hello"},
                meta=conversation_meta(AGENT),
            )
            answer = await client.call_tool(
                LOCAL.tool(TASK_LIST), {}, meta=conversation_meta(AGENT)
            )

    data = answer.data
    assert data["agent_name"] == AGENT
    assert data["error"] == ""
    assert [
        (row["task_id"], row["member"], row["direction"], row["status"])
        for row in data["tasks"]
    ] == [("task-1", AGENT, "sent", "pending")]


@pytest.mark.asyncio
async def test_a_task_list_on_a_switched_off_network_names_its_own_section() -> None:
    """A machine with no `subagent:` section has no tasks, and is told why.

    The same sentence the roster's `error` carries (`switch_off`), because both
    answers are about one switch — and it must not name the other network's
    section, which is a key this machine does not have.
    """
    server = build_server(net=LOCAL, connecting=False)
    async with Client(server) as client:
        answer = await client.call_tool(
            LOCAL.tool(TASK_LIST), {}, meta=conversation_meta(AGENT)
        )

    assert answer.data["tasks"] == []
    assert "`subagent:` section" in answer.data["error"]
    assert "a2a" not in answer.data["error"].lower()


@pytest.mark.asyncio
async def test_a_reply_on_the_subagent_network_carries_no_remote_word(
    tmp_path: Path, window: Window
) -> None:
    """**The words follow the network, and here the envelope is the word.**

    The two terminal lines render `Peer **x** …` on the remote network, where the
    word exists so that the marker's `from` is not read as the receiver — the
    reason `MARKER_PREFIX` is `PeerAgent`.  On the subagent network the same
    sentence has two possible readers (a maker reading about its subagent, a
    subagent reading about its maker or a sibling) and no relationship word is
    true for both, so the line names the far end by name and lets
    `[Subagent:…]` and the `Subagent(<name>)> ` bubble say what it is.
    """
    session = local_member(tmp_path, subagent="")
    session.mesh.on_task_completion(TASK, "done", COMPLETED, "tester", "task")
    await drain_until_idle(session, window=window)

    said = window.handed[0]
    assert said["text"] == (
        f"{marker(LOCAL, 'tester', TASK, type='task_response')}"
        f"**tester** completed async task (ID: `{TASK}`):\n\ndone"
    )
    assert said["channel"] == channel_for(LOCAL, "tester")


@pytest.mark.asyncio
async def test_forget_gives_up_a_members_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**The counterpart of `join`**, and the only way a place is given up while a process lives.

    A member can stop existing while the plugin is serving it — `subagent_remove`
    stops the loop and deletes the directory, and neither of those unsubscribes
    anything — so the plugin is told, with the one verb this system uses for a
    thing that should not exist any more.  What it does is what its lifespan does
    for every session: cancel the writer, retire the connections
    (`drop_session`).

    **And the proof that the place was really given up is that taking it again
    builds a new one**, which is the same road a member that was never woken
    takes: the name is still a subagent on disk — a removal that *did* delete it
    would leave the send with nowhere to go — so the next send connects it from
    scratch.
    """
    connected: list[str] = []
    disconnected: list[str] = []

    async def connect(self: Any) -> None:
        self._connected = True
        connected.append(self.agent_name)

    async def disconnect(self: Any, **kwargs: Any) -> None:
        disconnected.append(self.agent_name)

    async def send_message(self: Any, agent: str, message: str, **kw: Any) -> str:
        return TASK

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": "tester", "message": "hello"},
                meta=conversation_meta(AGENT),
            )
            first = await client.call_tool(
                FORGET,
                {"agent": AGENT, "subagent": "tester"},
                meta=conversation_meta(AGENT),
            )
            # The member's is the only connection this retires, and reading it
            # here is what makes that assertable: the lifespan retires the rest
            # when this client exits, which is a shutdown and not a removal.
            assert disconnected == ["tester"]
            again = await client.call_tool(
                FORGET,
                {"agent": AGENT, "subagent": "tester"},
                meta=conversation_meta(AGENT),
            )
            await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": "tester", "message": "again"},
                meta=conversation_meta(AGENT),
            )

    assert first.data["forgotten"] is True
    assert again.data["forgotten"] is False, "a place given up twice is given up once"
    assert connected == [AGENT, "tester", "tester"], (
        "the place was not given up: the same session answered the second send"
    )


@pytest.mark.asyncio
async def test_forgetting_a_member_withdraws_the_tasks_sent_to_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**A forced removal ends the member's work, so the ledger says so.**

    `subagent_remove` tells the network to forget the member, and the tasks
    sent *to* it are filed in the senders' sessions, which stay alive.  Left
    open, each is a `pending` row in `task_list` — a row documented as "still
    running" whose member no longer exists.  The withdrawal is recorded
    locally: there is no member left on its topic to publish to.
    """
    task = "task-the-member-was-removed-with"

    async def connect(self: Any) -> None:
        self._connected = True

    async def disconnect(self: Any, **kwargs: Any) -> None:
        pass

    async def send_message(
        self: Any,
        agent: str,
        message: str,
        *,
        message_type: str = "task_request",
        files: Any = None,
    ) -> str:
        get_store().record_send(task, agent)
        self._sends[task] = _OutboundSend(task, agent, "session", "{}")
        return task

    inbound_members: list[str] = []

    async def withdraw_inbound_from(self: Any, member: str) -> int:
        inbound_members.append(member)
        return 0

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    monkeypatch.setattr(A2AMesh, "send_message", send_message)
    monkeypatch.setattr(A2AMesh, "withdraw_inbound_from", withdraw_inbound_from)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            await client.call_tool(
                LOCAL.tool(SEND_MESSAGE),
                {"agent_name": "tester", "message": "hello"},
                meta=conversation_meta(AGENT),
            )
            before = await client.call_tool(
                LOCAL.tool(TASK_LIST), {}, meta=conversation_meta(AGENT)
            )
            await client.call_tool(
                FORGET,
                {"agent": AGENT, "subagent": "tester"},
                meta=conversation_meta(AGENT),
            )
            after = await client.call_tool(
                LOCAL.tool(TASK_LIST), {}, meta=conversation_meta(AGENT)
            )

    assert [(row["task_id"], row["status"]) for row in before.data["tasks"]] == [
        (task, "pending")
    ], "the send is open before the member is removed"
    assert after.data["tasks"] == [], (
        "a removed member is still reported as running a task"
    )
    record = get_store().get(task)
    assert record is not None and record.status == "cancelled"
    assert set(inbound_members) == {"tester"}, (
        "the tasks the member sent were not swept"
    )


@pytest.mark.asyncio
async def test_withdrawing_a_removed_member_settles_the_tasks_it_sent(
    window: Window,
) -> None:
    """**The other direction: the rows the removed member left behind.**

    A task the member sent lives in the *receiver's* inbound table, not in the
    member's session, so dropping that session leaves it open.  Its reply topic
    is gone — no answer can ever be published — and a live round keeps a
    responder slot waiting for one.  Settling it as cancelled makes `task_list`
    true again, and the receiver's model gets the same withdrawal line a cancel
    delivers.  A bare message is not a task; its delivery settles it.
    """
    session = wired(window=window)
    session.mesh._connected = True
    session.mesh._inbound.add(TASK, PEER)
    session.mesh._inbound.add("a-message", PEER, kind="message")
    session.mesh._inbound.add("someone-elses", "other")

    withdrawn = await session.mesh.withdraw_inbound_from(PEER)

    assert withdrawn == 1
    removed = session.mesh._inbound.get(TASK)
    message = session.mesh._inbound.get("a-message")
    other = session.mesh._inbound.get("someone-elses")
    assert removed is not None and removed.state == CANCELLED
    assert message is not None and message.state == WORKING
    assert other is not None and other.state == WORKING
    assert {row["task_id"] for row in session.mesh.open_tasks()} == {
        "a-message",
        "someone-elses",
    }, "the removed member's task is still open"

    await drain_until_idle(session, window=window)
    text = window.handed[-1]["text"]
    assert a2a_message_type(text, REMOTE) == "cancel_task"
    assert f'"task_id": "{TASK}"' in text
    assert "withdrew this task" in text


# ── groups: the vocabulary, the store, the wire, and the five tools ─────────
#
# A group is a named roster with an owner.  Its state is the member's own —
# every member persists what it learned under its own directory — and every
# cross-member fact travels as a directed event on `member:<name>`.  The tests
# below are in four layers: the vocabulary, the store's rules, the mesh's
# routing, and the tools that write.

GROUP = "builders"
GID = "g1"


def group_event(
    kind: str = group_store.GROUP_MESSAGE,
    *,
    sender: str = PEER,
    owner: str = PEER,
    members: tuple[str, ...] = (PEER, AGENT),
    gid: str = GID,
    group: str = GROUP,
    text: str = "hello",
) -> dict[str, Any]:
    """One group wire event, shaped the way the mesh publishes it."""
    return {
        "sender": sender,
        "kind": kind,
        "group": group,
        "owner": owner,
        "gid": gid,
        "members": list(members),
        "text": text,
    }


def directed(payload: dict[str, Any], to: str) -> FakeMessage:
    """An event on *to*'s directed topic — the only place group traffic lands."""
    return FakeMessage(
        f"a2a/v1/event/default/default/member:{to}",
        json.dumps(payload).encode(),
    )


def test_group_vocabulary_is_the_networks_own() -> None:
    """Two networks, two group words, and the sender's kind does not choose."""
    assert REMOTE.group_channel == "peer_agent_group"
    assert REMOTE.group_marker == "[PeerAgentGroup:"
    assert REMOTE.group_bubble == "PeerAgentGroup"
    assert LOCAL.group_channel == "subagent_group"
    assert LOCAL.group_marker == "[SubagentGroup:"
    assert LOCAL.group_bubble == "SubagentGroup"
    # The local network's maker is the same group speaker as its subagents.
    assert LOCAL_AGENT.group_channel == LOCAL.group_channel
    assert LOCAL_AGENT.group_marker == LOCAL.group_marker
    assert LOCAL_AGENT.group_bubble == LOCAL.group_bubble
    assert REMOTE.tool(GROUP_SET) == "peer_agent_group_set"
    assert LOCAL.tool(GROUP_SEND_MESSAGE) == "subagent_group_send_message"

    text = group_store.group_marker(REMOTE, PEER, GROUP, PEER)
    assert text == (
        '[PeerAgentGroup:{"from": "jill", "group": "builders", '
        '"owner": "jill", "type": "group_message"}] '
    )
    assert (
        group_store.group_channel_for(REMOTE, GROUP, PEER)
        == "peer_agent_group:builders:jill"
    )
    # A group name may contain a bracket; `json.dumps` keeps it inside the
    # payload rather than letting it end the marker.
    odd = group_store.group_marker(LOCAL, PEER, "a]b", PEER)
    assert '"group": "a]b"' in odd


def test_group_and_member_names_are_validated_for_their_uses() -> None:
    assert group_store.valid_group_name("builders")
    assert group_store.valid_group_name("研发 小组")
    assert not group_store.valid_group_name("a:b"), (
        "the channel split would be ambiguous"
    )
    assert not group_store.valid_group_name("a/b")
    assert not group_store.valid_group_name("a+b")
    assert not group_store.valid_group_name("a#b")
    assert not group_store.valid_group_name("a\x00b")
    assert not group_store.valid_group_name("")
    assert not group_store.valid_group_name(" padded ")
    assert group_store.valid_member_name("a:b"), "a sender's colon is not a split"
    assert not group_store.valid_member_name("a/b"), "a member is a topic segment"
    assert group_store.clean_members("alice", ["bob", "alice", "bob"]) == (
        "alice",
        "bob",
    )
    with pytest.raises(group_store.GroupError):
        group_store.clean_members("alice", ["a/b"])


def test_group_state_round_trips_through_yaml(tmp_path: Path) -> None:
    path = tmp_path / "groups.yaml"
    store = group_store.GroupStore(path)
    store.learn(
        group_store.GroupEvent(
            group_store.GROUP_MESSAGE, PEER, GROUP, PEER, GID, (PEER, AGENT), "hi"
        )
    )
    store.add_tombstone("old-project", "g0")
    store.save()

    again = group_store.GroupStore.load(path)
    assert again.get(GROUP).members == (PEER, AGENT)
    assert again.get(GROUP).owner == PEER
    assert again.is_tombstoned("old-project", "g0")


def test_the_two_networks_keep_their_group_stores_apart(tmp_path: Path) -> None:
    """**A group is per network, and so is its file.**

    Both plugin processes serve the same member directory.  One shared file
    would be loaded once into each process's memory and rewritten whole by
    each, so the last save wins and can resurrect a group the other process
    disbanded.  The same group name on the two networks is two groups.
    """
    with in_home(tmp_path):
        peer_path = group_store.groups_path(AGENT, net=REMOTE)
        local_path = group_store.groups_path(AGENT, net=LOCAL)
        assert peer_path != local_path

        peer = group_store.GroupStore.load(peer_path)
        peer.learn(
            group_store.GroupEvent(
                group_store.KIND_SET, AGENT, GROUP, AGENT, "peer-gid", (AGENT, PEER), ""
            )
        )
        peer.save()

        local = group_store.GroupStore.load(local_path)
        assert local.get(GROUP) is None, "a peer group is not a local group"
        local.learn(
            group_store.GroupEvent(
                group_store.KIND_SET,
                AGENT,
                GROUP,
                AGENT,
                "local-gid",
                (AGENT, "tester"),
                "",
            )
        )
        local.save()

        assert group_store.GroupStore.load(peer_path).get(GROUP).members == (
            AGENT,
            PEER,
        )
        assert group_store.GroupStore.load(local_path).get(GROUP).members == (
            AGENT,
            "tester",
        )

        # A disband is the peer store's alone; the local store's next save
        # cannot write the group back.
        peer = group_store.GroupStore.load(peer_path)
        peer.forget(peer.get(GROUP))
        peer.save()
        assert group_store.GroupStore.load(peer_path).get(GROUP) is None
        assert group_store.GroupStore.load(local_path).get(GROUP) is not None


def test_a_corrupt_group_file_is_set_aside_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "groups.yaml"
    path.write_text("groups: [not-a-mapping", encoding="utf-8")

    store = group_store.GroupStore.load(path)

    assert store.groups == {}
    assert ".corrupt" in store.load_error and "repair" in store.load_error
    assert not path.exists(), "the unreadable file was left where a write would meet it"
    assert path.with_name("groups.yaml.corrupt").read_text(encoding="utf-8") == (
        "groups: [not-a-mapping"
    )


def test_a_second_corruption_does_not_destroy_the_first_preserved_copy(
    tmp_path: Path,
) -> None:
    """**The quarantine is one slot, and it is not overwritten.**  The first
    `.corrupt` is the only file the older groups can still be recovered from;
    replacing it with a second damaged copy would destroy that evidence.  Both
    files stay where they are and mutations refuse."""
    path = tmp_path / "groups.yaml"
    corrupt = path.with_name("groups.yaml.corrupt")
    corrupt.write_text("the first damage", encoding="utf-8")
    path.write_text("groups: [also broken", encoding="utf-8")

    store = group_store.GroupStore.load(path)

    assert store.groups == {}
    assert store.load_error, "the refusal is visible to every mutation"
    assert corrupt.read_text(encoding="utf-8") == "the first damage"
    assert path.read_text(encoding="utf-8") == "groups: [also broken"


def test_an_unreadable_group_entry_quarantines_the_file_not_just_the_entry(
    tmp_path: Path,
) -> None:
    """**One bad entry is damage to the file, not a group to skip.**

    The file is machine-written, so an entry this build cannot read is a file
    this build did not write.  Skipping it left the other groups in memory and
    the next successful save rewrote the file without it — damage made
    permanent by the first event after load (SDD Appendix C).
    """
    path = tmp_path / "groups.yaml"
    path.write_text(
        "version: 1\n"
        "groups:\n"
        "  team:\n"
        "    gid: g1\n"
        "    owner: jack\n"
        "    members: [jack]\n"
        "    updated: now\n"
        "  broken: not-a-mapping\n",
        encoding="utf-8",
    )

    store = group_store.GroupStore.load(path)

    assert store.groups == {}, "the good entry is not served beside the damage"
    assert "broken" in store.load_error
    assert path.with_name("groups.yaml.corrupt").is_file(), "the bytes survive"


def test_an_unreadable_tombstone_quarantines_the_file(tmp_path: Path) -> None:
    """A tombstone is machine-written too; a broken one is the file's damage."""
    path = tmp_path / "groups.yaml"
    path.write_text(
        f"version: {group_store.SCHEMA_VERSION}\n"
        "groups: {}\n"
        "tombstones:\n"
        "  - gid: g1\n",
        encoding="utf-8",
    )

    store = group_store.GroupStore.load(path)

    assert store.groups == {}
    assert "tombstone" in store.load_error
    assert path.with_name("groups.yaml.corrupt").is_file()


def test_a_group_message_teaches_the_group_and_is_delivered() -> None:
    store = group_store.GroupStore()
    event = group_store.GroupEvent(
        group_store.GROUP_MESSAGE, PEER, GROUP, PEER, GID, (PEER, AGENT), "hi"
    )

    result = group_store.apply_event(store, event, AGENT)

    assert result.deliver and result.changed
    assert store.get(GROUP).members == (PEER, AGENT)


def test_a_foreign_or_stale_group_event_cannot_change_the_roster() -> None:
    """A sender not in the roster, a stale gid, and a member's seizure all fail."""
    store = group_store.GroupStore()
    learned = group_store.GroupEvent(
        group_store.GROUP_MESSAGE, PEER, GROUP, PEER, GID, (PEER, AGENT), "hi"
    )
    group_store.apply_event(store, learned, AGENT)

    foreign = group_store.GroupEvent(
        group_store.GROUP_MESSAGE,
        "eve",
        GROUP,
        PEER,
        GID,
        (PEER, AGENT, "eve"),
        "let me in",
    )
    assert not group_store.apply_event(store, foreign, AGENT).deliver
    assert store.get(GROUP).members == (PEER, AGENT)

    stale = group_store.GroupEvent(
        group_store.GROUP_MESSAGE, PEER, GROUP, PEER, "g2", (PEER, AGENT), "old"
    )
    assert not group_store.apply_event(store, stale, AGENT).deliver

    seizure = group_store.GroupEvent(
        group_store.KIND_SET, AGENT, GROUP, AGENT, GID, (PEER, AGENT, "eve"), ""
    )
    assert not group_store.apply_event(store, seizure, AGENT).changed
    assert store.get(GROUP).owner == PEER


def test_a_plain_members_message_cannot_rewrite_the_roster() -> None:
    """**Only owner traffic changes membership**, and a member's message is not it.

    Every message carries its sender's view of the roster, and a receiver that
    adopted it would let any member do what the module docstring reserves for the
    owner: add an agent the owner never invited, or omit this receiver and evict
    it.  The message is still a message from a member, so it is delivered — what
    it may not do is move the roster, the owner or the tombstone.
    """
    store = group_store.GroupStore()
    group_store.apply_event(
        store,
        group_store.GroupEvent(
            group_store.GROUP_MESSAGE, PEER, GROUP, PEER, GID, (PEER, AGENT), "hi"
        ),
        AGENT,
    )

    widened = group_store.GroupEvent(
        group_store.GROUP_MESSAGE,
        AGENT,
        GROUP,
        PEER,
        GID,
        (PEER, AGENT, "eve"),
        "let eve in",
    )
    result = group_store.apply_event(store, widened, AGENT)

    assert result.deliver and not result.changed
    assert store.get(GROUP).members == (PEER, AGENT), "the owner's roster stands"

    evicted = group_store.GroupEvent(
        group_store.GROUP_MESSAGE, AGENT, GROUP, PEER, GID, (PEER,), "you are out"
    )
    result = group_store.apply_event(store, evicted, AGENT)

    assert result.deliver and not result.changed, "a member cannot evict the receiver"
    assert store.get(GROUP) is not None
    assert not store.is_tombstoned(GROUP, GID)


def test_an_owner_set_can_remove_a_member_and_a_tombstone_stops_a_late_message() -> (
    None
):
    store = group_store.GroupStore()
    group_store.apply_event(
        store,
        group_store.GroupEvent(
            group_store.GROUP_MESSAGE, PEER, GROUP, PEER, GID, (PEER, AGENT), "hi"
        ),
        AGENT,
    )

    removed = group_store.GroupEvent(
        group_store.KIND_SET, PEER, GROUP, PEER, GID, (PEER,), ""
    )
    result = group_store.apply_event(store, removed, AGENT)

    assert result.changed and not result.deliver
    assert store.get(GROUP) is None
    assert store.is_tombstoned(GROUP, GID), "the late message must not resurrect it"

    late = group_store.GroupEvent(
        group_store.GROUP_MESSAGE,
        PEER,
        GROUP,
        PEER,
        GID,
        (PEER, AGENT),
        "still there?",
    )
    assert not group_store.apply_event(store, late, AGENT).deliver
    assert store.get(GROUP) is None

    # The owner's `group_set` is the re-invitation: it clears the tombstone.
    reinvited = group_store.GroupEvent(
        group_store.KIND_SET, PEER, GROUP, PEER, GID, (PEER, AGENT), ""
    )
    assert group_store.apply_event(store, reinvited, AGENT).changed
    assert store.get(GROUP).members == (PEER, AGENT)
    assert not store.is_tombstoned(GROUP, GID)


def test_an_owner_leaving_hands_the_group_to_the_first_remaining_member() -> None:
    store = group_store.GroupStore()
    group_store.apply_event(
        store,
        group_store.GroupEvent(
            group_store.GROUP_MESSAGE,
            PEER,
            GROUP,
            PEER,
            GID,
            (PEER, AGENT, "bob"),
            "hi",
        ),
        AGENT,
    )

    # The departing owner hands it to the first remaining member in roster
    # order, which is jack here.
    leave = group_store.GroupEvent(
        group_store.KIND_LEAVE, PEER, GROUP, AGENT, GID, (AGENT, "bob"), ""
    )
    result = group_store.apply_event(store, leave, AGENT)

    assert result.changed
    assert store.get(GROUP).owner == AGENT
    assert store.get(GROUP).members == (AGENT, "bob")


def test_a_disband_is_owner_only_and_a_late_one_does_not_drop_a_new_group() -> None:
    store = group_store.GroupStore()
    group_store.apply_event(
        store,
        group_store.GroupEvent(
            group_store.GROUP_MESSAGE, PEER, GROUP, PEER, GID, (PEER, AGENT), "hi"
        ),
        AGENT,
    )

    not_owner = group_store.GroupEvent(
        group_store.KIND_DISBANDED, AGENT, GROUP, AGENT, GID, (PEER, AGENT), ""
    )
    assert not group_store.apply_event(store, not_owner, AGENT).changed
    assert store.get(GROUP) is not None

    gone = group_store.GroupEvent(
        group_store.KIND_DISBANDED, PEER, GROUP, PEER, GID, (PEER, AGENT), ""
    )
    assert group_store.apply_event(store, gone, AGENT).changed
    assert store.get(GROUP) is None

    # The name is free again with a new gid, and the old disband cannot touch it.
    fresh = group_store.GroupEvent(
        group_store.GROUP_MESSAGE,
        PEER,
        GROUP,
        PEER,
        "g2",
        (PEER, AGENT),
        "new group",
    )
    assert group_store.apply_event(store, fresh, AGENT).deliver
    assert not group_store.apply_event(store, gone, AGENT).changed
    assert store.get(GROUP).gid == "g2"


@pytest.mark.asyncio
async def test_group_events_are_read_only_on_the_members_own_topic() -> None:
    mesh = A2AMesh(default_config().peer_agent, AGENT)
    messages: list[dict[str, Any]] = []
    controls: list[dict[str, Any]] = []

    async def take(data: dict[str, Any]) -> None:
        messages.append(data)

    mesh.on_group_message = take
    mesh.on_group_control = controls.append
    payload = group_event()

    await mesh._handle_event(directed(payload, AGENT))
    assert len(messages) == 1

    await mesh._handle_event(directed(payload, PEER))
    assert len(messages) == 1, "another member's directed topic is not ours"

    await mesh._handle_event(
        FakeMessage(
            "a2a/v1/event/default/default/broadcast", json.dumps(payload).encode()
        )
    )
    assert len(messages) == 1, "a directed event is not a broadcast"

    await mesh._handle_event(
        directed(group_event(group_store.KIND_SET, text=""), AGENT)
    )
    assert len(controls) == 1
    assert len(messages) == 1, "a control is not a message"


@pytest.mark.asyncio
async def test_group_fanout_is_one_directed_event_per_member_never_the_sender() -> None:
    mesh = A2AMesh(default_config().peer_agent, AGENT)

    class Recorder:
        def __init__(self) -> None:
            self.sent: list[tuple[str, dict[str, Any], int]] = []

        async def publish(self, topic: str, payload: str, qos: int = 0) -> None:
            self.sent.append((topic, json.loads(payload), qos))

    recorder = Recorder()
    mesh._outbound = recorder  # type: ignore[assignment]
    mesh._connected = True

    sent = await mesh.group_fanout(
        [PEER, "bob", AGENT, PEER],
        kind=group_store.GROUP_MESSAGE,
        group=GROUP,
        owner=PEER,
        members=(PEER, "bob", AGENT),
        gid=GID,
        text="hi",
    )

    assert sent == 2, "the sender is not a recipient, and a duplicate is one name"
    assert [topic for topic, _, _ in recorder.sent] == [
        mesh._topics.event(f"member:{PEER}"),
        mesh._topics.event("member:bob"),
    ]
    for _, payload, qos in recorder.sent:
        assert qos == 0
        assert payload["sender"] == AGENT
        assert payload["group"] == GROUP
        assert payload["members"] == [PEER, "bob", AGENT]

    recorder.sent.clear()
    with pytest.raises(group_store.GroupError):
        await mesh.group_fanout(
            ["a/b"],
            kind=group_store.GROUP_MESSAGE,
            group=GROUP,
            owner=PEER,
            members=(PEER, AGENT),
            gid=GID,
            text="hi",
        )
    assert recorder.sent == [], "a bad name must not leave a partial fan-out"


@pytest.mark.asyncio
async def test_a_group_message_carries_its_files_to_every_recipient() -> None:
    """One event id names the batch, so every member stores it the same way."""
    mesh = A2AMesh(default_config().peer_agent, AGENT)

    class Recorder:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def publish(self, topic: str, payload: str, qos: int = 0) -> None:
            self.sent.append(json.loads(payload))

    recorder = Recorder()
    mesh._outbound = recorder  # type: ignore[assignment]
    mesh._connected = True
    file_part = {
        "raw": base64.b64encode(b"payload").decode("ascii"),
        "filename": "note.txt",
        "mediaType": "text/plain",
    }

    sent = await mesh.group_fanout(
        [PEER, "bob"],
        kind=group_store.GROUP_MESSAGE,
        group=GROUP,
        owner=PEER,
        members=(PEER, "bob", AGENT),
        gid=GID,
        text="",
        files=[file_part],
    )

    assert sent == 2
    assert len({one["event_id"] for one in recorder.sent}) == 1
    for one in recorder.sent:
        assert one["text"] == ""
        assert one["parts"] == [file_part]
        parsed = group_store.parse_event(one)
        assert parsed is not None
        assert parsed.files == (file_part,)
        assert parsed.event_id == one["event_id"]


@pytest.mark.asyncio
async def test_a_group_message_arrives_on_the_group_channel(window: Window) -> None:
    session = wired(window=window)
    await session.mesh._handle_event(directed(group_event(), AGENT))
    await drain_until_idle(session, window=window)

    handed = window.handed[-1]
    assert handed["channel"] == "peer_agent_group:builders:jill"
    assert handed["text"].startswith(
        '[PeerAgentGroup:{"from": "jill", "group": "builders", '
        '"owner": "jill", "type": "group_message"}] '
    )
    assert session.groups.get(GROUP).owner == PEER
    assert session.groups.get(GROUP).members == (PEER, AGENT)


@pytest.mark.asyncio
async def test_a_group_messages_files_are_stored_off_the_reader_thread(
    window: Window, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A group receive is disk work, and the reader also routes replies.**

    The direct inbound path stores files through `to_thread`; a group message
    carries the same parts with no task id, and decoding and fsyncing up to
    8 files / 16 MB on the loop's own thread delays every reply and artifact
    the reader is there for.
    """
    from slife2.plugins.a2a import parts as wire

    session = wired(window=window)
    threads: list[int] = []
    real = wire.receive_files

    def receiving(*args: Any, **kwargs: Any):
        threads.append(threading.get_ident())
        return real(*args, **kwargs)

    monkeypatch.setattr(wire, "receive_files", receiving)
    payload = group_event()
    payload["parts"] = [
        {
            "raw": base64.b64encode(b"hello").decode("ascii"),
            "filename": "note.txt",
            "mediaType": "text/plain",
        }
    ]

    await session.mesh._handle_event(directed(payload, AGENT))
    await drain_until_idle(session, window=window)

    assert threads, "the files were never stored"
    assert threads[0] != threading.get_ident(), "the write ran on the reader's thread"
    assert "note.txt" in window.handed[-1]["text"]


@pytest.mark.asyncio
async def test_a_group_control_changes_the_store_and_starts_no_turn(
    window: Window,
) -> None:
    session = wired(window=window)
    await session.mesh._handle_event(
        directed(group_event(group_store.KIND_SET, text=""), AGENT)
    )
    await drain_until_idle(session, window=window)

    assert session.groups.get(GROUP).owner == PEER
    assert window.handed == [], "membership bookkeeping is not a conversation"


@pytest.mark.asyncio
async def test_a_local_group_message_wears_subagent_group_from_the_maker(
    tmp_path: Path, agent_server: AgentServer
) -> None:
    """The maker and a sibling both read `SubagentGroup`; the sender is `@`-named."""
    session = local_member(tmp_path, subagent="tester")
    payload = group_event(sender=AGENT, owner=AGENT, members=(AGENT, "tester"))
    await session.mesh._handle_event(directed(payload, "tester"))
    await drain_until_idle(session, agent=agent_server)

    turn = agent_server.turns[-1]
    assert turn["agent"] == AGENT
    assert turn["subagent"] == "tester"
    assert turn["channel"] == "subagent_group:builders:jack"
    assert turn["prompt"].startswith(
        '[SubagentGroup:{"from": "jack", "group": "builders", '
        '"owner": "jack", "type": "group_message"}] '
    )


@pytest.mark.asyncio
async def test_a_learned_group_is_saved_and_a_restart_reads_it(
    tmp_path: Path, window: Window
) -> None:
    with in_home(tmp_path):
        path = group_store.groups_path(AGENT, net=REMOTE)
        session = Session(
            agent=AGENT,
            net=REMOTE,
            mesh=A2AMesh(default_config().peer_agent, AGENT),
            groups=group_store.GroupStore.load(path),
        )
        _wire(session)
        await session.mesh._handle_event(directed(group_event(), AGENT))
        await drain_until_idle(session, window=window)

        assert path.is_file()
        again = group_store.GroupStore.load(path)
        assert again.get(GROUP).members == (PEER, AGENT)


@pytest.mark.asyncio
async def test_group_tools_on_the_peer_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Create, list, speak, leave, and disband — through the real registrations."""
    published: list[tuple[list[str], dict[str, Any]]] = []

    async def connect(self: Any) -> None:
        self._connected = True

    async def fanout(self: Any, recipients: Any, **kwargs: Any) -> int:
        targets = sorted(name for name in set(recipients) if name != self.agent_name)
        published.append((targets, kwargs))
        return len(targets)

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "group_fanout", fanout)

    with in_home(tmp_path):
        server = build(on_the_mesh=True)
        async with Client(server) as client:
            made = await client.call_tool(
                PEER_GROUP_SET,
                {"group": GROUP, "members": [PEER, "bob"]},
                meta=conversation_meta(AGENT),
            )
            listed = await client.call_tool(
                PEER_GROUP_LIST, {}, meta=conversation_meta(AGENT)
            )
            members_read = await client.call_tool(
                PEER_GROUP_MEMBER_LIST, {"group": GROUP}, meta=conversation_meta(AGENT)
            )
            spoke = await client.call_tool(
                PEER_GROUP_SEND_MESSAGE,
                {"group": GROUP, "message": "@jill hello"},
                meta=conversation_meta(AGENT),
            )
            left = await client.call_tool(
                PEER_GROUP_LEAVE, {"group": GROUP}, meta=conversation_meta(AGENT)
            )
            with pytest.raises(ToolError, match="no group named"):
                await client.call_tool(
                    PEER_GROUP_MEMBER_LIST,
                    {"group": GROUP},
                    meta=conversation_meta(AGENT),
                )
            await client.call_tool(
                PEER_GROUP_SET,
                {"group": "other", "members": [PEER]},
                meta=conversation_meta(AGENT),
            )
            removed = await client.call_tool(
                PEER_GROUP_REMOVE, {"group": "other"}, meta=conversation_meta(AGENT)
            )

        assert made.data["owner"] == AGENT
        assert made.data["members"] == [AGENT, PEER, "bob"]
        assert "sent" not in made.data, (
            "a publish count is the transport's, not the model's"
        )

        assert published[0][0] == sorted([PEER, "bob"])
        assert published[0][1]["kind"] == group_store.KIND_SET
        assert published[0][1]["group"] == GROUP
        assert published[0][1]["owner"] == AGENT
        assert published[0][1]["members"] == (AGENT, PEER, "bob")

        assert listed.data["groups"] == [
            {
                "group": GROUP,
                "owner": AGENT,
                "role": "owner",
            }
        ]
        assert members_read.data["group"] == GROUP
        assert members_read.data["owner"] == AGENT
        assert members_read.data["members"] == [AGENT, PEER, "bob"]
        assert members_read.data["role"] == "owner"
        assert members_read.data["error"] == ""
        assert spoke.data["sent"] is True
        assert published[1][1]["kind"] == group_store.GROUP_MESSAGE
        assert published[1][1]["text"] == "@jill hello"

        assert left.data["left"] is True
        assert left.data["owner"] == PEER
        assert left.data["members"] == [PEER, "bob"]
        assert (
            group_store.GroupStore.load(group_store.groups_path(AGENT, net=REMOTE)).get(
                GROUP
            )
            is None
        )
        assert removed.data["disbanded"] is True
        assert (
            group_store.GroupStore.load(group_store.groups_path(AGENT, net=REMOTE)).get(
                "other"
            )
            is None
        )


@pytest.mark.asyncio
async def test_a_quarantined_groups_file_refuses_every_group_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**Damage is not "no groups".**

    A file this build cannot read is preserved as `.corrupt`, and every group
    tool fails with the path and the repair.  A list that answered an empty
    roster would tell the model the conversation knows no groups — a fact the
    damage did not make — and a write would overwrite the bytes that still hold
    them.
    """
    with in_home(tmp_path):
        path = group_store.groups_path(AGENT, net=REMOTE)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("groups: [not-a-mapping", encoding="utf-8")
        server = build(on_the_mesh=True)
        async with Client(server) as client:
            with pytest.raises(ToolError, match="\\.corrupt"):
                await client.call_tool(
                    PEER_GROUP_LIST, {}, meta=conversation_meta(AGENT)
                )
            with pytest.raises(ToolError, match="\\.corrupt"):
                await client.call_tool(
                    PEER_GROUP_MEMBER_LIST,
                    {"group": GROUP},
                    meta=conversation_meta(AGENT),
                )
            with pytest.raises(ToolError, match="\\.corrupt"):
                await client.call_tool(
                    PEER_GROUP_SET,
                    {"group": GROUP, "members": [PEER]},
                    meta=conversation_meta(AGENT),
                )


@pytest.mark.asyncio
async def test_a_peer_group_and_a_local_group_stay_in_their_own_lists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The shape reported from a live session: each tool listed the other
    network's groups, and a disbanded group stayed listed because the other
    process kept writing its stale copy back.

    With a file per network, each server is the only writer of its store: a
    group set on one network is absent from the other's list, and disbanding
    it survives every save the other server makes.
    """

    async def connect(self: Any) -> None:
        self._connected = True

    async def fanout(self: Any, recipients: Any, **kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "group_fanout", fanout)

    async def listed(server: FastMCP, tool: str) -> list[str]:
        async with Client(server) as client:
            answer = await client.call_tool(tool, {}, meta=conversation_meta(AGENT))
        return [one["group"] for one in answer.data["groups"]]

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        peer = build(on_the_mesh=True)
        async with Client(peer) as client:
            await client.call_tool(
                PEER_GROUP_SET,
                {"group": "peer-g2", "members": [PEER]},
                meta=conversation_meta(AGENT),
            )

        assert await listed(local_build(), LOCAL.tool(GROUP_LIST)) == []

        local = local_build()
        async with Client(local) as client:
            await client.call_tool(
                LOCAL.tool(GROUP_SET),
                {"group": "sub-g1", "members": ["tester"]},
                meta=conversation_meta(AGENT),
            )

        assert await listed(build(on_the_mesh=True), PEER_GROUP_LIST) == ["peer-g2"]

        # Disband on the peer side, then let the local side save its own store.
        peer = build(on_the_mesh=True)
        async with Client(peer) as client:
            removed = await client.call_tool(
                PEER_GROUP_REMOVE, {"group": "peer-g2"}, meta=conversation_meta(AGENT)
            )
        assert removed.data["disbanded"] is True

        assert await listed(build(on_the_mesh=True), PEER_GROUP_LIST) == []
        assert await listed(local_build(), LOCAL.tool(GROUP_LIST)) == ["sub-g1"]


@pytest.mark.asyncio
async def test_a_send_to_an_empty_group_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """**A group whose only member is the sender is empty, and a send is refused.**

    The roster can end this way — everyone else left or was removed — and the
    fan-out would publish to nobody while answering `sent`, which a model reads
    as a delivery.  The refusal is the fact the model can act on.
    """
    published: list[tuple[list[str], dict[str, Any]]] = []

    async def connect(self: Any) -> None:
        self._connected = True

    async def fanout(self: Any, recipients: Any, **kwargs: Any) -> int:
        targets = sorted(name for name in set(recipients) if name != self.agent_name)
        published.append((targets, kwargs))
        return len(targets)

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "group_fanout", fanout)

    with in_home(tmp_path):
        # The state a member is left in when everyone else has gone: its own
        # persisted record, which the session loads on its first call.
        path = group_store.groups_path(AGENT, net=REMOTE)
        store = group_store.GroupStore(path)
        store.learn(
            group_store.GroupEvent(
                group_store.KIND_SET, AGENT, GROUP, AGENT, GID, (AGENT,), ""
            )
        )
        store.save()
        server = build(on_the_mesh=True)
        async with Client(server) as client:
            with pytest.raises(ToolError, match="is empty"):
                await client.call_tool(
                    PEER_GROUP_SEND_MESSAGE,
                    {"group": GROUP, "message": "@jill hello"},
                    meta=conversation_meta(AGENT),
                )

    assert published == [], "a send to an empty group publishes nothing"


@pytest.mark.asyncio
async def test_the_local_group_roster_refuses_unknown_members(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def connect(self: Any) -> None:
        self._connected = True

    async def fanout(self: Any, recipients: Any, **kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "group_fanout", fanout)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        server = local_build(configured=True)
        async with Client(server) as client:
            with pytest.raises(ToolError, match="subagents"):
                await client.call_tool(
                    LOCAL.tool(GROUP_SET),
                    {"group": GROUP, "members": ["nobody"]},
                    meta=conversation_meta(AGENT),
                )


@pytest.mark.asyncio
async def test_only_the_owner_can_change_or_disband_a_group(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def connect(self: Any) -> None:
        self._connected = True

    async def fanout(self: Any, recipients: Any, **kwargs: Any) -> int:
        return 0

    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "group_fanout", fanout)

    with in_home(tmp_path):
        write_subagent(AGENT, "tester")
        write_subagent(AGENT, "tester2")
        tester_path = group_store.groups_path(AGENT, "tester", net=LOCAL)
        tester_store = group_store.GroupStore(tester_path)
        tester_store.learn(
            group_store.GroupEvent(
                group_store.KIND_SET,
                AGENT,
                GROUP,
                AGENT,
                GID,
                (AGENT, "tester"),
                "",
            )
        )
        tester_store.save()
        server = local_build(configured=True)
        async with Client(server) as client:
            with pytest.raises(ToolError, match="belongs to"):
                await client.call_tool(
                    LOCAL.tool(GROUP_SET),
                    {"group": GROUP, "members": ["tester2"]},
                    meta=conversation_meta(AGENT, "tester"),
                )
            with pytest.raises(ToolError, match="only the owner"):
                await client.call_tool(
                    LOCAL.tool(GROUP_REMOVE),
                    {"group": GROUP},
                    meta=conversation_meta(AGENT, "tester"),
                )
            left = await client.call_tool(
                LOCAL.tool(GROUP_LEAVE),
                {"group": GROUP},
                meta=conversation_meta(AGENT, "tester"),
            )

        assert left.data["left"] is True
        assert left.data["members"] == [AGENT]
        assert group_store.GroupStore.load(tester_path).get(GROUP) is None


@pytest.mark.asyncio
async def test_the_group_send_schema_teaches_the_mention_convention() -> None:
    tools = {tool.name: tool for tool in await build().list_tools()}

    description = tools[PEER_GROUP_SEND_MESSAGE].description

    assert "@name" in description
    assert "@all" in description
    assert "@所有人" in description, "the Chinese form, for a Chinese conversation"
    assert "@jack @jill" in description, "several mentions are one more name"
    assert "A mention is attention, not delivery" in description
    assert "still receives the message" in description
    assert "`from` (the sender), the group and its owner" in description
    assert "members are a" in description
    assert "separate read" in description
    assert PEER_GROUP_MEMBER_LIST in description
    assert "A group chat is casual" in description
    assert "silence" in description
    assert "'pending' or 'undelivered'" in description


@pytest.mark.asyncio
async def test_the_group_set_schema_spells_out_the_roster_contract() -> None:
    """**The three facts a model gets wrong are in the schema**, on both
    networks: that `members` is the other members and not a delta, that a
    replacement drops anyone left out, and that only the owner may call it."""
    for factory, set_tool, member_tool in (
        (build, PEER_GROUP_SET, PEER_GROUP_MEMBER_LIST),
        (local_build, LOCAL.tool(GROUP_SET), LOCAL.tool(GROUP_MEMBER_LIST)),
    ):
        tools = {tool.name: tool for tool in await factory().list_tools()}

        # Wrapped at the source, so compare the words rather than the line breaks.
        description = " ".join(tools[set_tool].description.split())

        assert "`members` is every other member (at least one)" in description
        assert "you are added automatically" in description
        assert "replaces the roster" in description
        assert "anyone you omit is removed" in description
        assert member_tool in description
        assert "Only the owner can change the roster" in description


@pytest.mark.asyncio
async def test_a_subagent_turn_is_submitted_while_the_previous_one_runs(
    tmp_path: Path,
) -> None:
    """**The member road submits a turn; it does not await it.**

    That is what the agent server's cut-in needs: `send_message` appends to the
    conversation's inbox before taking the lock, and a running turn's
    `_check_new_input` takes the head at its next iteration.  The writer used to
    await `run_turn`, so the inbox stayed empty and every group message became
    its own turn — the difference between a subagent and an agent, whose window
    submits immediately.  The gate makes the first turn unmissable: both calls
    must have started before either is released, in queue order.
    """
    started: list[str] = []
    release = asyncio.Event()

    class Answer:
        def __init__(self) -> None:
            self.data = {"text": "done"}

    class GatedAgent:
        async def call_tool(
            self, name: str, arguments: dict[str, Any], timeout: float | None = None
        ) -> Answer:
            started.append(str(arguments.get("prompt", "")))
            await release.wait()
            return Answer()

    session = local_member(tmp_path, subagent="tester")
    session.post("first", AGENT, "a group message")
    session.post("second", AGENT, "a group message")
    writer = asyncio.create_task(
        _drain(session, default_config(), None, GatedAgent())  # type: ignore[arg-type]
    )
    try:
        deadline = (  # timeouts: the value this test is built around, not a budget
            asyncio.get_running_loop().time() + 5.0
        )  # timeouts: the value this test is built around, not a budget
        while len(started) < 2:
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(
                    "the second member turn was not submitted while the first ran"
                )
            await asyncio.sleep(0.01)
        assert started == ["first", "second"], "the queue order is the turn order"
    finally:
        release.set()
        writer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer


def test_the_inbound_cap_evicts_a_paused_task_last() -> None:
    """**The cap is terminal-first, and interrupted work last.**  The key put a
    `working` round and an `interrupted` one in the same class, so the older
    paused task — the one whose peer is waiting on a person — was evicted before
    a newer live round."""
    from slife2.plugins.a2a.inbound_store import MAX_INBOUND, InboundStore

    store = InboundStore()
    store.add("paused", PEER)
    store.interrupt("paused", "input_required", "which one?")
    for index in range(MAX_INBOUND + 60):
        store.add(f"round-{index}", PEER)

    store.prune(ttl=10**9)

    assert store.get("paused") is not None, "the paused task went first"
    assert len(store._tasks) <= MAX_INBOUND


def test_a_roster_is_measured_after_de_duplicating_on_both_reads() -> None:
    """**The wire parser and the groups file are one validation.**  The parser
    refused more than `MAX_MEMBERS` *raw* entries before de-duplicating while
    the loader de-duplicated first, so the same roster loaded from a file and
    was dropped as a `group_set`."""
    from slife2.plugins.a2a.groups import MAX_MEMBERS

    raw = [PEER] * (MAX_MEMBERS + 1)
    assert group_store._roster(PEER, raw) == (PEER,)

    event = group_store.parse_event(
        {
            "kind": group_store.KIND_SET,
            "sender": PEER,
            "group": GROUP,
            "owner": PEER,
            "gid": GID,
            "members": raw,
        }
    )
    assert event is not None and event.members == (PEER,)


def test_an_answer_target_falls_back_to_the_route_and_its_kind(tmp_path: Path) -> None:
    """**Three caches, one order.**  The send, then the record, then the route
    that outlives both; the kind is the route's, so a bare message's pause is
    not reported as a task line."""
    from types import SimpleNamespace

    from slife2.plugins.a2a.mesh import _OutboundSend, _Route

    mesh = local_member(tmp_path, subagent="tester").mesh
    route = _Route(task_id="t", round=1, agent=PEER, kind="message")
    record = SimpleNamespace(agent_name=PEER)

    assert mesh._answer_target(None, None, route) == (PEER, "message")
    assert mesh._answer_target(None, record, route) == (PEER, "task")
    plain = _OutboundSend("t", PEER, "session", "{}", record=False)
    assert mesh._answer_target(plain, record, route) == (PEER, "message")
    assert mesh._answer_target(None, None, None) is None


@pytest.mark.asyncio
async def test_a_refused_join_gives_its_window_reason_back(monkeypatch) -> None:
    """**A join that refuses before holding must not keep the WINDOW reason.**

    `connected` takes the WINDOW hold, and the post-conflict refusal raised
    before the only release — the `finally` around `_hold_open`.  One leaked
    hold per retry meant a later successful join's window could leave without
    ever starting the departure: the agent stayed advertised online with nobody
    at it, which is the presence lie SDD §9.2 forbids.
    """
    from slife2.libs.host.config import (
        OrganizationSettings,
        PostSettings,
        ProfileSettings,
    )
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now(AGENT, post="coder", post_profile="acme"))
    config = default_config()
    object.__setattr__(config, "peer_agent", settings())
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={"coder": PostSettings(description="the coder post")}
                )
            }
        ),
    )
    real = A2AMesh.list_agents

    def list_agents(self):
        cards = real(self)
        cards.append(
            AgentCard(agent_name="jill", status="online", post="coder", profile="acme")
        )
        return cards

    async def connect(self) -> None:
        self._connected = True

    async def disconnect(self) -> None:
        pass

    monkeypatch.setattr(A2AMesh, "list_agents", list_agents)
    monkeypatch.setattr(A2AMesh, "connect", connect)
    monkeypatch.setattr(A2AMesh, "disconnect", disconnect)
    sessions = _sessions_that_hold_a_window(monkeypatch)
    server = build_server(source=lambda: config, connecting=False)

    async with Client(server) as client:
        with pytest.raises(ToolError, match="already taken by 'jill'"):
            await client.call_tool(JOIN, {"agent": AGENT})

    assert sessions, "the join never took its window hold"
    assert not sessions[0].reasons.get(WINDOW), "the refused join kept its hold"
