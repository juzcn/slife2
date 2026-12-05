"""The private approval_request tool: the waiter and its terminal."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from slife2.libs.harness.signature import SignatureVerdict
from slife2.libs.host.config import (
    APPROVAL_HUMAN,
    A2ASettings,
    OrganizationSettings,
    PostSettings,
    ProfileSettings,
    default_config,
)
from slife2.libs.host.paths import in_home
from slife2.libs.host.runtime import (
    STAFFING_ATTENDED,
    AgentClaim,
    write_claim,
)
from slife2.libs.plugin.audience import conversation_meta
from slife2.plugins.a2a import server as a2a_server
from slife2.plugins.a2a.approval import ApprovalInfo
from slife2.plugins.a2a.inbound_store import InboundStore
from slife2.plugins.a2a.mesh import A2AMesh, AgentCard
from slife2.plugins.a2a.server import Session, _approval, _reoffer, build_server
from slife2.plugins.a2a.states import COMPLETED, REJECTED

pytestmark = pytest.mark.unit

AGENT = "jack"
#: The post *AGENT* took.  A post is a role; the agent's name is the memory.
AGENT_POST = "approver"
#: The post the private tool addresses, held in this test by an agent of the
#: same name (the classic shape the mock wire's send records).
POST = "jill"
TOOL = "peer_agent_approval_request"


@pytest.fixture(autouse=True)
def a_peer_holding_the_post(monkeypatch) -> None:
    """Advertise *POST* as an agent holding that post, as a retained card would.

    The resolver reads the roster's post extension; without a broker in these
    tests, a card is what a peer that took the post would have published.
    """
    # The sender took *AGENT_POST*, so naming it is naming its own role.
    write_claim(AgentClaim.now(AGENT, post=AGENT_POST, post_profile="acme"))
    real = A2AMesh.list_agents

    def list_agents(self):
        cards = real(self)
        if not any(str(card.agent_name) == POST for card in cards):
            cards.append(
                AgentCard(agent_name=POST, status="online", post=POST, profile="acme")
            )
        return cards

    monkeypatch.setattr(A2AMesh, "list_agents", list_agents)


def config():
    base = default_config()
    object.__setattr__(base, "peer_agent", A2ASettings(configured=True))
    return base


class Sent:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, str, dict[str, str]]] = []
        self.files: list[dict[str, Any]] = []


async def connected(self: A2AMesh) -> None:
    self._connected = True


def a_send(sent: Sent, outcome: str, result: str):
    async def send_message(
        self: A2AMesh,
        agent: str,
        message: str,
        *,
        message_type: str = "task_request",
        task_id: str = "",
        variables: dict[str, str] | None = None,
        files: list[dict[str, Any]] | None = None,
    ) -> str:
        sent.calls.append((agent, message, message_type, task_id, variables or {}))
        sent.files = list(files or [])
        # The tool registers the waiter before it publishes; answer on the next
        # tick so the waiter is there.
        asyncio.get_running_loop().call_soon(
            self.on_task_completion, task_id, result, outcome, agent, "task"
        )
        return task_id

    return send_message


async def ask(client: Client, **overrides: Any):
    arguments = {
        "post": POST,
        "call_id": "c1",
        "tool": "sensitive",
        "arguments": '{"path": "/x"}',
        "action_class": "payment",
    }
    arguments.update(overrides)
    return await client.call_tool(TOOL, arguments, meta=conversation_meta(AGENT))


@pytest.mark.asyncio
async def test_a_completed_approval_grants_the_gated_call(monkeypatch) -> None:
    sent = Sent()
    monkeypatch.setattr(A2AMesh, "connect", connected)
    monkeypatch.setattr(A2AMesh, "send_message", a_send(sent, COMPLETED, "fine"))

    async with Client(build_server(source=config, connecting=False)) as client:
        answer = await ask(client)

    assert answer.data["approved"] is True
    assert answer.data["deferred"] is False
    assert answer.data["post"] == POST
    assert len(sent.calls) == 1
    agent, message, message_type, task_id, variables = sent.calls[0]
    assert agent == POST
    assert message_type == "task_request"
    assert task_id
    assert variables["approval"] == "1"
    assert variables["approval_class"] == "payment"
    assert variables["approval_call_id"] == "c1"
    assert variables["approval_tool"] == "sensitive"
    assert "sensitive" in message


@pytest.mark.asyncio
async def test_a_rejected_approval_refuses_with_its_reason(monkeypatch) -> None:
    sent = Sent()
    monkeypatch.setattr(A2AMesh, "connect", connected)
    monkeypatch.setattr(A2AMesh, "send_message", a_send(sent, REJECTED, "not this one"))

    async with Client(build_server(source=config, connecting=False)) as client:
        answer = await ask(client)

    assert answer.data["approved"] is False
    assert answer.data["deferred"] is False
    assert "not this one" in answer.data["reason"]


@pytest.mark.asyncio
async def test_a_post_cannot_approve_its_own_call(monkeypatch) -> None:
    sent = Sent()
    monkeypatch.setattr(A2AMesh, "connect", connected)
    monkeypatch.setattr(A2AMesh, "send_message", a_send(sent, COMPLETED, "fine"))

    async with Client(build_server(source=config, connecting=False)) as client:
        with pytest.raises(ToolError, match="own call"):
            await ask(client, post=AGENT_POST)
    assert sent.calls == []


def test_an_approval_record_carries_its_level_and_the_signature_flag() -> None:
    store = InboundStore()
    task = store.add("t1", POST)
    info = ApprovalInfo(
        requester=POST, action_class="payment", tool="pay", call_id="c1"
    )

    store.mark_approval("t1", info)
    assert task.kind == "approval"
    assert task.approval is info

    store.set_approval_level("t1", APPROVAL_HUMAN)
    assert task.approval_level == APPROVAL_HUMAN
    assert task.signature_required

    store.set_approval_level("t1", "machine")
    assert not task.signature_required


def _org_config(*, approvals: dict[str, str]) -> Any:
    config = default_config()
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={
                        AGENT_POST: PostSettings(
                            description="the approval post", approvals=approvals
                        )
                    },
                )
            },
        ),
    )
    return config


def _an_approval_session() -> Session:
    from slife2.libs.host.config import REMOTE

    write_claim(AgentClaim.now(AGENT, post=AGENT_POST, post_profile="acme"))
    session = Session(
        agent=AGENT,
        net=REMOTE,
        mesh=A2AMesh(A2ASettings(configured=True), AGENT),
    )
    session.mesh._inbound.add("t1", POST)
    session.mesh._inbound.mark_approval(
        "t1",
        ApprovalInfo(
            requester=POST,
            action_class="payment",
            tool="pay",
            call_id="c1",
            arguments_text='{"amount": 10}',
        ),
    )
    return session


@pytest.mark.asyncio
async def test_a_human_class_needs_a_person_and_a_machine_class_falls_through(
    monkeypatch,
) -> None:
    settled: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        Session,
        "settle",
        lambda self, task_id, outcome, text="": settled.append(
            (task_id, outcome, text)
        ),
    )
    monkeypatch.setattr(a2a_server, "staffing_of", lambda _name: "unattended")
    session = _an_approval_session()

    human = _org_config(approvals={"default": APPROVAL_HUMAN})
    assert await _approval(session, human, "t1", None) is True
    assert settled[-1][1] == REJECTED
    assert "unattended" in settled[-1][2]

    machine = _org_config(approvals={"payment": "machine"})
    assert await _approval(session, machine, "t1", None) is False
    assert len(settled) == 1, "a machine class is the ordinary turn"


@pytest.mark.asyncio
async def test_an_attended_human_class_signs_and_settles(monkeypatch) -> None:
    settled: list[tuple[str, str, str]] = []
    asked: list[Any] = []
    monkeypatch.setattr(
        Session,
        "settle",
        lambda self, task_id, outcome, text="": settled.append(
            (task_id, outcome, text)
        ),
    )
    monkeypatch.setattr(a2a_server, "staffing_of", lambda _name: STAFFING_ATTENDED)

    async def sign(_config, _agent, request, **_kwargs):
        asked.append(request)
        return SignatureVerdict(True, "signed")

    monkeypatch.setattr(a2a_server, "sign_at_window", sign)
    session = _an_approval_session()
    config = _org_config(approvals={"default": APPROVAL_HUMAN})

    assert await _approval(session, config, "t1", None) is True

    assert settled == [("t1", COMPLETED, "signed")]
    assert asked[0].requester == POST
    assert asked[0].tool == "pay"
    assert asked[0].arguments == {"amount": 10}


@pytest.mark.asyncio
async def test_a_persistent_waiter_keeps_waiting_through_unreachable() -> None:
    """**`unreachable` is the ladder's verdict, not the peer's.**  The broker
    may still hold the request, so a persistent waiter stays open."""
    from slife2.libs.host.config import REMOTE
    from slife2.plugins.a2a.approval import ApprovalWait
    from slife2.plugins.a2a.mesh import UNREACHABLE
    from slife2.plugins.a2a.server import _wire

    mesh = A2AMesh(A2ASettings(configured=True), AGENT, persistent=True)
    session = Session(agent=AGENT, net=REMOTE, mesh=mesh)
    _wire(session)
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    session.approvals["t1"] = ApprovalWait(future, "jill", "payment", "c1", "t1")

    session.mesh.on_task_completion("t1", "never reached", UNREACHABLE, "jill")

    assert not future.done()
    session.approvals.pop("t1", None)

    plain = A2AMesh(A2ASettings(configured=True), AGENT)
    plain_session = Session(agent=AGENT, net=REMOTE, mesh=plain)
    _wire(plain_session)
    plain_future: asyncio.Future[dict[str, Any]] = (
        asyncio.get_running_loop().create_future()
    )
    plain_session.approvals["t1"] = ApprovalWait(
        plain_future, "jill", "payment", "c1", "t1"
    )
    plain_session.mesh.on_task_completion("t1", "never reached", UNREACHABLE, "jill")
    assert plain_future.done()
    assert plain_future.result()["deferred"] is True


@pytest.mark.asyncio
async def test_a_restored_human_approval_is_offered_and_settled(
    monkeypatch,
) -> None:
    settled: list[tuple[str, str, str]] = []
    asked: list[Any] = []

    async def settle(_self, record, outcome, text=""):
        settled.append((record.task_id, outcome, text))

    async def sign(_config, _agent, request, **_kwargs):
        asked.append(request)
        return SignatureVerdict(True, "signed again")

    monkeypatch.setattr(A2AMesh, "settle_persisted", settle)
    monkeypatch.setattr(a2a_server, "sign_at_window", sign)
    monkeypatch.setattr(a2a_server, "staffing_of", lambda _name: STAFFING_ATTENDED)
    session = _an_approval_session()
    record = session.mesh.inbound("t1")
    assert record is not None
    config = _org_config(approvals={"default": APPROVAL_HUMAN})

    assert await _reoffer(session, config, record, None) is True

    assert settled == [("t1", COMPLETED, "signed again")]
    assert asked[0].requester == POST
    assert asked[0].arguments == {"amount": 10}


@pytest.mark.asyncio
async def test_a_restored_approval_is_left_for_an_unattended_or_failed_window(
    monkeypatch,
) -> None:
    settled: list[Any] = []
    asked: list[Any] = []

    async def settle(_self, record, outcome, text=""):
        settled.append(record.task_id)

    async def sign(_config, _agent, request, **_kwargs):
        asked.append(request)
        return SignatureVerdict(False, "no window", reached=False)

    monkeypatch.setattr(A2AMesh, "settle_persisted", settle)
    monkeypatch.setattr(a2a_server, "sign_at_window", sign)
    session = _an_approval_session()
    record = session.mesh.inbound("t1")
    assert record is not None
    config = _org_config(approvals={"default": APPROVAL_HUMAN})

    monkeypatch.setattr(a2a_server, "staffing_of", lambda _name: "unattended")
    assert await _reoffer(session, config, record, None) is False
    assert asked == [] and settled == []

    monkeypatch.setattr(a2a_server, "staffing_of", lambda _name: STAFFING_ATTENDED)
    assert await _reoffer(session, config, record, None) is False
    assert settled == [], "an unreachable window is not a refusal"


@pytest.mark.asyncio
async def test_a_restored_machine_class_is_left_pending(monkeypatch) -> None:
    monkeypatch.setattr(a2a_server, "staffing_of", lambda _name: STAFFING_ATTENDED)
    session = _an_approval_session()
    record = session.mesh.inbound("t1")
    assert record is not None
    config = _org_config(approvals={"payment": "machine"})

    assert await _reoffer(session, config, record, None) is False


@pytest.mark.asyncio
async def test_a_post_without_a_charter_cannot_approve(monkeypatch) -> None:
    settled: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        Session,
        "settle",
        lambda self, task_id, outcome, text="": settled.append(
            (task_id, outcome, text)
        ),
    )
    config = default_config()
    session = _an_approval_session()

    assert await _approval(session, config, "t1", None) is True
    assert settled and settled[-1][1] == REJECTED
    assert "no charter" in settled[-1][2]


@pytest.mark.asyncio
async def test_a_name_the_mesh_cannot_carry_is_refused(monkeypatch) -> None:
    sent = Sent()
    monkeypatch.setattr(A2AMesh, "connect", connected)
    monkeypatch.setattr(A2AMesh, "send_message", a_send(sent, COMPLETED, "fine"))

    async with Client(build_server(source=config, connecting=False)) as client:
        with pytest.raises(ToolError, match="not a post name"):
            await ask(client, post="not a name")
    assert sent.calls == []


@pytest.mark.asyncio
async def test_files_the_call_names_ride_the_approval(monkeypatch, tmp_path) -> None:
    """The private tool sends the sources it was given as wire parts."""
    sent = Sent()
    monkeypatch.setattr(A2AMesh, "connect", connected)
    monkeypatch.setattr(A2AMesh, "send_message", a_send(sent, COMPLETED, "fine"))
    source = tmp_path / "draft.md"
    source.write_text("# draft")

    async with Client(build_server(source=config, connecting=False)) as client:
        with in_home(tmp_path):
            answer = await ask(
                client,
                arguments='{"path": "draft.md"}',
                files=["draft.md"],
            )

    assert answer.data["approved"] is True
    assert sent.files and sent.files[0]["filename"] == "draft.md"
    assert sent.files[0]["mediaType"] == "text/markdown"
