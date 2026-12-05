"""The requester half of a delegated approval."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from slife2.libs.harness.approvals import request_approval
from slife2.libs.turn.messages import ToolCall
from slife2.libs.turn.tools import ApprovalRequest

pytestmark = pytest.mark.unit


class FakeClient:
    def __init__(self, data: Any) -> None:
        self.data = data
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    async def call_tool(
        self, name: str, arguments: dict[str, Any], **kwargs: Any
    ) -> SimpleNamespace:
        self.calls.append((name, arguments, kwargs))
        return SimpleNamespace(data=self.data)


class FakeRuntime:
    def __init__(self, client: FakeClient | None) -> None:
        self.client = client

    async def a2a(self) -> FakeClient | None:
        return self.client


def a_call() -> ToolCall:
    return ToolCall(id="c1", name="sensitive", arguments={"path": "/tmp/x"})


def an_answer(**overrides: Any) -> dict[str, Any]:
    base = {
        "approved": False,
        "deferred": False,
        "reason": "",
        "task_id": "t1",
        "post": "ceo",
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_a_completed_approval_grants() -> None:
    client = FakeClient(an_answer(approved=True, reason="looks fine"))
    verdict = await request_approval(
        FakeRuntime(client),
        ("jack", ""),
        a_call(),
        ApprovalRequest(post="ceo", action_class="payment"),
        home="/tmp/home",
    )

    assert verdict.approved
    assert not verdict.deferred
    name, arguments, kwargs = client.calls[0]
    assert name == "peer_agent_approval_request"
    assert arguments["post"] == "ceo"
    assert arguments["action_class"] == "payment"
    assert arguments["call_id"] == "c1"
    assert arguments["tool"] == "sensitive"
    assert '"path": "/tmp/x"' in arguments["arguments"]
    assert "timeout" in kwargs
    assert kwargs["meta"]


@pytest.mark.asyncio
async def test_a_refusal_carries_the_reason() -> None:
    client = FakeClient(an_answer(reason="that path is outside the post"))
    verdict = await request_approval(
        FakeRuntime(client), ("jack", ""), a_call(), ApprovalRequest(post="ceo")
    )

    assert not verdict.approved
    assert not verdict.deferred
    assert "outside the post" in verdict.text


@pytest.mark.asyncio
async def test_a_deferred_answer_is_not_a_refusal() -> None:
    client = FakeClient(an_answer(deferred=True, reason="the post is unattended"))
    verdict = await request_approval(
        FakeRuntime(client), ("jack", ""), a_call(), ApprovalRequest(post="ceo")
    )

    assert not verdict.approved
    assert verdict.deferred
    assert "unattended" in verdict.text


@pytest.mark.asyncio
async def test_an_unreadable_answer_is_a_refusal() -> None:
    client = FakeClient("yes please")
    verdict = await request_approval(
        FakeRuntime(client), ("jack", ""), a_call(), ApprovalRequest(post="ceo")
    )

    assert not verdict.approved
    assert "unreadable" in verdict.text


@pytest.mark.asyncio
async def test_a_contradictory_answer_is_a_refusal() -> None:
    client = FakeClient(an_answer(approved=True, deferred=True))
    verdict = await request_approval(
        FakeRuntime(client), ("jack", ""), a_call(), ApprovalRequest(post="ceo")
    )

    assert not verdict.approved
    assert "contradicted" in verdict.text


@pytest.mark.asyncio
async def test_no_peer_network_is_a_refusal() -> None:
    verdict = await request_approval(
        FakeRuntime(None), ("jack", ""), a_call(), ApprovalRequest(post="ceo")
    )

    assert not verdict.approved
    assert "not on the peer network" in verdict.text


@pytest.mark.asyncio
async def test_the_files_the_call_names_travel_with_the_question(
    tmp_path: Path,
) -> None:
    """A path argument that is a real file is what a file approval is about."""
    (tmp_path / "draft.md").write_text("# draft")
    call = ToolCall(id="c1", name="publish", arguments={"source": "draft.md"})
    client = FakeClient(an_answer(approved=True))

    verdict = await request_approval(
        FakeRuntime(client),
        ("jack", ""),
        call,
        ApprovalRequest(post="ceo"),
        home=str(tmp_path),
    )

    assert verdict.approved
    _name, arguments, _kwargs = client.calls[0]
    assert arguments["files"] == ["draft.md"]
