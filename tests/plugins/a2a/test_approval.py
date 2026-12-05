"""The private approval_request tool: the waiter and its terminal."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from slife2.libs.host.config import A2ASettings, default_config
from slife2.libs.plugin.audience import conversation_meta
from slife2.plugins.a2a.mesh import A2AMesh
from slife2.plugins.a2a.server import build_server
from slife2.plugins.a2a.states import COMPLETED, REJECTED

pytestmark = pytest.mark.unit

AGENT = "jack"
POST = "jill"
TOOL = "peer_agent_approval_request"


def config():
    base = default_config()
    object.__setattr__(base, "peer_agent", A2ASettings(configured=True))
    return base


class Sent:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str, str, dict[str, str]]] = []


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
    ) -> str:
        sent.calls.append((agent, message, message_type, task_id, variables or {}))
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
    return await client.call_tool(
        TOOL, arguments, meta=conversation_meta(AGENT)
    )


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
    monkeypatch.setattr(
        A2AMesh, "send_message", a_send(sent, REJECTED, "not this one")
    )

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
            await ask(client, post=AGENT)
    assert sent.calls == []


@pytest.mark.asyncio
async def test_a_name_the_mesh_cannot_carry_is_refused(monkeypatch) -> None:
    sent = Sent()
    monkeypatch.setattr(A2AMesh, "connect", connected)
    monkeypatch.setattr(A2AMesh, "send_message", a_send(sent, COMPLETED, "fine"))

    async with Client(build_server(source=config, connecting=False)) as client:
        with pytest.raises(ToolError, match="not a post name"):
            await ask(client, post="not a name")
    assert sent.calls == []
