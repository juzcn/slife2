"""A pre-restart approval is offered to the window that joins."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP

from slife2.libs.host.config import (
    A2ASettings,
    OrganizationSettings,
    PostSettings,
    ProfileSettings,
    default_config,
)
from slife2.libs.host.paths import a2a_inbox_db
from slife2.libs.host.runtime import AgentClaim, clear_claim, write_claim
from slife2.plugins.a2a.approval import ApprovalInfo
from slife2.plugins.a2a.inbound_store import InboundTask, iso_now
from slife2.plugins.a2a.inbox_store import InboxStore
from slife2.plugins.a2a.mesh import A2AMesh
from slife2.plugins.a2a.server import build_server

pytestmark = pytest.mark.unit


async def until(predicate: Any, what: str, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(what)
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_a_restored_approval_is_reoffered_on_join(
    isolated_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = "finance"
    config = default_config()
    object.__setattr__(config, "peer_agent", A2ASettings(configured=True))
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            active="acme",
            profiles={
                "acme": ProfileSettings(
                    mode="org",
                    posts={
                        agent: PostSettings(
                            description="the finance post",
                            approvals={"default": "human"},
                        )
                    },
                )
            },
        ),
    )
    info = ApprovalInfo(
        requester="jill",
        action_class="payment",
        tool="pay",
        call_id="c1",
        arguments_text='{"amount": 10}',
    )
    record = InboundTask(
        "t1",
        "jill",
        iso_now(),
        kind="approval",
        approval=info,
        context_id="ctx-1",
        response_topic="a2a/v1/reply/acme/ops/finance/s1",
        correlation="corr-1",
        request_id="rpc-1",
        files=[
            {
                "name": "receipt.pdf",
                "media_type": "application/pdf",
                "size": 10,
                "path": "agents/finance/a2a-files/x/receipt.pdf",
            }
        ],
    )
    store = InboxStore.open(a2a_inbox_db(agent), agent=agent)
    store.record_inbound(
        record,
        response_topic=record.response_topic,
        correlation=record.correlation,
        request_id=record.request_id,
        text="please approve",
        variables=info.to_variables(),
    )
    write_claim(AgentClaim.now(agent))

    async def connect(self: A2AMesh) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)

    signed: list[dict[str, Any]] = []
    tui: FastMCP = FastMCP("tui")

    @tui.tool
    async def sign(agent: str, request: str) -> dict[str, Any]:
        signed.append(json.loads(request))
        return {"approved": True, "reason": "signed after the restart"}

    try:
        async with Client(tui) as window_client:
            server = build_server(
                source=lambda: config,
                connecting=False,
                window_client=window_client,
            )
            async with Client(server) as client:
                joining = asyncio.create_task(
                    client.call_tool("join", {"agent": agent}, timeout=None)
                )
                try:
                    await until(lambda: bool(signed), "the signature was not asked")
                    await until(
                        lambda: not store.pending_approvals(),
                        "the persisted terminal was not written",
                    )
                finally:
                    joining.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await joining
    finally:
        clear_claim(agent)

    assert signed[0]["tool"] == "pay"
    assert signed[0]["post"] == agent
    assert [one["name"] for one in signed[0]["files"]] == ["receipt.pdf"]
