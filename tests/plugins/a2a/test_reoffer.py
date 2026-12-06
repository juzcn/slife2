"""A pending approval is offered to the window that joins.

**The file is the source, not a start-up snapshot.**  A signature that outlived
the previous process and one a live round parked are the same pending fact, and
a join reads the member's durable inbox rather than a list captured when the
plugin started.
"""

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
    Config,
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

AGENT = "finance"
POST = "finance-post"


async def until(predicate: Any, what: str, *, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(what)
        await asyncio.sleep(0.01)


def _config() -> Config:
    config = default_config()
    object.__setattr__(config, "peer_agent", A2ASettings(configured=True))
    object.__setattr__(
        config,
        "organization",
        OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={
                        POST: PostSettings(
                            description="the finance post",
                            approvals={"default": "human"},
                        )
                    },
                )
            },
        ),
    )
    return config


def _seed_pending() -> InboxStore:
    """Write one pending approval into the member's durable inbox."""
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
    store = InboxStore.open(a2a_inbox_db(AGENT), agent=AGENT)
    store.record_inbound(
        record,
        response_topic=record.response_topic,
        correlation=record.correlation,
        request_id=record.request_id,
        text="please approve",
        variables=info.to_variables(),
    )
    return store


async def _join_and_sign(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    signed: list[dict[str, Any]],
    store: InboxStore,
) -> None:
    """Join the server, and answer the signature the join should offer."""

    async def connect(self: A2AMesh) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)

    tui: FastMCP = FastMCP("tui")

    @tui.tool
    async def sign(agent: str, request: str) -> dict[str, Any]:
        signed.append(json.loads(request))
        return {"approved": True, "reason": "signed after the restart"}

    async with Client(tui) as window_client:
        server = build_server(
            source=lambda: config,
            connecting=False,
            window_client=window_client,
        )
        async with Client(server) as client:
            joining = asyncio.create_task(
                client.call_tool("join", {"agent": AGENT}, timeout=None)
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


@pytest.mark.asyncio
async def test_a_restored_approval_is_reoffered_on_join(
    isolated_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config()
    store = _seed_pending()
    write_claim(AgentClaim.now(AGENT, post=POST, post_profile="acme"))

    signed: list[dict[str, Any]] = []
    try:
        await _join_and_sign(config, monkeypatch, signed, store)
    finally:
        clear_claim(AGENT)

    assert signed[0]["tool"] == "pay"
    assert signed[0]["post"] == POST
    assert [one["name"] for one in signed[0]["files"]] == ["receipt.pdf"]
    assert not store.pending_approvals(), "the persisted terminal was written"


@pytest.mark.asyncio
async def test_an_approval_written_after_start_is_reoffered_on_join(
    isolated_runtime: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The inbox is read at the join, not scanned at the start.**  A record a
    live round wrote after start-up has to be offered by the next join; a
    snapshot taken when the plugin started never held it."""
    config = _config()
    write_claim(AgentClaim.now(AGENT, post=POST, post_profile="acme"))

    async def connect(self: A2AMesh) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)

    signed: list[dict[str, Any]] = []
    tui: FastMCP = FastMCP("tui")

    @tui.tool
    async def sign(agent: str, request: str) -> dict[str, Any]:
        signed.append(json.loads(request))
        return {"approved": True, "reason": "signed after the park"}

    try:
        async with Client(tui) as window_client:
            server = build_server(
                source=lambda: config,
                connecting=False,
                window_client=window_client,
            )
            async with Client(server) as client:
                # The plugin has started; the approval arrives (and is written)
                # only now, as a live one would be.
                store = _seed_pending()
                joining = asyncio.create_task(
                    client.call_tool("join", {"agent": AGENT}, timeout=None)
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
        clear_claim(AGENT)

    assert signed[0]["tool"] == "pay"
    assert not store.pending_approvals()
