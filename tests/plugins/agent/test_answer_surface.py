"""`answer_surface`: the call that resolves a blocking surface's future.

The method is the server's half of the handshake — the window's answer arrives
as a management call, not on the turn's one-way progress stream — so these are
the three outcomes that handshake promises: taken, a cancellation, and a race
that is reported rather than raised.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from slife2.libs.plugin.audience import conversation_key
from slife2.plugins.agent.core import AgentCore

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


#: The key is the request token, never the provider's call id — the latter is
#: reused across responses, and an answer naming it must not decide a later
#: question (SDD §14.1).
REQUEST = "req-1"


def core_with(future: asyncio.Future[dict | None]) -> SimpleNamespace:
    loop = SimpleNamespace(surfaces={REQUEST: future})
    return SimpleNamespace(conversations={conversation_key("jack", ""): loop})


async def test_an_action_is_taken_and_resolved() -> None:
    future: asyncio.Future[dict | None] = asyncio.Future()
    answer = await AgentCore.answer_surface(
        core_with(future), "jack", REQUEST, {"name": "save"}
    )

    assert answer == {"answered": True, "text": ""}
    assert future.result() == {"name": "save"}


async def test_a_cancellation_resolves_to_none() -> None:
    future: asyncio.Future[dict | None] = asyncio.Future()
    answer = await AgentCore.answer_surface(
        core_with(future), "jack", REQUEST, None, cancelled=True
    )

    assert answer["answered"] is True
    assert future.result() is None


async def test_a_provider_call_id_does_not_answer_a_request() -> None:
    """The pair is keyed by the request token; `c1` is what the provider reused."""
    future: asyncio.Future[dict | None] = asyncio.Future()
    answer = await AgentCore.answer_surface(
        core_with(future), "jack", "c1", {"name": "save"}
    )

    assert answer["answered"] is False
    assert not future.done()


async def test_nothing_waiting_is_an_answer_not_an_error() -> None:
    answer = await AgentCore.answer_surface(
        SimpleNamespace(conversations={}), "jack", REQUEST, {"x": 1}
    )

    assert answer["answered"] is False
    assert "Nothing is waiting" in answer["text"]


async def test_a_lost_race_is_reported() -> None:
    future: asyncio.Future[dict | None] = asyncio.Future()
    future.set_result({"first": True})
    answer = await AgentCore.answer_surface(
        core_with(future), "jack", REQUEST, {"second": True}
    )

    assert answer["answered"] is False
    assert future.result() == {"first": True}
