"""The TUI probe: a message typed into the window, and the next turn it ends.

The TUI server and the agent server are faked here; what is pinned is the
probe's contract with them — submit on the window's own channel, take the mark
before it, and answer with the first turn that ends after it.
"""

from __future__ import annotations

import pytest
from fastmcp.exceptions import ToolError

from slife2.clients import tui
from slife2.clients.a2a import ProbeError
from slife2.libs.host.config import AGENT_SERVER_NAME, TUI_SERVER_NAME, default_config
from slife2.libs.plugin.vocabulary import WINDOW_CHANNEL

pytestmark = pytest.mark.unit


class FakeWindow:
    """The TUI server: records submits, and can refuse the first ones."""

    def __init__(self, error: Exception | None = None, refusals: int = 0) -> None:
        self.error = error
        self.refusals = refusals
        self.succeeded = False
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name, arguments, **kwargs):
        self.calls.append((name, arguments))
        if self.error is not None:
            raise self.error
        if self.refusals:
            self.refusals -= 1
            raise ToolError("no window is showing tb-1's conversation")
        self.succeeded = True
        return None


class FakeAgent:
    """The agent server: the turns before the submit, and after it."""

    def __init__(self, window: FakeWindow, before, after) -> None:
        self.window = window
        self.before = before
        self.after = after

    async def call_tool(self, name, arguments, **kwargs):
        assert name == tui.TRANSCRIPT
        # The pre-submit reads are the ones before a submit was accepted.
        return {"turns": self.after if self.window.succeeded else self.before}


def install(
    monkeypatch,
    before,
    after,
    *,
    error: Exception | None = None,
    refusals: int = 0,
) -> FakeWindow:
    window = FakeWindow(error, refusals)
    agent = FakeAgent(window, before, after)
    config = default_config()

    async def fake_open(url, *, name="", fallback_tool="", timeout=None):
        # **The probe proves which server it reached**, like every other hop;
        # an empty name skips the identity check and would believe a stranger
        # on a stale port (SDD §3.6).
        if url == config.server("agent").url:
            assert name == AGENT_SERVER_NAME
            assert fallback_tool == tui.TRANSCRIPT
            return agent
        if url == config.server("tui").url:
            assert name == TUI_SERVER_NAME
            assert fallback_tool == tui.SUBMIT
            return window
        raise AssertionError(url)

    async def fake_close(client):
        return None

    monkeypatch.setattr(tui, "open_server", fake_open)
    monkeypatch.setattr(tui, "close_server", fake_close)
    monkeypatch.setattr(tui, "tool_payload", lambda result: result)
    monkeypatch.setattr(tui, "conversation_meta", lambda agent: {"agent": agent})
    return window


def a_turn(turn_id: int, answer: str) -> dict:
    return {
        "turn_id": turn_id,
        "channel": WINDOW_CHANNEL,
        "messages": [
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": answer},
        ],
    }


@pytest.mark.asyncio
async def test_the_probe_submits_as_the_person_and_returns_the_next_turn(
    monkeypatch,
) -> None:
    window = install(monkeypatch, [], [a_turn(1, "the answer")])

    result = await tui.probe_tui(default_config(), "tb-1", "do it", timeout=5)

    name, arguments = window.calls[0]
    assert name == tui.SUBMIT
    assert arguments == {
        "agent": "tb-1",
        "text": "do it",
        "channel": WINDOW_CHANNEL,
    }
    assert result.text == "the answer"
    assert result.task_id == "1"


@pytest.mark.asyncio
async def test_a_turn_that_ended_before_the_submit_is_not_the_answer(
    monkeypatch,
) -> None:
    """The mark is read before the submit; an earlier turn is not the reply."""
    install(
        monkeypatch,
        [a_turn(7, "the old answer")],
        [a_turn(7, "the old answer"), a_turn(8, "the new answer")],
    )

    result = await tui.probe_tui(default_config(), "tb-1", "do it", timeout=5)

    assert result.text == "the new answer"
    assert result.task_id == "8"


@pytest.mark.asyncio
async def test_a_window_that_attaches_a_moment_late_is_retried(monkeypatch) -> None:
    """A refusal proves nothing was written, so the submit is repeated."""
    window = install(monkeypatch, [], [a_turn(1, "the answer")], refusals=1)

    result = await tui.probe_tui(default_config(), "tb-1", "do it", timeout=10)

    assert result.text == "the answer"
    assert len(window.calls) == 2
    assert window.succeeded


@pytest.mark.asyncio
async def test_a_window_that_cannot_take_the_message_is_a_probe_failure(
    monkeypatch,
) -> None:
    install(monkeypatch, [], [], error=RuntimeError("nobody is looking"))

    with pytest.raises(ProbeError, match="could not be reached"):
        await tui.probe_tui(default_config(), "tb-1", "do it", timeout=5)


@pytest.mark.asyncio
async def test_no_new_turn_is_a_timeout(monkeypatch) -> None:
    install(monkeypatch, [], [])

    with pytest.raises(ProbeError, match="no answer"):
        await tui.probe_tui(default_config(), "tb-1", "do it", timeout=0)
