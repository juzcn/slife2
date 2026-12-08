"""The TUI probe: a message typed into the window, and the turn it starts.

The TUI server and the agent server are faked here; what is pinned is the
probe's contract with them — submit on a channel of its own, and read the turn
that carries that channel as the answer.
"""

from __future__ import annotations

import pytest

from slife2.clients import tui
from slife2.clients.a2a import ProbeError
from slife2.libs.host.config import AGENT_SERVER_NAME, TUI_SERVER_NAME, default_config

pytestmark = pytest.mark.unit


class FakeWindow:
    """The TUI server: records the submit, and the channel it was given."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name, arguments, **kwargs):
        self.calls.append((name, arguments))
        if self.error is not None:
            raise self.error
        return None


class FakeAgent:
    """The agent server: the stored turns this probe's read sees."""

    def __init__(self, window: FakeWindow, turns) -> None:
        self.window = window
        self.turns = turns

    async def call_tool(self, name, arguments, **kwargs):
        assert name == tui.TRANSCRIPT
        channel = self.window.calls[0][1]["channel"]
        return {"turns": self.turns(channel)}


def install(monkeypatch, turns, *, error: Exception | None = None) -> FakeWindow:
    window = FakeWindow(error)
    agent = FakeAgent(window, turns)
    config = default_config()

    async def fake_open(url, *, name="", fallback_tool="", timeout=None):
        # **The probe proves which server it reached**, like every other hop;
        # an empty name skips the identity check and would believe a stranger
        # on a stale port (SDD §3.6).
        if url == config.server("tui").url:
            assert name == TUI_SERVER_NAME
            assert fallback_tool == tui.SUBMIT
            return window
        if url == config.server("agent").url:
            assert name == AGENT_SERVER_NAME
            assert fallback_tool == tui.TRANSCRIPT
            return agent
        raise AssertionError(url)

    async def fake_close(client):
        return None

    monkeypatch.setattr(tui, "open_server", fake_open)
    monkeypatch.setattr(tui, "close_server", fake_close)
    monkeypatch.setattr(tui, "tool_payload", lambda result: result)
    monkeypatch.setattr(tui, "conversation_meta", lambda agent: {"agent": agent})
    return window


def answering(channel: str) -> list[dict]:
    return [
        {
            "turn_id": 7,
            "channel": channel,
            "messages": [
                {"role": "user", "content": "do it"},
                {"role": "assistant", "content": "the answer"},
            ],
        }
    ]


@pytest.mark.asyncio
async def test_the_probe_submits_and_returns_the_turn_it_started(monkeypatch) -> None:
    window = install(monkeypatch, answering)

    result = await tui.probe_tui(default_config(), "tb-1", "do it", timeout=5)

    name, arguments = window.calls[0]
    assert name == tui.SUBMIT
    assert arguments == {
        "agent": "tb-1",
        "text": "do it",
        "channel": result.task_id,
    }
    assert result.task_id.startswith(tui.PROBE_CHANNEL)
    assert result.text == "the answer"


@pytest.mark.asyncio
async def test_a_turn_from_another_channel_is_not_the_answer(monkeypatch) -> None:
    """**The channel, not the assistant text, names the turn.**  A row from
    another turn is somebody else's answer even when it is the only one."""
    install(monkeypatch, lambda channel: answering("tui"))

    with pytest.raises(ProbeError, match="no answer"):
        await tui.probe_tui(default_config(), "tb-1", "do it", timeout=0)


@pytest.mark.asyncio
async def test_a_window_that_cannot_take_the_message_is_a_probe_failure(
    monkeypatch,
) -> None:
    install(
        monkeypatch,
        answering,
        error=RuntimeError("nobody is looking at tb-1's conversation"),
    )

    with pytest.raises(ProbeError, match="could not be reached"):
        await tui.probe_tui(default_config(), "tb-1", "do it", timeout=5)
