"""The TUI probe: a message typed into a window, and the next turn it ends.

The message goes through the TUI server's `submit` on the window's own channel —
exactly where a person's typing goes — and the window runs it as an ordinary
turn, or folds it into the one already running.  The answer is the next stored
turn that ends after the submission: its last assistant text.
"""

from __future__ import annotations

import asyncio
from typing import Any

from slife2.clients.a2a import ProbeError, ProbeResult
from slife2.helpers import timeouts as _T
from slife2.libs.host.config import AGENT_SERVER_NAME, TUI_SERVER_NAME, Config
from slife2.libs.plugin.audience import conversation_meta
from slife2.libs.plugin.protocol import close_server, open_server, tool_payload
from slife2.libs.plugin.vocabulary import (
    SUBMIT,
    TRANSCRIPT,
    WINDOW_CHANNEL,
    refused,
)
from slife2.libs.store.db import message_text


def _turn_answer(turn: dict[str, Any]) -> str:
    """The turn's last assistant text."""
    for message in reversed(turn.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return message_text(message.get("content"))
    return ""


def _last_turn(turns: list[dict[str, Any]]) -> int:
    """The highest stored turn id, or 0 for a conversation with no turns."""
    return max(
        (
            turn["turn_id"]
            for turn in turns
            if isinstance(turn, dict) and isinstance(turn.get("turn_id"), int)
        ),
        default=0,
    )


async def probe_tui(
    config: Config,
    agent: str,
    prompt: str,
    *,
    timeout: float | None = None,
) -> ProbeResult:
    """Type *prompt* into *agent*'s window, and answer with the next turn.

    Raises:
        ProbeError: no window is showing *agent*, the agent server is
            unreachable, or no answer appears within *timeout*.
    """
    if timeout is None:
        timeout = _T.timeouts.deliver.probe
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    meta = conversation_meta(agent)
    window = None
    agent_server = None
    try:
        try:
            agent_server = await open_server(
                config.server("agent").url,
                name=AGENT_SERVER_NAME,
                fallback_tool=TRANSCRIPT,
                timeout=_T.timeouts.transport.window,
            )
            window = await open_server(
                config.server("tui").url,
                name=TUI_SERVER_NAME,
                fallback_tool=SUBMIT,
                timeout=_T.timeouts.transport.window,
            )
        except Exception as exc:  # noqa: BLE001 - the open is the whole gate
            raise ProbeError(
                f"the probe's servers could not be reached: {exc}"
            ) from exc

        server = agent_server

        async def turns() -> list[dict[str, Any]]:
            try:
                payload = tool_payload(
                    await server.call_tool(
                        TRANSCRIPT, {"agent": agent, "subagent": ""}, meta=meta
                    )
                )
            except Exception as exc:  # noqa: BLE001 - the read is the whole gate
                raise ProbeError(f"the transcript could not be read: {exc}") from exc
            found = payload.get("turns")
            if not isinstance(found, list):
                raise ProbeError("the agent server answered with no turn list")
            return found

        # The last turn before the submission is the mark: the answer is the
        # first stored turn after it.  A refusal wrote nothing, so the mark is
        # read again for a retry — a turn that ended while the window was
        # starting is not this probe's.
        since = 0
        while True:
            since = _last_turn(await turns())
            try:
                await window.call_tool(
                    SUBMIT,
                    {"agent": agent, "text": prompt, "channel": WINDOW_CHANNEL},
                    meta=meta,
                )
                break
            except Exception as exc:  # noqa: BLE001 - the refused/unknown split
                if not refused(exc) or loop.time() >= deadline:
                    raise ProbeError(
                        f"the window showing {agent!r} could not be reached: {exc}"
                    ) from exc
                # **A window attaches a moment after its stack comes up.**  That
                # refusal proves nothing was written, so it is the one submit
                # worth repeating; the probe's timeout is the wait.
                await asyncio.sleep(_T.timeouts.pacing.reconnect)

        while True:
            for turn in await turns():
                if not isinstance(turn, dict):
                    continue
                turn_id = turn.get("turn_id")
                if not isinstance(turn_id, int) or turn_id <= since:
                    continue
                return ProbeResult(text=_turn_answer(turn), task_id=str(turn_id))
            if loop.time() >= deadline:
                raise ProbeError(f"no answer from {agent!r} within {timeout:.0f}s")
            await asyncio.sleep(_T.timeouts.pacing.probe_poll)
    finally:
        if window is not None:
            await close_server(window)
        if agent_server is not None:
            await close_server(agent_server)
