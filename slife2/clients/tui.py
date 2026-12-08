"""The TUI probe: a message typed into a window, and the turn it starts.

The message goes through the TUI server's `submit` — the door a person's typing
uses — on a channel of this probe's own.  The window runs it as an ordinary
turn, and the stored turn that carries that channel is the answer: its last
assistant text, written when the turn ends.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from slife2.clients.a2a import ProbeError, ProbeResult
from slife2.helpers import timeouts as _T
from slife2.libs.host.config import AGENT_SERVER_NAME, TUI_SERVER_NAME, Config
from slife2.libs.plugin.audience import conversation_meta
from slife2.libs.plugin.protocol import close_server, open_server, tool_payload
from slife2.libs.plugin.vocabulary import SUBMIT, TRANSCRIPT
from slife2.libs.store.db import message_text

#: The channel prefix this probe submits on.  Unique per probe, so the turn the
#: message starts is named by the record rather than matched by its text.
PROBE_CHANNEL = "probe-"


def _turn_answer(turn: dict[str, Any]) -> str:
    """The turn's last assistant text."""
    for message in reversed(turn.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return message_text(message.get("content"))
    return ""


async def probe_tui(
    config: Config,
    agent: str,
    prompt: str,
    *,
    timeout: float | None = None,
) -> ProbeResult:
    """Type *prompt* into *agent*'s window, and answer with the turn it starts.

    Raises:
        ProbeError: no window is showing *agent*, the agent server is
            unreachable, or no answer appears within *timeout*.
    """
    if timeout is None:
        timeout = _T.timeouts.deliver.probe
    channel = f"{PROBE_CHANNEL}{uuid.uuid4().hex[:12]}"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    meta = conversation_meta(agent)
    window = None
    agent_server = None
    try:
        try:
            window = await open_server(
                config.server("tui").url,
                name=TUI_SERVER_NAME,
                fallback_tool=SUBMIT,
                timeout=_T.timeouts.transport.window,
            )
            await window.call_tool(
                SUBMIT,
                {"agent": agent, "text": prompt, "channel": channel},
                meta=meta,
            )
        except Exception as exc:  # noqa: BLE001 - the submit is the whole gate
            raise ProbeError(
                f"the window showing {agent!r} could not be reached: {exc}"
            ) from exc

        try:
            agent_server = await open_server(
                config.server("agent").url,
                name=AGENT_SERVER_NAME,
                fallback_tool=TRANSCRIPT,
                timeout=_T.timeouts.transport.window,
            )
        except Exception as exc:  # noqa: BLE001 - the read is the whole gate
            raise ProbeError(f"the agent server is not reachable: {exc}") from exc

        while True:
            try:
                payload = tool_payload(
                    await agent_server.call_tool(
                        TRANSCRIPT, {"agent": agent, "subagent": ""}, meta=meta
                    )
                )
            except Exception as exc:  # noqa: BLE001 - the read is the whole gate
                raise ProbeError(f"the transcript could not be read: {exc}") from exc
            turns = payload.get("turns")
            if not isinstance(turns, list):
                raise ProbeError("the agent server answered with no turn list")
            for turn in turns:
                if not isinstance(turn, dict) or turn.get("channel") != channel:
                    continue
                return ProbeResult(text=_turn_answer(turn), task_id=channel)
            if loop.time() >= deadline:
                raise ProbeError(f"no answer from {agent!r} within {timeout:.0f}s")
            await asyncio.sleep(_T.timeouts.pacing.probe_poll)
    finally:
        if agent_server is not None:
            await close_server(agent_server)
        if window is not None:
            await close_server(window)
