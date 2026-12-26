"""Asking another post to approve a call.

**The gate parks the call; the answer is a task's terminal.**  A `_approve` that
names a post becomes one private a2a call, and the call it gates does not run
until the approver's terminal arrives.  `completed` grants, `rejected` / `failed`
/ `cancelled` refuse, and `input_required` / `auth_required` / `unreachable`
defer with the reason.  Nothing here retries: the requester ladder is the a2a
plugin's, and a second copy of an approval is a second decision.

**An unreadable answer is a refusal.**  A response that is not the structured
verdict is never read as "approved" or as a default; the call did not run and
the model is told why.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from slife2.helpers import timeouts as _T
from slife2.libs.host.config import APPROVAL_REQUEST, REMOTE
from slife2.libs.host.paths import home as home_dir
from slife2.libs.plugin.audience import ConversationId, conversation_meta
from slife2.libs.turn.tools import ApprovalRequest, ApprovalVerdict
from slife2.plugins.a2a.approval import APPROVAL_ARGUMENT_CHARS
from slife2.plugins.a2a.parts import argument_files

if TYPE_CHECKING:
    from slife2.libs.turn.messages import ToolCall
    from slife2.libs.turn.runtime import TurnRuntime


async def request_approval(
    runtime: TurnRuntime,
    identity: ConversationId,
    call: ToolCall,
    request: ApprovalRequest,
    *,
    home: str = "",
) -> ApprovalVerdict:
    """Ask *request.post* to decide *call*, and map its answer."""
    client = await runtime.a2a()
    if client is None:
        return ApprovalVerdict(
            False,
            "Error: this machine is not on the peer network, so there is no "
            "post to ask; set `a2a_peer_agent:` or use `_approve: true`.",
        )
    arguments = json.dumps(call.arguments, ensure_ascii=False, default=str)
    if len(arguments) > APPROVAL_ARGUMENT_CHARS:
        arguments = arguments[:APPROVAL_ARGUMENT_CHARS] + " …(truncated)"
    # **A file approval carries the file.**  The arguments name paths; the ones
    # that resolve to a real file (or an http(s) address) travel with the
    # question, so the approver's model reads the file and a person signing it
    # sees the path.  The full serialized arguments still go too.
    sources = argument_files(call.arguments, Path(home) if home else home_dir())
    try:
        answer = await client.call_tool(
            REMOTE.tool(APPROVAL_REQUEST),
            {
                "post": request.post,
                "call_id": call.id,
                "tool": call.name,
                "arguments": arguments,
                "action_class": request.action_class,
                "files": sources,
            },
            meta=conversation_meta(*identity, home=home),
            timeout=_T.timeouts.deliver.approval + _T.timeouts.deliver.reply_first,
        )
    except Exception as exc:  # noqa: BLE001 - every failure here is the gate's refusal, not the turn's
        return ApprovalVerdict(
            False,
            f"Error: the approval request to {request.post!r} failed: {exc}",
        )
    data = getattr(answer, "data", None)
    if not isinstance(data, dict):
        return ApprovalVerdict(
            False,
            f"Error: the approval answer from {request.post!r} was unreadable; "
            f"the call was not run.",
        )
    approved = data.get("approved")
    deferred = data.get("deferred", False)
    reason = data.get("reason", "")
    if not isinstance(approved, bool) or not isinstance(deferred, bool):
        return ApprovalVerdict(
            False,
            f"Error: the approval answer from {request.post!r} was unreadable; "
            f"the call was not run.",
        )
    if approved and deferred:
        return ApprovalVerdict(
            False,
            f"Error: the approval answer from {request.post!r} contradicted "
            f"itself; the call was not run.",
        )
    text = str(reason or "")
    if approved:
        return ApprovalVerdict(True)
    if deferred:
        return ApprovalVerdict(
            False,
            text or f"{request.post!r} did not decide; the call was not run.",
            deferred=True,
        )
    return ApprovalVerdict(
        False,
        text or f"{request.post!r} refused; the call was not run.",
    )
