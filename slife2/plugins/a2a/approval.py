"""The approval wire: an A2A task that asks a post for a decision.

**An approval is a task, not a second protocol.**  The requester sends a
`task_request` whose variables say it is an approval, whose class the
approver's charter maps to `machine` or `human`, and whose `completed` /
`rejected` is the decision.  The `_approve` gate parks the tool call; this
module is the shape that crosses the wire and the waiter that the completion
resolves.

The approval currently lives in `slife2-a2a` because the transport is a mesh
task.  **Extraction point**: give it its own plugin when approvals need a
channel that is not the mesh (WeChat, email, a web console), an independent
ledger or clock, or a tool family too large for the a2a server.  The seams are
`ApprovalInfo` (wire shape), the private `approval_request` tool (requester),
and the inbound record's approval fields (approver).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from slife2.plugins.a2a.mesh import UNREACHABLE
from slife2.plugins.a2a.responder import AUTH_REQUIRED, INPUT_REQUIRED
from slife2.plugins.a2a.states import COMPLETED

#: The variable that marks a task as an approval.  Its presence is the whole
#: classification; a task without it is an ordinary task.
APPROVAL = "approval"
APPROVAL_CLASS = "approval_class"
APPROVAL_CALL_ID = "approval_call_id"
APPROVAL_TOOL = "approval_tool"
APPROVAL_ARGUMENTS = "approval_arguments"

#: The longest serialized call the approver is shown.  A longer one is cut with
#: a note; the signer is deciding the shape of the action, not reading a dump.
APPROVAL_ARGUMENT_CHARS = 4096


@dataclass(frozen=True)
class ApprovalInfo:
    """What a requester asks a post to decide, as the wire carries it."""

    requester: str
    action_class: str = ""
    call_id: str = ""
    tool: str = ""
    arguments_text: str = "{}"

    def to_variables(self) -> dict[str, str]:
        return {
            APPROVAL: "1",
            APPROVAL_CLASS: self.action_class,
            APPROVAL_CALL_ID: self.call_id,
            APPROVAL_TOOL: self.tool,
            APPROVAL_ARGUMENTS: self.arguments_text,
        }

    @classmethod
    def from_variables(
        cls, variables: Mapping[str, str], requester: str
    ) -> ApprovalInfo | None:
        """The approval a task's variables describe, or None for an ordinary task."""
        if variables.get(APPROVAL) != "1":
            return None
        return cls(
            requester=requester,
            action_class=str(variables.get(APPROVAL_CLASS) or ""),
            call_id=str(variables.get(APPROVAL_CALL_ID) or ""),
            tool=str(variables.get(APPROVAL_TOOL) or ""),
            arguments_text=str(variables.get(APPROVAL_ARGUMENTS) or "{}"),
        )

    def text(self) -> str:
        """The task's message: what the approver's model reads."""
        class_phrase = (
            f" (class {self.action_class!r})" if self.action_class else ""
        )
        return (
            f"{self.requester} asks you to approve a call to {self.tool!r}"
            f"{class_phrase}. Arguments: {self.arguments_text}. "
            f"Answer `completed` to approve, `rejected` to decline, or "
            f"`input_required` with the question you need answered."
        )


@dataclass
class ApprovalWait:
    """One requester-side approval in flight, and the future the gate waits on.

    **Registered before the publish**, so a fast approver cannot answer a task
    whose waiter does not exist yet.  The completion path pops it and resolves
    it; a waiter that is already done (the tool timed out a moment earlier) is
    left for the ordinary late-answer line.
    """

    future: asyncio.Future[dict[str, Any]]
    post: str
    action_class: str
    call_id: str
    task_id: str

    def resolve(self, outcome: str, result: str, peer: str) -> None:
        if self.future.done():
            return
        approved = outcome == COMPLETED
        deferred = outcome in (INPUT_REQUIRED, AUTH_REQUIRED, UNREACHABLE)
        reason = result
        if outcome == UNREACHABLE and not reason:
            reason = f"{peer} was never reached"
        self.future.set_result(
            {
                "approved": approved,
                "deferred": deferred,
                "reason": reason,
                "task_id": self.task_id,
                "post": self.post,
            }
        )
