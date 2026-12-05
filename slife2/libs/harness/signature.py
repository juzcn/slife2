"""The person's signature on an approval: the window's request and answer.

**A signature is not a tool approval.**  `_approve` asks before a call the agent
is about to run; a signature is the approver's person answering a peer's task in
the post's name.  The shapes are separate for that reason: the request names
the requester, the post, the call and its class; the verdict is a person's yes
or no and the reason they gave.  The window draws one row and the a2a plugin
turns the answer into the task's terminal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SignatureRequest:
    """What a person is asked to sign, as the window receives it."""

    requester: str
    post: str
    tool: str
    arguments: dict[str, Any]
    action_class: str = ""
    task_id: str = ""
    #: Files the gated call named, already stored under this post's home: each
    #: is `name` with an optional `media_type`, `size`, `path` (relative to the
    #: home) or `url`.  The person reads the names and opens the paths; the
    #: signature is still one yes or no.
    files: tuple[dict[str, Any], ...] = ()

    def to_wire(self) -> dict[str, Any]:
        return {
            "requester": self.requester,
            "post": self.post,
            "tool": self.tool,
            "arguments": self.arguments,
            "action_class": self.action_class,
            "task_id": self.task_id,
            "files": [dict(one) for one in self.files],
        }

    @classmethod
    def from_wire(cls, raw: Any) -> SignatureRequest:
        """Read one request, or raise `ValueError` naming what is missing."""
        if not isinstance(raw, dict):
            raise ValueError("a signature request is a mapping")
        requester = raw.get("requester")
        post = raw.get("post")
        tool = raw.get("tool")
        arguments = raw.get("arguments")
        action_class = raw.get("action_class", "")
        task_id = raw.get("task_id", "")
        raw_files = raw.get("files", [])
        if not isinstance(requester, str) or not requester:
            raise ValueError("a signature request needs `requester`")
        if not isinstance(post, str) or not post:
            raise ValueError("a signature request needs `post`")
        if not isinstance(tool, str) or not tool:
            raise ValueError("a signature request needs `tool`")
        if not isinstance(arguments, dict):
            raise ValueError("a signature request needs `arguments`")
        if not isinstance(action_class, str):
            raise ValueError("`action_class` must be a string")
        if not isinstance(task_id, str):
            raise ValueError("`task_id` must be a string")
        if not isinstance(raw_files, list) or not all(
            isinstance(one, dict) for one in raw_files
        ):
            raise ValueError("`files` must be a list of mappings")
        return cls(
            requester=requester,
            post=post,
            tool=tool,
            arguments=arguments,
            action_class=action_class,
            task_id=task_id,
            files=tuple(dict(one) for one in raw_files),
        )


@dataclass(frozen=True)
class SignatureVerdict:
    """A person's answer: signed or refused, with the reason they gave.

    `reached` is false when the window could not be asked at all — no window,
    a dropped stream, an unreadable reply.  That is not a refusal: the request
    stays open for the next attended join, and a writer that treats it as "no"
    is the one that loses a signature to a transport failure.
    """

    approved: bool
    reason: str = ""
    reached: bool = True
