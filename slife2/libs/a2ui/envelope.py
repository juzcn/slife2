"""The generic surface envelope the core carries and the TUI dispatches.

The core (`libs/turn`) knows a surface only as an opaque mapping plus a
`blocking` flag; this module is the A2UI producer's spelling of that mapping,
and the TUI renderer's reader.  A future surface kind uses the same envelope
with its own `kind` and payload.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from slife2.libs.plugin.vocabulary import BLOCKING_META_KEY, SURFACE_META_KEY

#: The two `ToolResult.meta` keys a surface producer writes.  The gateway, hub,
#: and tool client read them by name from the vocabulary module, so the core
#: never imports this A2UI-specific package.
__all__ = [
    "BLOCKING_META_KEY",
    "SURFACE_META_KEY",
    "SurfaceEnvelope",
]

#: How long a surface title may be.  The title is a header line, not a payload.
MAX_TITLE = 120


@dataclass(frozen=True)
class SurfaceEnvelope:
    """One surface: what kind it is, how long it lives, and its payload.

    `lifecycle` is `blocking` (the tool call waits for the user's action) or
    `persistent` (the tool returns and the action is a later message).  v1
    implements blocking; the field is here so a persistent surface is a
    producer/TUI addition rather than a core change.

    `payload` is opaque to the core and to any renderer that does not know
    `kind`.  A2UI's payload is `{"catalogId", "surfaceId", "messages"}`.
    """

    kind: str
    version: str
    lifecycle: str
    payload: dict[str, Any]
    title: str = ""

    def to_wire(self) -> dict[str, Any]:
        """The mapping the plugin puts under `SURFACE_META_KEY`."""
        return {
            "kind": self.kind,
            "version": self.version,
            "lifecycle": self.lifecycle,
            "payload": self.payload,
            "title": self.title,
        }

    @classmethod
    def from_wire(cls, raw: Any) -> SurfaceEnvelope:
        """Read a producer's mapping, refusing anything this build cannot draw.

        A refusal is a `ValueError`; the TUI turns it into a text fallback, in
        the same spirit as `events.decode` dropping a line it has no word for.
        """
        if not isinstance(raw, dict):
            raise ValueError("a surface must be a mapping")
        kind = raw.get("kind")
        version = raw.get("version")
        lifecycle = raw.get("lifecycle")
        payload = raw.get("payload")
        title = raw.get("title", "")
        if not isinstance(kind, str) or not kind:
            raise ValueError("a surface needs a non-empty `kind`")
        if not isinstance(version, str) or not version:
            raise ValueError("a surface needs a non-empty `version`")
        if lifecycle not in {"blocking", "persistent"}:
            raise ValueError(f"unknown surface lifecycle: {lifecycle!r}")
        if not isinstance(payload, dict):
            raise ValueError("a surface payload must be a mapping")
        if not isinstance(title, str):
            raise ValueError("a surface title must be text")
        return cls(
            kind=kind,
            version=version,
            lifecycle=lifecycle,
            payload=payload,
            title=title[:MAX_TITLE],
        )
