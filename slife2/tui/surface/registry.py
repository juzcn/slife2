"""The window's surface registry: one renderer per envelope `kind`.

The core carries a surface as opaque JSON; this is where the window decides who
draws it.  A2UI registers `a2ui`; a future kind adds a factory and nothing in the
core or the rest of the window changes.  An unknown kind falls back to text.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from textual.widget import Widget


class SurfaceRenderer(Protocol):
    """What one surface kind must provide to the generic screen."""

    def render(self, submit: Callable[[dict[str, Any]], None]) -> Widget: ...

    def dispose(self) -> None: ...


Factory = Callable[[dict[str, Any]], SurfaceRenderer]

_FACTORIES: dict[str, Factory] = {}


def register(kind: str, factory: Factory) -> None:
    """Register the renderer for one envelope `kind` (the last one wins)."""
    _FACTORIES[kind] = factory


def factory_for(kind: str) -> Factory | None:
    """The factory for `kind`, or None for a renderer this build does not have."""
    return _FACTORIES.get(kind)
