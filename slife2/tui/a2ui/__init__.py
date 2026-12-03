"""The A2UI renderer, registered under the envelope `kind` `a2ui`."""

from __future__ import annotations

from typing import Any

from slife2.tui.a2ui.render import A2uiRenderer
from slife2.tui.surface.registry import register


def _factory(payload: dict[str, Any]) -> A2uiRenderer:
    # The catalog is a setting both sides read.  A failure to read the config
    # leaves the shipped terminal catalog, which is what a fresh home has.
    try:
        from slife2.libs.host.config import load_cached

        setting = load_cached().a2ui.catalog
    except Exception:  # noqa: BLE001 - the default catalog is the safe answer
        setting = "terminal"
    return A2uiRenderer(payload, setting)


register("a2ui", _factory)
