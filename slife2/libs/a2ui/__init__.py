"""A2UI for slife2: a terminal catalog, a surface envelope, and validation.

The A2UI-specific half of the surface feature.  The core (`libs/turn`) carries a
surface as an opaque mapping and never imports this package; the plugin
(`plugins/a2ui`) and the TUI renderer (`tui/a2ui`) are its two readers.
"""

from __future__ import annotations

from .catalog import (
    SUPPORTED_COMPONENTS,
    SUPPORTED_FUNCTIONS,
    TERMINAL_CATALOG_ID,
    catalog_summary,
    load_catalog,
    terminal_catalog,
)
from .envelope import (
    BLOCKING_META_KEY,
    SURFACE_META_KEY,
    SurfaceEnvelope,
)
from .validate import surface_error_text, validate_surface

__all__ = [
    "BLOCKING_META_KEY",
    "SUPPORTED_COMPONENTS",
    "SUPPORTED_FUNCTIONS",
    "SURFACE_META_KEY",
    "TERMINAL_CATALOG_ID",
    "SurfaceEnvelope",
    "catalog_summary",
    "load_catalog",
    "surface_error_text",
    "terminal_catalog",
    "validate_surface",
]
