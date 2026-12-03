"""The terminal A2UI catalog — a family, not a component table in code.

A2UI's catalog is the contract between the agent and the renderer: the
components and functions the renderer can draw, plus the instructions the model
is given.  The Basic Catalog is the published baseline; this module derives the
terminal's subset from it, and can load a custom catalog document from a path
named in `a2ui.catalog`.

**The supported set is the renderer's registry.**  A catalog that names a
component the Textual renderer cannot draw is refused here rather than at draw
time, so the model never composes an Image into a terminal.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from a2ui.core.basic_catalog import BasicCatalog
from a2ui.core.catalog import Catalog
from a2ui.core.exceptions import A2uiError

#: The components the Textual renderer implements.  Media (Image, Video,
#: AudioPlayer) and Icon are excluded: a terminal has no native renderer for
#: them, and a catalog that names them is a component the model would compose
#: and the screen would have to refuse.
SUPPORTED_COMPONENTS: tuple[str, ...] = (
    "Text",
    "Row",
    "Column",
    "Card",
    "Divider",
    "Button",
    "TextField",
    "CheckBox",
    "ChoicePicker",
    "Slider",
)

#: The catalog functions the terminal can evaluate.  `openUrl` is excluded: in a
#: terminal it means starting a browser, which is an external program and not a
#: renderer primitive; a surface that wants that is a v2 decision with an
#: approval, not a function call.
SUPPORTED_FUNCTIONS: tuple[str, ...] = (
    "required",
    "regex",
    "length",
    "numeric",
    "email",
    "formatString",
    "formatNumber",
    "formatCurrency",
    "formatDate",
    "pluralize",
    "and",
    "or",
    "not",
)

TERMINAL_CATALOG_ID = "https://slife2.local/a2ui/terminal/catalog.json"

#: The model's authoring guide, carried with the catalog.  The `a2ui` skill
#: repeats the examples; this is the short version every surface request carries.
TERMINAL_INSTRUCTIONS = """\
This is a terminal catalog. Use only these components: Text, Row, Column, Card,
Divider, Button, TextField, CheckBox, ChoicePicker, Slider. There are no images,
video, audio or icons.

Layout with Row and Column; wrap a group in Card to set it apart (the terminal
draws a left rule). A Button's `child` is a Text component used as its label,
and its `action` must be `{"event": {"name": ..., "context": ...}}` — no
function calls. Bind inputs to the data model with `{"@path": "/field"}`, and
give every TextField a `label`. A Slider takes plain-number `min` (default 0)
and `max` (required) and a bound `value`; `steps` is the number of divisions,
so `{"min": 1, "max": 5, "steps": 4}` snaps to whole numbers. Every surface
must contain at least one Button with an action.event: it is how the user
submits, and a surface without one is refused. The user's submission comes back
as the tool result; a cancellation comes back as a cancellation.
"""


@lru_cache(maxsize=1)
def terminal_catalog() -> Catalog:
    """The Basic Catalog v1.0, derived to the terminal's components/functions.

    Cached: the derived document is constant for this build, and both the
    plugin and the TUI load it on every surface.  It is treated as immutable,
    as `a2ui-core` requires of a catalog.
    """
    return BasicCatalog("1.0").derive(
        catalog_id=TERMINAL_CATALOG_ID,
        components=list(SUPPORTED_COMPONENTS),
        functions=list(SUPPORTED_FUNCTIONS),
        instructions=TERMINAL_INSTRUCTIONS,
    )


def load_catalog(setting: str) -> Catalog:
    """The catalog `a2ui.catalog` names: `terminal`, or a JSON document's path.

    A custom catalog is accepted only when every component and function it
    names is in the terminal's supported set; the renderer's registry and the
    model's prompt must agree on one universe.
    """
    setting = (setting or "terminal").strip()
    if setting in {"terminal", TERMINAL_CATALOG_ID}:
        return terminal_catalog()

    path = Path(setting).expanduser()
    if not path.is_file():
        raise A2uiError(f"catalog file not found: {setting}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise A2uiError(f"catalog {setting}: {exc}") from exc
    if not isinstance(document, dict):
        raise A2uiError(f"catalog {setting}: expected a JSON object")

    catalog = Catalog.from_json(document, protocol_version="1.0")
    unknown_components = [
        name for name in catalog.components if name not in SUPPORTED_COMPONENTS
    ]
    if unknown_components:
        raise A2uiError(
            f"catalog {setting}: the terminal cannot render "
            f"{', '.join(sorted(unknown_components))} "
            f"(supported: {', '.join(SUPPORTED_COMPONENTS)})"
        )
    unknown_functions = [
        name for name in catalog.functions if name not in SUPPORTED_FUNCTIONS
    ]
    if unknown_functions:
        raise A2uiError(
            f"catalog {setting}: the terminal cannot evaluate "
            f"{', '.join(sorted(unknown_functions))} "
            f"(supported: {', '.join(SUPPORTED_FUNCTIONS)})"
        )
    return catalog


def catalog_summary(catalog: Catalog) -> dict[str, Any]:
    """What `ui_catalog` hands the model: the contract, not the whole schema.

    The component names, the functions, and the instructions are what the model
    needs to compose a surface; the full JSON Schema is the renderer's business
    and would spend the model's context on definitions it cannot use.
    """
    return {
        "catalogId": catalog.catalog_id,
        "components": list(catalog.components),
        "functions": list(catalog.functions),
        "instructions": catalog.instructions or TERMINAL_INSTRUCTIONS,
    }
