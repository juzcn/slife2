"""Validate one `ui_surface` call against the terminal catalog.

The plugin's half of A2UI: the model writes A2UI messages, this module says
whether the renderer can draw them, and returns the envelope the core carries.
The validation is `a2ui-core`'s; this module only adds slife2's rules — one
surface per call, the terminal's catalog, `action.event` only, and a size bound.
"""

from __future__ import annotations

import json
import math
from typing import Any

from a2ui.core.exceptions import A2uiError
from a2ui.core.processing.message_processor import (
    MessageProcessor,
    MessageProcessorOptions,
)
from a2ui.core.validation import STRICT_VALIDATION

from .envelope import SurfaceEnvelope

#: The default bound, before `a2ui.max_bytes` overrides it.  The surface rides
#: a progress notification, whose own hops set no size ceiling; ASCII encoding
#: inflates non-ASCII text, so this is measured on the encoded form.
DEFAULT_MAX_BYTES = 32_768

#: The one lifecycle this build implements.
BLOCKING = "blocking"


def surface_error_text(error: Any) -> str:
    """One `a2ui-core` error, as the sentence the model corrects from."""
    if isinstance(error, dict):
        body = error.get("error")
        if isinstance(body, dict):
            code = body.get("code")
            message = body.get("message")
            path = body.get("path")
            parts = [str(part) for part in (code, message, path) if part]
            if parts:
                return ": ".join(parts)
        return json.dumps(error, ensure_ascii=False, separators=(",", ":"))
    return str(error)


def _components(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every component the messages create or update, for the action check."""
    found: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        for key in ("createSurface", "updateComponents"):
            body = message.get(key)
            if not isinstance(body, dict):
                continue
            entries = body.get("components")
            if isinstance(entries, list):
                found.extend(entry for entry in entries if isinstance(entry, dict))
    return found


def _has_submit_button(surface: Any) -> bool:
    """Whether the drawn tree has a Button the user can press to answer.

    **Walked from `root`, not from the components in the file.**  A component
    the root never references is not on the screen, so a Button sitting there
    cannot submit anything; strict validation refuses orphans anyway, and this
    is the rule stated over the tree the renderer draws.  The action must be an
    `event`, the only kind this build dispatches (the function-call check above
    names the other).
    """
    model = surface.components_model
    seen: set[str] = set()
    stack = ["root"]
    while stack:
        component_id = stack.pop()
        if component_id in seen:
            continue
        seen.add(component_id)
        component = model.get(component_id)
        if component is None:
            continue
        if component.type == "Button":
            action = component.properties.get("action")
            if isinstance(action, dict) and isinstance(action.get("event"), dict):
                return True
        stack.extend(model.get_child_ids(component_id))
    return False


def _non_finite(value: Any, where: str) -> str | None:
    """The path of the first `NaN` or infinity in *value*, or `None`.

    **JSON's non-finite numbers are not surfaces.**  Python's decoder accepts
    `NaN` and `Infinity` even though the JSON grammar does not, and the
    catalog's number fields take them: a `Slider` with `"min": NaN` passed this
    validation and then raised `ValueError: cannot convert float NaN to
    integer` inside the window's renderer — the surface never appeared, and the
    tool call waited for a question nobody could answer.  Refusing here is the
    same contract the component check keeps: a surface the terminal cannot draw
    is refused with a sentence the model can correct from, not at draw time.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return where
    if isinstance(value, dict):
        for key, item in value.items():
            found = _non_finite(item, f"{where}.{key}")
            if found is not None:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _non_finite(item, f"{where}[{index}]")
            if found is not None:
                return found
    return None


def validate_surface(
    messages: Any,
    catalog: Any,
    *,
    title: str = "",
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[SurfaceEnvelope | None, list[str]]:
    """Validate one surface call and return its envelope, or the reasons not.

    **A call is one surface.**  The blocking lifecycle has one question per tool
    call, so exactly one `createSurface` is required; updates to the same
    surface may follow it in the same call.  Cross-call updates are a persistent
    surface (v2), not something a blocking tool holds state for.

    Returns `(envelope, [])` on success and `(None, reasons)` on refusal.  The
    reasons are model-facing text: the model is expected to correct and retry.
    """
    if not isinstance(messages, list) or not messages:
        return None, ["messages: expected a non-empty list of A2UI messages"]

    creates = [
        message
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("createSurface"), dict)
    ]
    if len(creates) != 1:
        return None, [
            "messages: expected exactly one createSurface (one surface per "
            f"ui_surface call); found {len(creates)}"
        ]

    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            return None, [f"messages[{index}]: expected a mapping"]
        if message.get("version") != "1.0":
            return None, [
                f'messages[{index}].version: expected "1.0" '
                f"(got {message.get('version')!r})"
            ]

    if path := _non_finite(messages, "messages"):
        return None, [
            f"{path}: expected a finite number; NaN and infinity cannot be "
            f"drawn or submitted"
        ]

    surface = creates[0]["createSurface"]
    surface_id = surface.get("surfaceId")
    if not isinstance(surface_id, str) or not surface_id:
        return None, ["createSurface.surfaceId: expected a non-empty string"]
    catalog_id = surface.get("catalogId")
    if catalog_id != catalog.catalog_id:
        return None, [
            "createSurface.catalogId: expected "
            f"{catalog.catalog_id!r} (got {catalog_id!r}); call `ui_catalog` "
            "for the terminal catalog"
        ]

    for component in _components(messages):
        action = component.get("action")
        if isinstance(action, dict) and "functionCall" in action:
            return None, [
                f"component {component.get('id')!r}: action.functionCall is "
                "not supported; use action.event"
            ]

    encoded = json.dumps(messages, ensure_ascii=True, separators=(",", ":"))
    size = len(encoded.encode("utf-8"))
    if size > max_bytes:
        return None, [
            f"messages: {size} bytes is over the surface bound of {max_bytes}; "
            "use fewer/shorter components or a smaller form"
        ]

    processor = MessageProcessor(
        catalogs=[catalog],
        options=MessageProcessorOptions(
            validation_config=STRICT_VALIDATION,
            report_errors_only=True,
        ),
    )
    try:
        errors = processor.process_messages_with_errors(messages)
    except A2uiError as exc:
        return None, [str(exc)]
    if errors:
        return None, [surface_error_text(error) for error in errors]

    surface = processor.model.get_surface(surface_id)
    if surface is None:
        return None, [
            f"createSurface.surfaceId {surface_id!r}: the processor did not "
            "create the surface"
        ]

    if not _has_submit_button(surface):
        return None, [
            "components: the surface has no Button with an action.event, so "
            "the user would have no way to submit it; add one (a "
            "'Save'/'Close' Button is enough) and call `ui_surface` again"
        ]

    envelope = SurfaceEnvelope(
        kind="a2ui",
        version="1.0",
        lifecycle=BLOCKING,
        payload={
            "catalogId": catalog.catalog_id,
            "surfaceId": surface_id,
            "messages": messages,
        },
        title=(title or "").strip()[:120],
    )
    return envelope, []
