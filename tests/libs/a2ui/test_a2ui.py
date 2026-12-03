"""The terminal A2UI catalog and the one-surface validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from a2ui.core.basic_catalog import BasicCatalog

from slife2.libs.a2ui import (
    SUPPORTED_COMPONENTS,
    TERMINAL_CATALOG_ID,
    load_catalog,
    terminal_catalog,
    validate_surface,
)
from slife2.libs.a2ui.validate import surface_error_text

pytestmark = pytest.mark.unit


def _form(catalog_id: str = TERMINAL_CATALOG_ID) -> list[dict]:
    return [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "profile",
                "catalogId": catalog_id,
                "dataModel": {"name": "Ada", "status": ""},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["title", "name_field", "status", "save"],
                    },
                    {"id": "title", "component": "Text", "text": "Edit profile"},
                    {
                        "id": "name_field",
                        "component": "TextField",
                        "label": "Name",
                        "value": {"@path": "/name"},
                    },
                    {"id": "status", "component": "Text", "text": {"@path": "/status"}},
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {
                            "event": {
                                "name": "saveProfile",
                                "context": {"name": {"@path": "/name"}},
                            }
                        },
                    },
                    {"id": "save_label", "component": "Text", "text": "Save"},
                ],
            },
        }
    ]


def test_the_terminal_catalog_is_the_supported_subset() -> None:
    catalog = terminal_catalog()
    assert catalog.catalog_id == TERMINAL_CATALOG_ID
    assert list(catalog.components) == list(SUPPORTED_COMPONENTS)
    assert "openUrl" not in catalog.functions
    assert "Image" not in catalog.components


def test_a_custom_catalog_document_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "terminal.json"
    path.write_text(json.dumps(terminal_catalog().to_json()), encoding="utf-8")

    catalog = load_catalog(str(path))

    assert catalog.catalog_id == TERMINAL_CATALOG_ID
    assert list(catalog.components) == list(SUPPORTED_COMPONENTS)


def test_a_catalog_with_an_unrenderable_component_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "full.json"
    path.write_text(json.dumps(BasicCatalog("1.0").to_json()), encoding="utf-8")

    with pytest.raises(Exception, match="Image"):
        load_catalog(str(path))


def test_a_form_validates_into_a_blocking_envelope() -> None:
    envelope, errors = validate_surface(_form(), terminal_catalog(), title="Edit")

    assert errors == []
    assert envelope is not None
    assert envelope.kind == "a2ui"
    assert envelope.lifecycle == "blocking"
    assert envelope.title == "Edit"
    assert envelope.payload["surfaceId"] == "profile"


def _slider_form(slider: dict) -> list[dict]:
    messages = _form()
    surface = messages[0]["createSurface"]
    surface["dataModel"]["rating"] = 3
    surface["components"][0]["children"].insert(1, "rating")
    surface["components"].append(slider)
    return messages


def test_a_stepped_slider_validates_with_its_documented_shape() -> None:
    """`max` is required, `min` defaults to 0, and `steps` counts divisions."""
    slider = {
        "id": "rating",
        "component": "Slider",
        "label": "Rating",
        "min": 1,
        "max": 5,
        "steps": 4,
        "value": {"@path": "/rating"},
    }

    envelope, errors = validate_surface(_slider_form(slider), terminal_catalog())

    assert errors == []
    assert envelope is not None


def test_a_slider_without_max_is_refused() -> None:
    slider = {
        "id": "rating",
        "component": "Slider",
        "label": "Rating",
        "value": {"@path": "/rating"},
    }

    envelope, errors = validate_surface(_slider_form(slider), terminal_catalog())

    assert envelope is None
    assert any("'max' is a required property" in error for error in errors)


def test_an_unsupported_component_is_refused() -> None:
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "s",
                "catalogId": TERMINAL_CATALOG_ID,
                "components": [{"id": "root", "component": "Image", "url": "x"}],
            },
        }
    ]

    envelope, errors = validate_surface(messages, terminal_catalog())

    assert envelope is None
    assert any("Image" in error for error in errors)


def test_a_surface_without_a_submit_button_is_refused() -> None:
    """A blocking surface the user cannot answer is refused, not drawn dead."""
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "info",
                "catalogId": TERMINAL_CATALOG_ID,
                "components": [
                    {"id": "root", "component": "Column", "children": ["title"]},
                    {"id": "title", "component": "Text", "text": "Nothing to press"},
                ],
            },
        }
    ]

    envelope, errors = validate_surface(messages, terminal_catalog())

    assert envelope is None
    assert any("no Button" in error for error in errors)


def test_a_function_call_action_is_refused() -> None:
    messages = _form()
    components = messages[0]["createSurface"]["components"]
    components[-2]["action"] = {"functionCall": {"@call": "openUrl"}}

    envelope, errors = validate_surface(messages, terminal_catalog())

    assert envelope is None
    assert any("functionCall" in error for error in errors)


def test_the_catalog_id_must_match() -> None:
    envelope, errors = validate_surface(_form("other"), terminal_catalog())

    assert envelope is None
    assert any("catalogId" in error for error in errors)


def test_a_surface_over_the_size_bound_is_refused() -> None:
    envelope, errors = validate_surface(_form(), terminal_catalog(), max_bytes=200)

    assert envelope is None
    assert any("over the surface bound" in error for error in errors)


def test_an_error_reads_as_a_sentence() -> None:
    text = surface_error_text(
        {"error": {"code": "VALIDATION_FAILED", "message": "bad", "path": "/x"}}
    )
    assert "VALIDATION_FAILED" in text and "bad" in text and "/x" in text
