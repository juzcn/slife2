"""The A2UI plugin: the catalog probe and the surface tool's meta."""

from __future__ import annotations

import pytest
from fastmcp import Client

from slife2.libs.a2ui import TERMINAL_CATALOG_ID, load_catalog, validate_surface
from slife2.libs.host.config import default_config
from slife2.plugins.a2ui.server import build_server

pytestmark = pytest.mark.unit


def _form():
    return [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "profile",
                "catalogId": TERMINAL_CATALOG_ID,
                "dataModel": {"name": "Ada"},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["field", "save"],
                    },
                    {
                        "id": "field",
                        "component": "TextField",
                        "label": "Name",
                        "value": {"@path": "/name"},
                    },
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "label",
                        "action": {
                            "event": {
                                "name": "save",
                                "context": {"name": {"@path": "/name"}},
                            }
                        },
                    },
                    {"id": "label", "component": "Text", "text": "Save"},
                ],
            },
        }
    ]


@pytest.mark.asyncio
async def test_the_catalog_probe_names_the_terminal_contract() -> None:
    async with Client(build_server(default_config())) as client:
        result = await client.call_tool("ui_catalog", {})

    assert result.is_error is False
    assert result.data["catalogId"] == TERMINAL_CATALOG_ID
    assert "TextField" in result.data["components"]
    assert "Image" not in result.data["components"]


@pytest.mark.asyncio
async def test_a_surface_returns_its_envelope_in_meta() -> None:
    async with Client(build_server(default_config())) as client:
        result = await client.call_tool(
            "ui_surface", {"messages": _form(), "title": "Edit"}
        )

    assert result.is_error is False
    surface = result.meta["slife2/surface"]
    assert surface["kind"] == "a2ui"
    assert surface["lifecycle"] == "blocking"
    assert surface["title"] == "Edit"
    assert surface["payload"]["surfaceId"] == "profile"
    assert result.meta["slife2/blocking"] is True
    assert "Showing surface" in result.content[0].text


@pytest.mark.asyncio
async def test_a_refused_surface_is_a_tool_error() -> None:
    messages = _form()
    messages[0]["createSurface"]["components"][1] = {
        "id": "field",
        "component": "Image",
        "url": "x",
    }
    async with Client(build_server(default_config())) as client:
        result = await client.call_tool(
            "ui_surface", {"messages": messages}, raise_on_error=False
        )

    assert result.is_error is True
    assert "Image" in result.content[0].text


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_number_is_refused_before_the_renderer_sees_it(
    bad: float,
) -> None:
    """**JSON's NaN and infinity are not drawable numbers.**

    `a2ui-core`'s number schema admits them, and the Slider renderer turns
    `min: NaN` into `ValueError: cannot convert float NaN to integer` while the
    surface is being mounted — after the tool call has already parked.  The
    refusal belongs where the renderer's other limits are stated.
    """
    messages = _form()
    surface = messages[0]["createSurface"]
    surface["components"][0]["children"].append("level")
    surface["components"].append(
        {
            "id": "level",
            "component": "Slider",
            "label": "Level",
            "min": bad,
            "max": 10,
            "value": {"@path": "/level"},
        }
    )

    envelope, reasons = validate_surface(messages, load_catalog("terminal"))

    assert envelope is None
    assert any("finite" in reason for reason in reasons), reasons
