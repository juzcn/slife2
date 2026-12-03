"""A blocking surface: rendering, binding, submitting, cancelling, placement.

Two layers are pinned here.  The panel tests drive the A2UI renderer with a
real Textual app and prove the widgets write back to the data model the action
is resolved from.  The window tests prove the app's half of the handshake: the
panel it shows above the prompt, the `answer_surface` call it makes, and the
guards that keep a second question from being opened over it.
"""

from __future__ import annotations

from typing import Any

import pytest
from fakes import FakeAgentClient
from textual.app import App
from textual.widgets import Button

import slife2.tui.a2ui  # noqa: F401 - registers the A2UI renderer
from slife2.libs.a2ui import terminal_catalog
from slife2.libs.a2ui.envelope import SurfaceEnvelope
from slife2.libs.turn.events import SurfaceRequested
from slife2.tui.app import SlifeApp
from slife2.tui.surface.panel import FallbackRenderer, SurfacePanel
from slife2.tui.surface.registry import factory_for
from slife2.tui.widgets import HistoryInput

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

CATALOG = terminal_catalog().catalog_id


def form_wire() -> dict[str, Any]:
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "profile",
                "catalogId": CATALOG,
                "dataModel": {"name": "Ada", "status": ""},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["title", "field", "save"],
                    },
                    {"id": "title", "component": "Text", "text": "Edit profile"},
                    {
                        "id": "field",
                        "component": "TextField",
                        "label": "Name",
                        "value": {"@path": "/name"},
                    },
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
    return {
        "kind": "a2ui",
        "version": "1.0",
        "lifecycle": "blocking",
        "title": "Edit",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "profile",
            "messages": messages,
        },
    }


def row_buttons_wire() -> dict[str, Any]:
    """Two buttons in a Row, beside a field in the same Row.

    The row is the shape that used to clip: a `Row` was a `1fr`-tall
    `Horizontal`, and its children were sized against a height and width that
    did not match the content, so buttons landed outside the drawn area.  The
    renderer's groups are what this pins.
    """
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "approve",
                "catalogId": CATALOG,
                "dataModel": {"name": "Ada"},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["title", "row"],
                    },
                    {"id": "title", "component": "Text", "text": "Ship it?"},
                    {
                        "id": "row",
                        "component": "Row",
                        "children": ["field", "ok", "cancel"],
                        "justify": "end",
                    },
                    {
                        "id": "field",
                        "component": "TextField",
                        "label": "Name",
                        "value": {"@path": "/name"},
                    },
                    {
                        "id": "ok",
                        "component": "Button",
                        "variant": "primary",
                        "child": "ok_label",
                        "action": {"event": {"name": "ok"}},
                    },
                    {"id": "ok_label", "component": "Text", "text": "Ship"},
                    {
                        "id": "cancel",
                        "component": "Button",
                        "variant": "borderless",
                        "child": "cancel_label",
                        "action": {"event": {"name": "cancel"}},
                    },
                    {"id": "cancel_label", "component": "Text", "text": "Back"},
                ],
            },
        }
    ]
    return {
        "kind": "a2ui",
        "version": "1.0",
        "lifecycle": "blocking",
        "title": "Ship",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "approve",
            "messages": messages,
        },
    }


def long_wire() -> dict[str, Any]:
    """A surface taller than the panel's cap: it has to scroll inside."""
    rows = [f"row{i}" for i in range(24)]
    components: list[dict[str, Any]] = [
        {"id": "root", "component": "Column", "children": [*rows, "ok"]},
        *[
            {"id": row, "component": "Text", "text": f"Line {index + 1}"}
            for index, row in enumerate(rows)
        ],
        {
            "id": "ok",
            "component": "Button",
            "child": "ok_label",
            "action": {"event": {"name": "ok"}},
        },
        {"id": "ok_label", "component": "Text", "text": "Done"},
    ]
    return {
        "kind": "a2ui",
        "version": "1.0",
        "lifecycle": "blocking",
        "title": "Long",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "long",
            "messages": [
                {
                    "version": "1.0",
                    "createSurface": {
                        "surfaceId": "long",
                        "catalogId": CATALOG,
                        "components": components,
                    },
                }
            ],
        },
    }


def all_components_wire() -> dict[str, Any]:
    components = [
        {
            "id": "root",
            "component": "Column",
            "children": [
                "check",
                "single",
                "multi",
                "slider",
                "field",
                "save",
            ],
        },
        {
            "id": "check",
            "component": "CheckBox",
            "label": "Agree",
            "value": {"@path": "/agree"},
        },
        {
            "id": "single",
            "component": "ChoicePicker",
            "label": "Pick",
            "options": [
                {"label": "One", "value": "1"},
                {"label": "Two", "value": "2"},
            ],
            "value": {"@path": "/pick"},
            "variant": "mutuallyExclusive",
        },
        {
            "id": "multi",
            "component": "ChoicePicker",
            "label": "Pick many",
            "options": [
                {"label": "X", "value": "x"},
                {"label": "Y", "value": "y"},
            ],
            "value": {"@path": "/many"},
            "variant": "multipleSelection",
        },
        {
            "id": "slider",
            "component": "Slider",
            "label": "N",
            "min": 0,
            "max": 10,
            "value": {"@path": "/n"},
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
                    "name": "go",
                    "context": {
                        "agree": {"@path": "/agree"},
                        "pick": {"@path": "/pick"},
                        "many": {"@path": "/many"},
                        "n": {"@path": "/n"},
                        "name": {"@path": "/name"},
                    },
                }
            },
        },
        {"id": "label", "component": "Text", "text": "Go"},
    ]
    return {
        "kind": "a2ui",
        "version": "1.0",
        "lifecycle": "blocking",
        "title": "All",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "s",
            "messages": [
                {
                    "version": "1.0",
                    "createSurface": {
                        "surfaceId": "s",
                        "catalogId": CATALOG,
                        "dataModel": {
                            "agree": False,
                            "pick": [],
                            "many": ["x"],
                            "n": 3,
                            "name": "Ada",
                        },
                        "components": components,
                    },
                }
            ],
        },
    }


class Host(App):
    """An app whose only content is the surface panel under test."""

    def __init__(self, wire: dict[str, Any]) -> None:
        super().__init__()
        self._wire = wire
        self.result: dict[str, Any] | None | str = "never"

    def compose(self):
        yield SurfacePanel()

    def on_mount(self) -> None:
        envelope = SurfaceEnvelope.from_wire(self._wire)
        factory = factory_for(envelope.kind)
        renderer = (
            factory(envelope.payload)
            if factory is not None
            else FallbackRenderer(envelope.kind, envelope.payload)
        )
        self.query_one(SurfacePanel).show(envelope.title or "surface", renderer)

    def on_surface_panel_submitted(self, message: SurfacePanel.Submitted) -> None:
        self.result = message.action

    def on_surface_panel_cancelled(self, message: SurfacePanel.Cancelled) -> None:
        self.result = None


async def wait_for(pilot, predicate, what: str) -> None:
    for _ in range(500):
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError(what)


# ── the panel ────────────────────────────────────────────────────────────────


async def test_a_form_submits_the_value_the_user_typed() -> None:
    app = Host(form_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Input

        fields = list(app.query(Input))
        fields[0].value = "Ada Lovelace"
        await pilot.pause()
        await pilot.click(list(app.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["name"] == "saveProfile"
    assert app.result["context"] == {"name": "Ada Lovelace"}


async def test_escape_cancels_with_nothing() -> None:
    app = Host(form_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert app.result is None


async def test_every_component_renders_and_binds() -> None:
    app = Host(all_components_wire())
    async with app.run_test(size=(100, 60)) as pilot:
        await pilot.pause()
        from textual.widgets import (
            Checkbox,
            Input,
            Select,
        )

        boxes = list(app.query(Checkbox))
        assert len(boxes) == 3, "Agree, and one per multiple-selection option"
        assert len(list(app.query(Select))) == 1
        assert len(list(app.query(Input))) == 2

        boxes[0].value = True
        list(app.query(Select))[0].value = "2"
        boxes[2].value = True  # the Y option, initially unchecked
        fields = list(app.query(Input))
        fields[0].value = "7"
        fields[1].value = "Bob"
        await pilot.pause()
        await pilot.click(list(app.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["context"] == {
        "agree": True,
        "pick": ["2"],
        "many": ["x", "y"],
        "n": 7.0,
        "name": "Bob",
    }


async def test_buttons_in_a_row_are_drawn_inside_it() -> None:
    """A Row is as wide as its content needs, not clipped to a stray fraction."""
    app = Host(row_buttons_wire())
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        buttons = list(app.query(Button))
        assert len(buttons) == 2
        panel = app.query_one(SurfacePanel)
        assert panel.active
        for button in buttons:
            assert button.visible
            assert button.size.width > 0
            assert (
                button.region.y + button.region.height
                <= panel.region.y + panel.region.height
            )
    assert app.result == "never"


async def test_a_checkbox_is_brackets_and_a_tick() -> None:
    """The terminal's habit, not Textual's filled toggle block."""
    app = Host(
        {
            "kind": "a2ui",
            "version": "1.0",
            "lifecycle": "blocking",
            "title": "Check",
            "payload": {
                "catalogId": CATALOG,
                "surfaceId": "check",
                "messages": [
                    {
                        "version": "1.0",
                        "createSurface": {
                            "surfaceId": "check",
                            "catalogId": CATALOG,
                            "dataModel": {"agree": False},
                            "components": [
                                {
                                    "id": "root",
                                    "component": "Column",
                                    "children": ["agree", "save"],
                                },
                                {
                                    "id": "agree",
                                    "component": "CheckBox",
                                    "label": "Agree",
                                    "value": {"@path": "/agree"},
                                },
                                {
                                    "id": "save",
                                    "component": "Button",
                                    "child": "label",
                                    "action": {"event": {"name": "ok"}},
                                },
                                {"id": "label", "component": "Text", "text": "OK"},
                            ],
                        },
                    }
                ],
            },
        }
    )
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        from textual.widgets import Checkbox

        box = app.query_one(Checkbox)
        assert box.render().plain.startswith("[ ]")
        box.value = True
        await pilot.pause()
        assert box.render().plain.startswith("[✓]")


async def test_an_unknown_kind_falls_back_to_text() -> None:
    app = Host(
        {
            "kind": "other",
            "version": "1",
            "lifecycle": "blocking",
            "payload": {"x": 1},
        }
    )
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        # The fallback still has a panel; Esc is the answer.
        assert app.query_one(SurfacePanel).active
        await pilot.press("escape")
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert app.result is None


# ── the window's handshake ──────────────────────────────────────────────────


def window() -> tuple[SlifeApp, FakeAgentClient]:
    client = FakeAgentClient(lambda _prompt, _on_event: "ok")
    app = SlifeApp(
        "http://test/mcp",
        client_factory=lambda: client,
        model_label="deepseek/deepseek-flash",
        agent="jack",
    )
    return app, client


def surface_event(
    wire: dict[str, Any] | None = None,
) -> SurfaceRequested:
    envelope = SurfaceEnvelope.from_wire(wire or form_wire())
    return SurfaceRequested("call-1", "ui_surface", envelope.to_wire())


async def test_the_window_sends_the_submitted_action_back() -> None:
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        from textual.widgets import Input

        await wait_for(
            pilot, lambda: list(app.screen.query(Input)), "the form never mounted"
        )
        list(app.screen.query(Input))[0].value = "Ada Lovelace"
        await pilot.pause()
        await pilot.click(list(app.screen.query(Button))[0])
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    call_id, action, cancelled = client.surface_answers[0]
    assert call_id == "call-1"
    assert cancelled is False
    assert action["name"] == "saveProfile"
    assert action["context"] == {"name": "Ada Lovelace"}


async def test_the_window_sends_a_cancellation_back() -> None:
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        await pilot.press("escape")
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    call_id, action, cancelled = client.surface_answers[0]
    assert (call_id, action, cancelled) == ("call-1", None, True)


async def test_the_surface_is_docked_above_the_prompt() -> None:
    """The question shares the window, not a modal over it."""
    app, _client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        # The window is the only screen; a modal would have pushed a second.
        assert len(app.screen_stack) == 1
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        panel = app.query_one(SurfacePanel)
        # `show` is a mount and a display change; the layout follows a frame.
        await wait_for(
            pilot, lambda: panel.region.height > 0, "the panel never laid out"
        )
        prompt = app.query_one(HistoryInput)
        assert panel.display
        assert panel.region.y + panel.region.height <= prompt.region.y
        # And the prompt is still there, below it.
        assert prompt.region.height > 0
        # **A field is one line**: label beside it, no box, one row.  A web
        # form would spend a title row, a label row and three input rows.
        from textual.widgets import Input

        field = app.query_one(Input)
        label = app.query_one(".a2ui-label")
        assert field.size.height == 1
        assert label.region.y == field.region.y, "the label is beside the field"
        assert app.query_one(Button).size.height == 1
        assert panel.size.height <= 7
        app._dismiss_surface(answer=False)
        await pilot.pause()


async def test_a_tall_surface_scrolls_inside_the_panel() -> None:
    """The cap is a window: a long form does not push the conversation away."""
    app, _client = window()
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event(long_wire()))
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        panel = app.query_one(SurfacePanel)
        await wait_for(pilot, lambda: panel.size.height > 0, "the panel never laid out")
        assert panel.size.height <= 15, "the strip is capped at half the window"
        assert panel.virtual_size.height > panel.size.height
        assert panel.max_scroll_y > 0
        app._dismiss_surface(answer=False)
        await pilot.pause()


async def test_ctrl_o_is_refused_while_a_surface_is_open() -> None:
    app, _client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        app.action_watch()
        await pilot.pause()
        assert app._choosing is False
        assert not list(app.query("ConversationPicker"))
        app._dismiss_surface(answer=False)
        await pilot.pause()
