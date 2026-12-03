"""A blocking surface: rendering, binding, submitting, and cancelling.

Two layers are pinned here.  The screen tests drive the A2UI renderer with a
real Textual app and prove the widgets write back to the data model the action
is resolved from.  The window tests prove the app's half of the handshake: the
screen it pushes, the `answer_surface` call it makes, and the guards that keep a
modal from being covered by a picker.
"""

from __future__ import annotations

from typing import Any

import pytest
from fakes import FakeAgentClient
from textual.app import App

import slife2.tui.a2ui  # noqa: F401 - registers the A2UI renderer
from slife2.libs.a2ui import terminal_catalog
from slife2.libs.a2ui.envelope import SurfaceEnvelope
from slife2.libs.turn.events import SurfaceRequested
from slife2.tui.app import SlifeApp
from slife2.tui.surface.registry import factory_for
from slife2.tui.surface.screen import FallbackRenderer, SurfaceScreen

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
    """An app whose only content is the surface screen under test."""

    def __init__(self, wire: dict[str, Any]) -> None:
        super().__init__()
        self._wire = wire
        self.result: dict[str, Any] | None | str = "never"

    def on_mount(self) -> None:
        envelope = SurfaceEnvelope.from_wire(self._wire)
        factory = factory_for(envelope.kind)
        renderer = (
            factory(envelope.payload)
            if factory is not None
            else FallbackRenderer(envelope.kind, envelope.payload)
        )
        self.push_screen(
            SurfaceScreen(envelope.kind, envelope.title, renderer), self._done
        )

    def _done(self, result: dict[str, Any] | None) -> None:
        self.result = result


async def wait_for(pilot, predicate, what: str) -> None:
    for _ in range(500):
        if predicate():
            return
        await pilot.pause(0.01)
    raise AssertionError(what)


# ── the screen ───────────────────────────────────────────────────────────────


async def test_a_form_submits_the_value_the_user_typed() -> None:
    app = Host(form_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Button, Input

        fields = list(app.screen.query(Input))
        fields[0].value = "Ada Lovelace"
        await pilot.pause()
        await pilot.click(list(app.screen.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the screen never closed")

    assert isinstance(app.result, dict)
    assert app.result["name"] == "saveProfile"
    assert app.result["context"] == {"name": "Ada Lovelace"}


async def test_escape_cancels_with_nothing() -> None:
    app = Host(form_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        await pilot.press("escape")
        await wait_for(pilot, lambda: app.result != "never", "the screen never closed")

    assert app.result is None


async def test_every_component_renders_and_binds() -> None:
    app = Host(all_components_wire())
    async with app.run_test(size=(100, 60)) as pilot:
        await pilot.pause()
        from textual.widgets import (
            Button,
            Checkbox,
            Input,
            Select,
            SelectionList,
        )

        screen = app.screen
        assert len(list(screen.query(Checkbox))) == 1
        assert len(list(screen.query(Select))) == 1
        assert len(list(screen.query(SelectionList))) == 1
        assert len(list(screen.query(Input))) == 2

        list(screen.query(Checkbox))[0].value = True
        list(screen.query(Select))[0].value = "2"
        list(screen.query(SelectionList))[0].select("y")
        fields = list(screen.query(Input))
        fields[0].value = "7"
        fields[1].value = "Bob"
        await pilot.pause()
        await pilot.click(list(screen.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the screen never closed")

    assert isinstance(app.result, dict)
    assert app.result["context"] == {
        "agree": True,
        "pick": ["2"],
        "many": ["x", "y"],
        "n": 7.0,
        "name": "Bob",
    }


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
        # The fallback still has a screen; Esc is the answer.
        assert isinstance(app.screen, SurfaceScreen)
        await pilot.press("escape")
        await wait_for(pilot, lambda: app.result != "never", "the screen never closed")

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


def surface_event() -> SurfaceRequested:
    envelope = SurfaceEnvelope.from_wire(form_wire())
    return SurfaceRequested("call-1", "ui_surface", envelope.to_wire())


async def test_the_window_sends_the_submitted_action_back() -> None:
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface_screen is not None, "the screen never opened"
        )
        from textual.widgets import Button, Input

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
            pilot, lambda: app._surface_screen is not None, "the screen never opened"
        )
        await pilot.press("escape")
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    call_id, action, cancelled = client.surface_answers[0]
    assert (call_id, action, cancelled) == ("call-1", None, True)


async def test_ctrl_o_is_refused_while_a_surface_is_open() -> None:
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface_screen is not None, "the screen never opened"
        )
        app.action_watch()
        await pilot.pause()
        assert app._choosing is False
        assert not list(app.query("ConversationPicker"))
        app._dismiss_surface(answer=False)
        await pilot.pause()
