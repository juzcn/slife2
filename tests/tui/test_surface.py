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
from textual.widgets import Button, Input

import slife2.tui.a2ui  # noqa: F401 - registers the A2UI renderer
from slife2.libs.a2ui import terminal_catalog
from slife2.libs.a2ui.envelope import SurfaceEnvelope
from slife2.libs.turn.events import SurfaceRequested
from slife2.tui.app import SlifeApp
from slife2.tui.surface.panel import FallbackRenderer, SurfacePanel
from slife2.tui.surface.registry import factory_for
from slife2.tui.widgets import HistoryInput, PlanView, QuestionStrip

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


def scalar_choice_wire() -> dict[str, Any]:
    """A single choice whose data model holds a scalar, not a string list."""
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "one",
                "catalogId": CATALOG,
                "dataModel": {"one": "a"},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["one", "save"],
                    },
                    {
                        "id": "one",
                        "component": "ChoicePicker",
                        "label": "One",
                        "variant": "mutuallyExclusive",
                        "value": {"@path": "/one"},
                        "options": [
                            {"label": "A", "value": "a"},
                            {"label": "B", "value": "b"},
                        ],
                    },
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {
                            "event": {
                                "name": "save",
                                "context": {"one": {"@path": "/one"}},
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
        "title": "One",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "one",
            "messages": messages,
        },
    }


def multi_default_wire() -> dict[str, Any]:
    """A multiple-selection picker whose data model starts with `b` chosen."""
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "multi",
                "catalogId": CATALOG,
                "dataModel": {"many": ["b"]},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["multi", "save"],
                    },
                    {
                        "id": "multi",
                        "component": "ChoicePicker",
                        "label": "Options",
                        "variant": "multipleSelection",
                        "value": {"@path": "/many"},
                        "options": [
                            {"label": "A", "value": "a"},
                            {"label": "B", "value": "b"},
                            {"label": "C", "value": "c"},
                        ],
                    },
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {
                            "event": {
                                "name": "save",
                                "context": {"many": {"@path": "/many"}},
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
        "title": "Multi",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "multi",
            "messages": messages,
        },
    }


def slider_wire(*, steps: int | None = None, initial: float = 40) -> dict[str, Any]:
    """One slider, min 0 max 100, starting at *initial*."""
    slider: dict[str, Any] = {
        "id": "n",
        "component": "Slider",
        "label": "Level",
        "min": 0,
        "max": 100,
        "value": {"@path": "/n"},
    }
    if steps is not None:
        slider["steps"] = steps
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "slider",
                "catalogId": CATALOG,
                "dataModel": {"n": initial},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["n", "save"],
                    },
                    slider,
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {
                            "event": {
                                "name": "save",
                                "context": {"n": {"@path": "/n"}},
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
        "title": "Slider",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "slider",
            "messages": messages,
        },
    }


def long_text_wire() -> dict[str, Any]:
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "long",
                "catalogId": CATALOG,
                "dataModel": {"text": ""},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["text", "save"],
                    },
                    {
                        "id": "text",
                        "component": "TextField",
                        "variant": "longText",
                        "label": "Notes",
                        "value": {"@path": "/text"},
                    },
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {
                            "event": {
                                "name": "save",
                                "context": {"text": {"@path": "/text"}},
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
        "title": "Long",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "long",
            "messages": messages,
        },
    }


def text_wire() -> dict[str, Any]:
    """A body line and a caption, for the terminal's typography."""
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "text",
                "catalogId": CATALOG,
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["body", "caption", "save"],
                    },
                    {"id": "body", "component": "Text", "text": "Body"},
                    {
                        "id": "caption",
                        "component": "Text",
                        "text": "Caption",
                        "variant": "caption",
                    },
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {"event": {"name": "save"}},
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
        "title": "Text",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "text",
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
        save = list(app.query(Button))[0]
        assert str(save.label) == "[ Save ]", "a default button reads as one"
        await pilot.click(save)
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["name"] == "saveProfile"
    assert app.result["context"] == {"name": "Ada Lovelace"}


async def test_a_multiple_choice_keeps_its_default_when_untouched() -> None:
    """The data model's initial list is drawn and submitted as it stands.

    A surface that arrives with `many: ["b"]` opens with B checked, and a
    submit that changes nothing returns the same list — the value the model
    put in the data model, not an empty list the renderer wrote over it.
    """
    app = Host(multi_default_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Checkbox

        boxes = list(app.query(Checkbox))
        assert [(str(box.label).strip(), box.value) for box in boxes] == [
            ("A", False),
            ("B", True),
            ("C", False),
        ]
        await pilot.click(list(app.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["context"] == {"many": ["b"]}


async def test_fast_typing_does_not_echo_forever() -> None:
    """Two keystrokes in flight must not fight the data model's echo.

    A `Changed` write notifies the binding; applying the notification back to
    the `Input` sets its value, which posts another `Changed`.  With more than
    one keystroke queued the echoes crossed and the window spun forever
    (`_text_field`'s `echo` flag is the fix).  Here the three changes are made
    in one turn, as a fast typist produces them.
    """
    app = Host(form_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Input

        field = list(app.query(Input))[0]
        for value in ("J", "Ju", "Jun"):
            field.value = value
        for _ in range(5):
            await pilot.pause()
        await pilot.click(list(app.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["context"] == {"name": "Jun"}


async def test_a_single_choice_with_a_scalar_default_is_shown_and_kept() -> None:
    """A model that wrote one string sees it selected, and gets a string back.

    The catalog's `value` is a string list, but the model sometimes writes a
    scalar.  The picker shows it, and a change keeps the shape: touching the
    control must not turn a scalar into a list mid-surface.
    """
    app = Host(scalar_choice_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Select

        select = app.query_one(Select)
        assert select.value == "a", "the scalar default is selected"
        select.value = "b"
        await pilot.pause()
        await pilot.click(list(app.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["context"] == {"one": "b"}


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
        assert len(list(app.query(Input))) == 1, "only the TextField is an Input"
        slider = app.query_one(".a2ui-slider")
        assert slider.value == 3.0

        boxes[0].value = True
        list(app.query(Select))[0].value = "2"
        boxes[2].value = True  # the Y option, initially unchecked
        app.query_one(Input).value = "Bob"
        # **Read the value after the key, and re-press if the focus lost the
        # race.**  Textual delivers a key to whatever is focused when it is
        # dispatched; a loaded parallel run can move the focus between
        # `focus()` and `press`, and a single press is then a key nobody got.
        # `End` is idempotent, so retrying it is safe and the assertion still
        # measures the binding rather than the scheduler.
        for _ in range(20):
            slider.focus()
            await pilot.pause(0.01)
            await pilot.press("end")
            await pilot.pause(0.01)
            if slider.value == 10.0:
                break
        assert slider.value == 10.0, "the slider did not take End"
        await pilot.click(list(app.query(Button))[0])
        await wait_for(pilot, lambda: app.result != "never", "the panel never closed")

    assert isinstance(app.result, dict)
    assert app.result["context"] == {
        "agree": True,
        "pick": ["2"],
        "many": ["x", "y"],
        "n": 10,
        "name": "Bob",
    }


async def test_buttons_in_a_row_are_drawn_inside_it() -> None:
    """A Row is as wide as its content needs, not clipped to a stray fraction."""
    app = Host(row_buttons_wire())
    async with app.run_test(size=(80, 30)) as pilot:
        await pilot.pause()
        buttons = list(app.query(Button))
        assert len(buttons) == 2
        # A button wears brackets; the borderless variant is a link.
        assert str(buttons[0].label).startswith("[ ")
        assert str(buttons[1].label) == "Back"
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


async def test_a_long_text_field_is_a_multiline_area() -> None:
    """`longText` spends a row on its label and three on the box."""
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event(long_text_wire()))
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        from textual.widgets import TextArea

        panel = app.query_one(SurfacePanel)
        await wait_for(pilot, lambda: bool(panel.query(TextArea)), "no area")
        area = panel.query_one(TextArea)
        label = panel.query_one(".a2ui-legend")
        assert label.region.y < area.region.y, "a long field's label is above it"
        area.text = "line one\nline two"
        await pilot.pause()
        await pilot.click(app.query_one(Button))
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    assert client.surface_answers[0][1]["context"] == {"text": "line one\nline two"}


async def test_text_typography_follows_the_variant() -> None:
    """A caption is muted and italic; body text is the ordinary colour."""
    app = Host(text_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        caption = app.query_one(".a2ui-caption")
        body = [
            widget
            for widget in app.query(".a2ui-text")
            if "a2ui-caption" not in widget.classes
        ][0]
        assert "italic" in str(caption.content.style)
        assert "italic" not in str(body.content.style)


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
    call_id: str = "call-1",
    request_id: str = "req-1",
) -> SurfaceRequested:
    envelope = SurfaceEnvelope.from_wire(wire or form_wire())
    return SurfaceRequested(call_id, "ui_surface", envelope.to_wire(), request_id)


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

    request_id, action, cancelled = client.surface_answers[0]
    assert request_id == "req-1", "the answer names the request token"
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

    request_id, action, cancelled = client.surface_answers[0]
    assert (request_id, action, cancelled) == ("req-1", None, True)


async def test_the_surface_is_docked_above_the_prompt() -> None:
    """The question shares the window, not a modal over it."""
    app, _client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        # The window is the only screen; a modal would have pushed a second.
        assert len(app.screen_stack) == 1
        app.query_one(PlanView).set_plan([{"text": "one step", "status": "active"}])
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
        plan = app.query_one(PlanView)
        assert panel.display
        # The strips take their own rows in order: surface, plan, prompt.
        assert panel.region.y + panel.region.height <= plan.region.y
        assert plan.region.y + plan.region.height <= prompt.region.y
        # And the prompt is still there, below them.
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


async def test_a_slider_is_a_terminal_bar_with_keys_and_a_click() -> None:
    """The slider is the renderer's own bar: keys own it, and a click sets it.

    End and Home are the app's transcript bindings, but inside an active
    surface they belong to its control; the test presses them and expects the
    slider to move, not the transcript.
    """
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event(slider_wire()))
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        await wait_for(
            pilot, lambda: bool(list(app.query(".a2ui-slider"))), "no slider"
        )
        slider = app.query_one(".a2ui-slider")
        await wait_for(pilot, lambda: slider.value == 40.0, "the default")

        slider.focus()
        await pilot.press("end")
        await pilot.pause()
        assert slider.value == 100.0, "End is the slider's, not the transcript's"
        await pilot.press("left")
        await pilot.pause()
        assert slider.value == 95.0
        await pilot.press("home")
        await pilot.pause()
        assert slider.value == 0.0

        # A click on the bar's right edge takes the maximum.
        await pilot.click(slider, offset=(slider.size.width - 3, 0))
        await pilot.pause()
        assert slider.value == 100.0

        await pilot.click(list(app.query(Button))[0])
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    assert client.surface_answers[0][1]["context"] == {"n": 100}


async def test_a_stepped_slider_moves_on_its_grid() -> None:
    """`steps` divides the range: 0–100 in 10 divisions moves by 10, not 5."""
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event(slider_wire(steps=10)))
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        await wait_for(
            pilot, lambda: bool(list(app.query(".a2ui-slider"))), "no slider"
        )
        slider = app.query_one(".a2ui-slider")
        await wait_for(pilot, lambda: slider.value == 40.0, "the default")

        slider.focus()
        await pilot.press("right")
        await pilot.pause()
        assert slider.value == 50.0
        await pilot.press("left")
        await pilot.pause()
        assert slider.value == 40.0

        await pilot.click(list(app.query(Button))[0])
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    answer = client.surface_answers[0][1]["context"]["n"]
    assert answer == 40
    assert type(answer) is int, "a moved whole value must not become a float"


async def test_an_off_grid_initial_value_submits_the_snapped_value() -> None:
    """The bar snaps 42 to 40, and the action carries the value it showed."""
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event(slider_wire(steps=10, initial=42)))
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        await wait_for(
            pilot, lambda: bool(list(app.query(".a2ui-slider"))), "no slider"
        )
        slider = app.query_one(".a2ui-slider")
        await wait_for(pilot, lambda: slider.value == 40.0, "the snap")

        await pilot.click(list(app.query(Button))[0])
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the answer never arrived"
        )

    answer = client.surface_answers[0][1]["context"]["n"]
    assert answer == 40
    assert type(answer) is int, "an untouched whole value stays an int"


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


async def test_the_surface_opens_with_the_keys_in_its_first_field() -> None:
    """Typing lands in the surface's first field, not in the prompt.

    The body mounts a frame after the panel shows; a focus pass that ran
    before its children existed left the keys on the prompt, and the panel was
    mouse-only until somebody clicked a field.
    """
    app, _client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot,
            lambda: isinstance(app.focused, Input),
            "the first field never took the keys",
        )
        await pilot.press("J")
        await pilot.pause()
        # The field's initial value is selected on focus, so the first key
        # replaces it — the point is that the key reached the surface's field.
        assert app.query_one(Input).value == "J"
        app._dismiss_surface(answer=False)
        await pilot.pause()


async def test_ctrl_s_and_ctrl_o_are_refused_while_a_surface_is_open() -> None:
    app, client = window()
    client.models_answer = [
        {
            "ref": "local/big",
            "provider": "local",
            "model": "big",
            "name": "Big",
            "marks": [],
            "context_window": 100_000,
            "max_tokens": 0,
        }
    ]
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        # Both keys are refused synchronously, before any worker starts.
        app.action_switch_model()
        assert app._switching is False
        app.action_watch()
        assert app._choosing is False
        await pilot.pause()
        assert not list(app.query("ModelPicker"))
        assert not list(app.query("ConversationPicker"))
        app._dismiss_surface(answer=False)
        await pilot.pause()


async def test_a_surface_opening_over_a_picker_takes_the_keys() -> None:
    """A picker that was open when the surface arrived closes, and the surface
    keeps the focus its first control was given."""
    app, client = window()
    client.models_answer = [
        {
            "ref": "local/big",
            "provider": "local",
            "model": "big",
            "name": "Big",
            "marks": [],
            "context_window": 100_000,
            "max_tokens": 0,
        }
    ]
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app.action_switch_model()
        await wait_for(pilot, lambda: bool(list(app.query("ModelPicker"))), "no picker")
        strip = app.query_one(QuestionStrip)
        assert strip.display

        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )
        await wait_for(
            pilot,
            lambda: not strip.display and not list(app.query("ModelPicker")),
            "the picker did not close",
        )
        panel = app._surface
        assert panel is not None
        focused = app.focused
        assert focused is not None
        assert panel in list(focused.ancestors), "the surface lost the keys"

        app._dismiss_surface(answer=False)
        await wait_for(
            pilot,
            lambda: app.focused is app.query_one(HistoryInput),
            "the prompt did not take the keys back",
        )


def linked_choice_wire() -> dict[str, Any]:
    """A picker and a text field bound to one path, for the follow test."""
    messages = [
        {
            "version": "1.0",
            "createSurface": {
                "surfaceId": "linked",
                "catalogId": CATALOG,
                "dataModel": {"one": "a"},
                "components": [
                    {
                        "id": "root",
                        "component": "Column",
                        "children": ["one", "field", "save"],
                    },
                    {
                        "id": "one",
                        "component": "ChoicePicker",
                        "label": "One",
                        "variant": "mutuallyExclusive",
                        "value": {"@path": "/one"},
                        "options": [
                            {"label": "A", "value": "a"},
                            {"label": "B", "value": "b"},
                        ],
                    },
                    {
                        "id": "field",
                        "component": "TextField",
                        "label": "Type",
                        "value": {"@path": "/one"},
                    },
                    {
                        "id": "save",
                        "component": "Button",
                        "child": "save_label",
                        "action": {
                            "event": {
                                "name": "save",
                                "context": {"one": {"@path": "/one"}},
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
        "title": "Linked",
        "payload": {
            "catalogId": CATALOG,
            "surfaceId": "linked",
            "messages": messages,
        },
    }


async def test_a_single_choice_follows_another_write_to_its_path() -> None:
    """**The picker is bound to its path, like the multi-select variant.**

    Without the binding, another control writing the same path left the
    `Select` showing the old value while the action context resolved the new
    one — the form submitted a value it did not display.
    """
    app = Host(linked_choice_wire())
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        from textual.widgets import Input, Select

        select = app.query_one(Select)
        assert select.value == "a"
        app.query_one(Input).value = "b"
        for _ in range(20):
            await pilot.pause(0.01)
            if select.value == "b":
                break

        assert select.value == "b", "the picker follows the data model"


async def test_a_second_surface_replaces_and_cancels_the_first() -> None:
    """**One question at a time.**  The panel's `show` overwrote its renderer
    without removing the old body; the first form stayed mounted and its
    buttons answered the second call id, while the first call waited out its
    deadline for a question that could no longer be answered.
    """
    app, client = window()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        app._ask_surface(surface_event())
        await wait_for(
            pilot, lambda: app._surface is not None, "the panel never opened"
        )

        app._ask_surface(surface_event(call_id="call-2", request_id="req-2"))
        await wait_for(
            pilot, lambda: bool(client.surface_answers), "the first was not cancelled"
        )
        panel = app.query_one(SurfacePanel)
        for _ in range(50):
            await pilot.pause(0.01)
            bodies = [
                child for child in panel.children if child.has_class("a2ui-column")
            ]
            if len(bodies) == 1:
                break
        assert bodies and len(bodies) == 1, "the old form is gone, not stacked"
        assert client.surface_answers[0] == ("req-1", None, True)
        assert app._surface_request_id == "req-2"
