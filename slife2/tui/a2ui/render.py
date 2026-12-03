"""A2UI components as Textual widgets.

The component registry is the terminal's half of the catalog: `Text` becomes a
`Static`, `TextField` an `Input`, a `Button` a Textual `Button`, and so on.  This
module only maps and binds; `a2ui-core` (`state.py`) resolves the expressions,
evaluates the bindings, and produces the action payload.

Text is drawn as `rich.text.Text`, never as Textual markup: model-provided text
is data, and a pair of brackets in it must not become a style.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rich.text import Text as RichText
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Rule,
    Select,
    SelectionList,
    Static,
)

from slife2.tui.a2ui.state import SurfaceState

Submit = Callable[[dict[str, Any]], None]


# Textual's message handlers are methods named after the message, so a stock
# widget cannot take a callback.  These four subclasses are the smallest seam
# that lets the renderer stay a function of the surface rather than a class per
# component; each one forwards its own message and nothing else.
class _CallbackInput(Input):
    def __init__(self, callback, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._callback = callback

    def on_input_changed(self, event: Input.Changed) -> None:
        self._callback(event)


class _CallbackCheckbox(Checkbox):
    def __init__(self, callback, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._callback = callback

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        self._callback(event)


class _CallbackButton(Button):
    def __init__(self, callback, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._callback = callback

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self._callback(event)


class _CallbackSelect(Select):
    def __init__(self, callback, options, **kwargs: Any) -> None:
        super().__init__(options, **kwargs)
        self._callback = callback

    def on_select_changed(self, event: Select.Changed) -> None:
        self._callback(event)


class _CallbackSelectionList(SelectionList):
    def __init__(self, callback, *selections: Any, **kwargs: Any) -> None:
        super().__init__(*selections, **kwargs)
        self._callback = callback

    def on_selection_list_selected_changed(
        self, event: SelectionList.SelectedChanged
    ) -> None:
        self._callback(event)


class A2uiRenderer:
    """Builds one surface's widget tree and maps its buttons to actions."""

    def __init__(self, payload: dict[str, Any], catalog_setting: str = "terminal"):
        self.state = SurfaceState(payload, catalog_setting)

    def render(self, submit: Submit) -> Widget:
        """The scrollable body of the surface, ready for a screen to compose."""
        root = self.state.component("root")
        if root is None:
            return VerticalScroll(Static(RichText("The surface has no root.")))
        return VerticalScroll(self._component("root", submit), id="a2ui-surface")

    def dispose(self) -> None:
        self.state.dispose()

    # --- one component -------------------------------------------------------

    def _component(self, component_id: str, submit: Submit) -> Widget:
        component = self.state.component(component_id)
        if component is None:
            return Static(RichText(f"(missing component {component_id!r})"))
        kind = component.type
        props = component.properties

        if kind == "Text":
            return self._text(props)
        if kind in {"Row", "Column"}:
            children = [
                self._component(child, submit) for child in self.state.children(component_id)
            ]
            return Horizontal(*children) if kind == "Row" else Vertical(*children)
        if kind == "Card":
            child = props.get("child")
            body: Widget = (
                self._component(child, submit)
                if isinstance(child, str)
                else Static(RichText("(empty card)"))
            )
            return Container(body, classes="a2ui-card")
        if kind == "Divider":
            return Rule()
        if kind == "Button":
            return self._button(component_id, props, submit)
        if kind == "TextField":
            return self._text_field(props)
        if kind == "CheckBox":
            return self._check_box(props)
        if kind == "ChoicePicker":
            return self._choice_picker(props)
        if kind == "Slider":
            return self._slider(props)
        return Static(RichText(f"[{kind}] is not supported by the terminal."))

    # --- leaves --------------------------------------------------------------

    def _text(self, props: dict[str, Any]) -> Static:
        value = props.get("text")
        initial = self.state.resolve(value)
        widget = Static(RichText(str(initial) if initial is not None else ""))

        def apply(resolved: Any) -> None:
            widget.update(RichText(str(resolved) if resolved is not None else ""))

        self.state.bind(value, apply)
        return widget

    def _button(self, component_id: str, props: dict[str, Any], submit: Submit) -> Button:
        child = props.get("child")
        label = ""
        if isinstance(child, str):
            child_model = self.state.component(child)
            if child_model is not None:
                value = child_model.properties.get("text")
                resolved = self.state.resolve(value)
                label = str(resolved) if resolved is not None else ""
        def pressed(_: Button.Pressed) -> None:
            action = self.state.dispatch(component_id)
            if action is not None:
                submit(action)

        return _CallbackButton(pressed, label=label or "Submit", classes="a2ui-button")

    def _text_field(self, props: dict[str, Any]) -> Widget:
        label = self.state.resolve(props.get("label"))
        value = props.get("value")
        initial = self.state.resolve(value)
        placeholder = self.state.resolve(props.get("placeholder"))
        variant = props.get("variant") or "shortText"
        guard = [False]

        def changed(event: Input.Changed) -> None:
            if guard[0]:
                return
            self.state.write(value, event.value)

        field = _CallbackInput(
            changed,
            value="" if initial is None else str(initial),
            placeholder="" if placeholder is None else str(placeholder),
            password=variant == "obscured",
            type="number" if variant == "number" else "text",
        )

        def apply(resolved: Any) -> None:
            guard[0] = True
            field.value = "" if resolved is None else str(resolved)
            guard[0] = False

        self.state.bind(value, apply)
        caption = Static(RichText("" if label is None else str(label)), classes="a2ui-label")
        return Vertical(caption, field, classes="a2ui-field")

    def _check_box(self, props: dict[str, Any]) -> Widget:
        label = self.state.resolve(props.get("label"))
        value = props.get("value")
        initial = self.state.resolve(value)
        guard = [False]

        def changed(event: Checkbox.Changed) -> None:
            if guard[0]:
                return
            self.state.write(value, bool(event.value))

        box = _CallbackCheckbox(
            changed,
            label="" if label is None else str(label),
            value=bool(initial),
            classes="a2ui-checkbox",
        )

        def apply(resolved: Any) -> None:
            guard[0] = True
            box.value = bool(resolved)
            guard[0] = False

        self.state.bind(value, apply)
        return box

    def _choice_picker(self, props: dict[str, Any]) -> Widget:
        label = self.state.resolve(props.get("label"))
        raw_options = props.get("options")
        options: list[Any] = raw_options if isinstance(raw_options, list) else []
        pairs: list[tuple[str, str]] = []
        for option in options:
            if not isinstance(option, dict):
                continue
            option_label = self.state.resolve(option.get("label"))
            value = option.get("value")
            if isinstance(value, str):
                pairs.append(
                    ("" if option_label is None else str(option_label), value)
                )
        value = props.get("value")
        selected = self.state.resolve(value)
        selected = [str(item) for item in selected] if isinstance(selected, list) else []
        variant = props.get("variant") or "mutuallyExclusive"

        if variant == "multipleSelection":

            def list_changed(event: SelectionList.SelectedChanged) -> None:
                self.state.write(value, list(event.selection_list.selected))

            picker: Widget = _CallbackSelectionList(
                list_changed,
                *[
                    (option_label, option_value, option_value in selected)
                    for option_label, option_value in pairs
                ],
                compact=True,
            )
        else:

            def select_changed(event: Select.Changed) -> None:
                chosen = event.value
                self.state.write(
                    value, [] if chosen is Select.NULL else [str(chosen)]
                )

            picker = _CallbackSelect(
                select_changed,
                pairs,
                value=selected[0] if selected else Select.NULL,
                allow_blank=True,
                classes="a2ui-select",
            )
        caption = Static(RichText("" if label is None else str(label)), classes="a2ui-label")
        return Vertical(caption, picker, classes="a2ui-field")

    def _slider(self, props: dict[str, Any]) -> Widget:
        # Textual 8.2.8 has no slider widget; a numeric field is the terminal's
        # honest mapping of the same bound number.
        label = self.state.resolve(props.get("label"))
        value = props.get("value")
        initial = self.state.resolve(value)
        minimum = props.get("min", 0)
        maximum = props.get("max", "")
        caption = " ".join(
            part
            for part in (
                "" if label is None else str(label),
                f"({minimum}–{maximum})" if maximum != "" else "",
            )
            if part
        )
        guard = [False]

        def changed(event: Input.Changed) -> None:
            if guard[0]:
                return
            try:
                number = float(event.value)
            except (TypeError, ValueError):
                return
            self.state.write(value, number)

        field = _CallbackInput(
            changed,
            value="" if initial is None else str(initial),
            type="number",
        )

        def apply(resolved: Any) -> None:
            guard[0] = True
            field.value = "" if resolved is None else str(resolved)
            guard[0] = False

        self.state.bind(value, apply)
        return Vertical(
            Static(RichText(caption), classes="a2ui-label"),
            field,
            classes="a2ui-field",
        )
