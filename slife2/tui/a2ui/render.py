"""A2UI components as Textual widgets.

The component registry is the terminal's half of the catalog: `Text` becomes a
`Static`, `TextField` an `Input`, a `Button` a Textual `Button`, and so on.  This
module only maps and binds; `a2ui-core` (`state.py`) resolves the expressions,
evaluates the bindings, and produces the action payload.

**Layout uses the non-expanding groups, not `Vertical`/`Horizontal`.**  Those
are `1fr` in both axes and clip their overflow, so a Row nested in a Row was
given a single column and its buttons were drawn outside the parent and cut
away — the "empty containers" a form with buttons in a Row showed.  `Column`
and `Row` mean "as tall as its content" in A2UI, which is what `VerticalGroup`
and `HorizontalGroup` are; a Row child with a `weight` takes its fraction of
the width.

**The surface is laid out for a character grid, not for a page.**  A field is
one line — its label beside it, not above it — and every control is one row:
Textual's compact modes for the input, the checkbox and the button, and the
renderer's own bar for the `Slider` (Textual has none), moved by the arrow keys,
Home/End and a click.  The exceptions are `longText`, a three-row `TextArea`
with its label above it, and a multiple-selection group, whose label sits above
its checkboxes.  A stack spends no blank rows between its children, and a
`Card` is a left rule rather than a box: a box costs two rows before it holds
anything, which a form of three fields cannot pay on a terminal.

**Typography is the terminal's.**  Body text is the ordinary colour, a caption
is muted and italic, a field label is muted, a link is underlined amber, and
the primary action is bold on the accent.  What the model wrote stays the
characters it wrote: no text is parsed as Textual markup, and a Button's label
is handed over as literal `Content` (Textual's own Button would read a string
label as markup).

Text is drawn as `rich.text.Text`, never as Textual markup: model-provided text
is data, and a pair of brackets in it must not become a style.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from rich.text import Text as RichText
from textual import events
from textual.binding import Binding
from textual.containers import HorizontalGroup, VerticalGroup
from textual.content import Content
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Rule,
    Select,
    Static,
    TextArea,
)

from slife2.libs.harness.i18n import t
from slife2.tui.a2ui.state import SurfaceState
from slife2.tui.theme import GLYPHS, PALETTE

Submit = Callable[[dict[str, Any]], None]

#: The A2UI alignment words an axis shares, and the terminal's own words.
#: `start`/`center`/`end` are the catalog's `justify` and `align` values; the
#: catalog's spacing words (`spaceBetween`, ...) have no terminal equivalent and
#: are left at the default rather than guessed at.
_ALIGN = {
    "start": ("left", "top"),
    "center": ("center", "middle"),
    "end": ("right", "bottom"),
}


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
    """A checkbox drawn the terminal way: `[ ]` off, `[✓]` on.

    Textual's `ToggleButton` draws a filled block with an `X` inside that is
    dim when off — a toggle look, not the bracket-and-tick a terminal form has
    used for decades.  The marker is replaced here; the label, the focus
    handling, the value and the change message stay Textual's.  `_button` is
    the seam `ToggleButton.render` reads, and the bracket pair makes the off
    state empty, which its public `BUTTON_*` characters cannot do (they always
    print something inside).
    """

    def __init__(self, callback, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._callback = callback

    @property
    def _button(self) -> Content:
        style = self.get_visual_style("toggle--button")
        inner = GLYPHS["check"] if self.value else " "
        return Content.assemble(("[", style), (inner, style), ("]", style))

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


class _CallbackTextArea(TextArea):
    def __init__(self, callback, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._callback = callback

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self._callback(event)


def _nice_unit(span: float) -> float:
    """A step a person can count: 1, 2 or 5 times a power of ten."""
    raw = span / 20.0
    if raw <= 0:
        return 1.0
    power = 10 ** math.floor(math.log10(raw))
    for multiple in (1, 2, 5, 10):
        if raw <= multiple * power:
            return multiple * power
    return 10 * power


class _Slider(Static, can_focus=True):
    """A one-row terminal slider: a bar, a value, and the arrow keys.

    Textual has no Slider widget, and a character grid has no thumb to drag:
    the bar is the control.  Left/Right move by the catalog's `steps` (or a
    twentieth of the range), Home/End go to the bounds, and a click on the bar
    takes the value under the pointer.  `min`/`max` are real here — they clamp
    and position — rather than a caption.
    """

    BINDINGS = [
        Binding("left", "previous", "Lower", show=False),
        Binding("right", "next", "Higher", show=False),
        Binding("home", "lowest", "Minimum", show=False),
        Binding("end", "highest", "Maximum", show=False),
    ]

    def __init__(
        self,
        value: Any,
        minimum: Any,
        maximum: Any,
        steps: Any,
        callback: Callable[[_Slider], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.minimum = float(minimum) if minimum is not None else 0.0
        self.maximum = float(maximum) if maximum is not None else self.minimum + 1.0
        if self.maximum <= self.minimum:
            self.maximum = self.minimum + 1.0
        span = self.maximum - self.minimum
        self._steps = int(steps) if isinstance(steps, int) and steps >= 1 else 0
        self._unit = span / self._steps if self._steps else _nice_unit(span)
        initial = float(value) if value is not None else self.minimum
        # A stepped slider's model value lives on the grid; a continuous one
        # keeps the value it was given, even if it is not on an arrow's step.
        self._value = self._quantize(initial) if self._steps else self._clamp(initial)
        self._callback = callback

    @property
    def value(self) -> int | float:
        """The value as an int when it is whole, else a float.

        The bar shows a whole number in whole-number steps, so the action
        context gets the same int whether or not the user moved it; a
        fractional value stays a float.  Keeping the bound model on this value
        (`_slider` writes it back) is what makes the JSON type independent of
        the interaction.
        """
        if self._value.is_integer():
            return int(self._value)
        return self._value

    def set_value(self, value: float, *, notify: bool = True) -> None:
        """Move to *value*, clamped and snapped; tell the model when asked."""
        snapped = self._quantize(value)
        if snapped == self._value:
            return
        self._value = snapped
        self.refresh()
        if notify:
            self._callback(self)

    # --- the bar -------------------------------------------------------------

    def _clamp(self, value: float) -> float:
        return min(max(value, self.minimum), self.maximum)

    def _quantize(self, value: float) -> float:
        value = self._clamp(value)
        if self._steps:
            unit = (self.maximum - self.minimum) / self._steps
        else:
            unit = self._unit
        snapped = self.minimum + round((value - self.minimum) / unit) * unit
        return round(self._clamp(snapped), 10)

    def _shown(self) -> str:
        if self._unit >= 1:
            return str(int(round(self._value)))
        digits = 1 if self._unit >= 0.1 else 2
        return f"{self._value:.{digits}f}"

    def _bar_width(self) -> int:
        return max(1, (self.content_size.width or 40) - len(self._shown()) - 1)

    def render(self) -> RichText:
        shown = self._shown()
        bar_width = self._bar_width()
        span = self.maximum - self.minimum
        filled = round((self._value - self.minimum) / span * bar_width)
        filled = min(max(filled, 0), bar_width)
        line = RichText()
        line.append("█" * filled, style=PALETTE["amber"])
        line.append("░" * (bar_width - filled), style=PALETTE["border-dim"])
        line.append(" " + shown, style=PALETTE["text"])
        return line

    # --- the keys and the pointer -------------------------------------------

    def action_previous(self) -> None:
        self.set_value(self._value - self._unit)

    def action_next(self) -> None:
        self.set_value(self._value + self._unit)

    def action_lowest(self) -> None:
        self.set_value(self.minimum)

    def action_highest(self) -> None:
        self.set_value(self.maximum)

    def on_click(self, event: events.Click) -> None:
        bar_width = self._bar_width()
        if not 0 <= event.x < bar_width:
            return
        fraction = event.x / max(bar_width - 1, 1)
        self.set_value(self.minimum + fraction * (self.maximum - self.minimum))


class A2uiRenderer:
    """Builds one surface's widget tree and maps its buttons to actions."""

    def __init__(self, payload: dict[str, Any], catalog_setting: str = "terminal"):
        self.state = SurfaceState(payload, catalog_setting)

    def render(self, submit: Submit) -> Widget:
        """The surface's component tree, ready for the panel to compose.

        The panel is the scroller, so this returns the body itself: a surface
        that fits is drawn whole, and one that does not scrolls inside the
        panel rather than growing past it.
        """
        root = self.state.component("root")
        if root is None:
            return VerticalGroup(
                Static(RichText("The surface has no root.")),
                classes="a2ui-column",
            )
        return self._component("root", submit)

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
            return self._layout(kind, component_id, props, submit)
        if kind == "Card":
            child = props.get("child")
            body: Widget = (
                self._component(child, submit)
                if isinstance(child, str)
                else Static(RichText("(empty card)"))
            )
            return VerticalGroup(body, classes="a2ui-card")
        if kind == "Divider":
            orientation = (
                "vertical" if props.get("axis") == "vertical" else "horizontal"
            )
            return Rule(orientation, classes="a2ui-divider")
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

    # --- layout --------------------------------------------------------------

    def _layout(
        self,
        kind: str,
        component_id: str,
        props: dict[str, Any],
        submit: Submit,
    ) -> Widget:
        """A Row or Column: children in order, sized by their own `weight`."""
        children: list[Widget] = []
        for child_id in self.state.children(component_id):
            child = self._component(child_id, submit)
            child.add_class("a2ui-row-item" if kind == "Row" else "a2ui-stack-item")
            self._size(kind, child_id, child)
            children.append(child)
        if kind == "Row":
            row = HorizontalGroup(*children, classes="a2ui-row")
            self._align(row, props.get("justify"), horizontal=True)
            self._align(row, props.get("align"), horizontal=False)
            return row
        column = VerticalGroup(*children, classes="a2ui-column")
        self._align(column, props.get("align"), horizontal=True)
        return column

    def _size(self, kind: str, child_id: str, widget: Widget) -> None:
        """A Row child's width: its `weight`, or its own content.

        **Textual's default width is `1fr`.**  Two `Text` children in a Row
        therefore split the row between them, the second is pushed past the
        clip, and the row reads as empty containers — the failure a form with
        its controls in a Row showed.  A2UI's Row is content-sized unless
        `weight` says otherwise, so a leaf with an intrinsic width is `auto`;
        containers and fields keep the fraction, which is what lets a field
        fill the space beside a button.

        A Column's weight has no axis to spend — the column is as tall as its
        content — so it is left alone rather than applied to a number with no
        meaning.
        """
        if kind != "Row":
            return
        child = self.state.component(child_id)
        if child is None:
            return
        weight = child.properties.get("weight")
        if (
            isinstance(weight, (int, float))
            and not isinstance(weight, bool)
            and weight > 0
        ):
            widget.styles.width = f"{weight:g}fr"
            return
        if child.type in {"Text", "CheckBox", "Button", "Divider"}:
            widget.styles.width = "auto"

    def _align(self, widget: Widget, value: Any, *, horizontal: bool) -> None:
        pair = _ALIGN.get(value) if isinstance(value, str) else None
        if pair is None:
            return
        if horizontal:
            widget.styles.align_horizontal = pair[0]
        else:
            widget.styles.align_vertical = pair[1]

    # --- leaves --------------------------------------------------------------

    def _text(self, props: dict[str, Any]) -> Static:
        value = props.get("text")
        caption = props.get("variant") == "caption"
        # The terminal's typography is what says what a piece of text is: a
        # caption is muted and italic, body text is the ordinary colour.  A
        # model's own brackets and asterisks stay the characters it wrote.
        style = f"italic {PALETTE['muted']}" if caption else PALETTE["text"]
        initial = self.state.resolve(value)
        widget = Static(
            RichText("" if initial is None else str(initial), style=style),
            classes="a2ui-text a2ui-caption" if caption else "a2ui-text",
        )

        def apply(resolved: Any) -> None:
            widget.update(
                RichText("" if resolved is None else str(resolved), style=style)
            )

        self.state.bind(value, apply)
        return widget

    def _button(
        self, component_id: str, props: dict[str, Any], submit: Submit
    ) -> Button:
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

        variant = props.get("variant") or "default"
        classes = "a2ui-button"
        if variant == "borderless":
            # The catalog's borderless variant is a link, and a link is amber
            # text; the other two are buttons and wear the terminal's brackets,
            # because a one-row control with only a dark background reads as
            # plain text.
            classes += " a2ui-borderless"
            shown = label or t("surface_submit")
        else:
            shown = f"[ {label or t('surface_submit')} ]"
        button = _CallbackButton(
            pressed,
            # **A literal `Content`, not a string.**  Textual's Button parses a
            # str label as markup, so our brackets vanished (`[ Save ]` reads as
            # a style tag) and a model's own `[bold]` would style the button.
            # `Content(text)` is the literal form.
            label=Content(shown),
            variant="primary" if variant == "primary" else "default",
            compact=True,
            classes=classes,
        )
        # Textual's Button pads its label with a blank row above and below
        # (`line-pad: 1`); a one-row grid has no row to give.  Compact mode
        # removes the border, and this restores the property's own default.
        button.styles.line_pad = 0
        return button

    def _field_row(self, caption: Any, control: Widget) -> Widget:
        """One field on one line: the label column, then the control.

        A web form puts the label above its input; a character grid pays a
        whole row for that, and a form of five fields pays five.  Beside it is
        the terminal's own shape, and the label column is a fixed width
        (`app.tcss`) so every control in a stack starts at the same column; a
        label too long for it is ellipsised, with the full text as its tooltip.
        """
        text = "" if caption is None else str(caption)
        label = Static(
            RichText(text),
            classes="a2ui-label a2ui-field-label",
        )
        if text:
            label.tooltip = text
        return HorizontalGroup(label, control, classes="a2ui-field")

    def _text_field(self, props: dict[str, Any]) -> Widget:
        label = self.state.resolve(props.get("label"))
        value = props.get("value")
        initial = self.state.resolve(value)
        placeholder = self.state.resolve(props.get("placeholder"))
        variant = props.get("variant") or "shortText"
        if variant == "longText":
            return self._long_text_field(label, value, initial, placeholder)
        guard = [False]
        #: **The user's own keystrokes must not be echoed back into the
        #: widget.**  `state.write` notifies the subscription synchronously,
        #: and applying that notification to the `Input` would set its value
        #: again — which posts another `Changed`, which writes again.  Two
        #: keystrokes in flight (`J`, then `Ju`) make the echoes cross and the
        #: window spins forever; the flag says "this notification is the echo
        #: of the value already on screen".
        echo = [False]

        def changed(event: Input.Changed) -> None:
            if guard[0]:
                return
            echo[0] = True
            try:
                self.state.write(value, event.value)
            finally:
                echo[0] = False

        field = _CallbackInput(
            changed,
            value="" if initial is None else str(initial),
            placeholder="" if placeholder is None else str(placeholder),
            password=variant == "obscured",
            type="number" if variant == "number" else "text",
            compact=True,
            classes="a2ui-input",
        )

        def apply(resolved: Any) -> None:
            if echo[0]:
                return
            text = "" if resolved is None else str(resolved)
            if field.value == text:
                return
            guard[0] = True
            field.value = text
            guard[0] = False

        self.state.bind(value, apply)
        return self._field_row(label, field)

    def _long_text_field(
        self, label: Any, value: Any, initial: Any, placeholder: Any
    ) -> Widget:
        """`longText` is a multi-line box, with its label above it.

        An inline label column works for a one-line control; a paragraph needs
        the width, so this is the one field that spends a row on its caption.
        Enter inserts a newline and Tab leaves the box, which is what `longText`
        is for.
        """
        guard = [False]
        # The text field's echo rule (`_text_field`), for the area's content.
        echo = [False]

        def changed(event: TextArea.Changed) -> None:
            if guard[0]:
                return
            echo[0] = True
            try:
                self.state.write(value, event.text_area.text)
            finally:
                echo[0] = False

        area = _CallbackTextArea(
            changed,
            text="" if initial is None else str(initial),
            placeholder="" if placeholder is None else str(placeholder),
            tab_behavior="focus",
            classes="a2ui-textarea",
        )

        def apply(resolved: Any) -> None:
            if echo[0]:
                return
            text = "" if resolved is None else str(resolved)
            if area.text == text:
                return
            guard[0] = True
            area.text = text
            guard[0] = False

        self.state.bind(value, apply)
        caption = Static(
            RichText("" if label is None else str(label)),
            classes="a2ui-label a2ui-legend",
        )
        return VerticalGroup(caption, area, classes="a2ui-field")

    def _check_box(self, props: dict[str, Any]) -> Widget:
        label = self.state.resolve(props.get("label"))
        value = props.get("value")
        initial = self.state.resolve(value)
        guard = [False]
        # The text field's echo rule, for the same reason (`_text_field`).
        echo = [False]

        def changed(event: Checkbox.Changed) -> None:
            if guard[0]:
                return
            echo[0] = True
            try:
                self.state.write(value, bool(event.value))
            finally:
                echo[0] = False

        box = _CallbackCheckbox(
            changed,
            label="" if label is None else str(label),
            value=bool(initial),
            compact=True,
            classes="a2ui-checkbox",
        )

        def apply(resolved: Any) -> None:
            if echo[0]:
                return
            wanted = bool(resolved)
            if box.value == wanted:
                return
            guard[0] = True
            box.value = wanted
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
                pairs.append(("" if option_label is None else str(option_label), value))
        value = props.get("value")
        resolved = self.state.resolve(value)
        if isinstance(resolved, str):
            # The catalog's `value` is a string list, but a model that writes
            # one string still gets it shown rather than silently unselected.
            selected = [resolved]
        elif isinstance(resolved, list):
            selected = [str(item) for item in resolved]
        else:
            selected = []
        variant = props.get("variant") or "mutuallyExclusive"

        if variant == "multipleSelection":
            # **A column of checkboxes, not a selection list.**  The terminal's
            # multiple choice is `[ ]`/`[✓]` rows; Textual's `SelectionList`
            # draws the same `X` block as its `Checkbox` and spends a border
            # around them, both the web-ish chrome this renderer avoids.
            values = [option_value for _, option_value in pairs]
            boxes: list[_CallbackCheckbox] = []
            guard = [False]
            # The text field's echo rule (`_text_field`): a toggle's own write
            # must not come back and set the checkboxes under the user.
            echo = [False]

            def box_changed(_: Checkbox.Changed) -> None:
                if guard[0]:
                    return
                echo[0] = True
                try:
                    self.state.write(
                        value,
                        [
                            item
                            for item, box in zip(values, boxes, strict=False)
                            if box.value
                        ],
                    )
                finally:
                    echo[0] = False

            for option_label, option_value in pairs:
                boxes.append(
                    _CallbackCheckbox(
                        box_changed,
                        label=option_label,
                        value=option_value in selected,
                        compact=True,
                        classes="a2ui-checkbox",
                    )
                )
            picker: Widget = VerticalGroup(*boxes, classes="a2ui-choices")

            def apply(resolved: Any) -> None:
                if echo[0]:
                    return
                if isinstance(resolved, list):
                    chosen = {str(item) for item in resolved}
                elif isinstance(resolved, str):
                    chosen = {resolved}
                else:
                    chosen = set()
                wanted = [option_value in chosen for option_value in values]
                if [box.value for box in boxes] == wanted:
                    return
                guard[0] = True
                for box, state in zip(boxes, wanted, strict=False):
                    box.value = state
                guard[0] = False

            self.state.bind(value, apply)
            caption = Static(
                RichText("" if label is None else str(label)),
                classes="a2ui-label a2ui-legend",
            )
            return VerticalGroup(caption, picker, classes="a2ui-field")

        def select_changed(event: Select.Changed) -> None:
            chosen = event.value
            # **Write back the shape the model used.**  A single choice bound
            # to a scalar stays a scalar; one bound to a list stays a list.
            # Otherwise a surface whose data model wrote `"vanilla"` would start
            # returning a list the moment somebody touched the picker.
            current = self.state.resolve(value)
            if isinstance(current, str):
                self.state.write(value, "" if chosen is Select.NULL else str(chosen))
            else:
                self.state.write(value, [] if chosen is Select.NULL else [str(chosen)])

        picker = _CallbackSelect(
            select_changed,
            pairs,
            value=selected[0] if selected else Select.NULL,
            allow_blank=True,
            compact=True,
            classes="a2ui-select",
        )
        option_values = [option_value for _, option_value in pairs]

        def apply(resolved: Any) -> None:
            # **The picker follows its path like every other control.**  Without
            # this, another write to the same path (a second control, a data
            # model update) left the visible selection behind: the form
            # submitted a value it did not show.  Setting the value posts a
            # `Changed` that writes the same value back; the second `apply`
            # finds it already shown and stops, so the echo settles.
            if isinstance(resolved, list):
                wanted = str(resolved[0]) if resolved else ""
            elif isinstance(resolved, str):
                wanted = resolved
            else:
                wanted = ""
            target = wanted if wanted in option_values else Select.NULL
            if picker.value != target:
                picker.value = target

        self.state.bind(value, apply)
        return self._field_row(label, picker)

    def _slider(self, props: dict[str, Any]) -> Widget:
        """The catalog's Slider as the terminal's own control: a one-row bar.

        Textual has no slider, and a character grid cannot drag a thumb, so
        `_Slider` draws the bar, steps with the arrow keys and reads a click.
        `min` (absent means 0), `max` and `steps` are the control's bounds and
        grid rather than a caption.  A bound number is clamped and snapped to
        that grid, and the normalised value is written back: the action context
        must resolve what the bar shows, not the number it was handed.
        """
        label = self.state.resolve(props.get("label"))
        value = props.get("value")
        initial = self.state.resolve(value)
        minimum = props.get("min")
        if minimum is None:
            minimum = 0
        maximum = props.get("max")
        steps = props.get("steps")
        caption = " ".join(
            part
            for part in (
                "" if label is None else str(label),
                f"({minimum}–{maximum})" if maximum is not None else "",
            )
            if part
        )
        echo = [False]

        def changed(slider: _Slider) -> None:
            echo[0] = True
            try:
                self.state.write(value, slider.value)
            finally:
                echo[0] = False

        slider = _Slider(
            initial,
            minimum,
            maximum,
            steps,
            changed,
            classes="a2ui-slider",
        )

        def apply(resolved: Any) -> None:
            if echo[0] or resolved is None:
                return
            slider.set_value(float(resolved), notify=False)
            # Keep the model on the bar's own value: snapped to `steps`,
            # clamped to the bounds, and an int when whole.  A numerically
            # equal write does not notify subscribers, so this cannot echo.
            self.state.write(value, slider.value)

        self.state.bind(value, apply)
        # `bind` subscribes but does not deliver the initial value to `apply`.
        if initial is not None:
            apply(initial)
        return self._field_row(caption, slider)
