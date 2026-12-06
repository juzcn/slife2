"""The fixed strip a blocking surface waits in.

A surface is a question, so it waits where the window's other questions wait:
between the transcript and the plan strip, above the prompt.  It used to be a
modal over the whole window, which hid the conversation the question is about
and the prompt it will continue from; the strip keeps both in view.

The panel is the scroller, like `QuestionStrip`: a form taller than the cap
scrolls inside it rather than pushing the transcript off the screen.  Its border
carries the title and the keys hint, so the body is the surface and nothing
else.  The screen knows nothing about A2UI — it asks the registry for a renderer
by `kind` and hands it the submit callback that ends the question.
"""

from __future__ import annotations

import json
from typing import Any

from rich.text import Text as RichText
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.message import Message as TextualMessage
from textual.widget import Widget
from textual.widgets import Static

from slife2.libs.harness.i18n import t
from slife2.tui.surface.registry import SurfaceRenderer
from slife2.tui.widgets import ChatView, HistoryInput


class SurfacePanel(VerticalScroll):
    """One blocking surface, drawn above the plan strip.

    Submit is the renderer's: a Button posts `Submitted(action)`.  Esc is the
    panel's: `Cancelled` is a cancellation, which the server returns to the
    model as a cancellation rather than a failure.

    **A surface nobody can answer is still escapable.**  The footer hint is in
    the border, so every surface says how to leave it; the submit button is the
    plugin's contract (`slife2.libs.a2ui.validate` refuses one that has none).
    """

    can_focus = True

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    class Submitted(TextualMessage):
        """The renderer resolved an action from a pressed Button."""

        def __init__(self, panel: SurfacePanel, action: dict[str, Any]) -> None:
            self.panel = panel
            self.action = action
            super().__init__()

    class Cancelled(TextualMessage):
        """The person left without submitting — `Esc`, or the turn ended."""

        def __init__(self, panel: SurfacePanel) -> None:
            self.panel = panel
            super().__init__()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._renderer: SurfaceRenderer | None = None
        self._body: Widget | None = None
        #: What had the keys before the surface asked for them: the prompt, or a
        #: watch screen's transcript.  `Esc` and a submit both end in focus
        #: coming back here, which is where the person was.
        self._previous_focus: Widget | None = None
        self.display = False

    @property
    def active(self) -> bool:
        """Whether a surface is waiting for an answer."""
        return self._renderer is not None

    # --- the question --------------------------------------------------------

    def show(self, title: str, renderer: SurfaceRenderer) -> None:
        """Mount *renderer*'s body and put the question on screen."""
        self._renderer = renderer
        self.border_title = RichText(title)
        self.border_subtitle = RichText(t("surface_hint"))
        self._previous_focus = self.screen.focused
        self._body = renderer.render(self._submit)
        self.display = True
        self.mount(self._body)
        self.call_after_refresh(self._focus_first)

    def close(self) -> None:
        """Take the question down, dispose its state, and give the keys back."""
        body, self._body = self._body, None
        # **`is_mounted` is not the question.**  `show` registers the body as a
        # child immediately, but Textual sets `is_mounted` only when its mount
        # message is processed — so a surface replaced in the same turn as it
        # was shown skipped this removal and both forms stayed in the panel
        # (`remove()` queues the prune, which the body processes on mounting).
        if body is not None:
            body.remove()
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.dispose()
        self.border_title = None
        self.border_subtitle = None
        self.display = False
        self._restore_focus()

    def action_cancel(self) -> None:
        """Leave without an answer — the panel's `Esc`."""
        self.post_message(self.Cancelled(self))

    def _submit(self, action: dict[str, Any]) -> None:
        """The renderer's callback: one Button's resolved action."""
        self.post_message(self.Submitted(self, action))

    def _focus_first(self, attempt: int = 0) -> None:
        """Put the keys in the first thing that can take them.

        A form opens on its first field, and a confirmation on its button, so a
        person who pressed nothing yet can type or press `Enter` immediately.
        A surface with no focusable component focuses the panel, which keeps
        `Esc` and the wheel working without inventing a control.

        **The body mounts a frame after `show`.**  A refresh can land before
        its children exist, and then this finds nothing to focus — the keys
        stay on the prompt and the panel is mouse-only until somebody clicks a
        field.  The retry gives the mount its next frames; only a surface that
        truly has no focusable component settles for the panel.
        """
        if not self.is_mounted or not self.active:
            return
        # Someone — the first attempt, or the person — already has the keys
        # inside the panel: do not take them back.
        focused = self.screen.focused
        if (
            focused is not None
            and focused is not self
            and self in list(focused.ancestors)
        ):
            return
        for widget in self.query("*"):
            if widget.can_focus and widget.display and not widget.disabled:
                widget.focus()
                return
        if attempt < 5:
            self.call_after_refresh(self._focus_first, attempt + 1)
        else:
            self.focus()

    def _restore_focus(self) -> None:
        # **`is_mounted` is sticky.**  Textual does not clear it when a widget
        # is removed, so a picker that was focused when the surface opened and
        # closed on the blur still answers `True` here — and focusing it does
        # nothing, leaving the keys wherever the removal dropped them.
        # `parent` is the live answer: a removed widget has none.
        previous = self._previous_focus
        self._previous_focus = None
        if previous is not None and previous.parent is not None:
            previous.focus()
            return
        prompt = self.screen.query_one_optional(HistoryInput)
        if prompt is not None and prompt.parent is not None:
            prompt.focus()
        else:
            transcript = self.screen.query_one_optional(ChatView)
            if transcript is not None and transcript.parent is not None:
                transcript.focus()

    def on_unmount(self) -> None:
        """A panel taken down with its screen still owns its renderer."""
        renderer, self._renderer = self._renderer, None
        if renderer is not None:
            renderer.dispose()


class FallbackRenderer:
    """An unknown surface kind, drawn as its payload rather than dropped."""

    def __init__(self, kind: str, payload: dict[str, Any]) -> None:
        self._kind = kind
        self._payload = payload

    def render(self, submit) -> Widget:
        body = json.dumps(self._payload, ensure_ascii=False, indent=2)
        return Static(
            RichText(
                f"This window has no renderer for {self._kind!r} surfaces.\n\n{body}"
            ),
            classes="a2ui-text",
        )

    def dispose(self) -> None:
        return None
