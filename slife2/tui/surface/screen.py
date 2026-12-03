"""The generic modal a surface is drawn in.

A surface envelope says `blocking`, so the window shows it as a question: a
modal with a title, the renderer's body, and an Esc-to-cancel footer.  The
screen knows nothing about A2UI — it asks the registry for a renderer by `kind`
and hands it the submit callback that dismisses with the user's action.
"""

from __future__ import annotations

import json
from typing import Any

from rich.text import Text as RichText
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widgets import Static

from slife2.tui.surface.registry import SurfaceRenderer


class SurfaceScreen(ModalScreen[dict[str, Any] | None]):
    """One blocking surface, drawn by its kind's renderer.

    Submit is the renderer's: a Button calls `dismiss(action)`.  Esc is the
    screen's: `dismiss(None)` is a cancellation, which the server returns to the
    model as a cancellation rather than a failure.
    """

    DEFAULT_CSS = """
    SurfaceScreen {
        align: center middle;
    }
    SurfaceScreen #surface-dialog {
        width: 80%;
        max-width: 100;
        height: 80%;
        border: round $primary;
        background: $surface;
        padding: 1 2;
    }
    SurfaceScreen #surface-header {
        height: auto;
        text-style: bold;
        padding: 0 0 1 0;
    }
    SurfaceScreen #surface-footer {
        height: auto;
        color: $text-muted;
        padding: 1 0 0 0;
    }
    SurfaceScreen #a2ui-surface {
        height: 1fr;
    }
    SurfaceScreen .a2ui-card {
        border: round $secondary;
        padding: 1 2;
        margin: 1 0;
        height: auto;
    }
    SurfaceScreen .a2ui-field {
        height: auto;
        margin: 0 0 1 0;
    }
    SurfaceScreen .a2ui-label {
        height: auto;
        color: $text-muted;
    }
    SurfaceScreen .a2ui-button {
        margin: 1 1 0 0;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", priority=True),
    ]

    def __init__(self, kind: str, title: str, renderer: SurfaceRenderer) -> None:
        super().__init__()
        self._kind = kind
        self._title = title or f"{kind} surface"
        self._renderer = renderer

    def compose(self) -> ComposeResult:
        def submit(action: dict[str, Any]) -> None:
            self.dismiss(action)

        with Container(id="surface-dialog"):
            yield Static(RichText(self._title), id="surface-header")
            yield self._renderer.render(submit)
            yield Static(
                RichText("Esc cancels  ·  Tab moves focus"),
                id="surface-footer",
            )

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_unmount(self) -> None:
        self._renderer.dispose()


class FallbackRenderer:
    """An unknown surface kind, drawn as its payload rather than dropped."""

    def __init__(self, kind: str, payload: dict[str, Any]) -> None:
        self._kind = kind
        self._payload = payload

    def render(self, submit) -> Static:
        body = json.dumps(self._payload, ensure_ascii=False, indent=2)
        return Static(
            RichText(
                f"This window has no renderer for {self._kind!r} surfaces.\n\n{body}"
            )
        )

    def dispose(self) -> None:
        return None
