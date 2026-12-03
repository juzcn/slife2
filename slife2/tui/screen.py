"""The window's screen, with the one correction Textual's copy needs."""

from __future__ import annotations

from textual.geometry import Offset
from textual.screen import Screen
from textual.selection import Selection
from textual.widget import Widget


def _row_start(widget: Widget, start: Offset) -> Offset | None:
    """Where the rendered row *start.y* begins in the widget's text.

    A blank row — the empty line a trailing newline renders — has no segment to
    name a source offset, so it answers `None`.
    """
    if start.y >= widget.size.height:
        return None
    for segment in widget.render_line(start.y):
        style = segment.style
        if style is not None and style.meta:
            if "offset" in style.meta:
                x, y = style.meta["offset"]
                if y is not None:
                    return Offset(x, y)
    return None


class SlifeScreen(Screen[None]):
    """A screen whose copy cannot be taken down by a row that is not a line.

    A widget's content can end in a newline, which renders as an empty row
    `str.splitlines()` does not see, and a click in the bubble's left padding
    records the rendered row of a wrapped line rather than a line of the text.
    `Selection.extract` indexes the text with either, and a selection starting
    one row past its last line raises `IndexError` from the copy key, taking the
    window down (Textualize/textual#6708, open in every release through 8.2.8).

    **The rendered row knows the source offset it began at**, so the retry
    starts the selection there: a wrapped tail is copied rather than dropped,
    and a blank row contributes nothing because it has no segment to ask.  This
    override is the whole fix; delete it when Textual corrects the start line
    the way it already clamps the end.
    """

    def get_selected_text(self) -> str | None:
        """Get text under the selection, correcting a start on a rendered row."""
        if not self.selections:
            return None

        widget_text: list[str] = []
        for widget, selection in self.selections.items():
            # Filter out widgets that may have been removed since the text was selected
            if not widget.is_attached:
                continue
            try:
                selected_text_in_widget = widget.get_selection(selection)
            except IndexError:
                # Both ends are past the text's own lines (the fast path that
                # failed requires it), so each row is asked where it began.
                start = (
                    _row_start(widget, selection.start)
                    if selection.start is not None
                    else None
                )
                end = (
                    _row_start(widget, selection.end)
                    if selection.end is not None
                    else None
                )
                if (selection.start is not None and start is None) or (
                    selection.end is not None and end is None
                ):
                    continue
                try:
                    selected_text_in_widget = widget.get_selection(
                        Selection(start, end)
                    )
                except IndexError:
                    continue
            if selected_text_in_widget is not None:
                widget_text.extend(selected_text_in_widget)

        return "".join(widget_text).rstrip("\n")
