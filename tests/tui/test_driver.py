"""The Windows driver's terminal modes, where a hard kill leaves them on.

Textual's Windows driver writes escape sequences that the terminal turns into
mouse reports; what each mode reports decides what the window can do — and what
a shell inherits if the window dies before its shutdown path runs.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from slife2.tui.app import _windows_driver_class

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        sys.platform != "win32", reason="the quiet driver is the Windows one"
    ),
]


def _driver() -> Any:
    """The quiet driver, with just the output seam the mode writes use."""
    driver_class = _windows_driver_class()
    assert driver_class is not None
    driver: Any = object.__new__(driver_class)
    driver._mouse = True
    driver._written = []
    driver.write = driver._written.append
    driver.flush = lambda: None
    return driver


def test_a_drag_reports_while_its_button_is_held() -> None:
    """**A text selection is a drag, and `VT200_MOUSE` (1000) never reports
    one.**  It sends the press and the release and nothing between them, so no
    selection could form — the mode that adds a held button's motion is
    `BUTTON_EVENT_MOUSE` (1002).  Any-motion (1003) is still refused: a
    terminal left in it after a hard kill floods the shell."""
    driver = _driver()

    driver._enable_mouse_support()

    enabled = "".join(driver._written)
    assert "\x1b[?1002h" in enabled
    assert "\x1b[?1006h" in enabled
    assert "\x1b[?1003h" not in enabled

    driver._written.clear()
    driver._disable_mouse_support()
    disabled = "".join(driver._written)
    assert "\x1b[?1002l" in disabled
    assert "\x1b[?1006l" in disabled
