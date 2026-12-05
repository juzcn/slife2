"""The console input buffer, which outlives the window that owned it.

**A terminal answers questions as input.**  Textual asks a terminal for its
cursor position, its device attributes, and its colours, and reads the answers
as input events.  On Windows the console's input buffer is shared with the
shell that started the window: an answer still queued when the window exits is
read by the shell as typed text.  That is the wall of escape sequences on the
command line after a TUI exit — and pressing Enter tries to run it.

**Draining is one call, and only where the buffer is shared.**  A POSIX
terminal gives the shell no such queue to inherit, so the helper is a no-op
there.  It is called only for a windowed run, at the moment the window is
gone: a keystroke typed in the same instant is discarded too, which is the
smaller loss than a queued query answer.
"""

from __future__ import annotations

import sys

#: `STD_INPUT_HANDLE`, as the Windows API spells it.
_STD_INPUT_HANDLE = -10


def flush_console_input() -> None:
    """Discard input events queued for a window that has just exited."""
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [ctypes.c_uint32]
    kernel32.GetStdHandle.restype = ctypes.c_void_p
    kernel32.FlushConsoleInputBuffer.argtypes = [ctypes.c_void_p]
    kernel32.FlushConsoleInputBuffer.restype = ctypes.c_int

    handle = kernel32.GetStdHandle(_STD_INPUT_HANDLE & 0xFFFFFFFF)
    if handle not in (None, 0, ctypes.c_void_p(-1).value):
        kernel32.FlushConsoleInputBuffer(handle)
