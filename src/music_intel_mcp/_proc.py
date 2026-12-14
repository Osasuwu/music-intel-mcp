"""Subprocess spawn flags shared by the capture path's console children.

The collector runs under ``pythonw`` (no console). Windows gives every console
child of a console-less parent a new, foreground terminal window unless it is
spawned with ``CREATE_NO_WINDOW`` -- one window per captured track for the
WASAPI helper and ``fpcalc``.
"""

from __future__ import annotations

import sys

CREATE_NO_WINDOW = 0x08000000
"""``subprocess.CREATE_NO_WINDOW``; spelled out so it exists off Windows."""


def no_window_flags() -> int:
    """``creationflags`` that keep a console child windowless on Windows."""
    return CREATE_NO_WINDOW if sys.platform == "win32" else 0
