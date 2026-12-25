"""Where the collector's external files live: the native loopback helper,
``fpcalc``, the ONNX models and the packaged app's own data folder.

There are two layouts. In a **source checkout** the helper is built under
``native/``, the models sit in the gitignored ``.scratch/models/`` and
``fpcalc`` is on ``PATH``. In the **packaged app** (a PyInstaller one-folder
build, ``packaging/``) the helper and ``fpcalc`` ship inside the bundle, while
the models and everything the app writes go to ``%LOCALAPPDATA%\\music-intel``:
the bundle folder is replaced by every update and removed on uninstall.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

_CHECKOUT = Path(__file__).resolve().parents[2]
_APP_DIR_NAME = "music-intel"


def is_packaged() -> bool:
    """True inside the PyInstaller build, which sets both attributes."""
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def _bundled_bin(name: str) -> Path:
    return Path(sys._MEIPASS) / "bin" / name  # type: ignore[attr-defined]


def app_home() -> Path:
    """The packaged app's per-user folder. It does not depend on the working
    directory, which for an app started at login is ``system32``."""
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / "AppData" / "Local"
    return root / _APP_DIR_NAME


def loopback_helper_path() -> Path:
    name = "wasapi_loopback_helper.exe"
    if is_packaged():
        return _bundled_bin(name)
    return _CHECKOUT / "native" / "wasapi_loopback_helper" / name


def models_dir() -> Path:
    if is_packaged():
        return app_home() / "models"
    return _CHECKOUT / ".scratch" / "models"


def fpcalc_command() -> str:
    """The bundled binary's path, or the bare name to be found on ``PATH``."""
    if is_packaged():
        return str(_bundled_bin("fpcalc.exe"))
    return "fpcalc"


@dataclass(frozen=True)
class SharedBaseAddress:
    """Where a friend's app sends (#265). Not a secret: the key opens nothing
    without a personal code. ``owner`` is the name the app's texts use."""

    url: str
    key: str
    owner: str


def shared_base_address() -> SharedBaseAddress | None:
    """``shared_base.json``, put into the bundle by ``packaging/build.ps1``.
    ``None`` in a checkout and in a build made without an address."""
    if not is_packaged():
        return None
    path = Path(sys._MEIPASS) / "shared_base.json"  # type: ignore[attr-defined]
    if not path.is_file():
        return None
    return SharedBaseAddress(**json.loads(path.read_text(encoding="utf-8-sig")))
