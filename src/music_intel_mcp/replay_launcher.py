"""The replay browser's launcher (#325).

Spotify replay plays in a web-player tab of a dedicated browser profile, and
per-process loopback captures that browser's root process (#281). Finding the
root by exe name alone fails when the same browser also runs the user's daily
profile: two roots, and :func:`~music_intel_mcp.replay_spotify.
find_browser_root_pid` refuses to guess. The launcher removes the guess:

- the replay profile lives in its own ``--user-data-dir``
  (:func:`replay_profile_dir`), so its root is the one root process of the exe
  whose command line names that directory (:func:`find_profile_root_pid`);
- :func:`ensure_replay_browser` reuses a running instance of that profile or
  starts one at open.spotify.com, then waits for the pid and for the
  web player's Spotify Connect device. A first run waits for the user to log
  in to Spotify in the new window, so the device wait is long.

Chromium-family browsers only (Chrome, Edge, Brave): the profile and flags
are Chromium switches.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

_T = TypeVar("_T")

WEB_PLAYER_URL = "https://open.spotify.com"

CHROMIUM_FLAGS = (
    "--no-first-run",
    "--no-default-browser-check",
    # The web player starts playback on a Connect command, with no click on
    # the page; a fresh profile has no media engagement for the site yet.
    "--autoplay-policy=no-user-gesture-required",
)

DEFAULT_PID_WAIT_S = 30.0
DEFAULT_DEVICE_WAIT_S = 300.0
"""Long enough to log in to Spotify in the new window on a first run."""
DEFAULT_POLL_S = 3.0

_WEB_PLAYER_DEVICE_NAMES = {"chrome": "Web Player (Chrome)"}
"""Spotify's device name for the web player, by browser exe stem. Only the
names seen on a real account are listed; any other browser takes
``--device-name``."""


class ReplayBrowserError(RuntimeError):
    """The replay browser did not come up: no process, or no Connect device."""


@dataclass(frozen=True)
class ReplayBrowser:
    """A running replay browser: the root pid to capture, its web player's
    Connect device id, and whether this call started it."""

    pid: int
    device_id: str
    launched: bool


def default_device_name(exe_name: str) -> str | None:
    """The web player's Connect device name for ``exe_name``, or ``None`` when
    it is not known (the caller then needs an explicit name)."""
    return _WEB_PLAYER_DEVICE_NAMES.get(Path(exe_name).stem.lower())


def replay_profile_dir(exe_name: str, *, base: Path | None = None) -> Path:
    """The replay profile's ``--user-data-dir``: one per browser exe, under
    ``%LOCALAPPDATA%/music-intel/replay-browser`` unless ``base`` is given."""
    if base is None:
        local = os.environ.get("LOCALAPPDATA")
        root = Path(local) if local else Path.home() / ".local" / "share"
        base = root / "music-intel" / "replay-browser"
    return base / Path(exe_name).stem.lower()


def _same_path(a: str, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _user_data_dir(cmdline: list[str]) -> str | None:
    # Chromium reads a switch's value only in the ``--switch=value`` form.
    for arg in cmdline:
        if arg.startswith("--user-data-dir="):
            return arg.split("=", 1)[1].strip('"')
    return None


def find_profile_root_pid(
    processes: Iterable[Any],
    *,
    exe_name: str,
    profile_dir: Path,
    parent_name: Callable[[int], str | None],
) -> int | None:
    """The pid of the ``exe_name`` root process running ``profile_dir``, or
    ``None`` when no such instance runs. ``processes`` yields objects with
    ``info = {"pid", "name", "ppid", "cmdline"}`` (``psutil.process_iter``);
    ``parent_name`` maps a pid to its process name, ``None`` when gone.

    A root is a process whose parent is not ``exe_name`` itself; the browser's
    child processes (renderers, the audio service) are in its tree, which the
    capture includes. Several roots on one profile cannot happen while the
    browser keeps one instance per profile; if it does, :class:`LookupError`."""
    wanted = exe_name.lower()
    roots = []
    for proc in processes:
        info = proc.info
        if (info.get("name") or "").lower() != wanted:
            continue
        data_dir = _user_data_dir(info.get("cmdline") or [])
        if data_dir is None or not _same_path(data_dir, profile_dir):
            continue
        if (parent_name(info["ppid"]) or "").lower() != wanted:
            roots.append(info["pid"])
    if len(roots) > 1:
        pids = ", ".join(str(p) for p in roots)
        raise LookupError(f"several {exe_name} roots on {profile_dir} ({pids})")
    return roots[0] if roots else None


def launch_command(exe_path: Path, profile_dir: Path, url: str = WEB_PLAYER_URL) -> list[str]:
    """The command that starts the replay profile at ``url``."""
    return [str(exe_path), f"--user-data-dir={profile_dir}", *CHROMIUM_FLAGS, url]


def _wait_for(
    probe: Callable[[], _T | None],
    *,
    timeout_s: float,
    poll_s: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> _T | None:
    deadline = clock() + timeout_s
    while True:
        found = probe()
        if found is not None:
            return found
        if clock() >= deadline:
            return None
        sleep(poll_s)


def ensure_replay_browser(
    *,
    exe_path: Path,
    profile_dir: Path,
    find_pid: Callable[[], int | None],
    find_device: Callable[[], str | None],
    start: Callable[[list[str]], object] | None = None,
    notice: Callable[[str], None] = print,
    pid_wait_s: float = DEFAULT_PID_WAIT_S,
    device_wait_s: float = DEFAULT_DEVICE_WAIT_S,
    poll_s: float = DEFAULT_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> ReplayBrowser:
    """Reuse or start the replay profile, then wait for its root pid and its
    web player's Connect device.

    ``find_pid`` is :func:`find_profile_root_pid` over the live process list;
    ``find_device`` resolves the web player's device id, ``None`` while the
    account does not list it. A running instance is never started a second
    time: that would open another web-player tab in it. When the instance runs
    without a device, ``notice`` asks the user to open the web player in it.

    Raises :class:`ReplayBrowserError` when the process or the device does not
    appear in time."""
    start = start or _start_detached
    pid = find_pid()
    launched = False
    if pid is None:
        profile_dir.mkdir(parents=True, exist_ok=True)
        start(launch_command(exe_path, profile_dir))
        launched = True
        pid = _wait_for(find_pid, timeout_s=pid_wait_s, poll_s=poll_s, sleep=sleep, clock=clock)
        if pid is None:
            raise ReplayBrowserError(
                f"{exe_path.name} did not start on {profile_dir} within {pid_wait_s:.0f}s"
            )
    device = find_device()
    if device is None:
        if launched:
            notice(
                "replay browser started — log in to Spotify in its window if asked "
                f"(waiting up to {device_wait_s:.0f}s for the web player)"
            )
        else:
            notice(
                f"replay browser runs (pid {pid}) but its web player is not on the account — "
                f"open {WEB_PLAYER_URL} in it (waiting up to {device_wait_s:.0f}s)"
            )
        device = _wait_for(
            find_device, timeout_s=device_wait_s, poll_s=poll_s, sleep=sleep, clock=clock
        )
        if device is None:
            raise ReplayBrowserError(
                f"the web player did not appear on the account within {device_wait_s:.0f}s"
            )
    return ReplayBrowser(pid=pid, device_id=device, launched=launched)


def _start_detached(cmd: list[str]) -> subprocess.Popen[bytes]:
    """Start the browser so it outlives this process and owns no console."""
    return subprocess.Popen(  # noqa: S603 - the command is built by launch_command
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
    )


def resolve_browser_path(
    exe: str,
    *,
    app_path: Callable[[str], str | None] | None = None,
    which: Callable[[str], str | None] | None = None,
) -> Path | None:
    """The browser executable to start: ``exe`` itself when it is a path to a
    file, else the Windows "App Paths" registration of the exe name (where
    installers register Chrome and Edge, which are not on ``PATH``), else
    ``PATH``. ``None`` when none finds it."""
    import shutil

    candidate = Path(exe)
    if candidate.is_file():
        return candidate
    app_path = app_path or _registry_app_path
    which = which or shutil.which
    for found in (app_path(candidate.name), which(candidate.name)):
        if found and Path(found).is_file():
            return Path(found)
    return None


def _registry_app_path(exe_name: str) -> str | None:
    try:
        import winreg
    except ImportError:
        return None
    key_path = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe_name}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, key_path) as key:
                value, _ = winreg.QueryValueEx(key, None)
        except OSError:
            continue
        if value:
            return str(value).strip('"')
    return None
