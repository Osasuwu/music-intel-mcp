"""The Windows Core Audio readers behind the replay guards.

Windows-only and machine-local: it talks to the local Core Audio service, not
to a network API, and skips where there is no render endpoint (CI runners).

A reader that wraps an ``Activate`` result with ``ctypes.cast`` gets a second
Python owner of one COM reference: both release it when collected. Every guard
poll then over-released the interface it read; within a few hundred polls (a
replay run polls every 0.5 s) the object was freed under the reader and the
live run died with an access violation in ``_ctypes.pyd``, writing nothing.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import music_intel_mcp

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Core Audio is Windows-only")


def _default_render_endpoint():
    try:
        from pycaw.pycaw import AudioUtilities

        return AudioUtilities.GetDeviceEnumerator().GetDefaultAudioEndpoint(0, 1)
    except Exception:  # noqa: BLE001 -- the skip is the answer
        pytest.skip("no active render endpoint on this machine")


def _refs(p) -> int:
    n = p.AddRef()
    p.Release()
    return n - 1


@pytest.mark.parametrize("name", ["IAudioEndpointVolume", "IAudioSessionManager2"])
def test_an_activated_interface_holds_exactly_one_reference(name):
    """Dropping what ``_activate`` returned releases one reference, not two.

    An independent owner (a QueryInterface of the same object) watches the
    count: it must drop by exactly one. An over-release takes it to zero and
    frees the object under the watcher, so the old ``cast`` path reads back
    garbage here (or raises an access violation)."""
    from pycaw.api.audiopolicy import IAudioSessionManager2
    from pycaw.pycaw import IAudioEndpointVolume

    from music_intel_mcp.replay_guards import _activate

    iface = {
        "IAudioEndpointVolume": IAudioEndpointVolume,
        "IAudioSessionManager2": IAudioSessionManager2,
    }[name]
    activated = _activate(_default_render_endpoint(), iface)
    watcher = activated.QueryInterface(iface)
    before = _refs(watcher)
    del activated
    gc.collect()
    # Exact: a freed object reads back garbage, which a ">= 1" would accept.
    assert _refs(watcher) == before - 1


_FIRST_POLL = """
import sys
from pathlib import Path
from music_intel_mcp.replay_guards import (
    BoundedReader,
    build_replay_guards,
    com_thread_scope,
    read_render_peaks,
)
from music_intel_mcp.store import UserStore

if sys.argv[2] == "caller-multithreaded":
    scope = com_thread_scope()
    scope.__enter__()
assert "comtypes" not in sys.modules, "the premise: nothing has imported comtypes yet"
build_replay_guards(UserStore(Path(sys.argv[1])), browser_app_id="Chrome")()
BoundedReader(read_render_peaks, name="render peaks", thread_scope=com_thread_scope)()
"""


@pytest.mark.parametrize("caller", ["caller-plain", "caller-multithreaded"])
def test_the_first_poll_of_a_fresh_process_reads_the_endpoint(tmp_path, caller):
    """The guards' reads work when nothing imported comtypes before them (#354).

    comtypes initialises COM for the thread that first imports it. On a guard
    worker, already multithreaded, that import raised, and the audibility check
    counted the error as unmuted at every poll. A fresh process is the only
    place the first import can be seen: this one has comtypes loaded already."""
    _default_render_endpoint()  # skips where there is nothing to read
    # The child does not get pytest's `pythonpath`: without this it would run
    # whichever checkout is installed.
    src = str(Path(music_intel_mcp.__file__).resolve().parents[1])
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", _FIRST_POLL, str(tmp_path), caller],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        env={**os.environ, "PYTHONPATH": src},
    )
    assert run.returncode == 0, run.stderr
    journal = (tmp_path / "replay_guard_journal.jsonl").read_text(encoding="utf-8")
    checks = [r for r in map(json.loads, journal.splitlines()) if r["guard"] == "audibility"]
    assert len(checks) == 1
    assert "read error" not in checks[0]["reason"]
