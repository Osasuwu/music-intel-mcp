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
import sys

import pytest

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
