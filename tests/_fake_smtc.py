"""A stand-in for Windows' media sessions (``winsdk``), which CI does not have."""

from __future__ import annotations

import sys
import types


def done(value):
    async def op():
        return value

    return op()


class FakeSession:
    def __init__(self, app_id: str, title: str, artist: str) -> None:
        self.source_app_user_model_id = app_id
        self.refusals = 0
        self.show(title, artist)

    def show(self, title: str, artist: str) -> None:
        self._props = types.SimpleNamespace(title=title, artist=artist)

    def try_get_media_properties_async(self):
        if self.refusals:
            self.refusals -= 1
            raise OSError("the app is changing tracks")
        return done(self._props)

    def get_playback_info(self):
        return types.SimpleNamespace(playback_status="playing")


def install(monkeypatch, sessions: list[FakeSession]) -> None:
    """Make ``sessions`` (read live, so a test may change the list) the ones
    Windows reports."""
    manager = types.SimpleNamespace(get_sessions=lambda: sessions)
    control = types.ModuleType("winsdk.windows.media.control")
    control.GlobalSystemMediaTransportControlsSessionManager = types.SimpleNamespace(
        request_async=lambda: done(manager)
    )
    control.GlobalSystemMediaTransportControlsSessionPlaybackStatus = types.SimpleNamespace(
        PLAYING="playing"
    )
    for name in ("winsdk", "winsdk.windows", "winsdk.windows.media"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "winsdk.windows.media.control", control)
