"""While a replay runs, its browser is not the listener's (#361): the live
collector skips it and takes the track playing in another app."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from music_intel_mcp import cli, desktop_app, inference, nowplaying
from music_intel_mcp.live_identity import LiveIdentityResolver, SpotifyHistoryIndex
from music_intel_mcp.models import ListenEvent, TrackRef
from music_intel_mcp.replay_presence import announce_replay, running_replay_browser
from music_intel_mcp.store import UserStore


def _done(value):
    async def op():
        return value

    return op()


class _Session:
    def __init__(self, app_id: str, title: str, artist: str) -> None:
        self.source_app_user_model_id = app_id
        self._props = types.SimpleNamespace(title=title, artist=artist)

    def try_get_media_properties_async(self):
        return _done(self._props)

    def get_playback_info(self):
        return types.SimpleNamespace(playback_status="playing")


@pytest.fixture
def both_playing(monkeypatch):
    """SMTC lists the replay's Chrome tab first, then the listener's Edge tab;
    both tracks are in the listener's history, so both would be admitted."""
    sessions = [
        _Session("Chrome", "Replayed Song", "Old Artist"),
        _Session("MSEdge", "Heard Song", "New Artist"),
    ]
    manager = types.SimpleNamespace(get_sessions=lambda: sessions)
    control = types.ModuleType("winsdk.windows.media.control")
    control.GlobalSystemMediaTransportControlsSessionManager = types.SimpleNamespace(
        request_async=lambda: _done(manager)
    )
    control.GlobalSystemMediaTransportControlsSessionPlaybackStatus = types.SimpleNamespace(
        PLAYING="playing"
    )
    for name in ("winsdk", "winsdk.windows", "winsdk.windows.media"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "winsdk.windows.media.control", control)
    monkeypatch.setattr(nowplaying, "_process_id_for_app", lambda app_id: 1)
    return LiveIdentityResolver(
        history_index=SpotifyHistoryIndex.from_events(
            [
                ListenEvent(
                    played_at="2026-01-01T00:00:00+00:00",
                    source="spotify_extended",
                    track=TrackRef(spotify_id=spotify_id, name=name, artist=artist),
                )
                for spotify_id, name, artist in (
                    ("s1", "Replayed Song", "Old Artist"),
                    ("s2", "Heard Song", "New Artist"),
                )
            ]
        )
    )


def _tray_source(tmp_path, monkeypatch, resolver):
    seen = {}
    monkeypatch.setattr(desktop_app, "_build_live_resolver", lambda store: resolver)
    monkeypatch.setattr(desktop_app, "run_continuous_capture", lambda **kw: seen.update(kw))
    desktop_app._run_loop(threading.Event(), desktop_app._Status(), UserStore(root=tmp_path))
    return seen["now_playing_source"]


def _capture_loop_source(tmp_path, monkeypatch, resolver):
    seen = {}
    monkeypatch.setattr(cli, "_build_live_resolver", lambda args: resolver)
    monkeypatch.setattr(cli, "run_continuous_capture", lambda **kw: seen.update(kw))
    assert cli.main(["capture-loop", "--data-dir", str(tmp_path)]) == 0
    return seen["now_playing_source"]


@pytest.mark.parametrize("collector", [_tray_source, _capture_loop_source])
def test_the_collector_takes_the_listeners_track_while_a_replay_runs(
    tmp_path, monkeypatch, both_playing, collector
):
    monkeypatch.setattr(inference, "DiscogsEffnetOnnxModel", lambda: object())
    monkeypatch.setattr(inference, "MtgJamendoClassifier", lambda: object())
    source = collector(tmp_path, monkeypatch, both_playing)

    assert source.current().title == "Replayed Song"  # no replay: Chrome is an ordinary browser

    announce_replay(tmp_path, browser_stem="chrome")

    assert source.current().title == "Heard Song"
    assert not (tmp_path / "smtc_drops.jsonl").exists()  # skipped, not a rejected tab


def test_one_capture_takes_the_listeners_track_while_a_replay_runs(
    tmp_path, monkeypatch, both_playing, capsys
):
    # capture-spike names the app it cannot find a process for, and stops.
    monkeypatch.setattr(cli, "_build_live_resolver", lambda args: both_playing)
    monkeypatch.setattr(nowplaying, "_process_id_for_app", lambda app_id: None)
    announce_replay(tmp_path, browser_stem="chrome")

    assert cli.main(["capture-spike", "--data-dir", str(tmp_path)]) == 1
    assert "'MSEdge'" in capsys.readouterr().out


def test_a_run_file_read_while_it_is_being_written_names_no_replay(tmp_path):
    (tmp_path / "replay_run.json").write_text('{"pid": 12')

    assert running_replay_browser(tmp_path) is None


def test_a_replay_that_was_killed_no_longer_hides_its_browser(tmp_path):
    code = (
        "import sys, pathlib; from music_intel_mcp.replay_presence import announce_replay; "
        "announce_replay(pathlib.Path(sys.argv[1]), browser_stem='chrome'); "
        "print('up', flush=True); sys.stdin.read()"
    )
    replay = subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        # The child does not get pytest's `pythonpath`: without this it would
        # run whichever checkout is installed.
        env={**os.environ, "PYTHONPATH": str(Path(cli.__file__).resolve().parents[1])},
    )
    try:
        assert replay.stdout.readline().strip() == "up"
        assert running_replay_browser(tmp_path) == "chrome"
    finally:
        replay.kill()
        replay.communicate()

    assert running_replay_browser(tmp_path) is None


def test_another_process_that_got_the_replays_pid_is_not_the_replay(tmp_path):
    announce_replay(tmp_path, browser_stem="chrome")
    run_file = tmp_path / "replay_run.json"
    run_file.write_text(run_file.read_text().replace('"started": ', '"started": 1'))

    assert running_replay_browser(tmp_path) is None
