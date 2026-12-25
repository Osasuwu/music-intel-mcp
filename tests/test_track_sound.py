"""One record holds one track's sound (#368): the live collector against a
player whose tracks each have their own level."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from music_intel_mcp import capture, cli, desktop_app, inference, nowplaying
from music_intel_mcp.continuous_capture import run_continuous_capture
from music_intel_mcp.inference import ClassifierResult, InMemoryClassifier
from music_intel_mcp.live_identity import LiveIdentityResolver
from music_intel_mcp.live_pipeline import LiveCaptureResult
from music_intel_mcp.nowplaying import NowPlayingInfo
from music_intel_mcp.store import UserStore
from tests._fake_player import FakePlayer

A, B = 0.2, 0.5  # the level of each track's sound


class _LevelsHeard:
    """An "embedding" that says which levels the analysed sound had."""

    def embed(self, pcm, sample_rate):
        return np.array([pcm.min(), pcm.max()])


def _collect(
    tmp_path, player: FakePlayer, errors: list | None = None
) -> tuple[dict[str, list[float]], list[dict]]:
    """Run the collector until the player's timeline is over. Returns the
    levels stored per title, and the journal. ``errors`` is given when some are
    expected."""
    store = UserStore(root=tmp_path)
    stop = threading.Event()

    def sleep(seconds: float) -> None:
        player.sleep(seconds)
        if player.over:
            stop.set()

    seen_errors: list = [] if errors is None else errors
    run_continuous_capture(
        now_playing_source=player,
        live_identity_resolver=LiveIdentityResolver(),
        capture_factory=player.open_capture,
        embedding_model=_LevelsHeard(),
        classifier=InMemoryClassifier(result=ClassifierResult()),
        store=store,
        stop_event=stop,
        sleep=sleep,
        rss_reader=lambda: 0.0,
        on_error=lambda info, exc: seen_errors.append((info, exc)),
    )
    assert errors is not None or seen_errors == []
    assert player.captures and all(c.stopped for c in player.captures)
    levels = {
        r.provenance["raw_title"]: [round(x, 3) for x in r.embedding]
        for r in store.list_audio_analyses()
    }
    journal = (tmp_path / "live_capture_journal.jsonl").read_text(encoding="utf-8")
    return levels, [json.loads(line) for line in journal.splitlines()]


def _seen(journal: list[dict]) -> list[tuple[str, str, str]]:
    return [(e["raw_title"], e["outcome"], e["reason"]) for e in journal]


def test_a_skipped_track_is_not_stored_and_the_next_one_is_recorded_alone(tmp_path):
    levels, journal = _collect(tmp_path, FakePlayer(("a", 30, A), ("b", 200, B)))

    assert levels == {"b": [B, B]}
    assert _seen(journal) == [
        ("a", "interrupted", "another track plays, 29 s of sound"),
        ("b", "accepted", "analysed"),
    ]


def test_a_title_that_changes_late_does_not_let_the_next_track_in(tmp_path):
    # 12 s of head and 120 s of window end inside "b", whose title comes 2 s
    # after its sound.
    levels, _ = _collect(tmp_path, FakePlayer(("a", 131, A), ("b", 200, B), title_lag_s=2))

    assert levels == {"b": [B, B]}


def test_the_track_before_may_sound_for_12_s_under_the_new_title(tmp_path):
    fade = FakePlayer(("a", 200, A), ("b", 11, A), ("b", 200, B))

    levels, _ = _collect(tmp_path, fade)

    assert levels == {"a": [A, A], "b": [B, B]}


def test_a_track_paused_and_resumed_is_recorded_after_the_pause(tmp_path):
    player = FakePlayer(("a", 60, A), (None, 3, 0), ("a", 200, A))

    levels, journal = _collect(tmp_path, player)

    assert levels == {"a": [A, A]}
    assert _seen(journal) == [
        ("a", "interrupted", "playback stopped, 59 s of sound"),
        ("a", "accepted", "analysed"),
    ]


@pytest.mark.parametrize(("seconds", "missing"), [(0.5, None), (4, 0.0)], ids=["hole", "zeros"])
def test_a_window_never_spans_a_break_in_the_sound(tmp_path, seconds, missing):
    # The level differs before and after, to show what the window took. Unlike
    # Windows, the fake returns short for a hole of any length.
    player = FakePlayer(("a", 100, A), ("a", seconds, missing), ("a", 130, B))

    levels, journal = _collect(tmp_path, player)

    assert levels == {"a": [B, B]}
    assert len(journal) == 1


def test_a_player_that_gives_no_sound_ends_the_capture(tmp_path):
    """Spotify shows a track as playing while a phone or another PC plays it."""
    player = FakePlayer(("a", 300, 0.0))

    levels, journal = _collect(tmp_path, player)

    assert levels == {}
    assert _seen(journal) == [("a", "short", "the app plays and gives no sound, 0 s of sound")]


def test_another_app_taking_over_ends_the_capture(tmp_path, monkeypatch):
    player = FakePlayer(("a", 300, A))
    browser = FakePlayer(("a", 300, A), app_id="msedge.exe").current()
    spotify = player.current
    monkeypatch.setattr(player, "current", lambda: spotify() if player.clock < 50 else browser)

    _, journal = _collect(tmp_path, player)

    assert journal[0]["reason"] == "another track plays, 49 s of sound"


def test_a_capture_is_dropped_when_the_title_cannot_be_read(tmp_path, monkeypatch):
    player = FakePlayer(("a", 280, A))
    current = player.current

    def refuses_once_in_the_middle():
        if player.clock == 100:
            raise OSError("the session is gone")
        return current()

    monkeypatch.setattr(player, "current", refuses_once_in_the_middle)

    levels, journal = _collect(tmp_path, player, errors=[])

    assert _seen(journal) == [
        ("a", "interrupted", "now-playing unreadable: OSError, 99 s of sound"),
        ("a", "accepted", "analysed"),  # begun again, the track still plays
    ]
    assert levels == {"a": [A, A]}


def test_the_collector_outlives_a_media_session_that_refuses_for_a_while(tmp_path, monkeypatch):
    player = FakePlayer(("a", 200, A))
    current = player.current
    errors = []

    def refuses_at_first():
        if player.clock < 20:
            raise OSError("the session is gone")
        return current()

    monkeypatch.setattr(player, "current", refuses_at_first)

    levels, _ = _collect(tmp_path, player, errors)

    assert levels == {"a": [A, A]}
    assert [(info, str(exc)) for info, exc in errors] == [(None, "the session is gone")] * 4


def test_scattered_silences_do_not_add_up_to_a_player_without_sound(tmp_path):
    player = FakePlayer(*[("a", 5, A), ("a", 1, 0.0)] * 25, ("a", 140, A))

    assert _collect(tmp_path, player)[0] == {"a": [A, A]}


def test_one_capture_from_the_command_line_follows_its_track_too(tmp_path, monkeypatch, capsys):
    player = FakePlayer(("a", 30, A), ("b", 200, B))
    monkeypatch.setattr(nowplaying, "SmtcNowPlayingSource", lambda **_: player)
    monkeypatch.setattr(
        capture, "WasapiProcessLoopbackCapture", lambda target_pid: player.open_capture()
    )
    monkeypatch.setattr(inference, "DiscogsEffnetOnnxModel", _LevelsHeard)
    monkeypatch.setattr(inference, "MtgJamendoClassifier", lambda: None)
    monkeypatch.setattr(cli, "_build_live_resolver", lambda args: LiveIdentityResolver())

    assert cli.main(["capture-spike", "--data-dir", str(tmp_path)]) == 1

    assert "discarded capture (interrupted)" in capsys.readouterr().out


def test_the_tray_does_not_say_captured_for_a_capture_that_stored_nothing(tmp_path, monkeypatch):
    shown = []

    def collector(on_result, **_):
        track = NowPlayingInfo(title="a", artist="Artist", app_id="Spotify.exe")
        for outcome in ("interrupted", "short", "silent", "ok"):
            on_result(track, LiveCaptureResult(None, None, None, outcome=outcome))
            shown.append(status.get())

    monkeypatch.setattr(desktop_app, "run_continuous_capture", collector)
    monkeypatch.setattr(desktop_app, "_build_live_resolver", lambda store: LiveIdentityResolver())
    monkeypatch.setattr(inference, "DiscogsEffnetOnnxModel", lambda: None)
    monkeypatch.setattr(inference, "MtgJamendoClassifier", lambda: None)
    status = desktop_app._Status()

    desktop_app._run_loop(threading.Event(), status, UserStore(root=tmp_path))

    assert shown == ["skipped: Artist - a"] * 3 + ["captured: Artist - a"]
