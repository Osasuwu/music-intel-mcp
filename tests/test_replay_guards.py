"""Replay guards (#280): the audibility check, the SMTC yield and the local
notification behind run control's ``control_source``.

Fakes only: scripted Core Audio and SMTC readers, a fake clock and a recording
notifier. The Windows readers are thin and are checked against a live session
(PR testing notes), not here.
"""

from __future__ import annotations

import contextlib
import json

import pytest

from music_intel_mcp import replay_guards
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_guards import (
    QUIET_RESUME_S,
    AudibilityCheck,
    AudioSessionView,
    EndpointView,
    OwnTrackRecordingDriver,
    ReplayGuards,
    ReplayOwnTracks,
    SmtcSessionView,
    SmtcYield,
    build_replay_guards,
    replay_guard_journal_path,
    toast_xml,
)
from music_intel_mcp.store import UserStore

BROWSER = "chrome"


def _endpoint(*sessions: AudioSessionView, muted: bool = False) -> EndpointView:
    return EndpointView(muted=muted, sessions=tuple(sessions))


def _session(stem: str = BROWSER, *, active: bool = True, muted: bool = False) -> AudioSessionView:
    return AudioSessionView(stem=stem, active=active, muted=muted)


def _check(view: EndpointView | Exception) -> AudibilityCheck:
    def read() -> EndpointView:
        if isinstance(view, Exception):
            raise view
        return view

    return AudibilityCheck(read, browser_stem=BROWSER)


# --- audibility check -------------------------------------------------------


def test_replay_browser_playing_unmuted_on_default_endpoint_fails():
    result = _check(_endpoint(_session())).run()
    assert not result.passed


def test_muted_default_endpoint_passes_even_with_browser_session():
    assert _check(_endpoint(_session(), muted=True)).run().passed


def test_muted_replay_session_passes():
    assert _check(_endpoint(_session(muted=True))).run().passed


def test_no_browser_session_on_default_endpoint_passes():
    # The per-app route (#275): the browser renders elsewhere; other apps on
    # the default endpoint are the participant's own sound.
    assert _check(_endpoint(_session("spotify"), _session("game"))).run().passed


def test_inactive_browser_session_counts_as_no_session():
    # A session left behind on the default endpoint after per-app rerouting
    # stays listed but inactive (seen live on 2026-12-04).
    assert _check(_endpoint(_session(active=False))).run().passed


def test_one_unmuted_active_browser_session_among_muted_ones_fails():
    assert not _check(_endpoint(_session(muted=True), _session())).run().passed


class _Views:
    def __init__(self, *views: EndpointView) -> None:
        self.views = list(views)

    def __call__(self) -> EndpointView:
        return self.views.pop(0)


def test_a_session_gone_quiet_after_a_failure_does_not_clear_it():
    # Review finding on #280: run control pauses the driver on a failure, the
    # browser session then goes inactive, and "no active session" would pass
    # and resume audible replay -- a leak every pause/resume cycle.
    views = _Views(_endpoint(_session()), _endpoint(_session(active=False)))
    check = AudibilityCheck(views, browser_stem=BROWSER)
    assert not check.run().passed
    result = check.run()
    assert not result.passed
    assert "fix the route" in result.reason


@pytest.mark.parametrize(
    "fixed",
    [_endpoint(_session(active=False), muted=True), _endpoint(_session(muted=True))],
    ids=["endpoint muted", "session muted"],
)
def test_a_mute_clears_a_failure(fixed):
    views = _Views(_endpoint(_session()), fixed)
    check = AudibilityCheck(views, browser_stem=BROWSER)
    assert not check.run().passed
    assert check.run().passed


def test_read_error_counts_as_unmuted():
    result = _check(OSError("COM gone")).run()
    assert not result.passed
    assert "COM gone" in result.reason


# --- SMTC yield -------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _yield(smtc, peaks, clock=None) -> SmtcYield:
    return SmtcYield(
        lambda: smtc[0],
        lambda: peaks[0],
        browser_stem=BROWSER,
        clock=clock or _Clock(),
    )


def test_other_session_playing_and_rendering_pauses():
    y = _yield([[SmtcSessionView("Spotify.exe", True)]], [{"spotify": 0.3}])
    assert y.should_pause()


def test_playing_session_with_no_matching_audio_session_pauses():
    # A PLAYING app whose stem has no Core Audio session to read keeps the
    # locked rule: SMTC PLAYING alone is listening.
    y = _yield([[SmtcSessionView("Microsoft.ZuneMusic!App", True)]], [{}])
    assert y.should_pause()


def test_connect_phantom_playing_but_silent_does_not_pause():
    # Desktop Spotify reports PLAYING while another Connect device plays and
    # its session peak stays at zero (#275).
    smtc = [[SmtcSessionView("SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify", True)]]
    assert not _yield(smtc, [{"spotify": 0.0}]).should_pause()


def test_other_session_rendering_but_not_playing_does_not_pause():
    assert not _yield([[SmtcSessionView("Spotify.exe", False)]], [{"spotify": 0.5}]).should_pause()


def test_replay_browsers_own_session_never_pauses():
    assert not _yield([[SmtcSessionView("Chrome", True)]], [{"chrome": 0.8}]).should_pause()


def test_resume_waits_quiet_resume_s_after_listening_stops():
    clock = _Clock()
    smtc = [[SmtcSessionView("Spotify.exe", True)]]
    peaks = [{"spotify": 0.4}]
    y = _yield(smtc, peaks, clock)
    assert y.should_pause()
    smtc[0] = [SmtcSessionView("Spotify.exe", False)]
    clock.t += QUIET_RESUME_S - 1
    assert y.should_pause()
    clock.t += 1
    assert not y.should_pause()


def test_a_quiet_poll_inside_the_window_does_not_resume_early():
    # Owner's counter on #280: a quiet passage may read as not rendering for
    # one poll. The quiet window restarts from the last rendering poll.
    clock = _Clock()
    smtc = [[SmtcSessionView("Spotify.exe", True)]]
    peaks = [{"spotify": 0.4}]
    y = _yield(smtc, peaks, clock)
    assert y.should_pause()
    clock.t += 20
    peaks[0] = {"spotify": 0.0}
    assert y.should_pause()
    clock.t += 5
    peaks[0] = {"spotify": 0.4}
    assert y.should_pause()
    clock.t += QUIET_RESUME_S - 1
    peaks[0] = {"spotify": 0.0}
    assert y.should_pause()
    clock.t += 1
    assert not y.should_pause()


def test_smtc_read_error_does_not_pause():
    def boom():
        raise OSError("smtc down")

    y = SmtcYield(boom, lambda: {}, browser_stem=BROWSER, clock=_Clock())
    assert not y.should_pause()


def test_a_persistent_read_error_logs_once_not_every_poll(caplog):
    def boom():
        raise OSError("smtc down")

    y = SmtcYield(boom, lambda: {}, browser_stem=BROWSER, clock=_Clock())
    with caplog.at_level("WARNING"):
        for _ in range(5):
            y.should_pause()
    assert len([r for r in caplog.records if "smtc down" in r.getMessage()]) == 1


# --- the replay's own mirror (#310) -----------------------------------------

PHANTOM = "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"


def _own(*tracks: tuple[str, str]) -> ReplayOwnTracks:
    own = ReplayOwnTracks()
    for name, artist in tracks:
        own.note(TrackRef(spotify_id="x", name=name, artist=artist))
    return own


def _mirror_yield(title: str, peaks: dict[str, float], own: ReplayOwnTracks) -> SmtcYield:
    session = SmtcSessionView(PHANTOM, True, title=title, artist="Artist")
    return SmtcYield(
        lambda: [session], lambda: peaks, browser_stem=BROWSER, own_tracks=own, clock=_Clock()
    )


@pytest.mark.parametrize(
    "peaks",
    [{}, {"spotify": 0.4}],
    ids=["no audio session", "rendering session"],
)
def test_the_replays_own_track_mirrored_in_another_app_never_pauses(peaks):
    # #310: desktop Spotify on the replay account mirrors the browser replay as
    # a PLAYING session. With no Spotify.exe audio session the locked rule
    # counted it as the participant, and the run yielded to itself every cycle.
    assert not _mirror_yield("Song", peaks, _own(("Song", "Artist"))).should_pause()


def test_a_different_track_in_the_mirroring_app_still_pauses():
    assert _mirror_yield("Other Song", {}, _own(("Song", "Artist"))).should_pause()


@pytest.mark.parametrize(
    ("title", "artist", "own"),
    [
        ("  song ", "ARTIST", True),
        ("Song", "Artist, Guest", True),  # SMTC lists every artist, the queue the first
        ("Song", "Someone Else", False),
        ("Song (Live)", "Artist", False),
        ("", "Artist", False),
        ("Song", "", False),
    ],
)
def test_a_session_is_the_replays_own_when_title_and_artist_match(title, artist, own):
    assert _own(("Song", "Artist")).matches(title, artist) is own


@pytest.mark.parametrize(
    ("name", "title", "own"),
    [
        # #359: the API brackets a version suffix, desktop Spotify's SMTC
        # session writes it after a dash.
        ("Song (Live at Home)", "Song - Live at Home", True),
        ("Song - Live at Home", "Song (Live at Home)", True),
        ("Song [Live at Home]", "Song \u2013 Live at Home", True),
        ("Song (Live at Home)", "Song", False),
        ("Song (Live at Home)", "Song - Live at Work", False),
        # Nothing but punctuation is still a title, not an empty one.
        ("( )", "( )", True),
        ("( )", "-", False),
        ("( )", "", False),
    ],
)
def test_brackets_and_dashes_in_a_title_do_not_hide_the_replays_own_track(name, title, own):
    assert _own((name, "Artist")).matches(title, "Artist") is own


def test_the_artist_match_holds_the_other_way_round_too():
    # The queue may carry every artist where SMTC shows the first.
    assert _own(("Song", "Artist, Guest")).matches("Song", "Artist")


def test_the_previous_replay_track_still_counts_but_not_the_one_before():
    # A mirror can report PLAYING a poll before its title moves on.
    own = _own(("One", "A"), ("Two", "A"), ("Three", "A"))
    assert own.matches("Two", "A")
    assert own.matches("Three", "A")
    assert not own.matches("One", "A")


class _Inner:
    def __init__(self, *, refuse: bool = False) -> None:
        self.refuse = refuse
        self.calls: list[str] = []

    def play(self, track: TrackRef) -> None:
        if self.refuse:
            raise RuntimeError("refused")
        self.calls.append(f"play {track.name}")

    def pause(self) -> None:
        self.calls.append("pause")


def test_the_recording_driver_notes_a_track_only_once_its_play_is_accepted():
    own = ReplayOwnTracks()
    inner = _Inner(refuse=True)
    driver = OwnTrackRecordingDriver(inner, own)
    with pytest.raises(RuntimeError, match="refused"):
        driver.play(TrackRef(spotify_id="x", name="Song", artist="A"))
    assert not own.matches("Song", "A")
    inner.refuse = False
    driver.play(TrackRef(spotify_id="x", name="Song", artist="A"))
    driver.pause()
    assert own.matches("Song", "A")
    assert inner.calls == ["play Song", "pause"]


# --- the control source -----------------------------------------------------


class _Notifier:
    def __init__(self) -> None:
        self.shown: list[tuple[str, str]] = []

    def notify(self, title: str, message: str) -> None:
        self.shown.append((title, message))


class _Scripted:
    def __init__(self, values) -> None:
        self.values = list(values)

    def run(self):
        from music_intel_mcp.replay_guards import GuardResult

        passed = self.values.pop(0)
        return GuardResult(passed=passed, reason="ok" if passed else "audible")

    def should_pause(self) -> bool:
        return self.values.pop(0)


def _guards(tmp_path, audibility, smtc=None, notifier=None):
    store = UserStore(tmp_path)
    return ReplayGuards(
        audibility,
        smtc or _Scripted([False] * 20),
        journal_path=replay_guard_journal_path(store),
        notifier=notifier,
    ), replay_guard_journal_path(store)


def _lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_failed_audibility_check_pauses(tmp_path):
    guards, _ = _guards(tmp_path, _Scripted([False]))
    assert guards() == "pause"


def test_passing_checks_continue(tmp_path):
    guards, _ = _guards(tmp_path, _Scripted([True, True]))
    assert guards() == "continue"
    assert guards() == "continue"


def test_every_failing_check_and_every_change_journals_one_line(tmp_path):
    guards, path = _guards(tmp_path, _Scripted([True, True, False, False, True, True]))
    for _ in range(6):
        guards()
    audibility = [entry for entry in _lines(path) if entry["guard"] == "audibility"]
    # first check, two failures, the recovery; repeated passes stay quiet
    assert [entry["passed"] for entry in audibility] == [True, False, False, True]


def test_failed_check_notifies_once_per_failure_episode(tmp_path):
    notifier = _Notifier()
    guards, _ = _guards(tmp_path, _Scripted([False, False, True, False]), notifier=notifier)
    for _ in range(4):
        guards()
    assert len(notifier.shown) == 2


def test_smtc_yield_pauses_when_audibility_passes(tmp_path):
    guards, path = _guards(tmp_path, _Scripted([True, True]), smtc=_Scripted([True, False]))
    assert guards() == "pause"
    assert guards() == "continue"
    smtc_lines = [entry for entry in _lines(path) if entry["guard"] == "smtc_yield"]
    assert [entry["passed"] for entry in smtc_lines] == [False, True]


def test_without_an_smtc_yield_only_the_audibility_check_pauses(tmp_path):
    # #361: on an account of its own the replay runs beside the listener.
    path = tmp_path / "guards.jsonl"
    guards = ReplayGuards(_Scripted([True, False]), None, journal_path=path)

    assert [guards(), guards()] == ["continue", "pause"]
    assert [(e["guard"], e["passed"]) for e in _lines(path)] == [
        ("audibility", True),
        ("audibility", False),
    ]


@pytest.mark.parametrize(("yields", "signal"), [(True, "pause"), (False, "continue")])
def test_the_production_guards_leave_the_yield_out_when_asked(
    tmp_path, monkeypatch, yields, signal
):
    monkeypatch.setattr(replay_guards, "_import_core_audio", lambda: None)
    monkeypatch.setattr(replay_guards, "com_thread_scope", contextlib.nullcontext)
    monkeypatch.setattr(replay_guards, "read_default_endpoint", lambda: _endpoint(muted=True))
    monkeypatch.setattr(
        replay_guards, "read_smtc_sessions", lambda: [SmtcSessionView("Spotify.exe", True)]
    )
    monkeypatch.setattr(replay_guards, "read_render_peaks", lambda: {"spotify": 0.5})

    guards = build_replay_guards(
        UserStore(tmp_path), browser_app_id="Chrome", yield_to_listening=yields
    )

    assert guards() == signal


def test_failed_audibility_wins_without_reading_smtc(tmp_path):
    smtc = _Scripted([])  # would raise IndexError if read
    guards, _ = _guards(tmp_path, _Scripted([False]), smtc=smtc)
    assert guards() == "pause"


def test_a_notifier_that_raises_does_not_break_the_guard(tmp_path):
    class _Broken:
        def notify(self, title, message):
            raise OSError("toast failed")

    guards, _ = _guards(tmp_path, _Scripted([False]), notifier=_Broken())
    assert guards() == "pause"


def test_toast_xml_escapes_text():
    xml = toast_xml("Replay <stopped>", "reason: a & b")
    assert "&lt;stopped&gt;" in xml
    assert "a &amp; b" in xml


@pytest.mark.parametrize("stem", ["chrome", "msedge"])
def test_browser_stem_is_compared_case_insensitively(stem):
    view = _endpoint(AudioSessionView(stem=stem.upper(), active=True, muted=False))
    assert not AudibilityCheck(lambda: view, browser_stem=stem).run().passed
