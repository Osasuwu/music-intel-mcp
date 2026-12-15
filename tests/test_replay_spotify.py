"""The Spotify replay path (#281): the ``ReplayDriver`` adapter over
``SpotifyPlaybackClient``, the consent gate in front of the guards, the
account check before the first play, and the run that ties them to
``process_replay_queue``.

Fakes only: a scripted playback client, a capture that answers a tone, and
in-memory models. Nothing calls the live Spotify API.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from music_intel_mcp.automated_playback import (
    DeviceNotFoundError,
    SpotifyPlayRejected,
    TrackSkipped,
)
from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.inference import ClassifierResult, InMemoryClassifier, InMemoryEmbeddingModel
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_capture import replay_journal_path, replay_ledger_path
from music_intel_mcp.replay_guards import (
    QUIET_RESUME_S,
    GuardResult,
    ReplayGuards,
    ReplayOwnTracks,
    SmtcSessionView,
    SmtcYield,
)
from music_intel_mcp.replay_spotify import (
    AccountMismatchError,
    ConsentMissingError,
    SpotifyReplayDriver,
    consent_gated,
    find_browser_root_pid,
    run_spotify_replay,
)
from music_intel_mcp.store import UserStore

PHANTOM = "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"


def _tone(n: int = 800) -> np.ndarray:
    t = np.arange(n) / 16000
    return (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)


class _Client:
    """Scripted ``SpotifyPlaybackClient``: ``busy`` and per-track rejection
    statuses are set by the test; every call is recorded in order."""

    def __init__(self, *, busy: bool = False, reject: dict[str, int] | None = None) -> None:
        self.busy = busy
        self.reject = dict(reject or {})
        self.calls: list[tuple] = []
        self.device_found = True
        self.device_id = "dev-1"
        self.resolve_error: Exception | None = None

    def account_is_busy(self, *, ignore_device_id: str | None = None) -> bool:
        self.calls.append(("busy?", ignore_device_id))
        return self.busy

    def play(self, track_id: str) -> None:
        self.calls.append(("play", track_id))
        status = self.reject.get(track_id)
        if status is not None:
            raise SpotifyPlayRejected(status)

    def pause(self) -> None:
        self.calls.append(("pause",))

    def resolve_device_id(self, device_name: str) -> str:
        self.calls.append(("resolve", device_name))
        if self.resolve_error is not None:
            raise self.resolve_error
        if not self.device_found:
            raise DeviceNotFoundError(device_name)
        return "dev-1"

    def plays(self) -> list[str]:
        return [c[1] for c in self.calls if c[0] == "play"]


class _Capture:
    def start(self) -> None: ...

    def read(self, duration_s: float) -> AudioFrame:
        return AudioFrame(samples=_tone(), sample_rate=16000)

    def stop(self) -> None: ...


def _t(sid: str | None, name: str = "Song") -> TrackRef:
    return TrackRef(spotify_id=sid, name=name, artist="A")


def _run(
    store,
    queue,
    *,
    client,
    has_consent=lambda: True,
    account="replay-bot",
    me="replay-bot",
    fetched: list[bool] | None = None,
    capture=None,
    **kw,
):
    fetched = [] if fetched is None else fetched

    def fetch_account_id() -> str:
        fetched.append(True)
        return me

    results = run_spotify_replay(
        queue=queue,
        account=account,
        fetch_account_id=fetch_account_id,
        has_consent=has_consent,
        driver=SpotifyReplayDriver(client, device_name="Web Player (Chrome)"),
        track_duration_s=kw.pop("track_duration_s", lambda t: 0.05),
        capture=capture or _Capture(),
        store=store,
        embedding_model=InMemoryEmbeddingModel(vector=np.array([0.1], dtype=np.float32)),
        classifier=InMemoryClassifier(result=ClassifierResult(tags={"g": 0.9})),
        max_window_s=0.05,
        poll_interval_s=0.01,
        max_silence_wait_s=0.02,
        probe_short_window_s=0.02,
        raw_fingerprint_fn=lambda pcm, sr: ([1, 2, 3], 0.05),
        pause_poll_s=0.0,
        sleep=lambda s: None,
        **kw,
    )
    return results, fetched


def _journal(store: UserStore) -> list[dict]:
    path = replay_journal_path(store)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- the adapter --------------------------------------------------------- #


def test_driver_plays_the_spotify_uri_after_checking_the_account_is_free():
    client = _Client()
    SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t("abc"))
    assert client.calls == [("busy?", "dev-1"), ("play", "spotify:abc")]


def test_driver_does_not_play_on_a_busy_account():
    client = _Client(busy=True)
    with pytest.raises(TrackSkipped, match="account_busy"):
        SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t("abc"))
    assert client.plays() == []


def test_driver_skips_a_track_without_a_spotify_id_unplayed():
    client = _Client()
    with pytest.raises(TrackSkipped, match="missing_spotify_id"):
        SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t(None))
    assert client.plays() == []


def test_a_404_re_resolves_the_device_and_reports_play_failed():
    client = _Client(reject={"spotify:abc": 404})
    with pytest.raises(TrackSkipped, match="http_404"):
        SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t("abc"))
    assert ("resolve", "Web Player (Chrome)") in client.calls


def test_a_404_whose_device_is_gone_still_reports_play_failed():
    client = _Client(reject={"spotify:abc": 404})
    client.device_found = False
    with pytest.raises(TrackSkipped, match="not found"):
        SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t("abc"))


def test_a_403_does_not_re_resolve_the_device():
    client = _Client(reject={"spotify:abc": 403})
    with pytest.raises(TrackSkipped, match="http_403"):
        SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t("abc"))
    assert not any(c[0] == "resolve" for c in client.calls)


def test_driver_pause_pauses_the_player():
    client = _Client()
    SpotifyReplayDriver(client, device_name="Web Player (Chrome)").pause()
    assert client.calls == [("pause",)]


# --- the consent gate ---------------------------------------------------- #


def test_consent_gate_stops_when_consent_is_gone():
    assert consent_gated(lambda: False, lambda: "continue")() == "stop"


def test_consent_gate_passes_the_guards_signal_through():
    assert consent_gated(lambda: True, lambda: "pause")() == "pause"
    assert consent_gated(lambda: True, None)() == "continue"


def test_an_unreadable_consent_stops_the_run():
    def broken() -> bool:
        raise ValueError("old consent format")

    assert consent_gated(broken, lambda: "continue")() == "stop"


# --- the run ------------------------------------------------------------- #


def test_a_run_writes_analysis_keyed_by_the_spotify_id_and_no_history(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client()

    results, _ = _run(store, [_t("abc"), _t("def")], client=client)

    assert [r.outcome for r in results] == ["ok", "ok"]
    assert store.has_audio_analysis("spotify:abc")
    assert store.has_audio_analysis("spotify:def")
    assert store.load_history() == []
    assert not (tmp_path / "history.jsonl").exists()
    ok = [e for e in _journal(store) if e["outcome"] == "ok"]
    assert {e["capture_route"] for e in ok} == {"per_app_output"}
    ledger = replay_ledger_path(store).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["account"] for line in ledger] == ["replay-bot", "replay-bot"]


def test_an_account_mismatch_stops_the_run_with_nothing_played(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client()

    with pytest.raises(AccountMismatchError, match="someone-else"):
        _run(store, [_t("abc")], client=client, me="someone-else")

    assert client.calls == []
    assert _journal(store) == []
    assert not replay_ledger_path(store).exists()


def test_missing_consent_at_start_plays_nothing_and_never_asks_spotify(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client()

    fetched: list[bool] = []
    with pytest.raises(ConsentMissingError):
        _run(store, [_t("abc")], client=client, has_consent=lambda: False, fetched=fetched)

    assert fetched == []
    assert client.calls == []
    assert _journal(store) == []


def test_revoking_consent_during_a_capture_stops_it_at_the_next_read(tmp_path):
    store = UserStore(root=tmp_path)
    state = SimpleNamespace(granted=True)

    class _RevokingCapture(_Capture):
        def read(self, duration_s: float) -> AudioFrame:
            state.granted = False  # the owner revokes while the track plays
            # A frame shorter than the window, so the capture reads again.
            return AudioFrame(samples=_tone(80), sample_rate=16000)

    client = _Client()
    results, _ = _run(
        store,
        [_t("abc"), _t("def")],
        client=client,
        has_consent=lambda: state.granted,
        capture=_RevokingCapture(),
    )

    assert client.plays() == ["spotify:abc"]
    assert [r.outcome for r in results] == ["stopped"]
    assert not store.has_audio_analysis("spotify:abc")


def test_revoking_consent_mid_run_stops_it(tmp_path):
    store = UserStore(root=tmp_path)
    state = SimpleNamespace(granted=True)

    class _RevokingClient(_Client):
        def pause(self) -> None:  # the first capture's end: the owner revokes now
            super().pause()
            state.granted = False

    client = _RevokingClient()

    results, _ = _run(
        store,
        [_t("abc"), _t("def"), _t("ghi")],
        client=client,
        has_consent=lambda: state.granted,
    )

    assert client.plays() == ["spotify:abc"]
    assert [r.outcome for r in results] == ["ok"]
    stop = [e for e in _journal(store) if e["track_id"] == "__run__"]
    assert stop[0]["reason"] == "control_stop"


def test_a_mirror_of_the_replays_own_track_does_not_make_the_run_yield(tmp_path):
    # #310 live run: desktop Spotify on the replay account mirrors each track
    # the browser plays as a PLAYING SMTC session with no audio session, and the
    # run yielded to it on every track (89 cycles in a row) and never advanced.
    store = UserStore(root=tmp_path)
    client = _Client()
    names = {"spotify:abc": "Song A", "spotify:def": "Song B"}
    reads = SimpleNamespace(n=0)

    def mirror() -> list[SmtcSessionView]:
        reads.n += 1
        if reads.n > 50:  # bound the run if the guard keeps yielding
            return []
        last = client.calls[-1] if client.calls else ("none",)
        if last[0] != "play":
            return []
        return [SmtcSessionView(PHANTOM, True, title=names[last[1]], artist="A")]

    clock = SimpleNamespace(t=0.0)

    def tick() -> float:
        clock.t += QUIET_RESUME_S + 1  # every quiet window passes at once
        return clock.t

    own = ReplayOwnTracks()
    guards = ReplayGuards(
        SimpleNamespace(run=lambda: GuardResult(True, "muted")),
        SmtcYield(mirror, lambda: {}, browser_stem="chrome", own_tracks=own, clock=tick),
        journal_path=None,
    )

    results, _ = _run(
        store,
        [_t("abc", "Song A"), _t("def", "Song B")],
        client=client,
        guards=guards,
        own_tracks=own,
    )

    assert [(r.track_id, r.outcome) for r in results] == [
        ("spotify:abc", "ok"),
        ("spotify:def", "ok"),
    ]
    assert [e for e in _journal(store) if e["outcome"] == "requeued"] == []


def test_a_404_track_is_requeued_as_play_failed_once(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client(reject={"spotify:abc": 404})

    results, _ = _run(store, [_t("abc"), _t("def")], client=client)

    assert [(r.track_id, r.outcome) for r in results] == [
        ("spotify:abc", "play_failed"),
        ("spotify:def", "ok"),
        ("spotify:abc", "play_failed"),
    ]
    requeued = [e for e in _journal(store) if e["outcome"] == "requeued"]
    assert [(e["track_id"], e["reason"]) for e in requeued] == [("spotify:abc", "play_failed")]
    assert client.calls.count(("resolve", "Web Player (Chrome)")) == 2


def test_a_busy_account_is_requeued_once(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client(busy=True)

    results, _ = _run(store, [_t("abc")], client=client)

    assert [r.outcome for r in results] == ["play_failed", "play_failed"]
    requeued = [e for e in _journal(store) if e["outcome"] == "requeued"]
    assert [e["track_id"] for e in requeued] == ["spotify:abc"]


def test_a_403_is_not_requeued(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client(reject={"spotify:abc": 403})

    results, _ = _run(store, [_t("abc"), _t("def")], client=client)

    assert [(r.track_id, r.outcome) for r in results] == [
        ("spotify:abc", "play_failed"),
        ("spotify:def", "ok"),
    ]
    assert [e for e in _journal(store) if e["outcome"] == "requeued"] == []


def test_tracks_without_a_spotify_id_are_journaled_and_never_played(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client()
    # Three id-less tracks in a row would otherwise trip the failure streak.
    queue = [_t(None, "x"), _t(None, "y"), _t(None, "z"), _t("abc")]

    results, _ = _run(store, queue, client=client)

    assert [r.outcome for r in results] == ["ok"]
    assert client.plays() == ["spotify:abc"]
    skipped = [e for e in _journal(store) if e["reason"] == "missing_spotify_id"]
    assert len(skipped) == 3
    assert {e["outcome"] for e in skipped} == {"play_failed"}


def test_a_404_whose_re_resolve_errors_keeps_the_404_reason():
    client = _Client(reject={"spotify:abc": 404})
    client.resolve_error = ConnectionError("devices endpoint down")
    with pytest.raises(TrackSkipped, match="http_404; device re-resolve failed"):
        SpotifyReplayDriver(client, device_name="Web Player (Chrome)").play(_t("abc"))


def test_a_duration_lookup_failure_falls_back_to_the_full_window(tmp_path):
    store = UserStore(root=tmp_path)

    def broken(track: TrackRef) -> float:
        raise ConnectionError("tracks endpoint down")

    results, _ = _run(store, [_t("abc")], client=_Client(), track_duration_s=broken)

    assert [r.outcome for r in results] == ["ok"]


# --- the capture target -------------------------------------------------- #


def _proc(pid: int, name: str, ppid: int) -> SimpleNamespace:
    return SimpleNamespace(info={"pid": pid, "name": name, "ppid": ppid})


def test_browser_root_pid_is_the_process_whose_parent_is_another_program():
    procs = [
        _proc(20, "chrome.exe", 10),
        _proc(10, "chrome.exe", 4),
        _proc(4, "explorer.exe", 1),
        _proc(30, "chrome.exe", 10),
    ]
    names = {p.info["pid"]: p.info["name"] for p in procs}
    assert find_browser_root_pid("chrome.exe", procs, parent_name=names.get) == 10


def test_browser_root_pid_is_matched_case_insensitively():
    procs = [_proc(10, "Chrome.EXE", 4)]
    assert find_browser_root_pid("chrome.exe", procs, parent_name=lambda pid: "explorer.exe") == 10
    assert find_browser_root_pid("CHROME.exe", procs, parent_name=lambda pid: "explorer.exe") == 10


def test_two_browser_roots_raise_naming_both():
    procs = [_proc(10, "chrome.exe", 4), _proc(11, "chrome.exe", 5)]
    with pytest.raises(LookupError, match=r"10.*11"):
        find_browser_root_pid("chrome.exe", procs, parent_name=lambda pid: "explorer.exe")


def test_no_running_browser_raises():
    with pytest.raises(LookupError, match="chrome.exe"):
        find_browser_root_pid("chrome.exe", [], parent_name=lambda pid: None)
