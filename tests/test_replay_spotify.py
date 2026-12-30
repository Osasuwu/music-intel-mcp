"""The Spotify replay path (#281): the ``ReplayDriver`` adapter over
``SpotifyPlaybackClient``, the consent gate in front of the guards, the
account check before the first play, and the run that ties them to
``process_replay_queue``.

Fakes only: a scripted playback client, a capture that answers a tone, and
in-memory models. Nothing calls the live Spotify API.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from music_intel_mcp.automated_playback import (
    DeviceNotFoundError,
    PlaybackState,
    SpotifyPlayRejected,
    TrackNotInMarketError,
    TrackSkipped,
)
from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.inference import ClassifierResult, InMemoryClassifier, InMemoryEmbeddingModel
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_capture import PlayYielded, replay_journal_path, replay_ledger_path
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
    is_takeover,
    run_spotify_replay,
)
from music_intel_mcp.shared_store import spotify_track_uri
from music_intel_mcp.store import UserStore

PHANTOM = "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"


def _tone(n: int = 800) -> np.ndarray:
    t = np.arange(n) / 16000
    return (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)


QUIET = PlaybackState(is_playing=False, device_id=None, track_uris=frozenset())


def _phone(uri: str = "spotify:track:owner-song") -> PlaybackState:
    """The owner listening on another Connect device of the same account."""
    return PlaybackState(is_playing=True, device_id="phone", track_uris=frozenset({uri}))


class _Client:
    """Scripted ``SpotifyPlaybackClient`` on the owner's account.

    ``live`` is what the replay device does: a play makes it play that track,
    a pause addressed to it (or unaddressed) stops it. ``other`` set by the
    test is the owner playing on another device, which the account then
    reports instead; ``state_error`` makes the state read fail. ``twins`` maps
    a requested uri to the market twin Spotify plays for it: the state then
    names the twin alone, as the live player does (#353). Every call is
    recorded in order; a pause that reaches the owner's playback, and a play
    sent while the owner plays, are recorded in ``violations``."""

    def __init__(self, *, reject: dict[str, int] | None = None) -> None:
        self.reject = dict(reject or {})
        self.calls: list[tuple] = []
        self.device_found = True
        self.device_id = "dev-1"
        self.resolve_error: Exception | None = None
        self.live = QUIET
        self.other: PlaybackState | None = None
        self.state_error: Exception | None = None
        self.twins: dict[str, str] = {}
        self.twin_error: Exception | None = None
        self.not_in_market: set[str] = set()
        self.violations: list[tuple] = []

    def playback_state(self) -> PlaybackState:
        self.calls.append(("state?",))
        if self.state_error is not None:
            raise self.state_error
        return self.other if self.other is not None else self.live

    def market_twin_uri(self, track_id: str) -> str | None:
        self.calls.append(("twin?", track_id))
        if self.twin_error is not None:
            raise self.twin_error
        if track_id in self.not_in_market:
            raise TrackNotInMarketError(track_id)
        return self.twins.get(spotify_track_uri(track_id))

    def play(self, track_id: str) -> None:
        self.calls.append(("play", track_id))
        if self.other is not None:
            self.violations.append(("play over the owner", track_id))
        status = self.reject.get(track_id)
        if status is not None:
            raise SpotifyPlayRejected(status)
        uri = spotify_track_uri(track_id)
        self.live = PlaybackState(
            is_playing=True,
            device_id=self.device_id,
            track_uris=frozenset({self.twins.get(uri, uri)}),
        )

    def pause(self, *, device_id: str | None = None) -> None:
        self.calls.append(("pause", device_id))
        if self.other is not None and device_id in (None, self.other.device_id):
            self.violations.append(("paused the owner", device_id))
        if device_id in (None, self.live.device_id):
            self.live = replace(self.live, is_playing=False)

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


class _Clock:
    """Time that moves only while the run sleeps between pause polls, so a
    quiet wait is measured in the run's own pause polls. ``on_sleep`` is the
    test's hook for what the owner does meanwhile."""

    def __init__(self) -> None:
        self.t = 0.0
        self.on_sleep = None

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds
        if self.on_sleep is not None:
            self.on_sleep(self.t)


def _driver(client, clock: _Clock | None = None, **kw) -> SpotifyReplayDriver:
    # account_poll_s=0: the account is read at every poll, so a test needs no
    # wall-clock throttle to see the owner start or stop.
    return SpotifyReplayDriver(
        client,
        device_name="Web Player (Chrome)",
        account_poll_s=kw.pop("account_poll_s", 0.0),
        clock=(clock or _Clock()).now,
        **kw,
    )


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
    clock: _Clock | None = None,
    driver: SpotifyReplayDriver | None = None,
    **kw,
):
    fetched = [] if fetched is None else fetched
    clock = clock or _Clock()

    def fetch_account_id() -> str:
        fetched.append(True)
        return me

    results = run_spotify_replay(
        queue=queue,
        account=account,
        fetch_account_id=fetch_account_id,
        has_consent=has_consent,
        driver=driver or _driver(client, clock),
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
        pause_poll_s=5.0,
        sleep=clock.sleep,
        **kw,
    )
    return results, fetched


def _journal(store: UserStore) -> list[dict]:
    path = replay_journal_path(store)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --- the adapter --------------------------------------------------------- #


def test_driver_plays_the_spotify_uri_once_the_account_reads_quiet():
    # The account check is the last call before the play: a slow twin lookup in
    # between would leave time for the owner to start listening (#353).
    client = _Client()
    _driver(client).play(_t("abc"))
    assert client.calls == [("twin?", "spotify:abc"), ("state?",), ("play", "spotify:abc")]


def test_driver_does_not_play_while_the_owner_plays_on_another_device():
    client = _Client()
    client.other = _phone()
    with pytest.raises(PlayYielded, match="account_busy"):
        _driver(client).play(_t("abc"))
    assert client.plays() == []


def test_driver_treats_an_unreadable_account_as_busy():
    client = _Client()
    client.state_error = ConnectionError("player endpoint down")
    with pytest.raises(PlayYielded, match="account_state_unreadable"):
        _driver(client).play(_t("abc"))
    assert client.plays() == []


def test_the_replay_device_still_on_its_last_track_is_not_the_owner():
    # A lagging or failed pause of the last track leaves the replay device
    # playing it: replay's own playback, not someone using the account.
    client = _Client()
    driver = _driver(client)
    driver.play(_t("abc"))
    driver.play(_t("def"))
    assert client.plays() == ["spotify:abc", "spotify:def"]


def test_the_replay_device_still_on_its_last_tracks_twin_is_not_the_owner():
    client = _Client()
    client.twins = {"spotify:track:abc": "spotify:track:twin"}
    driver = _driver(client)
    driver.play(_t("abc"))
    driver.play(_t("def"))
    assert client.plays() == ["spotify:abc", "spotify:def"]


def test_driver_skips_a_track_without_a_spotify_id_unplayed():
    client = _Client()
    with pytest.raises(TrackSkipped, match="missing_spotify_id"):
        _driver(client).play(_t(None))
    assert client.plays() == []


def test_a_404_re_resolves_the_device_and_reports_play_failed():
    client = _Client(reject={"spotify:abc": 404})
    with pytest.raises(TrackSkipped, match="http_404"):
        _driver(client).play(_t("abc"))
    assert ("resolve", "Web Player (Chrome)") in client.calls


def test_a_404_whose_device_is_gone_still_reports_play_failed():
    client = _Client(reject={"spotify:abc": 404})
    client.device_found = False
    with pytest.raises(TrackSkipped, match="not found"):
        _driver(client).play(_t("abc"))


def test_a_403_does_not_re_resolve_the_device():
    client = _Client(reject={"spotify:abc": 403})
    with pytest.raises(TrackSkipped, match="http_403"):
        _driver(client).play(_t("abc"))
    assert not any(c[0] == "resolve" for c in client.calls)


def test_driver_pause_is_addressed_to_the_replay_device():
    client = _Client()
    client.live = PlaybackState(
        is_playing=True, device_id="dev-1", track_uris=frozenset({"spotify:track:abc"})
    )
    _driver(client).pause()
    assert client.calls == [("state?",), ("pause", "dev-1")]
    assert client.live.is_playing is False


def test_driver_pause_leaves_the_owner_playing_on_another_device():
    # The owner took the account to the phone: a pause now, addressed or not,
    # would be the owner's song stopping (#325).
    client = _Client()
    client.other = _phone()
    _driver(client).pause()
    assert [c for c in client.calls if c[0] == "pause"] == []
    assert client.violations == []


def test_driver_pause_sends_nothing_when_the_replay_device_is_already_quiet():
    client = _Client()
    client.live = PlaybackState(
        is_playing=False, device_id="dev-1", track_uris=frozenset({"spotify:track:abc"})
    )
    _driver(client).pause()
    assert [c for c in client.calls if c[0] == "pause"] == []


def test_driver_pause_sends_nothing_when_the_account_is_unreadable():
    # Fail closed: not knowing who plays, the driver touches nothing.
    client = _Client()
    client.live = PlaybackState(
        is_playing=True, device_id="dev-1", track_uris=frozenset({"spotify:track:abc"})
    )
    client.state_error = RuntimeError("token refresh failed")
    _driver(client).pause()
    assert [c for c in client.calls if c[0] == "pause"] == []


# --- the end-of-window check (#325) -------------------------------------- #


def _played(client: _Client, sid: str = "abc", **kw) -> SpotifyReplayDriver:
    driver = _driver(client, **kw)
    driver.play(_t(sid))
    return driver


def test_confirm_passes_while_the_replay_device_plays_the_queued_track():
    client = _Client()
    assert _played(client).confirm_playback(_t("abc")) is None


def test_confirm_passes_a_relinked_copy_of_the_queued_track():
    # Spotify may play a relinked copy: the item's uri differs, its
    # linked_from is the uri replay asked for, and the state carries both.
    client = _Client()
    driver = _played(client)
    client.live = replace(
        client.live, track_uris=frozenset({"spotify:track:relinked", "spotify:track:abc"})
    )
    assert driver.confirm_playback(_t("abc")) is None


def test_the_twin_of_the_last_track_is_a_takeover_during_the_next_one():
    client = _Client()
    client.twins = {"spotify:track:abc": "spotify:track:twin"}
    driver = _played(client)
    driver.play(_t("def"))
    client.live = replace(client.live, track_uris=frozenset({"spotify:track:twin"}))
    assert driver.confirm_playback(_t("def")) == "takeover"


def test_confirm_fails_when_the_replay_device_was_paused():
    client = _Client()
    driver = _played(client)
    client.live = replace(client.live, is_playing=False)
    assert driver.confirm_playback(_t("abc")) == "takeover: replay device paused"


def test_confirm_fails_when_the_replay_device_plays_another_track():
    client = _Client()
    driver = _played(client)
    client.live = replace(client.live, track_uris=frozenset({"spotify:track:owner-song"}))
    assert driver.confirm_playback(_t("abc")) == "takeover"


def test_confirm_fails_when_the_owner_moved_the_account_to_another_device():
    client = _Client()
    driver = _played(client)
    client.other = _phone()
    assert driver.confirm_playback(_t("abc")) == "account_busy"


def test_confirm_fails_when_the_replay_device_is_no_longer_the_active_one():
    # The owner moved playback to the phone and paused it there, or the web
    # player went away: nothing plays, and not on the replay's device.
    client = _Client()
    driver = _played(client)
    client.other = replace(_phone(), is_playing=False)
    assert driver.confirm_playback(_t("abc")) == "takeover: replay device not active"


def test_confirm_fails_when_the_account_is_unreadable():
    client = _Client()
    driver = _played(client)
    client.state_error = ConnectionError("player endpoint down")
    assert driver.confirm_playback(_t("abc")) == "account_state_unreadable"


def test_a_failed_confirm_pauses_the_run_for_a_full_quiet_wait():
    # The owner paused the web player mid-capture. The account reads quiet,
    # but the next track must not start at once over his pause: the run
    # waits, like any pause, until the account has read quiet for
    # QUIET_RESUME_S, counted from the first quiet read after the failure.
    clock = _Clock()
    client = _Client()
    driver = _played(client, clock=clock, account_poll_s=30.0)
    clock.t = 100.0
    client.live = replace(client.live, is_playing=False)
    assert driver.confirm_playback(_t("abc")) == "takeover: replay device paused"

    signals = []
    for t in (100.0, 130.0, 100.0 + 30.0 + QUIET_RESUME_S):
        clock.t = t
        signals.append(driver.account())
    assert signals == ["pause", "pause", "continue"]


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
        def pause(self, *, device_id: str | None = None) -> None:
            # the first capture's end: the owner revokes now
            super().pause(device_id=device_id)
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
        if not client.live.is_playing:
            return []
        return [SmtcSessionView(PHANTOM, True, title=names[client.plays()[-1]], artist="A")]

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


def test_the_owner_listening_mid_capture_pauses_the_run_until_the_account_is_quiet(tmp_path):
    # #325: during abc's capture the owner starts his own music on the phone
    # (Connect moves the account there, so the web player stops). The run
    # pauses without touching his playback, the attempt yields, and nothing
    # plays again until the account has read quiet for QUIET_RESUME_S.
    store = UserStore(root=tmp_path)
    clock = _Clock()
    owner = SimpleNamespace(taken=False, cleared_at=None, reads=0)
    play_times: list[float] = []

    class _OwnersAccount(_Client):
        def playback_state(self) -> PlaybackState:
            owner.reads += 1
            if owner.reads > 500:  # bound the run if nothing ever pauses
                self.other = None
            return super().playback_state()

        def play(self, track_id: str) -> None:
            play_times.append(clock.t)
            super().play(track_id)

    client = _OwnersAccount()

    class _OwnerStartsListening(_Capture):
        def read(self, duration_s: float) -> AudioFrame:
            if not owner.taken:
                owner.taken = True
                client.live = replace(client.live, is_playing=False)
                client.other = _phone()
            # Shorter than the window, so the capture polls control again.
            return AudioFrame(samples=_tone(80), sample_rate=16000)

    def owner_stops(t: float) -> None:
        if client.other is not None and t >= 10.0:
            client.other = None
            owner.cleared_at = t

    clock.on_sleep = owner_stops

    results, _ = _run(
        store,
        [_t("abc"), _t("def")],
        client=client,
        clock=clock,
        capture=_OwnerStartsListening(),
    )

    assert [(r.track_id, r.outcome, r.reason) for r in results] == [
        ("spotify:abc", "yielded", "account_busy"),
        ("spotify:def", "ok", None),
        ("spotify:abc", "ok", None),
    ]
    assert client.violations == []
    assert owner.cleared_at == 10.0
    assert play_times[1] >= owner.cleared_at + QUIET_RESUME_S


def test_a_track_spotify_plays_as_its_market_twin_is_kept(tmp_path):
    # #353: the player's state names the twin alone, with no linked_from. The
    # first live run read each such track as a takeover, twice, and lost it.
    store = UserStore(root=tmp_path)
    client = _Client()
    client.twins = {"spotify:track:abc": "spotify:track:twin"}

    results, _ = _run(store, [_t("abc"), _t("def")], client=client)

    assert [(r.track_id, r.outcome, r.reason) for r in results] == [
        ("spotify:abc", "ok", None),
        ("spotify:def", "ok", None),
    ]
    assert store.has_audio_analysis("spotify:abc")


def test_a_failed_twin_lookup_still_plays_and_accepts_only_the_requested_track(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client()
    client.twin_error = ConnectionError("tracks endpoint down")
    client.twins = {"spotify:track:def": "spotify:track:twin"}

    results, _ = _run(store, [_t("abc"), _t("def")], client=client)

    assert [(r.track_id, r.outcome, r.reason) for r in results][:2] == [
        ("spotify:abc", "ok", None),
        ("spotify:def", "yielded", "takeover"),
    ]


def test_a_capture_whose_web_player_was_paused_is_discarded_and_the_run_waits(tmp_path):
    # #325: the owner pauses the web player mid-capture. Nobody plays, so the
    # account reads quiet and no poll interrupts the capture, but the buffer
    # holds a stopped track. The end-of-window check discards it, and the
    # next track waits for the account to read quiet, as after any yield.
    store = UserStore(root=tmp_path)
    clock = _Clock()
    play_times: list[float] = []

    class _Account(_Client):
        def play(self, track_id: str) -> None:
            play_times.append(clock.t)
            super().play(track_id)

    client = _Account()
    owner = SimpleNamespace(paused=False)

    class _OwnerPausesTheTab(_Capture):
        def read(self, duration_s: float) -> AudioFrame:
            if not owner.paused:
                owner.paused = True
                client.live = replace(client.live, is_playing=False)
            return super().read(duration_s)

    results, _ = _run(
        store,
        [_t("abc"), _t("def")],
        client=client,
        clock=clock,
        capture=_OwnerPausesTheTab(),
        driver=_driver(client, clock, account_poll_s=30.0),
    )

    assert [(r.track_id, r.outcome, r.reason) for r in results] == [
        ("spotify:abc", "yielded", "takeover: replay device paused"),
        ("spotify:def", "ok", None),
        ("spotify:abc", "ok", None),
    ]
    assert play_times[1] >= QUIET_RESUME_S
    assert client.violations == []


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


def test_a_403_is_not_requeued(tmp_path):
    store = UserStore(root=tmp_path)
    client = _Client(reject={"spotify:abc": 403})

    results, _ = _run(store, [_t("abc"), _t("def")], client=client)

    assert [(r.track_id, r.outcome) for r in results] == [
        ("spotify:abc", "play_failed"),
        ("spotify:def", "ok"),
    ]
    assert [e for e in _journal(store) if e["outcome"] == "requeued"] == []


def test_tracks_not_in_the_market_neither_stop_the_run_nor_come_back_on_resume(tmp_path):
    """Three tracks Spotify does not offer in the account's market stood at the
    head of the queue: every resumed run tried them first and ended on the
    three-failure rule, for a day and a half (2026-12-29)."""
    store = UserStore(root=tmp_path)
    client = _Client()
    client.not_in_market = {"spotify:x", "spotify:y", "spotify:z"}

    first, _ = _run(store, [_t("x"), _t("y"), _t("z"), _t("abc")], client=client)
    resumed, _ = _run(store, [_t("x"), _t("y"), _t("z"), _t("def")], client=client, resume=True)

    assert [(r.track_id, r.outcome, r.reason) for r in first] == [
        ("spotify:x", "play_failed", "not_in_market"),
        ("spotify:y", "play_failed", "not_in_market"),
        ("spotify:z", "play_failed", "not_in_market"),
        ("spotify:abc", "ok", None),
    ]
    assert [(r.track_id, r.outcome) for r in resumed] == [("spotify:def", "ok")]
    assert client.plays() == ["spotify:abc", "spotify:def"]


def test_three_refused_plays_still_stop_the_run_and_come_back_on_resume(tmp_path):
    """A 403 on tracks the market has is about the account or the player."""
    store = UserStore(root=tmp_path)
    client = _Client(reject={"spotify:x": 403, "spotify:y": 403, "spotify:z": 403})

    first, _ = _run(store, [_t("x"), _t("y"), _t("z"), _t("abc")], client=client)
    client.reject.clear()
    resumed, _ = _run(store, [_t("x")], client=client, resume=True)

    assert [(r.track_id, r.reason) for r in first] == [
        ("spotify:x", "http_403"),
        ("spotify:y", "http_403"),
        ("spotify:z", "http_403"),
    ]
    assert [(r.track_id, r.outcome) for r in resumed] == [("spotify:x", "ok")]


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
        _driver(client).play(_t("abc"))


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


def test_a_track_the_owner_takes_over_twice_is_a_play_failure_then_retried(tmp_path):
    # #325: the owner pauses the web player on abc's first two attempts. The
    # first is a yield; the second in a row is a play failure that spends
    # abc's one requeue, so abc does not wait its turn forever.
    store = UserStore(root=tmp_path)
    clock = _Clock()
    client = _Client()
    pauses_left = {"spotify:track:abc": 2}

    class _OwnerPausesAbc(_Capture):
        def read(self, duration_s: float) -> AudioFrame:
            (uri,) = client.live.track_uris or {None}
            if client.live.is_playing and pauses_left.get(uri, 0) > 0:
                pauses_left[uri] -= 1
                client.live = replace(client.live, is_playing=False)
            return super().read(duration_s)

    results, _ = _run(
        store,
        [_t("abc"), _t("def")],
        client=client,
        clock=clock,
        capture=_OwnerPausesAbc(),
        driver=_driver(client, clock, account_poll_s=30.0),
    )

    assert [(r.track_id, r.outcome, r.reason) for r in results] == [
        ("spotify:abc", "yielded", "takeover: replay device paused"),
        ("spotify:def", "ok", None),
        ("spotify:abc", "play_failed", "takeover_repeated: takeover: replay device paused"),
        ("spotify:abc", "ok", None),
    ]
    assert client.violations == []


def test_a_busy_account_is_not_a_takeover():
    assert is_takeover("takeover")
    assert is_takeover("takeover: replay device paused")
    assert not is_takeover("account_busy")
    assert not is_takeover("account_state_unreadable")
    assert not is_takeover("takeover_repeated: takeover")
    assert not is_takeover(None)


def test_something_playing_on_the_replay_device_before_the_first_play_is_a_yield():
    # #325: nothing is ours before the run's first play, so a track on the
    # replay device was picked by someone else; replay must not replace it.
    client = _Client()
    client.live = PlaybackState(
        is_playing=True, device_id="dev-1", track_uris=frozenset({"spotify:track:owner-song"})
    )
    with pytest.raises(PlayYielded) as raised:
        _driver(client).play(_t("abc"))
    assert str(raised.value) == "account_busy"
    assert client.plays() == []


def test_a_takeover_found_before_the_play_is_a_busy_yield_not_a_takeover():
    # #325 decision 6: the owner took the device over during abc; the next
    # track has not played, so it yields busy and is not marked taken over.
    client = _Client()
    driver = _driver(client)
    driver.play(_t("abc"))
    client.live = PlaybackState(
        is_playing=True, device_id="dev-1", track_uris=frozenset({"spotify:track:owner-song"})
    )
    with pytest.raises(PlayYielded) as raised:
        driver.play(_t("def"))
    assert str(raised.value) == "account_busy"
    assert client.plays() == ["spotify:abc"]
