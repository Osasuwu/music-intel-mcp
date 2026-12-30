"""The Spotify replay path (#281, S5 of the AFK-replay chain #262).

Pieces the ``replay-capture-spotify`` command wires together:

- :class:`SpotifyReplayDriver` -- the :class:`~music_intel_mcp.replay_capture.
  ReplayDriver` over :class:`~music_intel_mcp.automated_playback.
  SpotifyPlaybackClient`. A busy account at play time is a yield, not a
  failure (#325: replay shares the owner's account); a 404 from the player
  re-resolves the device. A track Spotify plays as its market twin counts as
  the track asked for (#353). Every other refused play is a
  :class:`~music_intel_mcp.automated_playback.TrackSkipped`, which the
  capture journals as ``play_failed``; the queue requeues it once only when
  :func:`is_retryable_play_failure` (a stale-device 404, a repeated
  takeover). Near the end of each window it confirms the replay device
  still plays the track; a miss is a takeover (:func:`is_takeover`), and a
  track taken over twice in a row is a play failure.
- :class:`AccountYield` -- polls the account's playback (every
  :data:`ACCOUNT_POLL_S`) and pauses the run while something other than the
  replay plays on it, resuming after the account has been quiet for
  ``quiet_resume_s`` (``--quiet-resume``).
- :func:`consent_gated` -- the run-control source: ``stop`` once the
  ``replay-capture`` consent is gone or unreadable, else the guards' signal
  (#280), which :func:`run_spotify_replay` combines with the account's
  (:class:`AccountYield`). Run control polls it before every track and
  every capture read.
- :func:`run_spotify_replay` -- checks the consent and the account (``GET /me``
  ``id`` against ``--account``) before anything plays, then hands the queue
  to :func:`~music_intel_mcp.replay_capture.process_replay_queue` with the
  per-app capture route, the replay journal and the replay ledger. Replay
  writes no listening events: ``history.jsonl`` is organic listening only.
  Given ``own_tracks``, every track the driver plays is noted there, so the
  guards' SMTC yield tells the replay's own mirror from the participant
  (#310).
- :func:`find_browser_root_pid` -- the replay browser's root process, the
  target of per-process loopback capture (its child audio process is in the
  tree the capture includes).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any, Protocol

from .automated_playback import (
    DeviceNotFoundError,
    PlaybackState,
    SpotifyPlayRejected,
    TrackNotInMarketError,
    TrackSkipped,
)
from .models import TrackRef
from .replay_capture import (
    DEFAULT_REPLAY_WINDOW_S,
    NOT_IN_MARKET,
    TAKEOVER_REPEATED,
    PlayYielded,
    ReplayCaptureOutcome,
    _journal,
    process_replay_queue,
    replay_journal_path,
    replay_ledger_path,
)
from .replay_control import ControlSignal
from .replay_guards import QUIET_RESUME_S, OwnTrackRecordingDriver, ReplayOwnTracks
from .shared_store import canonical_track_id, spotify_track_uri

logger = logging.getLogger(__name__)

REPLAY_CAPTURE_SCOPE = "replay-capture"
"""The consent scope replay checks, compared exactly (#276 AC3, #281)."""


class ConsentMissingError(RuntimeError):
    """``replay-capture`` consent is not granted: nothing may play."""


class AccountMismatchError(RuntimeError):
    """The token's account is not the ``--account`` the run was started for."""

    def __init__(self, expected: str, actual: str) -> None:
        super().__init__(
            f"the Spotify token belongs to '{actual}', not the replay account '{expected}'"
        )
        self.expected = expected
        self.actual = actual


MISSING_SPOTIFY_ID = "missing_spotify_id"
_RETRYABLE_PREFIXES = ("http_404", TAKEOVER_REPEATED)

ACCOUNT_POLL_S = 30.0
"""How often the run control reads the account's playback state (#325): a
slower poll than the guards', as each read is a Web API call."""

ACCOUNT_BUSY = "account_busy"
"""Yield reason: the account plays on a device that is not the replay's, or
on the replay's device while the run is paused for the owner."""

ACCOUNT_UNREADABLE = "account_state_unreadable"
"""Yield reason: the playback state could not be read. Not knowing who plays
is treated as someone playing (grill #325, S1)."""

TAKEOVER = "takeover"
"""Yield reason prefix: the replay's own device plays something replay did
not ask for, so someone took it over."""

DEVICE_PAUSED = f"{TAKEOVER}: replay device paused"
"""End-of-window yield reason: the replay's device is active but paused."""

DEVICE_INACTIVE = f"{TAKEOVER}: replay device not active"
"""End-of-window yield reason: nothing plays, and the active device (if any)
is not the replay's."""


def is_takeover(reason: str | None) -> bool:
    """A yield because someone took the replay's own device over
    (:data:`TAKEOVER` and its sub-reasons), not because the account is busy
    elsewhere or unreadable (#325)."""
    return reason is not None and (reason == TAKEOVER or reason.startswith(f"{TAKEOVER}:"))


def is_retryable_play_failure(reason: str | None) -> bool:
    """A refused play worth one more try: a 404 from a stale device (the
    driver has re-resolved it), or a track taken over twice in a row
    (:data:`~music_intel_mcp.replay_capture.TAKEOVER_REPEATED`, #325), which
    gets its one requeue like any failure. A 403, a missing id or any other
    refusal will fail the same way again. A busy account is no refusal: the
    driver yields (:class:`~music_intel_mcp.replay_capture.PlayYielded`)."""
    return reason is not None and reason.startswith(_RETRYABLE_PREFIXES)


class PlaybackClient(Protocol):
    """The slice of ``SpotifyPlaybackClient`` the driver uses."""

    @property
    def device_id(self) -> str | None: ...

    def playback_state(self) -> PlaybackState: ...

    def market_twin_uri(self, track_id: str) -> str | None: ...

    def play(self, track_id: str) -> None: ...

    def pause(self, *, device_id: str | None = None) -> None: ...

    def resolve_device_id(self, device_name: str) -> str: ...


class AccountYield:
    """Whether someone other than the replay is using the playback account
    (#325). On an account the run shares with its owner, the owner's own
    listening always wins; on a dedicated one (#361), another player on it
    would stop the replay's track.

    :meth:`refresh` reads the playback state and sets :attr:`reason` (None
    when the account is quiet): playing on another device or with no device
    is :data:`ACCOUNT_BUSY`, an unreadable state :data:`ACCOUNT_UNREADABLE`,
    and the replay's own device playing a uri outside the ones replay last
    expected (:meth:`expect`) :data:`TAKEOVER`. The replay's device still on
    that last track is the replay's own lag, not someone else.

    Called, it is a run-control source: it reads at most every ``poll_s``,
    answers ``pause`` once a reason appears, and stays paused until the
    account has read quiet for ``quiet_resume_s`` -- while paused, the
    replay's own device playing anything is the owner's (they picked the web
    player), so it reads busy."""

    def __init__(
        self,
        read_state: Callable[[], PlaybackState],
        *,
        device_id: Callable[[], str | None],
        quiet_resume_s: float = QUIET_RESUME_S,
        poll_s: float = ACCOUNT_POLL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read_state = read_state
        self._device_id = device_id
        self._quiet_resume_s = quiet_resume_s
        self._poll_s = poll_s
        self._clock = clock
        self._expected: frozenset[str] = frozenset()
        self._paused = False
        self._last_read: float | None = None
        self._quiet_since: float | None = None
        self.reason: str | None = None

    def expect(self, uris: Iterable[str]) -> None:
        """The uris the track about to play on the replay's device answers to."""
        self._expected = frozenset(uris)

    def refresh(self) -> PlaybackState | None:
        """Read the state now; None when it could not be read."""
        now = self._clock()
        self._last_read = now
        try:
            state = self._read_state()
        except Exception as exc:  # noqa: BLE001 -- logged, and reads as a busy account
            logger.warning("playback state unreadable: %s: %s", type(exc).__name__, exc)
            self.reason = ACCOUNT_UNREADABLE
            self._quiet_since = None
            return None
        self.reason = self._classify(state)
        if self.reason is not None:
            self._quiet_since = None
        elif self._quiet_since is None:
            self._quiet_since = now
        return state

    def _classify(self, state: PlaybackState) -> str | None:
        if not state.is_playing:
            return None
        ours = self._device_id()
        if state.device_id is None or state.device_id != ours or self._paused:
            return ACCOUNT_BUSY
        if not self._expected or state.track_uris.isdisjoint(self._expected):
            # Before the run's first play nothing is ours: whatever plays on
            # the replay device was picked by someone else (#325).
            return TAKEOVER
        return None

    def confirm(self) -> str | None:
        """Whether the replay's device is the active one and still playing
        the track last expected (:meth:`expect`), read now: None, or the
        reason the capture under way must be discarded (#325). The answer
        becomes :attr:`reason`, so a failed check pauses the run at its next
        poll until the account has read quiet for ``quiet_resume_s``, counted
        from the first quiet read after it."""
        state = self.refresh()
        if state is None:
            return self.reason
        if state.device_id != self._device_id():
            reason = ACCOUNT_BUSY if state.is_playing else DEVICE_INACTIVE
        elif not state.is_playing:
            reason = DEVICE_PAUSED
        elif state.track_uris.isdisjoint(self._expected):
            reason = TAKEOVER
        else:
            reason = None
        self.reason = reason
        if reason is not None:
            self._quiet_since = None
        return reason

    def __call__(self) -> ControlSignal:
        now = self._clock()
        if self._last_read is None or now - self._last_read >= self._poll_s:
            self.refresh()
        if not self._paused:
            if self.reason is None:
                return "continue"
            self._paused = True
            return "pause"
        if (
            self.reason is None
            and self._quiet_since is not None
            and now - self._quiet_since >= self._quiet_resume_s
        ):
            self._paused = False
            return "continue"
        return "pause"


class SpotifyReplayDriver:
    """``ReplayDriver`` over the Spotify player, bound to one named device
    (the web-player tab in the replay browser, decision ``12681cbc``).
    :attr:`account` is its :class:`AccountYield`: a play is refused with
    :class:`~music_intel_mcp.replay_capture.PlayYielded` while someone else
    uses the account."""

    def __init__(
        self,
        client: PlaybackClient,
        *,
        device_name: str,
        quiet_resume_s: float = QUIET_RESUME_S,
        account_poll_s: float = ACCOUNT_POLL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client
        self._device_name = device_name
        self.account = AccountYield(
            client.playback_state,
            device_id=lambda: client.device_id,
            quiet_resume_s=quiet_resume_s,
            poll_s=account_poll_s,
            clock=clock,
        )

    def play(self, track: TrackRef) -> None:
        if track.spotify_id is None:
            raise TrackSkipped(MISSING_SPOTIFY_ID)
        uri = f"spotify:{track.spotify_id}"
        # Looked up before the account check, so nothing slow sits between
        # reading the account quiet and the play.
        answers_to = self._uris_of(uri)
        self.account.refresh()
        if self.account.reason is not None:
            # Before the play nothing of this track is playing, so a takeover
            # found now did not take this track over: it is the account being
            # busy, a pure yield that marks no track (#325, decision 6).
            reason = self.account.reason
            raise PlayYielded(ACCOUNT_BUSY if reason == TAKEOVER else reason)
        self.account.expect(answers_to)
        try:
            self._client.play(uri)
        except SpotifyPlayRejected as exc:
            reason = f"http_{exc.status_code}"
            if exc.status_code == 404:
                # The device id went stale (the tab reloaded, or the player
                # re-registered): look it up again for the requeued attempt.
                try:
                    self._client.resolve_device_id(self._device_name)
                except DeviceNotFoundError:
                    reason += f"; device '{self._device_name}' not found on re-resolve"
                except Exception as resolve_exc:  # noqa: BLE001 -- joins the 404's reason
                    reason += f"; device re-resolve failed: {type(resolve_exc).__name__}"
            raise TrackSkipped(reason) from exc

    def _uris_of(self, uri: str) -> set[str]:
        """The uris the player may report for ``uri``: its own and its market
        twin's. The player's state may name the twin alone (#353), so the pair
        is looked up beforehand. A track the market does not have is skipped
        there and then, before any play. A failed lookup costs a relinked track its
        capture, never the run: only the requested uri is then ours."""
        uris = {spotify_track_uri(uri)}
        try:
            twin = self._client.market_twin_uri(uri)
        except TrackNotInMarketError as exc:
            raise TrackSkipped(NOT_IN_MARKET) from exc
        except Exception as exc:  # noqa: BLE001 -- logged; only the asked uri is then ours
            logger.warning("market twin lookup failed: %s", type(exc).__name__)
        else:
            if twin is not None:
                uris.add(twin)
        return uris

    def confirm_playback(self, track: TrackRef) -> str | None:
        """The end-of-window check (#325, :meth:`AccountYield.confirm`) for
        ``track``, the one :meth:`play` started last; None keeps the capture."""
        return self.account.confirm()

    def pause(self) -> None:
        """Pause the replay's own device, and only when a fresh state read
        shows it playing (#325). The account is shared with the owner: an
        unaddressed pause, or one sent on a stale read, would stop the
        owner's playback on whatever device he moved to. A failed read sends
        nothing."""
        ours = self._client.device_id
        try:
            state = self._client.playback_state()
        except Exception as exc:  # noqa: BLE001 -- logged, and no pause is sent
            logger.warning("pause skipped, playback state unreadable: %s", type(exc).__name__)
            return
        if ours is None or not state.is_playing or state.device_id != ours:
            return
        self._client.pause(device_id=ours)


def consent_gated(
    has_consent: Callable[[], bool],
    guards: Callable[[], ControlSignal] | None,
) -> Callable[[], ControlSignal]:
    """A control source that answers ``stop`` while consent is missing or
    cannot be read (fail closed), and otherwise the guards' signal."""

    def source() -> ControlSignal:
        try:
            granted = has_consent()
        except Exception:
            logger.exception("replay-capture consent could not be read; stopping")
            return "stop"
        if not granted:
            return "stop"
        return guards() if guards is not None else "continue"

    return source


def preflight(
    *, account: str, fetch_account_id: Callable[[], str], has_consent: Callable[[], bool]
) -> None:
    """Consent first, then the account: raises :class:`ConsentMissingError`
    (without asking Spotify anything) or :class:`AccountMismatchError`."""
    if not has_consent():
        raise ConsentMissingError(f"consent with scope '{REPLAY_CAPTURE_SCOPE}' is not granted")
    actual = fetch_account_id()
    if actual != account:
        raise AccountMismatchError(account, actual)


def run_spotify_replay(
    *,
    queue: list[TrackRef],
    account: str,
    fetch_account_id: Callable[[], str],
    has_consent: Callable[[], bool],
    driver: SpotifyReplayDriver,
    track_duration_s: Callable[[TrackRef], float],
    guards: Callable[[], ControlSignal] | None = None,
    own_tracks: ReplayOwnTracks | None = None,
    **kwargs: Any,
) -> list[ReplayCaptureOutcome]:
    """Check consent, then the account, then replay ``queue`` (drained in
    place) through :func:`process_replay_queue` on the per-app route.

    Raises :class:`ConsentMissingError` or :class:`AccountMismatchError`
    before anything plays. ``kwargs`` go to ``process_replay_queue`` (capture,
    store, models, ``resume``, ``notifier``, ``keep_awake``, timings).
    ``own_tracks`` gets every track the driver played (#310); pass the same
    log to the guards."""
    preflight(account=account, fetch_account_id=fetch_account_id, has_consent=has_consent)
    replay_driver = driver if own_tracks is None else OwnTrackRecordingDriver(driver, own_tracks)

    def yield_to_others() -> ControlSignal:
        # Both sources are called on every poll, so each keeps its own quiet
        # timer current; the account throttles its own Web API reads.
        signals = (driver.account(), guards() if guards is not None else "continue")
        if "stop" in signals:
            return "stop"
        return "pause" if "pause" in signals else "continue"

    def duration(track: TrackRef) -> float:
        # Called outside the capture attempt, so a failure here would end the
        # run: fall back to the full window, which the capture caps anyway.
        try:
            return track_duration_s(track)
        except Exception:
            logger.exception("track duration lookup failed; using the full window")
            return DEFAULT_REPLAY_WINDOW_S

    store = kwargs.pop("store")
    journal_path = replay_journal_path(store)
    now = kwargs.get("now") or (lambda: datetime.now(UTC))
    # A track with no Spotify id can never play: journal it once and keep it
    # out of the loop, where a run of them would trip the failure streak.
    playable = []
    for track in queue:
        if track.spotify_id is None:
            ts = now()
            _journal(
                journal_path,
                track_id=canonical_track_id(track),
                outcome="play_failed",
                started_at=ts,
                ended_at=ts,
                reason=MISSING_SPOTIFY_ID,
            )
        else:
            playable.append(track)
    queue[:] = playable

    return process_replay_queue(
        queue=queue,
        track_duration_s=duration,
        driver=replay_driver,
        store=store,
        journal_path=journal_path,
        account=account,
        ledger_path=replay_ledger_path(store),
        capture_route="per_app_output",
        control_source=consent_gated(has_consent, yield_to_others),
        # Read right after the source said pause: the account's reason when
        # it was the account that paused, else None (a guard's organic yield).
        pause_reason=lambda: driver.account.reason,
        confirm_playback=driver.confirm_playback,
        retryable_play_failure=is_retryable_play_failure,
        takeover_yield=is_takeover,
        **kwargs,
    )


def find_browser_root_pid(
    exe_name: str,
    processes: Iterable[Any],
    *,
    parent_name: Callable[[int], str | None],
) -> int:
    """The pid of the one ``exe_name`` process whose parent is not
    ``exe_name`` itself -- the browser's root. ``processes`` yields objects
    with ``info = {"pid", "name", "ppid"}`` (``psutil.process_iter``);
    ``parent_name`` maps a pid to its process name, ``None`` when gone.

    Raises :class:`LookupError` when there is none, or when there are several
    (two browser instances or profiles): capturing the wrong one would record
    silence, so the caller must pick one with ``--browser-pid``."""
    wanted = exe_name.lower()
    roots = []
    for proc in processes:
        if (proc.info.get("name") or "").lower() != wanted:
            continue
        parent = parent_name(proc.info["ppid"])
        if (parent or "").lower() != wanted:
            roots.append(proc.info["pid"])
    if not roots:
        raise LookupError(f"no running {exe_name} process found")
    if len(roots) > 1:
        pids = ", ".join(str(p) for p in roots)
        raise LookupError(f"several {exe_name} roots ({pids}); pass --browser-pid")
    return roots[0]
