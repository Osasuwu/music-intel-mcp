"""The Spotify replay path (#281, S5 of the AFK-replay chain #262).

Pieces the ``replay-capture-spotify`` command wires together:

- :class:`SpotifyReplayDriver` -- the :class:`~music_intel_mcp.replay_capture.
  ReplayDriver` over :class:`~music_intel_mcp.automated_playback.
  SpotifyPlaybackClient`. Before every play it checks that the account is
  not busy; a 404 from the player re-resolves the device. Every refused play
  is a :class:`~music_intel_mcp.automated_playback.TrackSkipped`, which the
  capture journals as ``play_failed``; the queue requeues it once only when
  :func:`is_retryable_play_failure` (a stale-device 404, a busy account).
- :func:`consent_gated` -- the run-control source: ``stop`` once the
  ``replay-capture`` consent is gone or unreadable, else the guards' signal
  (#280). Run control polls it before every track and every capture read.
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
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any, Protocol

from .automated_playback import DeviceNotFoundError, SpotifyPlayRejected, TrackSkipped
from .models import TrackRef
from .replay_capture import (
    DEFAULT_REPLAY_WINDOW_S,
    ReplayCaptureOutcome,
    _journal,
    process_replay_queue,
    replay_journal_path,
    replay_ledger_path,
)
from .replay_control import ControlSignal
from .replay_guards import OwnTrackRecordingDriver, ReplayOwnTracks
from .shared_store import canonical_track_id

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
_RETRYABLE_PREFIXES = ("http_404", "account_busy")


def is_retryable_play_failure(reason: str | None) -> bool:
    """A refused play worth one more try: a 404 from a stale device (the
    driver has re-resolved it) or a busy account. A 403, a missing id or any
    other refusal will fail the same way again."""
    return reason is not None and reason.startswith(_RETRYABLE_PREFIXES)


class PlaybackClient(Protocol):
    """The slice of ``SpotifyPlaybackClient`` the driver uses."""

    @property
    def device_id(self) -> str | None: ...

    def account_is_busy(self, *, ignore_device_id: str | None = None) -> bool: ...

    def play(self, track_id: str) -> None: ...

    def pause(self) -> None: ...

    def resolve_device_id(self, device_name: str) -> str: ...


class SpotifyReplayDriver:
    """``ReplayDriver`` over the Spotify player, bound to one named device
    (the web-player tab in the replay browser, decision ``12681cbc``)."""

    def __init__(self, client: PlaybackClient, *, device_name: str) -> None:
        self._client = client
        self._device_name = device_name

    def play(self, track: TrackRef) -> None:
        if track.spotify_id is None:
            raise TrackSkipped(MISSING_SPOTIFY_ID)
        # Our own device still playing (a lagging or failed pause of the last
        # track) is not someone else using the account.
        if self._client.account_is_busy(ignore_device_id=self._client.device_id):
            raise TrackSkipped("account_busy")
        try:
            self._client.play(f"spotify:{track.spotify_id}")
        except SpotifyPlayRejected as exc:
            reason = f"http_{exc.status_code}"
            if exc.status_code == 404:
                # The device id went stale (the tab reloaded, or the player
                # re-registered): look it up again for the requeued attempt.
                try:
                    self._client.resolve_device_id(self._device_name)
                except DeviceNotFoundError:
                    reason += f"; device '{self._device_name}' not found on re-resolve"
                except Exception as resolve_exc:  # keep the 404 the run acts on
                    reason += f"; device re-resolve failed: {type(resolve_exc).__name__}"
            raise TrackSkipped(reason) from exc

    def pause(self) -> None:
        self._client.pause()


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
        control_source=consent_gated(has_consent, guards),
        retryable_play_failure=is_retryable_play_failure,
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
