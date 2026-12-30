"""Replay capture contract (#166, pilot slice 1).

Automated playback (#128/#159) and live capture (#124/#139) are today two
loops that never meet: playback advances on wall clock alone, capture starts
whenever it starts, and a short/silent buffer would be embedded and written
first-write-wins, never replaced. This module is the single contract joining
them for the replay pilot: capture is armed on the target process **before**
the play call, the window anchors on the first non-silent frame and lasts
``min(track_duration, max_window_s)``, the driver pauses once the window is
collected, and a capture whose RMS is below threshold or whose buffer came up
short is discarded and journaled rather than silently embedded.

Identity is taken directly from the queue's ``TrackRef`` via
``canonical_track_id`` — this entry point never calls
``LiveIdentityResolver.resolve()`` or computes a chromaprint fingerprint for
identity purposes (decision ``2e17aafa``, refined by the #166 AC1 comment
thread and #140 decision ``09cf6008``).

Fingerprint sidecar (#270): every accepted capture runs ``fpcalc`` once more
on its analysed PCM and writes the raw chromaprint array with
``UserStore.write_fingerprint`` -- beside the analysis record (the pool when
one is configured), where ``near-dup scan`` reads fingerprints. It is evidence
for near-duplicate reconciliation only; the record key stays the queue's. A
missing or failing ``fpcalc`` never discards the capture: the attempt stays
``ok`` and its journal entry carries ``fingerprint_error``.

Record contract (#276, grill 2026-11-03):

- **Yield.** A pause from run control (#279: a pause handled inside
  :class:`~music_intel_mcp.replay_control.RunControl`, polled before every
  capture read) ends the attempt ``yielded`` and discards its buffer.
  ``process_replay_queue`` puts a yielded track at the back of the queue
  without spending its requeue, until the track has yielded
  ``YIELD_STREAK_LIMIT`` times in a row (#359). (#276 shipped this as a ``should_yield``
  callable; #279 folded it into run control -- one control path.)
- **Ledger.** With ``ledger_path`` set, every play attempt appends one
  :class:`ReplayLedgerEntry` -- every outcome, ``play_failed`` and ``yielded``
  included -- and an empty ``account`` is refused before capture starts. The
  ledger audits the replay account's windows; it is not applied to a
  participant's own history export. Replay ran on the owner's own account from
  #325 to #361, so that account's export holds replay plays; dropping them by
  the ledger is #329.
- **Capture route.** ``capture_route`` (:data:`CaptureRoute`) is required. It
  goes on the per-user analysis record (the root record) and on the ``ok``
  journal entry; a pool record gains no field (pool records stay
  provenance-free, ``446d7d0a``, #197), so under a pool the journal entry is
  the per-user record of the route.
- **Window probe.** Every accepted capture appends exactly one
  :class:`~music_intel_mcp.window_probe.WindowPair` to
  ``<data_root>/window_probe.jsonl`` -- written here, not by a caller-supplied
  rider (decision (a) on #276, 16.11, replacing the #169 rider pattern). The
  long leg reuses this capture's inference embedding; the short leg costs one
  extra embedding pass over a front truncation of the same buffer.

Run control (#279, decision ``81859701``): one ``control_source`` polled in
the queue loop and before every capture read, stop rules over consecutive
attempt outcomes, every ``Exception`` from the driver or the capture as a
journaled ``error`` outcome, keep-awake held only while a capture is in
progress, and one ``run_stopped`` journal line with the stop reason. See
:mod:`~music_intel_mcp.replay_control` and :func:`process_replay_queue`.

``on_capture_analyzed`` stays as an optional observer, called once per
*accepted* capture with the analyzed PCM and its inference result; a
discarded silent/short/yielded capture never reaches it.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, get_args, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .automated_playback import TrackSkipped
from .capture import LoopbackSource, RingBufferSink
from .chromaprint_fpcalc import compute_raw_fingerprint
from .inference import (
    EMBEDDING_SPACE_VERSION,
    AudioEmbeddingModel,
    ClassifierModel,
    run_inference,
)
from .models import TrackRef
from .replay_control import (
    DEFAULT_PAUSE_POLL_S,
    FAILURE_STREAK_LIMIT,
    SILENT_STREAK_LIMIT,
    YIELD_STREAK_LIMIT,
    ControlSignal,
    KeepAwake,
    Notifier,
    NullKeepAwake,
    RunControl,
)
from .replay_guards import notify_safely
from .shared_store import canonical_track_id
from .store import CaptureWindow, UserStore
from .window_probe import (
    DEFAULT_SHORT_WINDOW_S,
    append_window_pair,
    embed_window_pair,
    window_probe_path,
)

logger = logging.getLogger(__name__)

# Conservative, uncalibrated constants (issue #166 is `afk:2-plan`: these are
# judgement calls the plan pins now, not values derived from a real pool --
# same stance as #140 decision `bdb3c02a`). FakeLoopbackCapture's 0.1-amplitude
# test tone has RMS~=0.0707, comfortably above this threshold.
RMS_SILENCE_THRESHOLD = 0.01
DEFAULT_REPLAY_WINDOW_S = 120.0
SILENCE_POLL_INTERVAL_S = 0.5
MAX_SILENCE_WAIT_S = 20.0  # #275: 11.3 s start observed live; a cold tab start is slower still
CONFIRM_LEAD_S = 5.0
"""How long before the end of the track the playback check runs at the latest
(#325): at the very end the player may already have stopped or moved on."""

ReplayOutcome = Literal[
    "ok",
    "silent",
    "short",
    "play_failed",
    "sample_rate_mismatch",
    "yielded",
    "error",
    "stopped",
]

CaptureRoute = Literal["per_app_output", "muted_endpoint", "cable"]
"""Where the replay browser's audio was routed (grill 2026-11-03 D17b): its
own per-process output on an unused endpoint, the muted default endpoint, or
a virtual cable."""

CAPTURE_ROUTES: tuple[str, ...] = get_args(CaptureRoute)

RawFingerprintFn = Callable[[np.ndarray, int], tuple[list[int], float]]
"""``(pcm, sample_rate) -> (raw chromaprint array, duration_s)``, the shape of
:func:`~music_intel_mcp.chromaprint_fpcalc.compute_raw_fingerprint`."""


class PlayYielded(Exception):
    """Raised by a driver's ``play`` when the track was not played because
    someone else is using the playback account (#325). The message is the
    reason. Unlike :class:`~music_intel_mcp.automated_playback.TrackSkipped`
    it is no failure of the track."""


@runtime_checkable
class ReplayDriver(Protocol):
    """The seam the replay loop drives playback through. Deliberately
    ``TrackRef``-shaped (not ``SpotifyPlaybackClient``'s string-track-id
    ``play``/no-arg ``pause``) so it is testable without a device/token; a
    thin adapter bridges the two in real CLI wiring."""

    def play(self, track: TrackRef) -> None: ...

    def pause(self) -> None: ...


class ReplayJournalEntry(BaseModel):
    """One JSONL line per replay attempt (AC5)."""

    model_config = ConfigDict(extra="forbid")

    track_id: str
    outcome: str
    started_at: str
    ended_at: str
    reason: str | None = None
    capture_route: str | None = None  # #276: set on ``ok`` entries only
    fingerprint_error: str | None = None  # #270: the capture was kept, fpcalc failed


class ReplayLedgerEntry(BaseModel):
    """One JSONL line per replay *play attempt* (#276, grill 2026-11-03 D3b;
    was one per loop invocation under #167 AC1). It audits the replay
    account's windows; an entry without an account is refused. Not applied to
    participants' history exports any more (D3: with a dedicated account
    every export row is organic listening). Replay ran on the owner's own
    account from #325 to #361, so that does not hold for his export; #329
    tracks it."""

    model_config = ConfigDict(extra="forbid")

    account: str = Field(min_length=1)
    data_root: str
    started_at: str
    ended_at: str


@dataclass(frozen=True)
class ReplayCaptureOutcome:
    track_id: str
    outcome: ReplayOutcome
    analysis_path: Path | None
    reason: str | None
    started_at: datetime
    ended_at: datetime


def _window_samples(window_s: float, sample_rate: int) -> int:
    """Samples in a ``window_s`` window, rounded so float error in
    ``window_s * sample_rate`` (117.893 s x 48 kHz) neither drops nor adds one."""
    return max(1, round(window_s * sample_rate))


def _rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


def append_journal_line(path: Path, line: str) -> None:
    """Append one JSON line. A run killed mid-write leaves a last line with no
    newline: start on a fresh line then, so this entry is not glued to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                line = "\n" + line
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def read_journal_lines(path: Path) -> list[dict]:
    """The entries of a JSONL attempt journal, oldest first. A line that does
    not parse, one cut short by a killed run, is skipped; a cut inside a
    character does not stop the read. A missing file has no entries."""
    if not path.exists():
        return []
    entries: list[dict] = []
    # Split on "\n" only: splitlines() also breaks at U+2028 inside a reason.
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and "track_id" in entry and "outcome" in entry:
            entries.append(entry)
    return entries


def append_replay_journal_entry(path: Path, entry: ReplayJournalEntry) -> None:
    append_journal_line(path, entry.model_dump_json())


def summarize_replay_journal(path: Path) -> dict[str, int]:
    """Per-outcome counts across every journaled attempt (AC5's CLI summary)."""
    return dict(Counter(entry["outcome"] for entry in read_journal_lines(path)))


RESUME_SKIP_ATTEMPTS = 2  # silent/short attempts after which a track is given up on


def journal_handled_track_ids(path: Path) -> set[str]:
    """Track ids a resumed run must not play again (#277): any with an ``ok``
    entry, and any with ``RESUME_SKIP_ATTEMPTS`` ``silent``/``short`` entries
    (the first attempt plus its one requeue), and any ``play_failed`` with
    reason :data:`NOT_IN_MARKET`. ``requeued``, ``yielded``, ``set_aside`` and
    other ``play_failed`` entries do not count. A missing journal handles nothing."""
    done: set[str] = set()
    failures: dict[str, int] = {}
    for entry in read_journal_lines(path):
        track_id, outcome = entry["track_id"], entry["outcome"]
        if outcome == "ok" or (outcome == "play_failed" and entry.get("reason") == NOT_IN_MARKET):
            done.add(track_id)
        elif outcome in ("silent", "short"):
            failures[track_id] = failures.get(track_id, 0) + 1
    done.update(t for t, n in failures.items() if n >= RESUME_SKIP_ATTEMPTS)
    return done


def is_track_analysed(store: UserStore, track: TrackRef) -> bool:
    """#277: a track is analysed when an audio-analysis record exists under
    its ``spotify:`` key or its ``mbid:`` key (or its canonical key)."""
    keys = [canonical_track_id(track)]
    if track.spotify_id:
        keys.append(f"spotify:{track.spotify_id}")
    if track.mbid:
        keys.append(f"mbid:{track.mbid}")
    return any(store.has_audio_analysis(key) for key in keys)


def replay_journal_path(store: UserStore) -> Path:
    return store.root / "replay_journal.jsonl"


def replay_ledger_path(store: UserStore) -> Path:
    return store.root / "replay_ledger.jsonl"


def append_replay_ledger_entry(path: Path, entry: ReplayLedgerEntry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")


def _journal(
    journal_path: Path | None,
    *,
    track_id: str,
    outcome: str,
    started_at: datetime,
    ended_at: datetime,
    reason: str | None,
    capture_route: str | None = None,
    fingerprint_error: str | None = None,
) -> None:
    if journal_path is None:
        return
    append_replay_journal_entry(
        journal_path,
        ReplayJournalEntry(
            track_id=track_id,
            outcome=outcome,
            started_at=started_at.isoformat(),
            ended_at=ended_at.isoformat(),
            reason=reason,
            capture_route=capture_route,
            fingerprint_error=fingerprint_error,
        ),
    )


_YIELD_REASON = "organic session playing"
_STOP_REASON = "control stop"
TAKEOVER_REPEATED = "takeover_repeated"
"""Reason prefix of the ``play_failed`` a track's second takeover in a row
ends with (#325): the owner took it back twice, so it spends its one
requeue and counts toward the failure streak instead of yielding again."""
NOT_IN_MARKET = "not_in_market"
"""Reason of the ``play_failed`` of a track Spotify does not offer in the
account's market. It says nothing about the player, so it does not count
toward the failure streak, and a resumed run does not try the track again."""
RUN_TRACK_ID = "__run__"
"""``track_id`` of the one journal line a run writes when it ends (#279)."""

RunStopReason = Literal["silent_streak", "failure_streak", "control_stop", "queue_empty"]

_FAILURE_OUTCOMES = frozenset({"play_failed", "sample_rate_mismatch", "error", "short"})
_REQUEUED_OUTCOMES = frozenset({"silent", "short", "error"})


def _require_account(ledger_path: Path | None, account: str | None) -> None:
    """#276 AC2: a ledger entry without an account is refused -- up front,
    before anything plays, not when the first entry is written."""
    if ledger_path is not None and not account:
        raise ValueError("a replay ledger needs the replay account (account is empty)")


def _release_keep_awake(keep_awake: KeepAwake) -> None:
    """Release in cleanup: a failure is logged, never raised (#279 AC4)."""
    try:
        keep_awake.release()
    except Exception:
        logger.exception("keep_awake.release() failed")


def run_replay_capture(
    *,
    track: TrackRef,
    duration_s: float,
    capture: LoopbackSource,
    driver: ReplayDriver,
    store: UserStore,
    embedding_model: AudioEmbeddingModel,
    classifier: ClassifierModel,
    journal_path: Path | None = None,
    rms_threshold: float = RMS_SILENCE_THRESHOLD,
    max_window_s: float = DEFAULT_REPLAY_WINDOW_S,
    poll_interval_s: float = SILENCE_POLL_INTERVAL_S,
    max_silence_wait_s: float = MAX_SILENCE_WAIT_S,
    expected_sample_rate: int | None = None,
    on_capture_analyzed: Callable[..., None] | None = None,
    control: RunControl | None = None,
    keep_awake: KeepAwake | None = None,
    account: str | None = None,
    ledger_path: Path | None = None,
    probe_short_window_s: float = DEFAULT_SHORT_WINDOW_S,
    raw_fingerprint_fn: RawFingerprintFn = compute_raw_fingerprint,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    capture_route: CaptureRoute,
    confirm_playback: Callable[[TrackRef], str | None] | None = None,
    repeated_takeover: Callable[[str], bool] | None = None,
) -> ReplayCaptureOutcome:
    """Run one replay capture attempt for ``track`` (already resolved by the
    caller's queue selection — no identity resolution happens here).

    ``control`` (#279) is polled before every capture read: ``stop`` ends the
    attempt ``stopped``; a pause handled inside it (its ``pause_epoch``
    moved) ends the attempt ``yielded``. Either way the buffer is discarded.
    ``keep_awake`` is held from the moment the capture is armed until the
    attempt's ``finally``. Any ``Exception`` from the driver or the capture
    ends the attempt ``error`` (reason ``"<ExcType>: <msg>"``); the
    ``finally`` attempts ``driver.pause()`` once play was attempted, and a
    failure there is logged, not raised, as is a failing pause on the
    attempt's own path (stop, sample-rate mismatch, end of window) and a
    failing keep-awake release: none of them changes the outcome. The same holds for the steps after
    the capture (inference, the analysis write, the window-pair probe line,
    ``on_capture_analyzed``): an ``Exception`` there is that track's ``error``.
    ``KeyboardInterrupt`` propagates after the same cleanup.

    ``confirm_playback`` (#325), when given, is asked once per capture
    whether ``track`` still plays where it should: at the end of the window,
    but no later than :data:`CONFIRM_LEAD_S` before the track itself ends. A
    reason ends the attempt ``yielded`` with that reason and
    the buffer discarded; an exception from it is the attempt's ``error``.

    ``repeated_takeover`` (#325), when given, turns a yield whose reason it
    accepts into ``play_failed`` with reason ``takeover_repeated: <reason>``,
    on every yield path: the play refused, a pause mid-capture, the
    playback check. The queue passes it only for a track already taken
    over on its previous attempt.

    An accepted capture is fingerprinted with ``raw_fingerprint_fn`` right
    after its analysis is written (#270); the sidecar goes through
    ``store.write_fingerprint`` under the queue's key. Any ``Exception`` from
    the fingerprint step leaves the outcome ``ok`` and is journaled as the
    entry's ``fingerprint_error`` (``"<ExcType>: <msg>"``).

    Raises ``ValueError`` before arming the capture when ``capture_route`` is
    not a :data:`CaptureRoute` or when ``ledger_path`` is set without an
    ``account``."""
    if capture_route not in CAPTURE_ROUTES:
        raise ValueError(f"capture_route must be one of {CAPTURE_ROUTES}, got {capture_route!r}")
    _require_account(ledger_path, account)
    keep_awake = keep_awake if keep_awake is not None else NullKeepAwake()
    track_id = canonical_track_id(track)
    started_at = now()
    window_len = min(duration_s, max_window_s)
    epoch0 = control.pause_epoch if control is not None else 0

    def _finish(
        outcome: ReplayOutcome,
        *,
        reason: str | None,
        analysis_path: Path | None = None,
        fingerprint_error: str | None = None,
    ):
        ended_at = now()
        _journal(
            journal_path,
            track_id=track_id,
            outcome=outcome,
            started_at=started_at,
            ended_at=ended_at,
            reason=reason,
            capture_route=capture_route if outcome == "ok" else None,
            fingerprint_error=fingerprint_error,
        )
        if ledger_path is not None:
            append_replay_ledger_entry(
                ledger_path,
                ReplayLedgerEntry(
                    account=account or "",
                    data_root=str(store.root),
                    started_at=started_at.isoformat(),
                    ended_at=ended_at.isoformat(),
                ),
            )
        return ReplayCaptureOutcome(
            track_id=track_id,
            outcome=outcome,
            analysis_path=analysis_path,
            reason=reason,
            started_at=started_at,
            ended_at=ended_at,
        )

    playing = False  # play was attempted and did not report TrackSkipped
    paused = False  # the driver was paused on this attempt's own path

    def _pause() -> None:
        # A failed pause is logged, never raised (as in RunControl.poll()): it
        # must not turn a stop/ok/mismatch attempt into ``error``. It counts as
        # attempted, so the ``finally`` does not pause a second time.
        nonlocal paused
        paused = True
        try:
            driver.pause()
        except Exception:
            logger.exception("driver.pause() failed on the capture's own path")

    def _yielded(reason: str) -> ReplayCaptureOutcome:
        if repeated_takeover is not None and repeated_takeover(reason):
            return _finish("play_failed", reason=f"{TAKEOVER_REPEATED}: {reason}")
        return _finish("yielded", reason=reason)

    def _interrupted() -> ReplayCaptureOutcome | None:
        """Poll ``control`` before a read: the finished ``stopped`` or
        ``yielded`` attempt, or None to go on reading. A yield carries the
        reason its pause began with (#325), else the organic-session one."""
        nonlocal paused
        if control is None:
            return None
        if control.poll() == "stop":
            _pause()
            return _finish("stopped", reason=_STOP_REASON)
        if control.pause_epoch != epoch0:
            paused = True  # RunControl paused the driver when the pause began
            return _yielded(control.last_pause_reason or _YIELD_REASON)
        return None

    check_pending = confirm_playback is not None

    def _unconfirmed(captured: int) -> ReplayCaptureOutcome | None:
        """Once ``captured`` samples reach ``check_samples``, ask
        ``confirm_playback`` once whether the track still plays where it
        should (#325): a reason discards the buffer and ends the attempt
        ``yielded``; the ``finally`` pauses the replay device."""
        nonlocal check_pending
        if not check_pending or captured < check_samples:
            return None
        check_pending = False
        reason = confirm_playback(track)
        if reason is None:
            return None
        return _yielded(reason)

    sink: RingBufferSink | None = None
    check_samples = 0
    try:
        capture.start()
        keep_awake.acquire()
        playing = True
        try:
            driver.play(track)
        except TrackSkipped as exc:
            playing = False
            return _finish("play_failed", reason=str(exc) or "play failed")
        except PlayYielded as exc:
            # Nothing of ours plays, so nothing is paused: a pause now would
            # land on whoever holds the account (#325).
            playing = False
            return _yielded(str(exc) or _YIELD_REASON)

        waited = 0.0
        while waited < max_silence_wait_s:
            if (done := _interrupted()) is not None:
                return done
            frame = capture.read(poll_interval_s)
            if expected_sample_rate is not None and frame.sample_rate != expected_sample_rate:
                _pause()
                return _finish(
                    "sample_rate_mismatch",
                    reason=f"got {frame.sample_rate}Hz, expected {expected_sample_rate}Hz",
                )
            if _rms(frame.samples) >= rms_threshold:
                window_samples = _window_samples(window_len, frame.sample_rate)
                # Check at the window's end, but never later than
                # CONFIRM_LEAD_S before the track's own end, where the player
                # stops by itself. The window opens on the first sound, so a
                # quiet start (``waited``) has already used up that much of
                # the track.
                until_check_s = min(window_len, duration_s - waited - CONFIRM_LEAD_S)
                check_samples = round(until_check_s * frame.sample_rate)
                # Room for the window plus the read that crosses it: the ring
                # must not evict here, or its total hovers just under a window
                # that the read size does not divide and the loop never ends
                # (a live run hung on its first track, 2026-12-04).
                sink = RingBufferSink(
                    max_seconds=window_len
                    + max(poll_interval_s, frame.samples.shape[0] / frame.sample_rate),
                    sample_rate=frame.sample_rate,
                    channels=frame.samples.shape[1],
                )
                sink.write(frame)
                break
            waited += poll_interval_s

        if sink is None:
            _pause()
            return _finish("silent", reason="no signal above threshold before max wait")

        while sink.total_samples < window_samples:
            if (done := _interrupted()) is not None:
                return done
            if (done := _unconfirmed(sink.total_samples)) is not None:
                return done
            frame = capture.read(poll_interval_s)
            if frame.samples.shape[0] == 0:
                break
            sink.write(frame)
        if (done := _unconfirmed(sink.total_samples)) is not None:
            return done

        _pause()
    except Exception as exc:  # noqa: BLE001 -- journaled; #279 AC4: never escapes the run
        return _finish("error", reason=f"{type(exc).__name__}: {exc}")
    finally:
        if playing and not paused:
            try:
                driver.pause()
            except Exception:
                logger.exception("driver.pause() failed in the capture's finally")
        try:
            capture.stop()
        except Exception:
            logger.exception("capture.stop() failed in the capture's finally")
        _release_keep_awake(keep_awake)

    if sink.total_samples < window_samples:
        return _finish(
            "short", reason=f"captured {sink.duration_s:.2f}s < window {window_len:.2f}s"
        )
    pcm = sink.read_all()[:window_samples]  # the read that crossed the window overshoots
    if _rms(pcm) < rms_threshold:
        return _finish("silent", reason=f"rms below threshold {rms_threshold}")

    try:
        inference = run_inference(
            pcm,
            sample_rate=sink.sample_rate,
            embedding_model=embedding_model,
            classifier=classifier,
        )
        analysis_path = store.write_audio_analysis(
            track_id=track_id,
            embedding=inference.embedding,
            tags=inference.tags,
            model_version=EMBEDDING_SPACE_VERSION,
            input_rms=inference.input_rms,
            capture_route=capture_route,
            # #313: the window the run asked for, from playback start; a track
            # shorter than it was captured whole but keeps the requested length.
            window=CaptureWindow("replay", window_start_s=0.0, window_len_s=max_window_s),
        )
        # #270: near-dup evidence beside the analysis record (pool when set),
        # keyed by the queue's track_id. Best-effort: a failure is journaled
        # on the ok entry, never a reason to discard the capture.
        fingerprint_error: str | None = None
        try:
            raw_fingerprint, fp_duration_s = raw_fingerprint_fn(pcm, sink.sample_rate)
            store.write_fingerprint(
                track_id=track_id, fingerprint=raw_fingerprint, duration_s=fp_duration_s
            )
        except Exception as exc:  # noqa: BLE001 -- journaled on the ok entry
            fingerprint_error = f"{type(exc).__name__}: {exc}"
        # #276 AC5: exactly one window-probe line per accepted capture, written
        # here rather than by a rider (decision (a), 16.11). Same buffer, and the
        # long leg is the embedding just computed.
        append_window_pair(
            window_probe_path(store),
            embed_window_pair(
                track_id=track_id,
                pcm=pcm,
                sample_rate=sink.sample_rate,
                embedding_model=embedding_model,
                short_window_s=probe_short_window_s,
                long_embedding=inference.embedding,
            ),
        )
        if on_capture_analyzed is not None:
            # Passive observer of an accepted capture, given the analyzed PCM,
            # never the raw frames.
            on_capture_analyzed(
                track_id=track_id,
                pcm=pcm,
                sample_rate=sink.sample_rate,
                embedding=inference.embedding,
                tags=inference.tags,
            )
    except Exception as exc:  # noqa: BLE001 -- journaled as this track's error (#279 AC4)
        return _finish("error", reason=f"{type(exc).__name__}: {exc}")
    return _finish(
        "ok", reason=None, analysis_path=analysis_path, fingerprint_error=fingerprint_error
    )


def process_replay_queue(
    *,
    queue: list[TrackRef],
    track_duration_s: Callable[[TrackRef], float],
    capture: LoopbackSource,
    driver: ReplayDriver,
    store: UserStore,
    embedding_model: AudioEmbeddingModel,
    classifier: ClassifierModel,
    journal_path: Path | None = None,
    requeue_limit: int = 1,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    account: str | None = None,
    ledger_path: Path | None = None,
    resume: bool = False,
    capture_route: CaptureRoute,
    control_source: Callable[[], ControlSignal] | None = None,
    keep_awake: KeepAwake | None = None,
    pause_poll_s: float = DEFAULT_PAUSE_POLL_S,
    sleep: Callable[[float], None] = time.sleep,
    notifier: Notifier | None = None,
    retryable_play_failure: Callable[[str | None], bool] | None = None,
    pause_reason: Callable[[], str | None] | None = None,
    takeover_yield: Callable[[str | None], bool] | None = None,
    **run_kwargs,
) -> list[ReplayCaptureOutcome]:
    """Drive ``queue`` (mutable, drained in place -- mirrors the CLI's
    existing ``_cmd_automated_playback`` requeue-via-append idiom) through
    :func:`run_replay_capture`, re-queuing a ``silent``/``short``/``error``
    track up to ``requeue_limit`` times (AC3; ``error`` spends a requeue,
    Пётр 16.11). A ``play_failed`` track is requeued the same way only when
    ``retryable_play_failure`` says its reason is transient (#281: the
    Spotify driver's stale-device 404; #325: a repeated takeover); without
    it, never. A ``yielded``
    track goes to the back of the queue and journals ``requeued`` (reason
    ``yielded``) without spending its requeue (#276); a ``stopped`` one is not requeued.

    A track that yields :data:`YIELD_STREAK_LIMIT` times in a row, whatever the
    reasons, is set aside (#359): it is not requeued, the journal gets one
    ``set_aside`` line with the last reason, and the run goes on. Without this a
    track that always yields kept the run from ever ending. Any other outcome of
    the track restarts its count. The journal does not settle such a track, so
    ``resume=True`` plays it again.

    Same-account replay (#325): ``pause_reason`` names why run control is
    paused (the account is busy or unreadable) for its notice and journal;
    ``confirm_playback`` (passed through ``run_kwargs`` to
    :func:`run_replay_capture`) checks the replay device still plays the track
    near the end of the window. ``takeover_yield`` says which yield reasons are
    takeovers: a track whose previous attempt was taken over, and is taken
    over again, ends ``play_failed`` with reason :data:`TAKEOVER_REPEATED`
    instead of yielding forever. Any other outcome resets that count.

    Run control (#279): ``control_source`` is wrapped in one
    :class:`~music_intel_mcp.replay_control.RunControl`, polled before each
    track and before every capture read; ``stop`` ends the run. The run also
    stops after :data:`SILENT_STREAK_LIMIT` consecutive ``silent`` attempts
    or :data:`FAILURE_STREAK_LIMIT` consecutive ``play_failed`` /
    ``sample_rate_mismatch`` / ``error`` / ``short`` ones, a ``play_failed``
    with reason :data:`NOT_IN_MARKET` left out; ``ok`` resets both
    streaks, ``yielded`` and ``stopped`` leave them. ``keep_awake`` is
    released at run end whatever happens. With ``journal_path`` set, the run
    ends with one journal line, ``track_id`` :data:`RUN_TRACK_ID`, outcome
    ``run_stopped`` and a :data:`RunStopReason` -- not written when an
    exception (``KeyboardInterrupt``) propagates. The same stop shows one
    local notification through ``notifier`` (#280); a failing notifier is
    logged and never loses the journal line.

    When ``ledger_path`` is given, each play attempt appends one window to the
    replay ledger (#276; appended, never overwritten, so windows survive
    restarts); ``account`` is then required, checked before the loop starts.

    ``resume=True`` (needs ``journal_path``) first drops every queued track the
    journal already settles (:func:`journal_handled_track_ids`, #277). Resuming
    or not, each track is checked with :func:`is_track_analysed` immediately
    before it is played and skipped, unplayed and unjournaled, when an analysis
    already exists."""
    _require_account(ledger_path, account)
    keep_awake = keep_awake if keep_awake is not None else NullKeepAwake()
    control = (
        RunControl(
            control_source,
            driver=driver,
            keep_awake=keep_awake,
            pause_poll_s=pause_poll_s,
            sleep=sleep,
            pause_reason=pause_reason,
        )
        if control_source is not None
        else None
    )
    run_started_at = now()
    results: list[ReplayCaptureOutcome] = []
    if resume and journal_path is not None:
        handled = journal_handled_track_ids(journal_path)
        queue[:] = [t for t in queue if canonical_track_id(t) not in handled]
    requeue_counts: dict[str, int] = {}
    taken_over: set[str] = set()  # tracks whose last attempt was a takeover
    yield_counts: dict[str, int] = {}  # each track's yields in a row
    set_aside = 0
    silent_streak = 0
    failure_streak = 0
    stop_reason: RunStopReason = "queue_empty"

    def _note(track_id: str, outcome: str, reason: str) -> None:
        ts = now()
        _journal(
            journal_path,
            track_id=track_id,
            outcome=outcome,
            started_at=ts,
            ended_at=ts,
            reason=reason,
        )

    def _requeued(track: TrackRef, track_id: str, reason: str) -> None:
        queue.append(track)
        _note(track_id, "requeued", reason)

    try:
        while queue:
            if control is not None and control.poll() == "stop":
                stop_reason = "control_stop"
                break
            track = queue.pop(0)
            if is_track_analysed(store, track):
                continue
            outcome = run_replay_capture(
                track=track,
                duration_s=track_duration_s(track),
                capture=capture,
                driver=driver,
                store=store,
                embedding_model=embedding_model,
                classifier=classifier,
                journal_path=journal_path,
                now=now,
                account=account,
                ledger_path=ledger_path,
                capture_route=capture_route,
                control=control,
                keep_awake=keep_awake,
                repeated_takeover=(
                    takeover_yield if canonical_track_id(track) in taken_over else None
                ),
                **run_kwargs,
            )
            results.append(outcome)
            if takeover_yield is not None:
                if (outcome.outcome == "yielded" and takeover_yield(outcome.reason)) or (
                    outcome.outcome == "play_failed"
                    and (outcome.reason or "").startswith(TAKEOVER_REPEATED)
                ):
                    taken_over.add(outcome.track_id)
                else:
                    taken_over.discard(outcome.track_id)

            if outcome.outcome == "stopped":
                stop_reason = "control_stop"
                break
            if outcome.outcome == "ok":
                silent_streak = failure_streak = 0
            elif outcome.outcome == "silent":
                silent_streak += 1
            elif outcome.outcome in _FAILURE_OUTCOMES and outcome.reason != NOT_IN_MARKET:
                failure_streak += 1

            if outcome.outcome == "yielded":
                yields = yield_counts.get(outcome.track_id, 0) + 1
                yield_counts[outcome.track_id] = yields
            else:
                yields = 0
                yield_counts.pop(outcome.track_id, None)

            if yields >= YIELD_STREAK_LIMIT:
                set_aside += 1
                _note(
                    outcome.track_id,
                    "set_aside",
                    f"yielded {yields} times in a row: {outcome.reason}",
                )
            elif outcome.outcome == "yielded":
                _requeued(track, outcome.track_id, "yielded")
            elif outcome.outcome in _REQUEUED_OUTCOMES or (
                outcome.outcome == "play_failed"
                and retryable_play_failure is not None
                and retryable_play_failure(outcome.reason)
            ):
                n = requeue_counts.get(outcome.track_id, 0)
                if n < requeue_limit:
                    requeue_counts[outcome.track_id] = n + 1
                    _requeued(track, outcome.track_id, outcome.outcome)

            if silent_streak >= SILENT_STREAK_LIMIT:
                stop_reason = "silent_streak"
                break
            if failure_streak >= FAILURE_STREAK_LIMIT:
                stop_reason = "failure_streak"
                break

        _journal(
            journal_path,
            track_id=RUN_TRACK_ID,
            outcome="run_stopped",
            started_at=run_started_at,
            ended_at=now(),
            reason=stop_reason,
        )
        notify_safely(
            notifier,
            "Replay run ended",
            f"reason: {stop_reason}; {len(results)} attempt(s)"
            + (f"; {set_aside} track(s) set aside, --resume plays them again" if set_aside else ""),
        )
    finally:
        _release_keep_awake(keep_awake)

    return results
