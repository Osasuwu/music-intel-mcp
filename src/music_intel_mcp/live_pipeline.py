"""Live-capture pipeline (#124, reordered by #139 AC1) — wires the seams:

loopback capture (AC1/AC2) -> chromaprint (AC1/AC7) -> live identity waterfall
(AC2/AC3/AC4/AC6) -> inference (AC3) -> local store + provenance sidecar (AC5).

Capture runs *first*, immediately on track-change; identity resolution
(including the chromaprint fingerprint) happens only after capture completes
— the OS media session's title/artist is enough to start recording, but the
audio itself is needed before AcoustID can be tried. This is the opposite
order of the original #124 spike, which resolved identity via the batch
waterfall before ever starting capture.

Every dependency is injected as a Protocol from its own module
(``nowplaying.NowPlayingSource``, ``capture.LoopbackSource``,
``inference.AudioEmbeddingModel``/``ClassifierModel``,
``live_identity.LiveIdentityResolver``), so the whole orchestration is
testable against fakes without touching WASAPI, SMTC, fpcalc, or
onnxruntime. The real backends are wired together and exercised only in the
live smoke session with the user.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from .capture import AudioFrame, LoopbackSource
from .chromaprint_fpcalc import compute_fingerprint, compute_raw_fingerprint
from .inference import (
    EMBEDDING_SPACE_VERSION,
    AudioEmbeddingModel,
    ClassifierModel,
    InferenceResult,
    run_inference,
)
from .live_identity import (
    LiveIdentityResolver,
    LiveResolvedIdentity,
    ProvenanceSidecar,
    normalize_track_name,
)
from .models import TrackRef
from .nowplaying import NowPlayingInfo, NowPlayingSource, track_key
from .replay_capture import (
    RMS_SILENCE_THRESHOLD,
    ReplayJournalEntry,
    _rms,
    append_replay_journal_entry,
)
from .shared_store import canonical_track_id
from .store import CaptureWindow, UserStore, load_aliases
from .track_sound import NoSound, TrackLost, track_sound

FingerprintFn = Callable[[np.ndarray, int], tuple[str, float]]
RawFingerprintFn = Callable[[np.ndarray, int], tuple[list[int], float]]

ALREADY_ANALYSED = "already analysed"
ANALYSED = "analysed"
"""The journal reasons of an accepted capture: skipped because its track has an
analysis, or analysed by this capture."""

LiveCaptureOutcome = Literal[
    "ok", "skipped", "silent", "short", "interrupted", "unavailable", "decode_failed"
]
DISCARDED_OUTCOMES = frozenset({"silent", "short", "interrupted"})
"""A capture that stored nothing."""

HEAD_S = 12.0
"""Dropped at the start of a capture (#368): Spotify can fade one track into the
next for up to 12 s, and the title does not say when the old one is gone."""

# #170 AC6: tier for an alias emitted when the participant's own youtube-
# history index recognizes a capture that a *score-gated* rung (acoustid/
# isrc/mbid) also resolved -- mirrors metadata_crosswalk.py's TIER constant
# and {loser, winner, tier} alias-line convention.
HISTORY_TITLE_MATCH_TIER = "history_title_match"
_SCORE_GATED_LEVELS = {"acoustid", "isrc", "mbid"}
_NEAR_MISS_LEVELS = {"spotify_search", "mb_name"}

# #326: tiers of the pool aliases a capture writes. ``collector_history`` joins
# a name-keyed capture to the participant's own history track (the history
# rung's hit); ``collector_spotify_search`` joins the Spotify id a search hit
# found to the deeper isrc/mbid key the capture was stored under.
COLLECTOR_HISTORY_TIER = "collector_history"
COLLECTOR_SPOTIFY_SEARCH_TIER = "collector_spotify_search"
_DEEPER_THAN_SPOTIFY_LEVELS = {"isrc", "mbid", "mb_name"}


def live_capture_journal_path(store: UserStore) -> Path:
    return store.root / "live_capture_journal.jsonl"


def youtube_near_miss_journal_path(store: UserStore) -> Path:
    return store.root / "youtube_history_near_miss.jsonl"


def _append_youtube_history_alias(store: UserStore, *, loser: str, winner: str) -> None:
    """Idempotent, mirroring metadata_crosswalk.py's convention: a ``loser``
    already present in ``aliases.jsonl`` is never re-aliased."""
    existing = load_aliases(store.aliases_path)
    if loser in existing:
        return
    aliases_path = store.aliases_path
    aliases_path.parent.mkdir(parents=True, exist_ok=True)
    line = {"loser": loser, "winner": winner, "tier": HISTORY_TITLE_MATCH_TIER}
    with aliases_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line) + "\n")


def _append_youtube_near_miss(
    store: UserStore,
    *,
    youtube_id: str,
    winner: str,
    winner_level: str,
    title: str,
    artist: str,
) -> None:
    path = youtube_near_miss_journal_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "youtube_id": youtube_id,
        "winner": winner,
        "winner_level": winner_level,
        "title": title,
        "artist": artist,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


class LiveCaptureJournalEntry(ReplayJournalEntry):
    """One line of ``live_capture_journal.jsonl`` (#326 decision 5): every
    capture pass, accepted or discarded, with the raw media-session strings
    and the rung that keyed it, so a later link step or a debugger can see why
    a record carries the key it does. A capture that ended before its window
    was full (``interrupted``, ``short``) is not identified: its key is the
    ``name:`` one and its level ``name`` (#368).
    ``rung_errors`` holds ``"<rung>: <ExceptionType>"`` only, never the
    message (an AcoustID error URL carries the API key).
    ``fingerprint_error`` is set when ``fpcalc`` failed: the AcoustID rung was
    skipped, or an analysed track has no fingerprint sidecar."""

    raw_title: str
    raw_artist: str
    level: str
    rung_errors: list[str] = []


def _journal_live_capture(
    journal_path: Path | None,
    *,
    track_id: str,
    outcome: str,
    reason: str,
    raw_title: str,
    raw_artist: str,
    identity: LiveResolvedIdentity,
    fingerprint_error: str | None,
    now: Callable[[], datetime],
) -> None:
    if journal_path is None:
        return
    ts = now().isoformat()
    append_replay_journal_entry(
        journal_path,
        LiveCaptureJournalEntry(
            track_id=track_id,
            outcome=outcome,
            started_at=ts,
            ended_at=ts,
            reason=reason,
            fingerprint_error=fingerprint_error,
            raw_title=raw_title,
            raw_artist=raw_artist,
            level=identity.level,
            rung_errors=list(identity.rung_errors),
        ),
    )


@dataclass
class LiveCaptureResult:
    identity: LiveResolvedIdentity
    inference: InferenceResult | None
    analysis_path: Path | None
    skipped: bool = False
    outcome: LiveCaptureOutcome = "ok"


def _why_lost(source: NowPlayingSource, track: NowPlayingInfo) -> str | None:
    """Why ``track`` is no longer the one playing, or ``None`` while it is. A
    media session that cannot be read proves nothing, so the track is lost."""
    try:
        now = source.current()
    except Exception as exc:  # noqa: BLE001 -- journaled as the reason
        return f"now-playing unreadable: {type(exc).__name__}"
    if now is None:
        return "playback stopped"
    return None if track_key(now) == track_key(track) else "another track plays"


def _record_window(
    capture: LoopbackSource, lost: Callable[[], str | None], *, window_s: float, head_s: float
) -> AudioFrame:
    """``window_s`` of one track's sound without a break in it. Raises
    :class:`~music_intel_mcp.track_sound.TrackLost` when the track is over
    first."""
    pieces: list[np.ndarray] = []
    head: int | None = None  # samples still to drop
    with closing(track_sound(capture, lost)) as sound:
        for frame in sound:
            if frame is None or not frame.samples.any():
                pieces.clear()  # never a window with a hole, or with a stretch of nothing
                continue
            if head is None:
                head = round(head_s * frame.sample_rate)
            pieces.append(frame.samples[head:])
            head -= min(head, len(frame.samples))
            window = round(window_s * frame.sample_rate)
            if sum(map(len, pieces)) >= window:
                break
    return AudioFrame(np.concatenate(pieces)[:window], frame.sample_rate)


def run_live_capture_spike(
    *,
    duration_s: float,
    now_playing_source: NowPlayingSource,
    live_identity_resolver: LiveIdentityResolver,
    capture: LoopbackSource,
    embedding_model: AudioEmbeddingModel,
    classifier: ClassifierModel,
    store: UserStore,
    fingerprint_fn: FingerprintFn = compute_fingerprint,
    raw_fingerprint_fn: RawFingerprintFn = compute_raw_fingerprint,
    journal_path: Path | None = None,
    rms_threshold: float = RMS_SILENCE_THRESHOLD,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    now_playing: NowPlayingInfo | None = None,
    head_s: float = HEAD_S,
) -> LiveCaptureResult | None:
    """Run one capture pass. ``None`` when nothing is currently playing (AC4 —
    there is no track to capture or identify against).

    ``now_playing`` is the track ``capture`` was opened for, when the caller
    has read it already. ``now_playing_source`` is asked throughout the capture
    whether that track still plays (#368): the pass ends ``interrupted``, with
    nothing stored, when it does not.

    Fingerprinting failure (``fpcalc`` missing, subprocess error, ...) is not
    fatal — the AcoustID rung is simply skipped and the waterfall falls
    through to the string chain, per this project's fragmentation-over-
    false-merge bias (AC3). The error goes on the pass's journal entry as
    ``fingerprint_error``, as in replay."""
    if now_playing is None:
        now_playing = now_playing_source.current()
    if now_playing is None:
        return None

    try:
        recorded = _record_window(
            capture,
            lambda: _why_lost(now_playing_source, now_playing),
            window_s=duration_s,
            head_s=head_s,
        )
    except TrackLost as exc:
        outcome: LiveCaptureOutcome = "short" if isinstance(exc, NoSound) else "interrupted"
        name_key = normalize_track_name(now_playing.title, now_playing.artist)
        identity = LiveResolvedIdentity(
            name=now_playing.title, artist=now_playing.artist, level="name", name_key=name_key
        )
        _journal_live_capture(
            journal_path,
            track_id=f"name:{name_key}",
            outcome=outcome,
            reason=str(exc),
            raw_title=now_playing.title,
            raw_artist=now_playing.artist,
            identity=identity,
            fingerprint_error=None,
            now=now,
        )
        return LiveCaptureResult(
            identity=identity, inference=None, analysis_path=None, outcome=outcome
        )
    pcm, sample_rate = recorded.samples, recorded.sample_rate

    fingerprint: str | None = None
    fingerprint_error: str | None = None
    fp_duration_s = len(pcm) / sample_rate
    try:
        fingerprint, fp_duration_s = fingerprint_fn(pcm, sample_rate)
    except Exception as exc:  # noqa: BLE001 -- journaled as fingerprint_error
        fingerprint_error = f"{type(exc).__name__}: {exc}"

    identity = live_identity_resolver.resolve(
        title=now_playing.title,
        artist=now_playing.artist,
        fingerprint=fingerprint,
        duration_s=fp_duration_s,
    )

    # #158 AC1: one function produces the key everywhere — build the same
    # TrackRef shape the backfill/history paths use and derive the key via
    # canonical_track_id, so a live-captured key and a batch-computed key for
    # the same identity are always identical.
    #
    # Exception: a name-only resolution (``identity.name_key`` set) must keep
    # using the live waterfall's *normalized* name key, not canonical_track_id's
    # plain-casefold name rung over the raw OS media-session title —
    # canonical_track_id() doesn't strip feat./"(Official Video)"/remaster
    # noise the way normalize_track_name() does (docs/domain/live-capture-identity.md,
    # "Normalization (AC4)"), so re-deriving through TrackRef would silently re-fragment
    # cosmetically-different titles of the same recording.
    if identity.name_key is not None:
        track_id = f"name:{identity.name_key}"
    else:
        track_ref = TrackRef(
            spotify_id=identity.spotify_id,
            isrc=identity.isrc,
            mbid=identity.mbid,
            youtube_id=identity.youtube_id,
            name=identity.name,
            artist=identity.artist,
        )
        track_id = canonical_track_id(track_ref)

    # #179: same RMS gate #166 defines for replay, applied to the organic
    # path — a capture below the RMS threshold must not embed and must not
    # write an audio-analysis file (silent, ad, or spoken-intro captures
    # mean-pool to near-identical vectors and are never replaced under
    # first-write-wins). Checked here, before both the
    # expensive inference/store-write steps below AND the #170 AC6 alias
    # write further down -- an unreliable capture must not mint a permanent
    # alias any more than it may mint a permanent embedding (code review on
    # PR #196: the AC6 block originally sat above this gate and could alias a
    # silent capture's score-gated match before the gate had a chance
    # to discard it).
    if _rms(pcm) < rms_threshold:
        reason = f"rms below threshold {rms_threshold}"
        _journal_live_capture(
            journal_path,
            track_id=track_id,
            outcome="silent",
            reason=reason,
            raw_title=now_playing.title,
            raw_artist=now_playing.artist,
            identity=identity,
            fingerprint_error=fingerprint_error,
            now=now,
        )
        return LiveCaptureResult(
            identity=identity, inference=None, analysis_path=None, outcome="silent"
        )

    # #170 AC6: the participant's own youtube-history index may recognize
    # this capture even when a *different* rung already won the waterfall --
    # e.g. fingerprinting resolves an mbid for a track the participant's
    # Takeout history also has under a youtube_id. That relationship is worth
    # recording even though it didn't win: a score-gated winner (acoustid/
    # isrc/mbid) is trustworthy enough to alias the history youtube_id to; a
    # non-score-gated winner (spotify_search/mb_name) is not, so it is only
    # journaled as a near-miss (docs/domain/youtube-music-stream-decode.md, #170 grill decision
    # 4c0041b5-cb93-4106-a92a-fcc03fb8ba41). The youtube rung itself winning,
    # or nothing resolving past the name key, needs no action here -- there
    # is no separate winner key to relate the history match to. Runs only
    # after the RMS gate above has confirmed this capture is reliable.
    # #326: an own-history winner is aliased too. It is the same evidence the
    # youtube rung itself keys a record on (an exact title/artist match in the
    # participant's own history), and since it wins before the youtube rung,
    # skipping it would stop the participant's YouTube plays from counting.
    if (
        identity.level not in ("youtube", "name")
        and live_identity_resolver.youtube_history_index is not None
    ):
        history_youtube_id = live_identity_resolver.lookup_youtube_history(
            title=now_playing.title, artist=now_playing.artist
        )
        if history_youtube_id:
            if identity.level in _SCORE_GATED_LEVELS or identity.level == "history":
                _append_youtube_history_alias(
                    store, loser=f"youtube:{history_youtube_id}", winner=track_id
                )
            elif identity.level in _NEAR_MISS_LEVELS:
                _append_youtube_near_miss(
                    store,
                    youtube_id=history_youtube_id,
                    winner=track_id,
                    winner_level=identity.level,
                    title=now_playing.title,
                    artist=now_playing.artist,
                )

    # #326 decisions 2-3: join the capture's key to the key history uses, as
    # a frozen pool alias, only once the gate above has accepted the capture.
    # A history-rung hit keeps its name: key (a spotify: key would claim the
    # replay leg's first-write-wins slot for that track) and aliases it to the
    # history track; a Spotify search hit stored under a deeper isrc/mbid key
    # aliases the Spotify id, which is how history keys it, to that key. When
    # the Spotify id is already aliased (the #178 crosswalk, an earlier
    # capture), that alias is frozen; the record joins through the key the
    # Spotify id resolves to instead.
    if identity.level == "history" and identity.history_key is not None:
        store.append_analysis_alias(track_id, identity.history_key, tier=COLLECTOR_HISTORY_TIER)
    elif identity.level in _DEEPER_THAN_SPOTIFY_LEVELS and identity.spotify_id is not None:
        spotify_key = f"spotify:{identity.spotify_id}"
        if not store.append_analysis_alias(
            spotify_key, track_id, tier=COLLECTOR_SPOTIFY_SEARCH_TIER
        ):
            joined_key = store.resolve_track_key(spotify_key)
            if joined_key not in (spotify_key, store.resolve_track_key(track_id)):
                store.append_analysis_alias(
                    track_id, joined_key, tier=COLLECTOR_SPOTIFY_SEARCH_TIER
                )

    # #126 AC1/AC4: dedup purely off the identity waterfall + local store — an
    # already-analyzed track is skipped, no re-inference (the expensive step).
    stored_analysis = store.find_audio_analysis(track_id)
    if stored_analysis is not None:
        _journal_live_capture(
            journal_path,
            track_id=track_id,
            outcome="accepted",
            reason=ALREADY_ANALYSED,
            raw_title=now_playing.title,
            raw_artist=now_playing.artist,
            identity=identity,
            fingerprint_error=fingerprint_error,
            now=now,
        )
        return LiveCaptureResult(
            identity=identity,
            inference=None,
            analysis_path=stored_analysis,
            skipped=True,
            outcome="skipped",
        )

    inference = run_inference(
        pcm, sample_rate=sample_rate, embedding_model=embedding_model, classifier=classifier
    )

    # #140 AC1: a second, separate fpcalc call against the same captured PCM
    # ("one temp wav, two calls") -- evidence for offline near-duplicate
    # comparison only, never an identity lookup, so failure here is exactly
    # as non-fatal as the compressed-fingerprint call above.
    try:
        raw_fingerprint, raw_fp_duration_s = raw_fingerprint_fn(pcm, sample_rate)
        store.write_fingerprint(
            track_id=track_id, fingerprint=raw_fingerprint, duration_s=raw_fp_duration_s
        )
    except Exception as exc:  # noqa: BLE001 -- journaled as fingerprint_error
        raw_error = f"{type(exc).__name__}: {exc}"
        if fingerprint_error is None:
            fingerprint_error = raw_error
        elif raw_error != fingerprint_error:
            fingerprint_error = f"{fingerprint_error}; {raw_error}"

    provenance = ProvenanceSidecar(
        raw_title=now_playing.title,
        raw_artist=now_playing.artist,
        app_id=now_playing.app_id,
        captured_at=now().isoformat(),
        chromaprint_fingerprint=fingerprint,
    )
    # #126 AC2: first-write-wins — write_audio_analysis atomically claims
    # track_id; a concurrent second writer for the same track discards its
    # write rather than overwriting (embeddings aren't meaningfully averageable).
    analysis_path = store.write_audio_analysis(
        track_id=track_id,
        embedding=inference.embedding,
        tags=inference.tags,
        provenance=provenance,
        model_version=EMBEDDING_SPACE_VERSION,
        input_rms=inference.input_rms,
        # #313: live capture joins the track wherever the listener is, so the
        # start of the window is not known; its length is the pass's window.
        window=CaptureWindow("live", window_start_s=None, window_len_s=duration_s),
    )
    _journal_live_capture(
        journal_path,
        track_id=track_id,
        outcome="accepted",
        reason=ANALYSED,
        raw_title=now_playing.title,
        raw_artist=now_playing.artist,
        identity=identity,
        fingerprint_error=fingerprint_error,
        now=now,
    )

    return LiveCaptureResult(identity=identity, inference=inference, analysis_path=analysis_path)
