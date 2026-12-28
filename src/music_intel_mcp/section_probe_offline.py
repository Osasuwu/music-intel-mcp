"""Section probe, offline stage (#312).

The design is fixed in ``docs/domain/multi-user-pilot.md`` § *Window gate —
decided by the section probe*; the operator steps are in
``docs/pilot-runbook.md`` § *Section probe*. This module is the offline
stage and the offline part of the report:

1. **Sample.** ``sample_population`` draws N random tracks from the root's own
   ≥3-valid-play population (the replay queue's grouping, ``_index_events``
   and ``MIN_VALID_PLAYS``). The sample is kept in
   ``section_probe/offline_sample.json`` so a later run resumes it.
2. **Find the audio.** The history carries no ``youtube_id``, so yt-dlp runs
   ``ytsearch5`` on artist and title, and the first result is taken whose
   duration is within 2 s of Spotify's ``duration_ms`` and whose title and
   channel say it is this track in this version (``match_candidate``, #371).
3. **Decode in memory** through the stream-decode backend
   (``stream_decode.YtDlpStreamDecodeSource``): yt-dlp extracts the stream
   URL, ffmpeg decodes it to a pipe. No audio file is written.
4. **Embed** (``embed_probe_track``): patch embeddings at hop 64 mel frames
   (half the patch, so the production hop-128 tiling is the even rows), in
   four gain modes -- RMS over the track, LUFS over the track, per-patch RMS,
   and RMS over the window, the last computed separately for each fixed
   window variant on that variant's own patches.
5. **Keep** one ``.npz`` of float16 embeddings per track under
   ``section_probe/offline/`` and one journal line per track, with the reason
   for every rejected one.

It writes nothing to the pool or to ``audio_analysis/`` (the pool is
first-write-wins, so a probe record would pre-empt the decision), and it runs
only on a non-participant root: searches go out for the owner's own history,
never a participant's.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from .capture import AudioFrame
from .inference import (
    _PATCH_FRAMES,
    _RMS_DEGENERATE_FLOOR,
    _RMS_NORMALIZATION_TARGET,
    DISCOGS_EFFNET_SAMPLE_RATE,
    EMBEDDING_SPACE_VERSION,
    _log_mel,
    _mono_at_model_rate,
    _power_mel,
)
from .models import ListenEvent, TrackRef
from .replay_capture import _rms, append_journal_line, read_journal_lines
from .replay_queue import MIN_VALID_PLAYS, _index_events
from .section_probe import section_probe_dir
from .shared_store import cache_path, canonical_track_id
from .store import UserStore, is_participant_root
from .stream_decode import (
    StreamDecodeFailedError,
    VideoUnavailableError,
    decode_rejection,
    journaled_outcome,
    redact_urls,
)
from .youtube_match import mismatch

OFFLINE_SAMPLE_SIZE = 2000
"""Domain doc: "2,000 random tracks from the owner's ≥3-play replay population"."""

SEARCH_RESULTS = 5
"""``ytsearch5``: the first five results are the candidates."""

DURATION_TOLERANCE_S = 2.0
"""A candidate is accepted when its duration is within 2 s of Spotify's."""

PATCH_HOP_FRAMES = 64
"""Patch hop in mel frames: half a 128-frame patch, ~1.02 s."""

LUFS_TARGET = -20.0
"""Integrated loudness the LUFS gain mode brings a track to. -20 matches the
level of the RMS modes' -20 dBFS target (``_RMS_NORMALIZATION_TARGET``)."""

OFFLINE_RULE_MIN_VALID = 1000
"""Domain doc: with ≥ 1,000 valid offline tracks the rule applies."""

OFFLINE_PRELIMINARY_MIN_VALID = 300
"""Domain doc: with 300–999 the result is preliminary; below 300 no conclusion."""

GAIN_MODES = ("track_rms", "track_lufs", "per_patch")
"""The three gain modes stored for the whole track. The fourth, RMS over the
window, is stored per window variant."""

WINDOW_VARIANTS = ("A30", "A60", "A120", "B30", "B60", "C3x20", "C3x30", "L30")
"""The fixed window variants of the domain doc. Adaptive is not here: its
window ends where the running mean stops moving, so it is computed in the
report from the stored patches."""

_MEL_HOP_SAMPLES = 256
_FRAME_HALF_SAMPLES = 256  # n_fft 512, centred frames
_PATCH_SECONDS = _PATCH_FRAMES * _MEL_HOP_SAMPLES / DISCOGS_EFFNET_SAMPLE_RATE

ProbeOutcome = str
"""``ok``; ``unmatched`` (no spotify id, duration lookup failed, search failed,
no results); ``duration_rejected`` (results, none within 2 s);
``title_rejected`` (some within 2 s, none of them this track by title, version
and artist, #371); ``unavailable`` (the video is gone); ``decode_failed`` (this
decode attempt failed, a later run tries again); ``short`` (the decode stopped
before the video's end, tried again too); ``silent`` (the decoded track is below
the silence gate)."""


# --------------------------------------------------------------------------- #
# paths


def offline_dir(store: UserStore) -> Path:
    return section_probe_dir(store) / "offline"


def offline_journal_path(store: UserStore) -> Path:
    return section_probe_dir(store) / "offline_journal.jsonl"


def offline_sample_path(store: UserStore) -> Path:
    return section_probe_dir(store) / "offline_sample.json"


def offline_track_path(store: UserStore, track_id: str) -> Path:
    return cache_path(offline_dir(store), track_id, ".npz")


# --------------------------------------------------------------------------- #
# sample


def sample_population(
    events: Iterable[ListenEvent], *, sample_size: int, seed: int
) -> list[TrackRef]:
    """``sample_size`` random tracks with ≥ ``MIN_VALID_PLAYS`` valid plays,
    reproducible by ``seed``; the whole population when it is smaller."""
    counts, reps, _ = _index_events(events)
    population = sorted(cid for cid, n in counts.items() if n >= MIN_VALID_PLAYS)
    rng = random.Random(seed)
    chosen = rng.sample(population, min(sample_size, len(population)))
    return [reps[cid] for cid in chosen]


def _load_or_draw_sample(store: UserStore, *, sample_size: int, seed: int) -> list[TrackRef]:
    path = offline_sample_path(store)
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["sample_size"] != sample_size or stored["seed"] != seed:
            raise ValueError(
                f"{path} holds a sample of {stored['sample_size']} with seed {stored['seed']}; "
                "run with those values to resume it, or remove the section probe's offline "
                "data to draw a new one"
            )
        return [TrackRef.model_validate(t) for t in stored["tracks"]]
    sample = sample_population(store.load_history(), sample_size=sample_size, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        path,
        json.dumps(
            {
                "sample_size": sample_size,
                "seed": seed,
                "tracks": [t.model_dump(mode="json") for t in sample],
            }
        ),
    )
    return sample


# --------------------------------------------------------------------------- #
# finding the audio


@dataclass(frozen=True)
class SearchCandidate:
    video_id: str
    duration_s: float | None
    title: str | None = None
    channel: str | None = None


class YouTubeSearch(Protocol):
    def search(self, query: str) -> list[SearchCandidate]: ...


class SearchFailedError(RuntimeError):
    """The search itself failed (network, extractor), as opposed to finding
    nothing."""


class YtDlpYouTubeSearch:
    """``ytsearch5`` through yt-dlp, flat (metadata only, nothing fetched but
    the result list)."""

    def search(self, query: str) -> list[SearchCandidate]:
        import yt_dlp

        opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist"}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(f"ytsearch{SEARCH_RESULTS}:{query}", download=False)
        except yt_dlp.utils.DownloadError as exc:
            raise SearchFailedError(str(exc)) from exc
        return [
            SearchCandidate(
                video_id=entry["id"],
                duration_s=float(entry["duration"]) if entry.get("duration") else None,
                title=entry.get("title"),
                channel=entry.get("channel") or entry.get("uploader"),
            )
            for entry in (info or {}).get("entries") or []
            if entry and entry.get("id")
        ]


def search_query(track: TrackRef) -> str:
    return f"{track.artist} {track.name}"


def match_candidate(
    candidates: list[SearchCandidate], track: TrackRef, spotify_duration_s: float
) -> tuple[SearchCandidate | None, list[str]]:
    """The first candidate, in result order, whose duration is within
    ``DURATION_TOLERANCE_S`` of Spotify's and that :func:`mismatch` finds
    nothing against, with the reasons the earlier ones of that duration were
    passed over. A candidate with no duration never matches."""
    passed_over: list[str] = []
    for candidate in candidates:
        if candidate.duration_s is None:
            continue
        if abs(candidate.duration_s - spotify_duration_s) > DURATION_TOLERANCE_S:
            continue
        why = mismatch(track, candidate.title, candidate.channel)
        if why is None:
            return candidate, passed_over
        passed_over.append(f"{candidate.video_id}: {why}")
    return None, passed_over


# --------------------------------------------------------------------------- #
# loudness


def _biquad(b: list[float], a: list[float], x: np.ndarray) -> np.ndarray:
    from scipy.signal import lfilter

    return lfilter(np.asarray(b) / a[0], np.asarray(a) / a[0], x)


def _k_weight(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting at any sample rate: the high-shelf (+4 dB at
    1.5 kHz) and the 38 Hz high-pass, as biquads designed for ``sample_rate``
    (the pyloudnorm parametrisation)."""
    w0 = 2 * np.pi * 1500.0 / sample_rate
    a_gain = 10 ** (4.0 / 40)
    alpha = np.sin(w0) / (2 * (1 / np.sqrt(2)))
    cos = np.cos(w0)
    sq = 2 * np.sqrt(a_gain) * alpha
    shelf_b = [
        a_gain * ((a_gain + 1) + (a_gain - 1) * cos + sq),
        -2 * a_gain * ((a_gain - 1) + (a_gain + 1) * cos),
        a_gain * ((a_gain + 1) + (a_gain - 1) * cos - sq),
    ]
    shelf_a = [
        (a_gain + 1) - (a_gain - 1) * cos + sq,
        2 * ((a_gain - 1) - (a_gain + 1) * cos),
        (a_gain + 1) - (a_gain - 1) * cos - sq,
    ]
    w0 = 2 * np.pi * 38.0 / sample_rate
    alpha = np.sin(w0) / (2 * 0.5)
    cos = np.cos(w0)
    hp_b = [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]
    hp_a = [1 + alpha, -2 * cos, 1 - alpha]
    return _biquad(hp_b, hp_a, _biquad(shelf_b, shelf_a, x))


def integrated_loudness(mono: np.ndarray, sample_rate: int) -> float | None:
    """BS.1770-4 integrated loudness of a mono signal, in LUFS: 400 ms blocks
    at 75 % overlap, the -70 LUFS absolute gate, then the -10 LU relative
    gate. ``None`` when the signal is shorter than one block or every block is
    gated out (silence)."""
    x = _k_weight(np.asarray(mono, dtype=np.float64), sample_rate)
    block = int(round(0.4 * sample_rate))
    step = int(round(0.1 * sample_rate))
    if x.shape[0] < block:
        return None
    squares = np.concatenate([[0.0], np.cumsum(x * x)])
    starts = np.arange(0, x.shape[0] - block + 1, step)
    z = (squares[starts + block] - squares[starts]) / block
    with np.errstate(divide="ignore"):
        loud = -0.691 + 10 * np.log10(z)
    gated = z[loud > -70.0]
    if gated.size == 0:
        return None
    relative = -0.691 + 10 * np.log10(gated.mean()) - 10.0
    with np.errstate(divide="ignore"):
        final = gated[(-0.691 + 10 * np.log10(gated)) > relative]
    if final.size == 0:
        return None
    return float(-0.691 + 10 * np.log10(final.mean()))


# --------------------------------------------------------------------------- #
# window variants


def variant_spans(name: str, duration_s: float) -> list[tuple[float, float]]:
    """The spans, in seconds, a fixed window variant takes from a track of
    ``duration_s``, clamped to the track:

    - ``A<L>``: the first L s;
    - ``B<L>``: L s centred on the middle of the track;
    - ``C3x<L>``: three windows of L s centred at a quarter, a half and three
      quarters of the track;
    - ``L30``: the last 30 s, ending 10 s before the end of the track.
    """
    d = float(duration_s)

    def centred(c: float, length: float) -> tuple[float, float]:
        return (max(0.0, c - length / 2), min(d, c + length / 2))

    if name.startswith("C3x"):
        length = float(name.removeprefix("C3x"))
        return [centred(q * d, length) for q in (0.25, 0.5, 0.75)]
    if name == "L30":
        return [(max(0.0, d - 40.0), max(0.0, d - 10.0))]
    length = float(name[1:])
    if name.startswith("A"):
        return [(0.0, min(d, length))]
    if name.startswith("B"):
        return [centred(d / 2, length)]
    raise ValueError(f"unknown window variant {name!r}")


# --------------------------------------------------------------------------- #
# embeddings


class PatchEmbedder(Protocol):
    def embed_patches(self, patches: np.ndarray) -> np.ndarray: ...


@dataclass
class WindowEmbeddings:
    """One window variant at window-RMS gain: the hop-64 patch indices it
    covers (rows of the track-level modes), their embeddings at the window's
    own gain, that gain, and the spans in seconds."""

    patch_index: np.ndarray
    embeddings: np.ndarray
    gain: float
    spans: list[tuple[float, float]]


@dataclass
class ProbeEmbeddings:
    modes: dict[str, np.ndarray]
    windows: dict[str, WindowEmbeddings]
    gains: dict[str, float | None]
    duration_s: float


def _rms_gain(signal: np.ndarray) -> float:
    """``_normalize_rms``'s gain: to -20 dBFS, or 1 below the degenerate floor."""
    if signal.size == 0:
        return 1.0
    rms = float(np.sqrt(np.mean(np.square(signal))))
    if rms < _RMS_DEGENERATE_FLOOR:
        return 1.0
    return _RMS_NORMALIZATION_TARGET / rms


def embed_probe_track(
    pcm: np.ndarray, sample_rate: int, embedder: PatchEmbedder
) -> ProbeEmbeddings:
    """Hop-64 patch embeddings of one decoded track in the four gain modes.

    The mel power spectrogram is computed once at unit gain; a gain g is the
    factor g**2 on it before the log, which is what normalising the signal
    first gives (``inference._power_mel``). Patch i covers mel frames
    [64 i, 64 i + 128), i.e. starts at 1.024 i s and lasts 2.048 s; the
    even rows are the production hop-128 tiling (``inference._mel_patches``)."""
    mono = _mono_at_model_rate(pcm, sample_rate)
    sr = DISCOGS_EFFNET_SAMPLE_RATE
    power = _power_mel(mono)
    if power.shape[0] < _PATCH_FRAMES:
        power = np.pad(power, ((0, _PATCH_FRAMES - power.shape[0]), (0, 0)))
    starts = np.arange(0, power.shape[0] - _PATCH_FRAMES + 1, PATCH_HOP_FRAMES)

    def patches(index: np.ndarray, gains: np.ndarray) -> np.ndarray:
        if index.size == 0:
            return np.zeros((0, _PATCH_FRAMES, power.shape[1]), dtype=np.float32)
        stack = np.stack([power[s : s + _PATCH_FRAMES] for s in starts[index]])
        return _log_mel(stack * (gains**2)[:, None, None]).astype(np.float32)

    def embed(index: np.ndarray, gains: np.ndarray) -> np.ndarray:
        if index.size == 0:
            return np.zeros((0, 0), dtype=np.float32)
        return np.asarray(embedder.embed_patches(patches(index, gains)), dtype=np.float32)

    every = np.arange(starts.size)
    ones = np.ones(starts.size)

    track_gain = _rms_gain(mono)
    loudness = integrated_loudness(mono, sr)
    lufs_gain = 1.0 if loudness is None else 10 ** ((LUFS_TARGET - loudness) / 20)
    patch_gains = np.array(
        [
            _rms_gain(
                mono[
                    max(0, s * _MEL_HOP_SAMPLES - _FRAME_HALF_SAMPLES) : (s + _PATCH_FRAMES - 1)
                    * _MEL_HOP_SAMPLES
                    + _FRAME_HALF_SAMPLES
                ]
            )
            for s in starts
        ]
    )
    modes = {
        "track_rms": embed(every, ones * track_gain),
        "track_lufs": embed(every, ones * lufs_gain),
        "per_patch": embed(every, patch_gains),
    }

    duration_s = mono.shape[0] / sr
    start_s = starts * _MEL_HOP_SAMPLES / sr
    eps = 1e-9
    windows: dict[str, WindowEmbeddings] = {}
    for name in WINDOW_VARIANTS:
        spans = variant_spans(name, duration_s)
        inside = np.zeros(starts.size, dtype=bool)
        sample_mask = np.zeros(mono.shape[0], dtype=bool)
        for t0, t1 in spans:
            inside |= (start_s >= t0 - eps) & (start_s + _PATCH_SECONDS <= t1 + eps)
            sample_mask[int(round(t0 * sr)) : int(round(t1 * sr))] = True
        index = np.flatnonzero(inside)
        gain = _rms_gain(mono[sample_mask])
        windows[name] = WindowEmbeddings(
            patch_index=index,
            embeddings=embed(index, np.full(index.size, gain)),
            gain=gain,
            spans=spans,
        )

    return ProbeEmbeddings(
        modes=modes,
        windows=windows,
        gains={
            "track_rms": track_gain,
            "track_lufs": lufs_gain,
            "track_loudness_lufs": loudness,
        },
        duration_s=duration_s,
    )


# --------------------------------------------------------------------------- #
# storage


@dataclass
class ProbeTrack:
    modes: dict[str, np.ndarray]
    windows: dict[str, WindowEmbeddings]
    meta: dict


def _atomic_write_text(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def save_probe_track(path: Path, embeddings: ProbeEmbeddings, meta: dict) -> None:
    """One ``.npz`` per track, float16 embeddings and int32 patch indices,
    written atomically so a crash never leaves a half file a resume trusts."""
    arrays: dict[str, np.ndarray] = {}
    for mode, rows in embeddings.modes.items():
        arrays[f"mode__{mode}"] = rows.astype(np.float16)
    windows_meta = {}
    for name, window in embeddings.windows.items():
        arrays[f"win__{name}"] = window.embeddings.astype(np.float16)
        arrays[f"idx__{name}"] = window.patch_index.astype(np.int32)
        windows_meta[name] = {"gain": window.gain, "spans": window.spans}
    full_meta = {**meta, "windows": windows_meta, "gains": embeddings.gains}
    arrays["meta"] = np.array(json.dumps(full_meta))
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp name does not end in .npz, so a reader globbing *.npz never
    # sees a partial file, and a failed write removes it.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_probe_track(path: Path) -> ProbeTrack:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        modes = {k.removeprefix("mode__"): data[k] for k in data.files if k.startswith("mode__")}
        windows = {
            name: WindowEmbeddings(
                patch_index=data[f"idx__{name}"],
                embeddings=data[f"win__{name}"],
                gain=info["gain"],
                spans=[tuple(s) for s in info["spans"]],
            )
            for name, info in meta["windows"].items()
        }
    return ProbeTrack(modes=modes, windows=windows, meta=meta)


# --------------------------------------------------------------------------- #
# journal


@dataclass
class OfflineJournalEntry:
    track_id: str
    outcome: ProbeOutcome
    at: str
    reason: str | None = None
    query: str | None = None
    youtube_id: str | None = None
    spotify_duration_s: float | None = None
    youtube_duration_s: float | None = None
    youtube_title: str | None = None
    youtube_channel: str | None = None
    candidate_durations_s: list[float | None] = field(default_factory=list)


def _append_journal(store: UserStore, entry: OfflineJournalEntry) -> None:
    line = json.dumps(asdict(entry), ensure_ascii=False)
    append_journal_line(offline_journal_path(store), line)


def read_offline_journal(store: UserStore) -> dict[str, dict]:
    """The last journal line per track (a later line supersedes an earlier),
    its outcome read by :func:`journaled_outcome`. A line cut short by a killed
    run is skipped, so its track counts as not yet probed and a resume probes
    it again."""
    return {
        entry["track_id"]: {**entry, "outcome": journaled_outcome(entry)}
        for entry in read_journal_lines(offline_journal_path(store))
    }


# Rejections a later run retries: the lookup or search failed (a network
# drop, a rate limit), so the track itself was never judged.
_RETRYABLE_REASONS = ("duration_lookup_failed", "search_failed")


def _is_retryable(entry: dict) -> bool:
    reason = str(entry.get("reason") or "")
    if entry.get("outcome") == "unmatched":
        return reason.startswith(_RETRYABLE_REASONS)
    return entry.get("outcome") in ("decode_failed", "short")


# --------------------------------------------------------------------------- #
# the run


class StreamDecoder(Protocol):
    def decode(self, youtube_id: str) -> AudioFrame: ...


@dataclass
class OfflineRunSummary:
    sampled: int
    already_journaled: int
    outcomes: dict[str, int]


def run_offline_probe(
    store: UserStore,
    *,
    sample_size: int,
    seed: int,
    search: YouTubeSearch,
    decoder: StreamDecoder,
    spotify_duration_s: Callable[[str], float],
    embedder: PatchEmbedder,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    on_track: Callable[[OfflineJournalEntry], None] | None = None,
) -> OfflineRunSummary:
    """Run the offline stage on ``store``'s own history, resuming its sample.

    Raises ``PermissionError`` on a participant root before anything is read
    or searched: the probe's searches are for the owner's history only."""
    if is_participant_root(store.root):
        raise PermissionError(
            f"{store.root} is a participant root; the section probe searches only the "
            "owner's own history"
        )
    sample = _load_or_draw_sample(store, sample_size=sample_size, seed=seed)
    done = read_offline_journal(store)
    outcomes: dict[str, int] = {}
    skipped = 0
    for track in sample:
        track_id = canonical_track_id(track)
        if track_id in done and not _is_retryable(done[track_id]):
            skipped += 1
            continue
        entry = _probe_one(
            store,
            track,
            track_id,
            search=search,
            decoder=decoder,
            spotify_duration_s=spotify_duration_s,
            embedder=embedder,
            now=now,
        )
        _append_journal(store, entry)
        outcomes[entry.outcome] = outcomes.get(entry.outcome, 0) + 1
        if on_track is not None:
            on_track(entry)
    return OfflineRunSummary(sampled=len(sample), already_journaled=skipped, outcomes=outcomes)


def _probe_one(
    store: UserStore,
    track: TrackRef,
    track_id: str,
    *,
    search: YouTubeSearch,
    decoder: StreamDecoder,
    spotify_duration_s: Callable[[str], float],
    embedder: PatchEmbedder,
    now: Callable[[], datetime],
) -> OfflineJournalEntry:
    at = now().isoformat()
    if track.spotify_id is None:
        return OfflineJournalEntry(track_id, "unmatched", at, reason="no_spotify_id")
    try:
        target = float(spotify_duration_s(track.spotify_id))
    except Exception as exc:  # noqa: BLE001 -- journaled; rejects this track, not the run
        return OfflineJournalEntry(
            track_id,
            "unmatched",
            at,
            reason=f"duration_lookup_failed: {type(exc).__name__}: {exc}",
        )
    query = search_query(track)
    base = {"query": query, "spotify_duration_s": target}
    try:
        candidates = search.search(query)
    except SearchFailedError as exc:
        return OfflineJournalEntry(
            track_id, "unmatched", at, reason=f"search_failed: {exc}", **base
        )
    if not candidates:
        return OfflineJournalEntry(track_id, "unmatched", at, reason="no_results", **base)
    durations = [c.duration_s for c in candidates]
    match, passed_over = match_candidate(candidates, track, target)
    if match is None and passed_over:
        return OfflineJournalEntry(
            track_id,
            "title_rejected",
            at,
            reason="; ".join(passed_over),
            candidate_durations_s=durations,
            **base,
        )
    if match is None:
        return OfflineJournalEntry(
            track_id,
            "duration_rejected",
            at,
            reason=f"no result within {DURATION_TOLERANCE_S} s of {target:.1f} s",
            candidate_durations_s=durations,
            **base,
        )
    found = {
        **base,
        "youtube_id": match.video_id,
        "youtube_duration_s": match.duration_s,
        "youtube_title": match.title,
        "youtube_channel": match.channel,
        "candidate_durations_s": durations,
    }
    try:
        frame = decoder.decode(match.video_id)
    except VideoUnavailableError as exc:
        return OfflineJournalEntry(track_id, "unavailable", at, reason=str(exc), **found)
    except StreamDecodeFailedError as exc:
        return OfflineJournalEntry(track_id, "decode_failed", at, reason=str(exc), **found)
    rejection = decode_rejection(frame, match.duration_s)
    if rejection is not None:
        outcome, reason = rejection
        return OfflineJournalEntry(track_id, outcome, at, reason=reason, **found)
    embeddings = embed_probe_track(frame.samples, frame.sample_rate, embedder)
    save_probe_track(
        offline_track_path(store, track_id),
        embeddings,
        {
            "track_id": track_id,
            "route": "youtube",
            "youtube_id": match.video_id,
            "spotify_duration_s": target,
            "youtube_duration_s": match.duration_s,
            "youtube_title": match.title,
            "youtube_channel": match.channel,
            "decoded_duration_s": embeddings.duration_s,
            "input_rms": _rms(frame.samples),
            "sample_rate": DISCOGS_EFFNET_SAMPLE_RATE,
            "mel_hop_samples": _MEL_HOP_SAMPLES,
            "patch_frames": _PATCH_FRAMES,
            "patch_hop_frames": PATCH_HOP_FRAMES,
            "embedding_space": EMBEDDING_SPACE_VERSION,
            "lufs_target": LUFS_TARGET,
            "created_at": at,
        },
    )
    return OfflineJournalEntry(track_id, "ok", at, **found)


# --------------------------------------------------------------------------- #
# report (offline part)


_MATCHED_OUTCOMES = {"ok", "unavailable", "decode_failed", "short", "silent"}
_SEARCHED_OUTCOMES = _MATCHED_OUTCOMES | {"duration_rejected", "title_rejected"}


@dataclass
class OfflineReport:
    sampled: int | None
    journaled: int
    valid: int
    label: str
    searched: int
    matched: int
    match_rate: float | None
    outcomes: dict[str, int]
    rejected: list[dict]


def sample_label(valid: int) -> str:
    if valid >= OFFLINE_RULE_MIN_VALID:
        return "rule applies"
    if valid >= OFFLINE_PRELIMINARY_MIN_VALID:
        return "preliminary"
    return "no conclusion"


def offline_report(store: UserStore) -> OfflineReport:
    """What the offline journal alone settles: the valid count and its label,
    the YouTube match rate, and every rejected track with its reason. The
    match rate counts the tracks that reached the search (an accepted result
    over those searched); the ones with no Spotify id or no duration never
    did."""
    journal = read_offline_journal(store)
    outcomes: dict[str, int] = {}
    for entry in journal.values():
        outcomes[entry["outcome"]] = outcomes.get(entry["outcome"], 0) + 1
    searched = sum(
        1
        for e in journal.values()
        if e["outcome"] in _SEARCHED_OUTCOMES
        or (e["outcome"] == "unmatched" and e.get("reason") == "no_results")
    )
    matched = sum(1 for e in journal.values() if e["outcome"] in _MATCHED_OUTCOMES)
    valid = outcomes.get("ok", 0)
    sample_path = offline_sample_path(store)
    sampled = (
        len(json.loads(sample_path.read_text(encoding="utf-8"))["tracks"])
        if sample_path.exists()
        else None
    )
    return OfflineReport(
        sampled=sampled,
        journaled=len(journal),
        valid=valid,
        label=sample_label(valid),
        searched=searched,
        matched=matched,
        match_rate=matched / searched if searched else None,
        outcomes=outcomes,
        rejected=[e for e in journal.values() if e["outcome"] != "ok"],
    )


def format_offline_report(report: OfflineReport, *, aggregates_only: bool = False) -> str:
    """``aggregates_only`` leaves out the rejected tracks' ids and reasons."""
    lines = ["section probe -- offline stage"]
    sampled = "?" if report.sampled is None else str(report.sampled)
    lines.append(f"  journaled: {report.journaled} of {sampled} sampled tracks")
    lines.append(
        f"  valid offline tracks: {report.valid} -- {report.label} "
        f"(rule applies at >= {OFFLINE_RULE_MIN_VALID}, preliminary at "
        f">= {OFFLINE_PRELIMINARY_MIN_VALID})"
    )
    if report.match_rate is None:
        lines.append("  YouTube match rate: no track searched yet")
    else:
        lines.append(
            f"  YouTube match rate: {report.match_rate:.1%} "
            f"({report.matched} of {report.searched} searched)"
        )
    for outcome, count in sorted(report.outcomes.items()):
        lines.append(f"    {outcome}: {count}")
    if aggregates_only:
        return "\n".join(lines)
    if report.rejected:
        lines.append("  rejected tracks:")
        for entry in report.rejected:
            reason = redact_urls(str(entry.get("reason") or ""))
            lines.append(f"    {entry['track_id']} -- {entry['outcome']} -- {reason}")
    lines.append(
        "  the window decision (variants, baselines, criteria, H3-H6): run with --windows. "
        "Not built yet: the live stage with transfer and route equivalence (#312)"
    )
    return "\n".join(lines)
