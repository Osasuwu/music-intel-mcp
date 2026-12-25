"""Replay queue selector (#163) — pilot slice 1.

``select_backfill_tracks`` (``backfill_playlist.py``) builds a queue from the
saved library *minus played tracks* — the inverse of this module's need. The
pilot's replay queue is the participant's own listening history filtered to
tracks with taste **signal**: a canonical key needs >=``min_valid_plays``
**valid** plays (``_is_valid``, the >=30s rule already used by the temporal
seed path, decision ``c69c6f17``) before it is worth spending an audio
analysis on, and a track already analyzed (pool or root, decision ``2e17aafa``)
is dropped since paying for a duplicate analysis wastes the pilot's bounded
processing budget.

Both dimensions the AC stratifies on are read straight off the listening
history: ``artist`` (``TrackRef.artist``) and a **release-year proxy** — the
year of the canonical key's *earliest* valid play. No release-year field
exists anywhere in the schema (``TrackRef``/``PlayContext``/``ListenEvent``/
``TrackMetadataRecord``), and fetching one is out of scope for a pure
selection-logic issue; per GLOSSARY.md's "proxy outputs are labelled"
invariant this is an explicitly-documented proxy, not real metadata.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .models import ListenEvent, TrackRef
from .shared_store import canonical_track_id
from .store import UserStore
from .temporal import _is_valid

MIN_VALID_PLAYS = 3
DEFAULT_REPLAY_QUEUE_CAP = 200
COVERAGE_TARGET = 0.8  # AC5.1 (decision 87277764)


@dataclass(frozen=True)
class _Candidate:
    cid: str
    track: TrackRef
    valid_plays: int
    year: int


def _index_events(
    events: Iterable[ListenEvent],
) -> tuple[dict[str, int], dict[str, TrackRef], dict[str, int]]:
    """Valid-play counts, one representative ``TrackRef``, and earliest valid-
    play year -- all keyed by canonical id. Shared by ``_candidates`` and
    ``replay_queue_coverage`` so both see the same grouping."""
    counts: dict[str, int] = {}
    reps: dict[str, TrackRef] = {}
    earliest_year: dict[str, int] = {}
    for event in events:
        cid = canonical_track_id(event.track)
        reps.setdefault(cid, event.track)
        if not _is_valid(event.context):
            continue
        counts[cid] = counts.get(cid, 0) + 1
        year = event.played_at.year
        if cid not in earliest_year or year < earliest_year[cid]:
            earliest_year[cid] = year
    return counts, reps, earliest_year


def _analysis_key(
    track: TrackRef, cid: str, resolve_mbid: Callable[[TrackRef], str | None] | None
) -> str:
    """The key to check ``has_audio_analysis`` against.

    History-import ``TrackRef``s (``spotify_extended.py``/``ingest.py``/
    ``youtube_music.py``) never carry ``mbid``/``isrc``, so their canonical id
    is ``spotify:<id>``/``youtube:<id>``/a name key -- while the live/AcoustID
    capture pipeline writes audio-analysis files keyed by the *resolved*
    ``mbid:<id>``. Without a bridge, a track analyzed via live capture is
    never recognized as "already analyzed" when it later shows up in
    ``history.jsonl`` (the same mismatch class PR #177 fixed for
    ``backfill_playlist.select_backfill_tracks`` via its ``resolve_mbid``
    param). ``resolve_mbid`` is that same bridge, reused here: when it
    resolves an MBID for ``track``, the analysis check uses ``mbid:<id>``
    instead of the raw canonical id; otherwise falls back to ``cid``
    unchanged (an absent/``None`` ``resolve_mbid`` is a no-op)."""
    mbid = resolve_mbid(track) if resolve_mbid else None
    return f"mbid:{mbid}" if mbid else cid


def _candidates(
    events: list[ListenEvent],
    *,
    min_valid_plays: int,
    has_audio_analysis: Callable[[str], bool],
    resolve_mbid: Callable[[TrackRef], str | None] | None = None,
    settled: Collection[str] = frozenset(),
) -> list[_Candidate]:
    counts, reps, earliest_year = _index_events(events)

    candidates: list[_Candidate] = []
    for cid, count in counts.items():
        if count < min_valid_plays or cid in settled:
            continue
        track = reps[cid]
        if has_audio_analysis(_analysis_key(track, cid, resolve_mbid)):
            continue
        candidates.append(
            _Candidate(cid=cid, track=track, valid_plays=count, year=earliest_year[cid])
        )
    return candidates


def _stratify_and_cap(candidates: list[_Candidate], *, cap: int) -> list[_Candidate]:
    """Round-robin across (artist, year-proxy) strata so no single artist or
    year can exhaust the cap before the others get a turn (AC3). Each stratum
    is visited once per round in a deterministic order (largest stratum
    first, tie-broken by artist/year); a stratum that runs dry simply drops
    out of the rotation, letting the remaining budget flow to the others."""
    buckets: dict[tuple[str, int], list[_Candidate]] = defaultdict(list)
    for candidate in candidates:
        buckets[(candidate.track.artist, candidate.year)].append(candidate)
    for bucket in buckets.values():
        bucket.sort(key=lambda c: (-c.valid_plays, c.cid))
    bucket_keys = sorted(buckets, key=lambda k: (-len(buckets[k]), k[0], k[1]))

    selected: list[_Candidate] = []
    while len(selected) < cap and any(buckets[key] for key in bucket_keys):
        for key in bucket_keys:
            if len(selected) >= cap:
                break
            bucket = buckets[key]
            if bucket:
                selected.append(bucket.pop(0))
    return selected


def select_replay_queue(
    events: Iterable[ListenEvent],
    *,
    has_audio_analysis: Callable[[str], bool],
    min_valid_plays: int = MIN_VALID_PLAYS,
    cap: int = DEFAULT_REPLAY_QUEUE_CAP,
    resolve_mbid: Callable[[TrackRef], str | None] | None = None,
    settled: Collection[str] = frozenset(),
    failed_attempts: Mapping[str, int] = MappingProxyType({}),
) -> list[TrackRef]:
    """The pilot replay queue: >=``min_valid_plays`` valid plays on the
    canonical key, minus tracks already analyzed (pool or root), stratified
    by artist/year-proxy and capped at ``cap`` (#163). ``resolve_mbid`` bridges
    history-import tracks (see ``_analysis_key``) to the mbid-keyed analysis
    store when supplied.

    ``settled`` and ``failed_attempts`` are what earlier runs journaled, by
    canonical track id (#341): a settled track is left out, and the cap is
    filled from the tracks with the fewest failed attempts first."""
    candidates = _candidates(
        list(events),
        min_valid_plays=min_valid_plays,
        has_audio_analysis=has_audio_analysis,
        resolve_mbid=resolve_mbid,
        settled=settled,
    )
    by_failures: dict[int, list[_Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_failures[failed_attempts.get(candidate.cid, 0)].append(candidate)
    selected: list[_Candidate] = []
    for failures in sorted(by_failures):
        selected += _stratify_and_cap(by_failures[failures], cap=cap - len(selected))
    return [candidate.track for candidate in selected]


def youtube_crosswalk_resolve_mbid(
    resolve_track_key: Callable[[str], str],
    resolve_mbid: Callable[[TrackRef], str | None] | None = None,
) -> Callable[[TrackRef], str | None]:
    """#170 AC3: extends the ``resolve_mbid`` bridge (see ``_analysis_key``)
    to youtube-origin ``TrackRef``s. History-import youtube tracks carry no
    isrc/mbid of their own to hand a plain ``resolve_mbid`` callable, so a
    track whose ``youtube:<id>`` key already crosswalks to an mbid-keyed pool
    entry -- via the alias chain #170 AC6 populates when a score-gated rung
    wins the live waterfall -- would otherwise queue for a redundant decode.
    ``resolve_track_key`` is the same participant-root-then-pool alias walk
    ``UserStore.resolve_track_key``/``store.resolve_key`` already perform
    (injected as a callable, not a store, matching this module's existing
    ``has_audio_analysis`` convention); an unaliased key echoes back
    unchanged, so no alias present is simply a no-op.

    Composes with (does not replace) an existing ``resolve_mbid`` bridge --
    e.g. the ``resolver.resolve(t).mbid`` lambda ``_cmd_replay_queue`` already
    wires -- so non-youtube tracks keep their ordinary spotify/isrc->mbid
    bridge. An alias winner that is itself isrc-keyed (no mbid found in the
    MB dump) is not bridged: the same dump already failed to resolve that
    isrc once, so nothing here would resolve it differently, and that track
    still queues for decode."""

    def _resolve(track: TrackRef) -> str | None:
        if resolve_mbid is not None:
            mbid = resolve_mbid(track)
            if mbid is not None:
                return mbid
        if track.youtube_id is None:
            return None
        resolved = resolve_track_key(f"youtube:{track.youtube_id}")
        if resolved.startswith("mbid:"):
            return resolved.removeprefix("mbid:")
        return None

    return _resolve


@dataclass(frozen=True)
class ReplayQueueStats:
    """The AC5.1 coverage stat (decision ``87277764``): share of **valid
    plays** covered by already-analysed + newly-queued tracks, over the
    full history -- not share of unique/eligible tracks."""

    eligible_track_count: int
    already_analyzed_count: int
    queued_count: int
    valid_play_coverage: float


def replay_queue_coverage(
    events: Iterable[ListenEvent],
    *,
    has_audio_analysis: Callable[[str], bool],
    min_valid_plays: int = MIN_VALID_PLAYS,
    cap: int = DEFAULT_REPLAY_QUEUE_CAP,
    resolve_mbid: Callable[[TrackRef], str | None] | None = None,
    settled: Collection[str] = frozenset(),
    failed_attempts: Mapping[str, int] = MappingProxyType({}),
) -> ReplayQueueStats:
    events = list(events)
    counts, reps, _earliest_year = _index_events(events)
    total_valid_plays = sum(counts.values())

    eligible_cids = {cid for cid, count in counts.items() if count >= min_valid_plays}
    analyzed_cids = {
        cid
        for cid in eligible_cids
        if has_audio_analysis(_analysis_key(reps[cid], cid, resolve_mbid))
    }
    queue = select_replay_queue(
        events,
        has_audio_analysis=has_audio_analysis,
        min_valid_plays=min_valid_plays,
        cap=cap,
        resolve_mbid=resolve_mbid,
        settled=settled,
        failed_attempts=failed_attempts,
    )
    queued_cids = {canonical_track_id(track) for track in queue}

    covered_plays = sum(counts[cid] for cid in analyzed_cids | queued_cids)
    coverage = covered_plays / total_valid_plays if total_valid_plays else 0.0

    return ReplayQueueStats(
        eligible_track_count=len(eligible_cids),
        already_analyzed_count=len(analyzed_cids),
        queued_count=len(queued_cids),
        valid_play_coverage=coverage,
    )


@dataclass(frozen=True)
class CoverageCeilingReport:
    """#170 AC8: the achievable coverage ceiling -- valid-play coverage at the
    current ``min_valid_plays`` threshold with the queue ``cap`` effectively
    removed -- measured against the AC5.1 >=80% target (decision ``87277764``,
    :data:`COVERAGE_TARGET`) *before* that criterion is applied to a real
    capture run. Isolates which of the two queue-selection knobs is the
    binding constraint: ``cap_should_be_lifted`` is true when raising
    ``DEFAULT_REPLAY_QUEUE_CAP`` alone would close the gap to a
    target-meeting ceiling; ``min_valid_plays_should_be_lifted`` is true when
    the ceiling itself falls short, meaning the cap is not the bottleneck --
    ``MIN_VALID_PLAYS`` would need lowering to admit more eligible tracks."""

    ceiling_coverage: float
    configured_coverage: float
    ceiling_meets_target: bool
    cap_should_be_lifted: bool
    min_valid_plays_should_be_lifted: bool


def measure_coverage_ceiling(
    events: Iterable[ListenEvent],
    *,
    has_audio_analysis: Callable[[str], bool],
    min_valid_plays: int = MIN_VALID_PLAYS,
    cap: int = DEFAULT_REPLAY_QUEUE_CAP,
    resolve_mbid: Callable[[TrackRef], str | None] | None = None,
    target: float = COVERAGE_TARGET,
    settled: Collection[str] = frozenset(),
    failed_attempts: Mapping[str, int] = MappingProxyType({}),
) -> CoverageCeilingReport:
    events = list(events)
    configured = replay_queue_coverage(
        events,
        has_audio_analysis=has_audio_analysis,
        min_valid_plays=min_valid_plays,
        cap=cap,
        resolve_mbid=resolve_mbid,
        settled=settled,
        failed_attempts=failed_attempts,
    )
    # A cap this high can never bind -- the queue can never hold more
    # candidates than there are events, so this measures the ceiling with
    # DEFAULT_REPLAY_QUEUE_CAP effectively lifted.
    ceiling = replay_queue_coverage(
        events,
        has_audio_analysis=has_audio_analysis,
        min_valid_plays=min_valid_plays,
        cap=len(events),
        resolve_mbid=resolve_mbid,
        settled=settled,
    )
    ceiling_meets_target = ceiling.valid_play_coverage >= target
    return CoverageCeilingReport(
        ceiling_coverage=ceiling.valid_play_coverage,
        configured_coverage=configured.valid_play_coverage,
        ceiling_meets_target=ceiling_meets_target,
        cap_should_be_lifted=(
            configured.valid_play_coverage < target <= ceiling.valid_play_coverage
        ),
        min_valid_plays_should_be_lifted=not ceiling_meets_target,
    )


def replay_queue_path(store: UserStore) -> Path:
    """Default queue file: ``<data_root>/replay_queue.jsonl`` (#277)."""
    return store.root / "replay_queue.jsonl"


def write_replay_queue_file(path: Path, queue: Iterable[TrackRef]) -> int:
    """Write ``queue`` as JSONL, one ``TrackRef`` per line in queue order
    (#277). Overwrites: the file is the current queue, not a log. Returns the
    number of tracks written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tracks = list(queue)
    with path.open("w", encoding="utf-8") as f:
        for track in tracks:
            f.write(track.model_dump_json() + "\n")
    return len(tracks)


def read_replay_queue_file(path: Path) -> list[TrackRef]:
    """Load a queue file written by :func:`write_replay_queue_file`, in file
    order, ready to hand to ``process_replay_queue`` (#277). Blank lines are
    ignored; a missing file or a malformed line raises."""
    tracks: list[TrackRef] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            tracks.append(TrackRef.model_validate_json(line))
    return tracks
