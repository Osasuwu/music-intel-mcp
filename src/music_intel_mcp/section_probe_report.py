"""Section probe (#312): the offline part of the window decision.

``docs/domain/multi-user-pilot.md`` § *Window gate — decided by the section
probe* fixes the rule. This module applies it to the tracks the offline stage
stored: every window variant against the full-track mean F (criteria 1-3), what
each window keeps of the heterogeneous tracks (criterion 4), H3's displacement
count, the side measurements H4-H6 and the cost in replay hours.

It reads ``section_probe/`` and writes nothing. Its text holds aggregates only.

The rule leaves some points open. Each has a default here and, where another
reading is plausible, the report also says which window that reading would pick
(:data:`OPEN_POINTS`). The defaults were written before the report was run on
the stored tracks.
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import hypergeom

from .section_probe import (
    BLOCK_PATCHES,
    RETENTION_MIN_SHARE,
    HeterogeneityResult,
    WindowRetention,
    block_correlation,
    h3_min_tracks,
    heterogeneity_index,
    median_track_distance,
    window_retention,
)
from .section_probe_offline import (
    OFFLINE_PRELIMINARY_MIN_VALID,
    WINDOW_VARIANTS,
    offline_dir,
    sample_label,
    variant_spans,
)
from .store import UserStore

DISPLACED_MAX = 0.05
"""Criterion 1."""
DISPLACED_MAX_STEEP = 0.025
"""Criterion 1 when the share rises by more than 1 pp from 1,000 to 2,000."""
DISPLACED_MAX_RISE = 0.01
CURVE_SIZES = (300, 1000, 2000)
RULE_SIZE = 2000
"""The sample the rule was written for."""

SAME_RECORDING = 0.10
"""Two tracks closer than this share of the median nearest-neighbour distance
hold the same recording, like two that were matched to one video."""

KNN_K = 10
KNN_MIN_OF_CEILING = 0.75
"""Criterion 2."""

COMMUNITY_SIZES = (5, 15, 30)
"""Tracks per community: K = N/5 decides, N/15 and N/30 are reported."""
COMMUNITY_MAX_RATIO = 1.5
"""Criterion 3."""
RANDOM_DRAWS = 50

H3_MIN_DISPLACED = 3
H3_MIN_RATIO = 2.0

ADAPTIVE_STEPS = {"AD10": 0.10, "AD05": 0.05, "AD20": 0.20}
"""The adaptive variant stops at the first ~10 s block, two segments or later,
at which the running mean moved by no more than this share of the median
nearest-neighbour distance over the last segment. The first one is the default."""

SAME_COST = 0.01
"""Variants whose hours differ by no more than this share cost the same."""

START_ANCHORED = ("A30", "A60", "A120")

OPEN_POINTS = (
    "criterion 1, N: the rule speaks of 2,000 tracks and the stored ones are fewer. "
    "Default: the share is projected to 2,000 with its rise over the last doubling of N, "
    "and that rise sets the limit (2.5 % above 1 pp, else 5 %). Others: the share at all "
    "stored tracks against 5 %, and against 2.5 %.",
    "criterion 1, the same recording twice: default, as the text says, any other track is "
    "a neighbour, so two copies of one recording are both displaced by every window. "
    "Other reading: copies (one video, or closer than 10 % of the median nearest-neighbour "
    "distance) are not each other's neighbours.",
    "criterion 2, neighbours: default, V's neighbours among the V vectors against F's "
    "among the F vectors, as in a pool captured with V. Other reading: V's neighbours "
    "among the F vectors.",
    "criterion 2, ceiling: default, one half of the blocks against the other. Other "
    "reading: each half against F, the comparison V gets; that ceiling is higher.",
    "criterion 3, communities: default, Ward clustering cut at K; a track changed when "
    "its community is not the one matched to its F community (best one-to-one matching). "
    "Other reading: average linkage.",
    "adaptive stop: default, the running mean moved by at most 10 % of the median "
    "nearest-neighbour distance over the last ~20 s, not before ~40 s. Others: 5 %, 20 %.",
    "H3 condition 3, 'displaced in A': default A120, the window nearest to C3x30 in "
    "length and the one production uses. The others are printed.",
    "cost: seconds listened to inside the window, as if replay could seek. Without seek "
    "a window costs the time to its end. Of windows equal in cost (within 1 %), the one "
    "that ends first is taken.",
    "adaptive gain: track gain, since the window gain would depend on the stop. F has "
    "track gain too, so this favours the adaptive variant; the fixed windows' numbers at "
    "track gain are printed beside.",
)


# --------------------------------------------------------------------------- #
# the stored tracks


@dataclass
class ProbeRows:
    """One track on the hop-128 tiling: ``track`` at track gain, ``windows`` the
    fixed variants at window gain, ``mean64`` the full mean at hop 64."""

    track: np.ndarray
    windows: dict[str, np.ndarray]
    window_index: dict[str, np.ndarray]
    mean64: np.ndarray
    duration_s: float
    video: str | None = None


def load_probe_rows(path: Path) -> ProbeRows:
    """The arrays the report needs from one stored track, as stored (float16).
    Even hop-64 rows are the hop-128 tiling."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        hop64 = data["mode__track_rms"]
        windows, index = {}, {}
        for name in WINDOW_VARIANTS:
            rows = data[f"idx__{name}"]
            even = rows % 2 == 0
            windows[name] = data[f"win__{name}"][even]
            index[name] = rows[even] // 2
    return ProbeRows(
        track=hop64[0::2],
        windows=windows,
        window_index=index,
        mean64=_mean(hop64),
        duration_s=float(meta["decoded_duration_s"]),
        video=meta.get("youtube_id"),
    )


def load_offline_rows(store: UserStore) -> tuple[list[ProbeRows], int]:
    """Every stored track that can be read, and how many files cannot."""
    rows, unreadable = [], 0
    for path in sorted(offline_dir(store).glob("*.npz")):
        try:
            rows.append(load_probe_rows(path))
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
            unreadable += 1
    return rows, unreadable


def _mean(rows: np.ndarray) -> np.ndarray:
    return np.asarray(rows, dtype=np.float64).mean(axis=0)


# --------------------------------------------------------------------------- #
# metrics. ``x`` and ``y`` are one vector per track, in the same order


def distance_matrix(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    sq = (x**2).sum(axis=1)[:, None] + (y**2).sum(axis=1)[None, :] - 2.0 * x @ y.T
    return np.sqrt(np.maximum(sq, 0.0))


def _without_self(distance: np.ndarray) -> np.ndarray:
    out = distance.copy()
    np.fill_diagonal(out, np.inf)
    return out


def closer_tracks(variant: np.ndarray, full: np.ndarray, full_distance: np.ndarray) -> np.ndarray:
    """Criterion 1, per track: how many other F lie nearer to its F than its own
    V does. A track is displaced when there is at least one. ``full_distance`` is
    F's distance matrix, inf on the diagonal."""
    own = np.linalg.norm(variant - full, axis=1)
    return (full_distance < own[:, None]).sum(axis=1)


def displaced_share(closer: np.ndarray, size: int) -> float:
    """The displaced share to expect in a random sample of ``size`` of these
    tracks: the chance that at least one closer track is in it, on average."""
    n = len(closer)
    return float(1.0 - hypergeom.pmf(0, n - 1, closer, size - 1).mean())


@dataclass(frozen=True)
class Displacement:
    """Criterion 1's share over the number of tracks. ``rise`` is what it gained
    over the last doubling, ``at_rule_size`` the share at 2,000 tracks: measured
    when they are there, else projected with that rise."""

    curve: dict[int, float]
    rise: float
    at_rule_size: float

    @property
    def interval(self) -> tuple[float, float]:
        """95 % Wilson interval of the share at all tracks, taken as independent."""
        n, p, z = max(self.curve), self.share, 1.96
        middle = p + z * z / (2 * n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        scale = 1 + z * z / n
        return (middle - half) / scale, (middle + half) / scale

    @property
    def share(self) -> float:
        return self.curve[max(self.curve)]

    @property
    def limit(self) -> float:
        return DISPLACED_MAX_STEEP if self.rise > DISPLACED_MAX_RISE else DISPLACED_MAX


def displacement(closer: np.ndarray) -> Displacement:
    n = len(closer)
    curve = {size: displaced_share(closer, size) for size in CURVE_SIZES if size < n}
    curve[n] = displaced_share(closer, n)
    end = min(n, RULE_SIZE)
    share = displaced_share(closer, end)
    rise = share - displaced_share(closer, end // 2)
    return Displacement(curve, rise, min(1.0, share + rise * math.log2(RULE_SIZE / end)))


def same_recording(full_distance: np.ndarray, videos: Sequence[str | None]) -> np.ndarray:
    """Pairs of tracks that hold one recording: matched to the same video, or
    nearly the same F."""
    limit = SAME_RECORDING * float(np.median(full_distance.min(axis=1)))
    names = np.array([v or "" for v in videos])
    pairs = (full_distance < limit) | ((names[:, None] == names) & (names != ""))
    np.fill_diagonal(pairs, False)
    return pairs


def nearest(distance: np.ndarray, k: int = KNN_K) -> np.ndarray:
    """Each row's ``k`` nearest columns, the track itself left out."""
    return np.argsort(_without_self(distance), axis=1, kind="stable")[:, :k]


def neighbour_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """kNN overlap@k: the mean share of neighbours two neighbour lists have in
    common."""
    return float(np.mean([len(set(x) & set(y)) / len(x) for x, y in zip(a, b, strict=True)]))


def communities(distance: np.ndarray, method: str = "ward") -> dict[int, np.ndarray]:
    """Labels of agglomerative clustering at K = N/5, N/15 and N/30, from the
    tracks' distance matrix."""
    clean = distance.copy()
    np.fill_diagonal(clean, 0.0)
    tree = linkage(squareform((clean + clean.T) / 2, checks=False), method=method)
    return {
        size: fcluster(tree, max(1, round(len(distance) / size)), criterion="maxclust")
        for size in COMMUNITY_SIZES
    }


def community_change(a: np.ndarray, b: np.ndarray) -> float:
    """The share of tracks whose community in ``b`` is not the one matched to
    their community in ``a``, under the best one-to-one matching."""
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    shared = np.zeros((ia.max() + 1, ib.max() + 1), dtype=int)
    np.add.at(shared, (ia, ib), 1)
    rows, cols = linear_sum_assignment(shared, maximize=True)
    return 1.0 - float(shared[rows, cols].sum()) / len(a)


def split_halves(track: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Means of the alternating ~10 s blocks: the block split-half."""
    odd = (np.arange(len(track)) // BLOCK_PATCHES) % 2 == 1
    if not odd.any():  # one block: halve it, there is nothing else to compare
        odd = np.arange(len(track)) >= len(track) / 2
    return _mean(track[~odd]), _mean(track[odd])


def adaptive_stop(track: np.ndarray, tolerance: float) -> int:
    """How many patches the adaptive variant takes: up to the first block end, at
    4 blocks or later, where the running mean moved by at most ``tolerance``
    since 2 blocks earlier. The whole track when it never settles."""
    total = np.asarray(track, dtype=np.float64).cumsum(axis=0)
    for blocks in range(4, len(track) // BLOCK_PATCHES + 1):
        now, before = blocks * BLOCK_PATCHES, (blocks - 2) * BLOCK_PATCHES
        if np.linalg.norm(total[now - 1] / now - total[before - 1] / before) <= tolerance:
            return now
    return len(track)


# --------------------------------------------------------------------------- #
# the report


@dataclass(frozen=True)
class VariantResult:
    """One window variant. The ``of_ceiling`` numbers are criterion 2's kNN
    overlap over the ceiling: as the default reads it, with the ceiling taken
    against F, and with every neighbour looked up among the F vectors."""

    name: str
    hours_per_1000: float
    hours_without_seek: float
    displacement: Displacement
    displacement_apart: Displacement
    random_displaced: float
    overlap: float
    of_ceiling: float
    of_ceiling_to_full: float
    of_ceiling_in_f: float
    random_of_ceiling: float
    change: dict[int, float]
    change_ratio: dict[int, float]
    change_ratio_range: tuple[float, float]
    change_ratio_average: float
    retention: WindowRetention
    heterogeneous_displaced: int
    heterogeneous_displaced_apart: int
    cosine_displaced: float
    cosine_of_ceiling: float
    track_gain_displaced: float
    track_gain_of_ceiling: float
    gain_shift: float
    ari: float


@dataclass(frozen=True)
class Reading:
    """One way to read the rule. The defaults are :data:`OPEN_POINTS`'s.
    ``displaced_max``: judge the share at all stored tracks against this limit
    instead of the projection to 2,000."""

    displaced_max: float | None = None
    copies_apart: bool = False
    ceiling_to_full: bool = False
    neighbours_in_f: bool = False
    average_linkage: bool = False
    adaptive: str = "AD10"
    h3: bool = False
    seek: bool = True


def passes_displacement(result: VariantResult, reading: Reading) -> bool:
    d = result.displacement_apart if reading.copies_apart else result.displacement
    if reading.displaced_max is not None:
        return d.share <= reading.displaced_max
    return d.at_rule_size <= d.limit


def passes_neighbours(result: VariantResult, reading: Reading) -> bool:
    if reading.neighbours_in_f:
        return result.of_ceiling_in_f >= KNN_MIN_OF_CEILING
    if reading.ceiling_to_full:
        return result.of_ceiling_to_full >= KNN_MIN_OF_CEILING
    return result.of_ceiling >= KNN_MIN_OF_CEILING


def passes_communities(result: VariantResult, reading: Reading) -> bool:
    if reading.average_linkage:
        return result.change_ratio_average <= COMMUNITY_MAX_RATIO
    return result.change_ratio[COMMUNITY_SIZES[0]] <= COMMUNITY_MAX_RATIO


def passes(result: VariantResult, reading: Reading) -> bool:
    return (
        passes_displacement(result, reading)
        and passes_neighbours(result, reading)
        and passes_communities(result, reading)
        and (not reading.h3 or result.retention.passes)
    )


def winner(results: Iterable[VariantResult], reading: Reading) -> str:
    """The cheapest passing variant, or ``full track``. Of variants that cost the
    same, the one whose window ends first: replay cannot seek today."""
    passing = [
        r
        for r in results
        if (r.name not in ADAPTIVE_STEPS or r.name == reading.adaptive) and passes(r, reading)
    ]
    if not passing:
        return "full track"

    def cost(r: VariantResult) -> float:
        return r.hours_per_1000 if reading.seek else r.hours_without_seek

    cheapest = min(cost(r) for r in passing)
    tied = [r for r in passing if cost(r) <= cheapest * (1 + SAME_COST)]
    return min(tied, key=lambda r: r.hours_without_seek).name


def h3_displacement(anchored: int, spread: int) -> bool:
    """H3's third condition, from the counts of heterogeneous tracks displaced in
    a start-anchored window and in C3x30."""
    return anchored >= H3_MIN_DISPLACED and (anchored + 1) / (spread + 1) >= H3_MIN_RATIO


@dataclass(frozen=True)
class WindowReport:
    tracks: int
    skipped: int
    full_hours_per_1000: float
    copies: int
    one_video: int
    ceiling: float
    ceiling_to_full: float
    ceiling_cosine: float
    split_half_distance: float
    hop_shift: float
    correlation: float
    yardstick: float
    flagged: int
    hdbscan_noise: float
    hdbscan_self_ari: float
    results: list[VariantResult]


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _ratio(value: float, base: float) -> float:
    return value / base if base > 0 else (math.inf if value > 0 else 0.0)


def _hdbscan(x: np.ndarray) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_cluster_size=3, copy=True).fit_predict(x)


def _self_ari(x: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> float:
    """H6: agreement of the clustering with itself on 80 % subsamples."""
    from sklearn.metrics import adjusted_rand_score

    scores = []
    for _ in range(10):
        pick = rng.choice(len(x), int(0.8 * len(x)), replace=False)
        scores.append(adjusted_rand_score(labels[pick], _hdbscan(x[pick])))
    return float(np.mean(scores))


def window_report(
    rows: Sequence[ProbeRows],
    *,
    draws: int = RANDOM_DRAWS,
    seed: int = 312,
    progress: Callable[[str], None] = lambda name: None,
) -> WindowReport:
    """The offline report. Tracks too short to give every variant a patch are
    left out and counted. ``progress`` is told each variant's name as it starts."""
    from sklearn.metrics import adjusted_rand_score

    usable = [
        t
        for t in rows
        if len(t.track) >= 2 and all(len(t.windows[name]) for name in WINDOW_VARIANTS)
    ]
    n = len(usable)
    if n < OFFLINE_PRELIMINARY_MIN_VALID:
        raise ValueError(
            f"{n} usable offline tracks; the rule gives no conclusion below "
            f"{OFFLINE_PRELIMINARY_MIN_VALID}"
        )
    draw_rng, ari_rng = (np.random.default_rng([seed, i]) for i in range(2))

    full = np.stack([_mean(t.track) for t in usable])
    between = _without_self(distance_matrix(full, full))
    full_near = nearest(between)
    full_groups = communities(between)
    full_groups_average = communities(between, "average")
    copies = same_recording(between, [t.video for t in usable])
    between_apart = np.where(copies, np.inf, between)
    videos = Counter(t.video for t in usable if t.video)
    unit_full = _unit(full)
    unit_between = _without_self(distance_matrix(unit_full, unit_full))
    unit_near = nearest(unit_between)

    halves = [split_halves(t.track) for t in usable]
    first, second = (np.stack([h[i] for h in halves]) for i in (0, 1))

    def ceiling_of(a: np.ndarray, b: np.ndarray) -> float:
        return neighbour_overlap(nearest(distance_matrix(a, a)), nearest(distance_matrix(b, b)))

    ceiling = ceiling_of(first, second)
    ceiling_cosine = ceiling_of(_unit(first), _unit(second))
    own_space = [
        neighbour_overlap(nearest(distance_matrix(h, h)), full_near) for h in (first, second)
    ]
    in_f_space = [
        neighbour_overlap(nearest(distance_matrix(h, full)), full_near) for h in (first, second)
    ]
    ceiling_to_full, ceiling_in_f = float(np.mean(own_space)), float(np.mean(in_f_space))

    tracks = {str(i): t.track for i, t in enumerate(usable)}
    correlation = block_correlation(tracks.values())
    yardstick = median_track_distance(full)
    index: Mapping[str, HeterogeneityResult | None] = heterogeneity_index(
        tracks, yardstick=yardstick, correlation=correlation
    )
    flagged = np.array([(r := index[str(i)]) is not None and r.flagged for i in range(n)])

    labels = _hdbscan(full)
    tolerance = float(np.median(between.min(axis=1)))

    def measure(
        name: str,
        windows: Sequence[np.ndarray],
        at_track_gain: np.ndarray,
        seconds: float,
        seconds_without_seek: float,
    ) -> VariantResult:
        progress(name)
        v = np.stack([_mean(w) for w in windows])
        inside = distance_matrix(v, v)
        overlap = neighbour_overlap(nearest(inside), full_near)
        closer = closer_tracks(v, full, between)
        closer_apart = closer_tracks(v, full, between_apart)
        track_gain_overlap = neighbour_overlap(
            nearest(distance_matrix(at_track_gain, at_track_gain)), full_near
        )
        in_f = neighbour_overlap(nearest(distance_matrix(v, full)), full_near)
        groups = communities(inside)
        change = {k: community_change(full_groups[k], groups[k]) for k in COMMUNITY_SIZES}
        average = community_change(
            full_groups_average[COMMUNITY_SIZES[0]],
            communities(inside, "average")[COMMUNITY_SIZES[0]],
        )
        # The baseline: as many patches as the window has, drawn from the track.
        budgets = [min(len(w), len(t.track)) for w, t in zip(windows, usable, strict=True)]
        random_changes: dict[int, list[float]] = {k: [] for k in COMMUNITY_SIZES}
        random_average = random_displaced = random_overlap = 0.0
        for _ in range(draws):
            r = np.stack(
                [
                    _mean(t.track[draw_rng.choice(len(t.track), b, replace=False)])
                    for t, b in zip(usable, budgets, strict=True)
                ]
            )
            apart = distance_matrix(r, r)
            drawn = communities(apart)
            for k in COMMUNITY_SIZES:
                random_changes[k].append(community_change(full_groups[k], drawn[k]))
            random_average += (
                community_change(
                    full_groups_average[COMMUNITY_SIZES[0]],
                    communities(apart, "average")[COMMUNITY_SIZES[0]],
                )
                / draws
            )
            random_displaced += float((closer_tracks(r, full, between) > 0).mean()) / draws
            random_overlap += neighbour_overlap(nearest(apart), full_near) / draws
        random_change = {k: float(np.mean(v)) for k, v in random_changes.items()}
        low, high = np.percentile(random_changes[COMMUNITY_SIZES[0]], (5, 95))
        unit = _unit(v)
        return VariantResult(
            name=name,
            hours_per_1000=seconds * 1000 / 3600,
            hours_without_seek=seconds_without_seek * 1000 / 3600,
            displacement=displacement(closer),
            displacement_apart=displacement(closer_apart),
            random_displaced=random_displaced,
            overlap=overlap,
            of_ceiling=_ratio(overlap, ceiling),
            of_ceiling_to_full=_ratio(overlap, ceiling_to_full),
            of_ceiling_in_f=_ratio(in_f, ceiling_in_f),
            random_of_ceiling=_ratio(random_overlap, ceiling),
            change=change,
            change_ratio={k: _ratio(change[k], random_change[k]) for k in COMMUNITY_SIZES},
            change_ratio_range=(
                _ratio(change[COMMUNITY_SIZES[0]], float(high)),
                _ratio(change[COMMUNITY_SIZES[0]], float(low)),
            ),
            change_ratio_average=_ratio(average, random_average),
            retention=window_retention(
                index,
                {str(i): w for i, w in enumerate(windows)},
                yardstick=yardstick,
                correlation=correlation,
            ),
            heterogeneous_displaced=int(((closer > 0) & flagged).sum()),
            heterogeneous_displaced_apart=int(((closer_apart > 0) & flagged).sum()),
            cosine_displaced=float((closer_tracks(unit, unit_full, unit_between) > 0).mean()),
            cosine_of_ceiling=_ratio(
                neighbour_overlap(nearest(distance_matrix(unit, unit)), unit_near), ceiling_cosine
            ),
            track_gain_displaced=float((closer_tracks(at_track_gain, full, between) > 0).mean()),
            track_gain_of_ceiling=_ratio(track_gain_overlap, ceiling),
            gain_shift=float(np.median(np.linalg.norm(v - at_track_gain, axis=1))),
            ari=float(adjusted_rand_score(labels, _hdbscan(v))),
        )

    results = []
    for name in WINDOW_VARIANTS:
        spans = [variant_spans(name, t.duration_s) for t in usable]
        results.append(
            measure(
                name,
                [t.windows[name] for t in usable],
                np.stack([_mean(t.track[t.window_index[name]]) for t in usable]),
                float(np.mean([_covered(s) for s in spans])),
                float(np.mean([max(b for _, b in s) for s in spans])),
            )
        )
    for name, share in ADAPTIVE_STEPS.items():
        stops = [adaptive_stop(t.track, share * tolerance) for t in usable]
        windows = [t.track[:s] for t, s in zip(usable, stops, strict=True)]
        seconds = float(
            np.mean([t.duration_s * s / len(t.track) for t, s in zip(usable, stops, strict=True)])
        )
        results.append(
            measure(name, windows, np.stack([_mean(w) for w in windows]), seconds, seconds)
        )

    return WindowReport(
        tracks=n,
        skipped=len(rows) - n,
        full_hours_per_1000=float(np.mean([t.duration_s for t in usable])) * 1000 / 3600,
        copies=int(copies.any(axis=1).sum()),
        one_video=sum(c for c in videos.values() if c > 1),
        ceiling=ceiling,
        ceiling_to_full=ceiling_to_full,
        ceiling_cosine=ceiling_cosine,
        split_half_distance=float(np.median(np.linalg.norm(first - second, axis=1))),
        hop_shift=float(
            np.median([np.linalg.norm(t.mean64 - f) for t, f in zip(usable, full, strict=True)])
        ),
        correlation=correlation,
        yardstick=yardstick,
        flagged=int(flagged.sum()),
        hdbscan_noise=float((labels == -1).mean()),
        hdbscan_self_ari=_self_ari(full, labels, ari_rng),
        results=results,
    )


def _covered(spans: Sequence[tuple[float, float]]) -> float:
    """Seconds inside the union of spans."""
    total, end = 0.0, 0.0
    for a, b in sorted(spans):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def pareto_front(results: Iterable[VariantResult]) -> list[str]:
    """Variants no other one beats on both displaced share and hours."""
    pool = list(results)
    return [
        r.name
        for r in sorted(pool, key=lambda r: r.hours_per_1000)
        if not any(
            (o.hours_per_1000, o.displacement.share) != (r.hours_per_1000, r.displacement.share)
            and o.hours_per_1000 <= r.hours_per_1000
            and o.displacement.share <= r.displacement.share
            for o in pool
        )
    ]


# --------------------------------------------------------------------------- #
# text. ASCII only: it is piped to files on Windows


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _verdict(ok: bool) -> str:
    return "pass" if ok else "FAIL"


READINGS = {
    "default reading": Reading(),
    "criterion 1: stored tracks, 5 %": Reading(displaced_max=DISPLACED_MAX),
    "criterion 1: stored tracks, 2.5 %": Reading(displaced_max=DISPLACED_MAX_STEEP),
    "criterion 1: copies apart": Reading(copies_apart=True),
    "criterion 2: ceiling against F": Reading(ceiling_to_full=True),
    "criterion 2: among F vectors": Reading(neighbours_in_f=True),
    "criterion 3: average linkage": Reading(average_linkage=True),
    "adaptive stop at 5 %": Reading(adaptive="AD05"),
    "adaptive stop at 20 %": Reading(adaptive="AD20"),
    "cost without seek": Reading(seek=False),
}


def _displacement_text(d: Displacement) -> str:
    return (
        f"at 2,000: {_pct(d.at_rule_size)}, limit {_pct(d.limit)} "
        f"(rise {100 * d.rise:+.2f} pp over the last doubling)"
    )


def _variant_lines(r: VariantResult) -> list[str]:
    base = Reading()
    first, *others = COMMUNITY_SIZES
    low, high = r.change_ratio_range
    least, most = r.displacement.interval
    curve = ", ".join(
        f"N={size} {_pct(share)}" for size, share in sorted(r.displacement.curve.items())
    )
    return [
        f"  {r.name}: {r.hours_per_1000:.1f} h ({r.hours_without_seek:.1f} h without seek)",
        f"    1 displaced {_displacement_text(r.displacement)} -- "
        f"{_verdict(passes_displacement(r, base))}",
        f"      {curve} (95 %: {_pct(least)} to {_pct(most)})",
        f"      random subset {_pct(r.random_displaced)}; cosine {_pct(r.cosine_displaced)}; "
        f"track gain {_pct(r.track_gain_displaced)}",
        f"      copies apart: {_pct(r.displacement_apart.share)}, "
        f"{_displacement_text(r.displacement_apart)}",
        f"    2 kNN overlap {r.overlap:.3f} = {r.of_ceiling:.3f} of the ceiling -- "
        f"{_verdict(passes_neighbours(r, base))}",
        f"      ceiling against F {r.of_ceiling_to_full:.3f}; among F vectors "
        f"{r.of_ceiling_in_f:.3f}; random subset {r.random_of_ceiling:.3f}; cosine "
        f"{r.cosine_of_ceiling:.3f}; track gain {r.track_gain_of_ceiling:.3f}",
        f"    3 community change at K = N/{first}: {_pct(r.change[first])} = "
        f"{r.change_ratio[first]:.2f} x random ({low:.2f}-{high:.2f} over 90 % of the draws) -- "
        f"{_verdict(passes_communities(r, base))}",
        "      "
        + ", ".join(f"N/{k} {_pct(r.change[k])} = {r.change_ratio[k]:.2f} x" for k in others)
        + f"; average linkage {r.change_ratio_average:.2f} x",
        f"    4 retention, only if H3 holds: {r.retention.kept} of {r.retention.flagged} "
        f"heterogeneous tracks -- {_verdict(r.retention.passes)} (needs {RETENTION_MIN_SHARE:.0%})",
    ]


def format_window_report(report: WindowReport) -> str:
    by_name = {r.name: r for r in report.results}
    n = report.tracks
    out = [
        "section probe -- window decision, offline part (aggregates only)",
        f"  tracks: {n} -- {sample_label(n)}; left out as too short: {report.skipped}",
        f"  tracks with a copy of their recording in the sample: {report.copies} "
        f"({report.one_video} share a video)",
        f"  block split-half ceiling, kNN overlap@{KNN_K}: {report.ceiling:.3f} "
        f"(cosine {report.ceiling_cosine:.3f}); a half against F: {report.ceiling_to_full:.3f}",
        f"  full track: {report.full_hours_per_1000:.1f} replay hours per 1,000 tracks",
        "",
        "criteria (AD.. = adaptive; hours per 1,000 tracks)",
    ]
    for r in report.results:
        out += _variant_lines(r)

    bar = h3_min_tracks(n)
    c3 = by_name["C3x30"].heterogeneous_displaced
    out += [
        "",
        "H3, track heterogeneity",
        f"  block correlation {report.correlation:.3f}, yardstick {report.yardstick:.4f}",
        "  1 controls: not measured -- UNDECIDED until the owner's control tracks exist",
        f"  2 random sample: {report.flagged} heterogeneous, bar {bar} -- "
        f"{_verdict(report.flagged >= bar)}",
        f"  3 displacement among the {report.flagged} (C3x30: {c3} displaced):",
    ]
    for name in START_ANCHORED:
        a = by_name[name].heterogeneous_displaced
        apart = by_name[name].heterogeneous_displaced_apart
        ratio = (a + 1) / (c3 + 1)
        ok = h3_displacement(a, c3)
        default = " (default reading)" if name == "A120" else ""
        out.append(
            f"    {name}: {a} displaced ({apart} with copies apart), ratio {ratio:.2f} -- "
            f"{_verdict(ok)}{default}"
        )

    possible = report.flagged >= bar and h3_displacement(
        by_name["A120"].heterogeneous_displaced, c3
    )
    out.append(
        "  => H3 waits for the controls: both columns below stay possible"
        if possible
        else "  => by the default reading H3 cannot hold, whatever the controls say: "
        "criteria 1-3 decide"
    )

    out += ["", "which window the rule picks"]
    out.append(f"  {'':34}{'H3 not shown':>14}{'H3 holds':>14}")
    for label, reading in READINGS.items():
        without = winner(report.results, reading)
        holds = winner(report.results, replace(reading, h3=True))
        out.append(f"  {label:34}{without:>14}{holds:>14}")
    out += [
        "  'H3 not shown' = criteria 1-3 alone: H3 fails, or the controls leave it open.",
        "  The choice still has to transfer to the live route.",
        f"  Pareto front, displaced share against hours: {', '.join(pareto_front(report.results))}",
        "",
        "side measurements (they open issues, never change the window)",
        f"  median block split-half distance: {report.split_half_distance:.4f}",
        "  H4 gain, window against track gain: "
        + ", ".join(
            f"{name} {by_name[name].gain_shift:.4f}"
            f"{' OPENS AN ISSUE' if by_name[name].gain_shift > report.split_half_distance else ''}"
            for name in WINDOW_VARIANTS
        ),
        f"  H5 patch hop, F at hop 64 against 128: {report.hop_shift:.4f}"
        + (" OPENS AN ISSUE" if report.hop_shift > report.split_half_distance else ""),
    ]
    h6 = f"  H6 HDBSCAN: self-ARI {report.hdbscan_self_ari:.2f}, noise {_pct(report.hdbscan_noise)}"
    if report.hdbscan_self_ari >= 0.5 and report.hdbscan_noise < 0.5:
        h6 += "; ARI against F: " + ", ".join(f"{r.name} {r.ari:.2f}" for r in report.results)
    else:
        h6 += "; ARI not shown (needs self-ARI >= 0.5 and noise < 50 %)"
    out += [h6, "", "points the rule leaves open, with the default used here"]
    out += [f"  - {point}" for point in OPEN_POINTS]
    out.append(
        "not in this report: controls, transfer and route equivalence (live stage), pool commit"
    )
    return "\n".join(out)
