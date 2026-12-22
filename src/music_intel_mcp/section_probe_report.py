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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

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
CURVE_DRAWS = 20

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
    "criterion 1, N: fewer than 2,000 stored tracks cannot show the rise from 1,000 to "
    "2,000. Default: the share at all tracks decides; at most 2.5 % passes and above 5 % "
    "fails either way, between them the verdict depends on the missing tracks.",
    "criterion 2, neighbours: default, V's neighbours among the V vectors against F's "
    "among the F vectors, as in a pool captured with V. Other reading: V's neighbours "
    "among the F vectors.",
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
    "adaptive gain: track gain, since the window gain would depend on the stop.",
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
    )


def load_offline_rows(store: UserStore) -> list[ProbeRows]:
    return [load_probe_rows(p) for p in sorted(offline_dir(store).glob("*.npz"))]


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


def displaced(variant: np.ndarray, full: np.ndarray, full_distance: np.ndarray) -> np.ndarray:
    """Criterion 1, per track: is V farther from its own F than F is from the
    nearest other F? ``full_distance`` is F's distance matrix, inf on the
    diagonal."""
    return np.linalg.norm(variant - full, axis=1) > full_distance.min(axis=1)


def displaced_curve(
    variant: np.ndarray, full: np.ndarray, full_distance: np.ndarray, rng: np.random.Generator
) -> dict[int, float]:
    """Displaced share at N = 300, 1,000 and 2,000 (mean over random subsamples),
    as far as there are tracks, and at all tracks."""
    n = len(full)
    own = np.linalg.norm(variant - full, axis=1)
    curve = {}
    for size in CURVE_SIZES:
        if size < n:
            shares = []
            for _ in range(CURVE_DRAWS):
                pick = rng.choice(n, size, replace=False)
                shares.append((own[pick] > full_distance[np.ix_(pick, pick)].min(axis=1)).mean())
            curve[size] = float(np.mean(shares))
    curve[n] = float((own > full_distance.min(axis=1)).mean())
    return curve


def displaced_limit(curve: Mapping[int, float]) -> float | None:
    """Criterion 1's threshold: 5 %, or 2.5 % when the share rises by more than
    1 pp from 1,000 to 2,000 tracks. None when 2,000 tracks are not there."""
    if 2000 not in curve:
        return None
    return DISPLACED_MAX_STEEP if curve[2000] - curve[1000] > DISPLACED_MAX_RISE else DISPLACED_MAX


def rise_per_doubling(curve: Mapping[int, float]) -> float | None:
    """How much the displaced share grows when the tracks double, from the
    smallest and the largest N. None with a single N."""
    low, high = min(curve), max(curve)
    if low == high:
        return None
    return (curve[high] - curve[low]) / math.log2(high / low)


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
    """One window variant. ``cosine`` holds the displaced share and the kNN
    share of the ceiling on unit vectors."""

    name: str
    hours_per_1000: float
    hours_without_seek: float
    curve: dict[int, float]
    random_displaced: float
    overlap: float
    of_ceiling: float
    of_ceiling_in_f: float
    random_of_ceiling: float
    change: dict[int, float]
    change_ratio: dict[int, float]
    change_ratio_average: float
    retention: WindowRetention
    heterogeneous_displaced: int
    cosine_displaced: float
    cosine_of_ceiling: float
    gain_shift: float
    ari: float

    @property
    def displaced_share(self) -> float:
        return self.curve[max(self.curve)]


@dataclass(frozen=True)
class Reading:
    """One way to read the rule. The defaults are :data:`OPEN_POINTS`'s.
    ``displaced_max`` counts only while :func:`displaced_limit` has no answer."""

    displaced_max: float = DISPLACED_MAX
    neighbours_in_f: bool = False
    average_linkage: bool = False
    adaptive: str = "AD10"
    h3: bool = False
    seek: bool = True


def passes(result: VariantResult, reading: Reading) -> bool:
    of_ceiling = result.of_ceiling_in_f if reading.neighbours_in_f else result.of_ceiling
    ratio = (
        result.change_ratio_average
        if reading.average_linkage
        else result.change_ratio[COMMUNITY_SIZES[0]]
    )
    limit = displaced_limit(result.curve)
    return (
        result.displaced_share <= (reading.displaced_max if limit is None else limit)
        and of_ceiling >= KNN_MIN_OF_CEILING
        and ratio <= COMMUNITY_MAX_RATIO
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
    ceiling: float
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
    curve_rng, draw_rng, ari_rng = (np.random.default_rng([seed, i]) for i in range(3))

    full = np.stack([_mean(t.track) for t in usable])
    between = _without_self(distance_matrix(full, full))
    full_near = nearest(between)
    full_groups = communities(between)
    full_groups_average = communities(between, "average")
    unit_full = _unit(full)
    unit_between = _without_self(distance_matrix(unit_full, unit_full))
    unit_near = nearest(unit_between)

    halves = [split_halves(t.track) for t in usable]
    first, second = (np.stack([h[i] for h in halves]) for i in (0, 1))

    def ceiling_of(a: np.ndarray, b: np.ndarray) -> float:
        return neighbour_overlap(nearest(distance_matrix(a, a)), nearest(distance_matrix(b, b)))

    ceiling = ceiling_of(first, second)
    ceiling_cosine = ceiling_of(_unit(first), _unit(second))
    # The other reading of criterion 2 looks up both sides among the F vectors.
    ceiling_in_f = float(
        np.mean(
            [
                neighbour_overlap(nearest(distance_matrix(h, full)), full_near)
                for h in (first, second)
            ]
        )
    )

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
        of_ceiling = _ratio(neighbour_overlap(nearest(inside), full_near), ceiling)
        in_f = neighbour_overlap(nearest(distance_matrix(v, full)), full_near)
        groups = communities(inside)
        change = {k: community_change(full_groups[k], groups[k]) for k in COMMUNITY_SIZES}
        average = community_change(
            full_groups_average[COMMUNITY_SIZES[0]],
            communities(inside, "average")[COMMUNITY_SIZES[0]],
        )
        # The baseline: as many patches as the window has, drawn from the track.
        budgets = [min(len(w), len(t.track)) for w, t in zip(windows, usable, strict=True)]
        random_change = {k: 0.0 for k in COMMUNITY_SIZES}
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
                random_change[k] += community_change(full_groups[k], drawn[k]) / draws
            random_average += (
                community_change(
                    full_groups_average[COMMUNITY_SIZES[0]],
                    communities(apart, "average")[COMMUNITY_SIZES[0]],
                )
                / draws
            )
            random_displaced += float(displaced(r, full, between).mean()) / draws
            random_overlap += neighbour_overlap(nearest(apart), full_near) / draws
        unit = _unit(v)
        return VariantResult(
            name=name,
            hours_per_1000=seconds * 1000 / 3600,
            hours_without_seek=seconds_without_seek * 1000 / 3600,
            curve=displaced_curve(v, full, between, curve_rng),
            random_displaced=random_displaced,
            overlap=of_ceiling * ceiling,
            of_ceiling=of_ceiling,
            of_ceiling_in_f=_ratio(in_f, ceiling_in_f),
            random_of_ceiling=_ratio(random_overlap, ceiling),
            change=change,
            change_ratio={k: _ratio(change[k], random_change[k]) for k in COMMUNITY_SIZES},
            change_ratio_average=_ratio(average, random_average),
            retention=window_retention(
                index,
                {str(i): w for i, w in enumerate(windows)},
                yardstick=yardstick,
                correlation=correlation,
            ),
            heterogeneous_displaced=int((displaced(v, full, between) & flagged).sum()),
            cosine_displaced=float(displaced(unit, unit_full, unit_between).mean()),
            cosine_of_ceiling=_ratio(
                neighbour_overlap(nearest(distance_matrix(unit, unit)), unit_near), ceiling_cosine
            ),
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
        ceiling=ceiling,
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
            (o.hours_per_1000, o.displaced_share) != (r.hours_per_1000, r.displaced_share)
            and o.hours_per_1000 <= r.hours_per_1000
            and o.displaced_share <= r.displaced_share
            for o in pool
        )
    ]


# --------------------------------------------------------------------------- #
# text. ASCII only: it is piped to files on Windows


def _pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def _verdict(ok: bool) -> str:
    return "pass" if ok else "FAIL"


def format_window_report(report: WindowReport) -> str:
    by_name = {r.name: r for r in report.results}
    n = report.tracks
    out = [
        "section probe -- window decision, offline part (aggregates only)",
        f"  tracks: {n} -- {sample_label(n)}; left out as too short: {report.skipped}",
        f"  block split-half ceiling, kNN overlap@{KNN_K}: {report.ceiling:.3f} "
        f"(cosine {report.ceiling_cosine:.3f})",
        f"  full track: {report.full_hours_per_1000:.1f} replay hours per 1,000 tracks",
        "",
        "criteria 1-3 (AD.. = adaptive; hours per 1,000 tracks)",
    ]
    sizes = sorted(report.results[0].curve)
    for r in report.results:
        d = r.displaced_share
        rise, limit = rise_per_doubling(r.curve), displaced_limit(r.curve)
        if limit is not None:
            one = f"{_verdict(d <= limit)} at {_pct(limit)}"
        elif d <= DISPLACED_MAX_STEEP:
            one = "pass"
        elif d <= DISPLACED_MAX:
            one = "pass at 5 %, FAIL at 2.5 %"
        else:
            one = "FAIL"
        k = COMMUNITY_SIZES[0]
        out += [
            f"  {r.name}: {r.hours_per_1000:.1f} h ({r.hours_without_seek:.1f} h without seek)",
            f"    1 displaced: {_pct(d)} -- {one}; "
            + ", ".join(f"N={s}: {_pct(r.curve[s])}" for s in sizes)
            + ("" if rise is None else f"; {100 * rise:+.1f} pp per doubling of N")
            + f"; random subset {_pct(r.random_displaced)}; cosine {_pct(r.cosine_displaced)}",
            f"    2 kNN overlap: {r.overlap:.3f} = {r.of_ceiling:.2f} of the ceiling -- "
            f"{_verdict(r.of_ceiling >= KNN_MIN_OF_CEILING)}; among F vectors "
            f"{r.of_ceiling_in_f:.2f}; random subset {r.random_of_ceiling:.2f}; "
            f"cosine {r.cosine_of_ceiling:.2f}",
            f"    3 community change, K = N/{k}: {_pct(r.change[k])} = {r.change_ratio[k]:.2f} x "
            f"random -- {_verdict(r.change_ratio[k] <= COMMUNITY_MAX_RATIO)}; "
            + ", ".join(
                f"N/{s}: {_pct(r.change[s])} = {r.change_ratio[s]:.2f} x"
                for s in COMMUNITY_SIZES[1:]
            )
            + f"; average linkage {r.change_ratio_average:.2f} x",
            f"    4 retention, only if H3 holds: {r.retention.kept} of {r.retention.flagged} "
            f"heterogeneous tracks -- {_verdict(r.retention.passes)} "
            f"(needs {RETENTION_MIN_SHARE:.0%})",
        ]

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
        ratio = (a + 1) / (c3 + 1)
        ok = h3_displacement(a, c3)
        default = " (default reading)" if name == "A120" else ""
        out.append(f"    {name}: {a} displaced, ratio {ratio:.2f} -- {_verdict(ok)}{default}")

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
    base = Reading()
    readings = [
        ("default reading", base),
        ("criterion 1 at 2.5 %", replace(base, displaced_max=DISPLACED_MAX_STEEP)),
        ("criterion 2 among F vectors", replace(base, neighbours_in_f=True)),
        ("criterion 3 by average linkage", replace(base, average_linkage=True)),
        ("adaptive stop at 5 %", replace(base, adaptive="AD05")),
        ("adaptive stop at 20 %", replace(base, adaptive="AD20")),
        ("cost without seek", replace(base, seek=False)),
    ]
    out.append(f"  {'':32}{'H3 not shown':>16}{'H3 holds':>16}")
    for label, reading in readings:
        without = winner(report.results, reading)
        holds = winner(report.results, replace(reading, h3=True))
        out.append(f"  {label:32}{without:>16}{holds:>16}")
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
