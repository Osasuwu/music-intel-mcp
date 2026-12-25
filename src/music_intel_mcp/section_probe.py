"""Section probe (#312): the measurement that decides the replay capture window.

The design is fixed in ``docs/domain/multi-user-pilot.md`` § *Window gate —
decided by the section probe*. This module holds the parts that need no stage
to exist yet: where the probe's data live (so ``purge`` can guard them) and the
**heterogeneity index** (``GLOSSARY.md`` → *Track heterogeneity*), which H3 and
criterion 4 of the decision rule run on.

The index asks one question of a track: do two parts of it differ by more than
two random tracks of the library typically do? That distance, the **yardstick**,
is :func:`median_track_distance`. The index is the **section-gap test**, on the
track's patch embeddings on the non-overlapping hop-128 tiling, one row per
patch, ~2 s each:

- patches are averaged into **blocks** of 5 (~10 s); a **section** is at least
  2 blocks (~20 s);
- the track is cut into sections: least scatter inside the sections plus a
  penalty per section, solved exactly by dynamic programming;
- the squared distance between two section means is corrected for the noise in
  them, which would otherwise make every distance too large. The noise allows
  for neighbouring blocks being alike, by one **block correlation** estimated
  over the whole sample: a single track of ~22 blocks is too short for its own;
- the p-value is for "the gap is at most the yardstick", twice: between single
  sections (this sees a slow build) and between groups of sections closer than
  the yardstick (this sees sections that come back, and pools their repeats);
- Benjamini-Hochberg at q = 0.05 runs across tracks, on the full track only. A
  window is judged by the size of its corrected gap (:func:`window_retention`).

It replaced a block-permutation test of the largest split-point difference
(#323) on 2026-12-22, before any index was run on real tracks. That test
missed sections that come back, fired on autocorrelated tracks without
sections, and could not reach significance on a window of 60 s or less whatever
the data. Measurements: PR #334. The first yardstick was the median
10-nearest-neighbour radius; the first pass over the stored tracks flagged 26 %
of them with it (``scripts/section_threshold_benchmark.py``).

Distances are Euclidean on raw vectors, the metric production HDBSCAN uses.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .store import UserStore

SECTION_PROBE_DIRNAME = "section_probe"

BLOCK_PATCHES = 5
"""Patches per block on the hop-128 tiling, ~10 s (domain doc: "alternating
blocks of about 10 s (5 patches)")."""

SEGMENT_BLOCKS = 2
"""Blocks per segment: a segment is ~20 s (GLOSSARY.md, *Track heterogeneity*).
It is also the shortest section."""

SECTION_PENALTY = 2.0
"""What one more section costs, in units of the noise of one block. Frozen
before the benchmark run of PR #334."""

HETEROGENEITY_Q = 0.05
HETEROGENEITY_KNN_K = 10

H3_MIN_TRACKS_PER_1300 = 10
H3_MIN_TRACKS = 3
"""H3 needs this many heterogeneous tracks in the random sample (owner,
2026-12-22): 10 per 1,300.
The floor is the 3 tracks that H3's displacement count needs in any sample."""

RETENTION_MIN_SHARE = 0.80
"""Criterion 4 of the decision rule."""

_CORRELATION_GRID = tuple(round(0.05 * i, 2) for i in range(19))  # 0 .. 0.90
_CORRELATION_ROUNDS = 4


def section_probe_dir(store: UserStore) -> Path:
    """``<data_root>/section_probe/``: everything the probe keeps (patch
    embeddings, journals). ``purge`` treats it as capture data."""
    return store.root / SECTION_PROBE_DIRNAME


def _block_means(patches: np.ndarray) -> np.ndarray | None:
    """Means of the blocks that fill whole segments, in track order, or None
    when the patches make fewer than two segments (one segment has no pair to
    compare, so a window that short cannot carry the index).

    Trailing patches that do not fill a segment are left out."""
    rows = np.asarray(patches, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError(f"patches must be a 2-D array (patches x dims), got shape {rows.shape}")
    if not np.isfinite(rows).all():
        # One NaN would turn the sample's block correlation, and with it every
        # other track's index, into "uniform" without an error.
        raise ValueError("patches must be finite")
    n_segments = rows.shape[0] // (BLOCK_PATCHES * SEGMENT_BLOCKS)
    if n_segments < 2:
        return None
    n_blocks = n_segments * SEGMENT_BLOCKS
    used = rows[: n_blocks * BLOCK_PATCHES]
    return used.reshape(n_blocks, BLOCK_PATCHES, rows.shape[1]).mean(axis=1)


def _cut_sections(blocks: np.ndarray, correlation: float) -> tuple[int, ...]:
    """Section edges in blocks, 0 and the block count included.

    The noise of one block is half the median squared difference of neighbours,
    which a few section boundaries barely move, scaled up for neighbours being
    alike."""
    n = len(blocks)
    centred = blocks - blocks.mean(axis=0)
    gram = centred @ centred.T
    total = np.zeros((n + 1, n + 1))
    total[1:, 1:] = gram.cumsum(axis=0).cumsum(axis=1)
    energy = np.concatenate([[0.0], np.diag(gram).cumsum()])
    noise = float(np.median((np.diff(blocks, axis=0) ** 2).sum(axis=1))) / 2 / (1 - correlation)

    best = [-SECTION_PENALTY * noise] + [math.inf] * n
    back = [0] * (n + 1)
    for end in range(SEGMENT_BLOCKS, n + 1):
        for start in range(end - SEGMENT_BLOCKS + 1):
            inner = total[end, end] - 2 * total[start, end] + total[start, start]
            scatter = energy[end] - energy[start] - inner / (end - start)
            cost = best[start] + scatter + SECTION_PENALTY * noise
            if cost < best[end]:
                best[end], back[end] = cost, start
    edges = [n]
    while edges[-1] > 0:
        edges.append(back[edges[-1]])
    return tuple(reversed(edges))


@cache
def _section_noise_terms(length: int, correlation: float) -> tuple[float, float, float]:
    """For a section of ``length`` blocks whose noise correlates as
    correlation^lag, per unit of block variance: the expected residual sum of
    squares, the expected sum of products of neighbouring residuals, and the
    variance of the section mean."""
    lag = np.abs(np.subtract.outer(np.arange(length), np.arange(length)))
    noise = np.power(float(correlation), lag)
    centre = np.eye(length) - 1 / length
    residual = centre @ noise @ centre
    return (
        float(np.trace(residual)),
        float(np.trace(residual, offset=1)),
        float(noise.sum() / length**2),
    )


def _section_residuals(
    blocks: np.ndarray, edges: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Section means, each block minus its section's mean, section lengths."""
    lengths = [b - a for a, b in pairwise(edges)]
    means = np.stack([blocks[a:b].mean(axis=0) for a, b in pairwise(edges)])
    return means, blocks - np.repeat(means, lengths, axis=0), lengths


def block_correlation(tracks: Iterable[np.ndarray]) -> float:
    """How alike neighbouring blocks are inside a section: the median over the
    sample's tracks, 0 to 0.90. Three kinds of track say nothing about it:
    shorter than two segments, without variation inside the sections, and cut
    into sections of 2 blocks only (their residuals are +x and -x whatever the
    correlation). With no other track the answer is 0."""
    blocks = [b for b in map(_block_means, tracks) if b is not None]
    correlation = 0.0
    for _ in range(_CORRELATION_ROUNDS):
        estimates = []
        for b in blocks:
            edges = _cut_sections(b, correlation)
            _, residuals, lengths = _section_residuals(b, edges)
            energy = float((residuals**2).sum())
            if max(lengths) < 3 or energy <= 1e-12 * float((b**2).sum()):
                continue
            products = (residuals[1:] * residuals[:-1]).sum(axis=1)
            products[[e - 1 for e in edges[1:-1]]] = 0  # across a boundary
            expected = []
            for candidate in _CORRELATION_GRID:
                terms = [_section_noise_terms(k, candidate) for k in lengths]
                expected.append(sum(x[1] for x in terms) / sum(x[0] for x in terms))
            estimates.append(np.interp(products.sum() / energy, expected, _CORRELATION_GRID))
        if not estimates:
            return 0.0
        correlation = float(np.median(estimates))
    return correlation


@dataclass(frozen=True)
class SectionGapTest:
    """``p_value`` is for "no two parts differ by more than the yardstick".
    ``gap`` is the largest noise-corrected distance between two sections (0 when
    there is one section or no gap beyond the noise). ``edges`` are the section
    boundaries in blocks of ~10 s, first and last included."""

    p_value: float
    gap: float
    edges: tuple[int, ...]


@dataclass
class _Part:
    """A section, or a group of sections: its mean, the variance of that mean
    per unit of block variance, its length in blocks."""

    mean: np.ndarray
    variance: float
    length: int


def section_gap_test(
    patches: np.ndarray, *, yardstick: float, correlation: float
) -> SectionGapTest | None:
    """The section-gap test of one track or window, or None when the patches
    make fewer than two segments. ``correlation`` is :func:`block_correlation`
    over the sample's full tracks."""
    blocks = _block_means(patches)
    if blocks is None:
        return None
    edges = _cut_sections(blocks, correlation)
    if len(edges) == 2:
        return SectionGapTest(p_value=1.0, gap=0.0, edges=edges)
    means, residuals, lengths = _section_residuals(blocks, edges)
    terms = [_section_noise_terms(k, correlation) for k in lengths]
    freedom = sum(x[0] for x in terms)
    gram = residuals @ residuals.T
    noise = float(np.trace(gram)) / freedom
    noise_sq = float((gram**2).sum()) / freedom**2

    def gap_sq(a: _Part, b: _Part) -> float:
        return float(((a.mean - b.mean) ** 2).sum()) - noise * (a.variance + b.variance)

    def smallest_p(parts: list[_Part]) -> float:
        """Over pairs of parts, with a Bonferroni factor for their number."""
        pairs = list(combinations(parts, 2))
        p = 1.0
        for a, b in pairs:
            excess = gap_sq(a, b) - yardstick**2
            if excess <= 0:
                continue
            spread = a.variance + b.variance
            diff = a.mean - b.mean
            along = float(((residuals @ diff) ** 2).sum()) / freedom / float(diff @ diff)
            error = math.sqrt(4 * yardstick**2 * along * spread + 2 * noise_sq * spread**2)
            p = min(p, len(pairs) * float(norm.sf(excess / error)) if error > 0 else 0.0)
        return p

    parts = [_Part(m, x[2], k) for m, x, k in zip(means, terms, lengths, strict=True)]
    gap = math.sqrt(max(0.0, *(gap_sq(a, b) for a, b in combinations(parts, 2))))
    p_sections = smallest_p(parts)
    while len(parts) > 1:
        a, b = min(combinations(parts, 2), key=lambda pair: gap_sq(*pair))
        if gap_sq(a, b) > yardstick**2:
            break
        length = a.length + b.length
        a.mean = (a.length * a.mean + b.length * b.mean) / length
        a.variance = (a.length**2 * a.variance + b.length**2 * b.variance) / length**2
        a.length = length
        parts = [part for part in parts if part is not b]
    p_groups = smallest_p(parts)
    return SectionGapTest(p_value=min(1.0, 2 * min(p_sections, p_groups)), gap=gap, edges=edges)


def benjamini_hochberg(p_values: Mapping[str, float], *, q: float = HETEROGENEITY_Q) -> set[str]:
    """Keys whose p-values are discoveries under the Benjamini–Hochberg step-up
    procedure at false-discovery rate ``q``."""
    if not p_values:
        return set()
    keys = sorted(p_values, key=lambda k: p_values[k])
    m = len(keys)
    cutoff = 0
    for rank, key in enumerate(keys, start=1):
        if p_values[key] <= q * rank / m:
            cutoff = rank
    return set(keys[:cutoff])


def median_track_distance(track_means: np.ndarray) -> float:
    """The index's yardstick: the median Euclidean distance between two tracks'
    means, over all pairs. Unlike a nearest-neighbour radius it does not shrink
    as the sample grows."""
    means = np.asarray(track_means, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] < 2:
        raise ValueError("need at least 2 track means")
    sq = (means**2).sum(axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * means @ means.T, 0.0))
    return float(np.median(dist[np.triu_indices(len(means), 1)]))


def median_knn_radius(track_means: np.ndarray, *, k: int = HETEROGENEITY_KNN_K) -> float:
    """Median, over tracks, of the Euclidean distance from a track's mean to its
    ``k``-th nearest other track. Needs more than ``k`` tracks. Reported beside
    the yardstick; the index does not use it."""
    means = np.asarray(track_means, dtype=np.float64)
    if means.ndim != 2 or means.shape[0] <= k:
        raise ValueError(
            f"need more than {k} track means, got {means.shape[0] if means.ndim == 2 else 0}"
        )
    sq = (means**2).sum(axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * means @ means.T, 0.0))
    np.fill_diagonal(dist, np.inf)
    kth = np.sort(dist, axis=1)[:, k - 1]
    return float(np.median(kth))


@dataclass(frozen=True)
class HeterogeneityResult:
    """One full track's index. ``flagged`` is the verdict H3 uses and the set
    criterion 4 starts from; ``p_value``, ``gap`` and ``edges`` are the
    evidence for it (:class:`SectionGapTest`)."""

    p_value: float
    gap: float
    edges: tuple[int, ...]
    flagged: bool


def heterogeneity_index(
    tracks: Mapping[str, np.ndarray],
    *,
    yardstick: float,
    correlation: float,
    q: float = HETEROGENEITY_Q,
) -> dict[str, HeterogeneityResult | None]:
    """The heterogeneity index for a set of full tracks, each given as its patch
    matrix (hop-128 tiling). ``yardstick`` is :func:`median_track_distance` over
    the sample's full-track means, ``correlation`` is :func:`block_correlation`
    over the sample.

    A track whose patches make fewer than two segments maps to None, and the
    Benjamini-Hochberg correction runs over the tracks that have an index.

    The domain doc's order holds for every caller: the block correlation and the
    noise next to the yardstick are read before any flag is shown."""
    tests = {
        track_id: section_gap_test(patches, yardstick=yardstick, correlation=correlation)
        for track_id, patches in tracks.items()
    }
    discoveries = benjamini_hochberg({k: t.p_value for k, t in tests.items() if t is not None}, q=q)
    return {
        track_id: None
        if test is None
        else HeterogeneityResult(
            p_value=test.p_value,
            gap=test.gap,
            edges=test.edges,
            flagged=track_id in discoveries,
        )
        for track_id, test in tests.items()
    }


def h3_min_tracks(sample_size: int) -> int:
    """How many heterogeneous tracks H3 needs in a random sample of this size."""
    return max(H3_MIN_TRACKS, math.ceil(H3_MIN_TRACKS_PER_1300 * sample_size / 1300))


@dataclass(frozen=True)
class WindowRetention:
    """Criterion 4 for one window variant: of the ``flagged`` tracks, ``kept``
    still show the difference inside the window."""

    kept: int
    flagged: int

    @property
    def passes(self) -> bool:
        return self.flagged > 0 and self.kept / self.flagged >= RETENTION_MIN_SHARE


def window_retention(
    full: Mapping[str, HeterogeneityResult | None],
    windows: Mapping[str, np.ndarray],
    *,
    yardstick: float,
    correlation: float,
) -> WindowRetention:
    """How many tracks flagged on the full track a window keeps.

    ``windows`` holds each flagged track's patches inside the window. The window
    keeps a track when its own noise-corrected gap exceeds the yardstick: the size
    is asked and not the significance, because a short window lacks the data for
    significance even when it holds both parts. A window with fewer than two
    segments keeps nothing. ``correlation`` is the full tracks' one."""
    flagged = [track_id for track_id, result in full.items() if result and result.flagged]
    kept = 0
    for track_id in flagged:
        test = section_gap_test(windows[track_id], yardstick=yardstick, correlation=correlation)
        kept += test is not None and test.gap > yardstick
    return WindowRetention(kept=kept, flagged=len(flagged))
