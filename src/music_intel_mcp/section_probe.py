"""Section probe (#312): the measurement that decides the replay capture window.

The design is fixed in ``docs/domain/multi-user-pilot.md`` § *Window gate —
decided by the section probe*. This module holds the parts that need no stage
to exist yet: where the probe's data live (so ``purge`` can guard them) and the
**heterogeneity index** (``CONTEXT.md`` → *Track heterogeneity*), which H3 and
criterion 4 of the decision rule run on.

The heterogeneity index works on one track's patch embeddings on the
non-overlapping hop-128 tiling, one row per patch, ~2 s each:

- patches are grouped into **blocks** of 5 (~10 s) and blocks into
  **segments** of 2 (~20 s);
- the test statistic is the **largest split-point difference** over the
  blocks: max over cuts k of sqrt(k(n-k)/n) * ||mean(blocks before k) -
  mean(blocks after k)||;
- its null distribution permutes the *blocks* (not single patches) 2,000
  times: a block keeps the similarity of neighbouring patches that every
  track has, while a patch shuffle would break it and flag almost everything;
- the per-track p-values are corrected with Benjamini–Hochberg across tracks
  at q = 0.05, and a track is flagged only when it is significant *and* the
  largest Euclidean distance between two of its segment means exceeds the
  median 10-nearest-neighbour radius between tracks, so its pieces differ as
  much as different tracks do.

Why the split-point statistic and not the largest segment-mean distance (the
first definition, PR #321): under the block null the largest segment-mean
distance does not detect a track made of two unrelated halves, the case #312's
acceptance criterion names. In almost every random block order some segment is
still pure first half and another pure second half, so the null reaches the
observed distance almost always. A random reorder rarely keeps all of one half
on one side of a cut, so the split-point statistic does. The segment-mean
distance stays as the radius test: it is a distance between pieces of the
track, which the split-point value, scaled by sqrt(k(n-k)/n), is not.

Distances are Euclidean on raw vectors, the metric production HDBSCAN uses.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .store import UserStore

SECTION_PROBE_DIRNAME = "section_probe"

BLOCK_PATCHES = 5
"""Patches per block on the hop-128 tiling, ~10 s (domain doc: "alternating
blocks of about 10 s (5 patches)")."""

SEGMENT_BLOCKS = 2
"""Blocks per segment: a segment is ~20 s (CONTEXT.md, *Track heterogeneity*)."""

HETEROGENEITY_PERMUTATIONS = 2000
HETEROGENEITY_Q = 0.05
HETEROGENEITY_KNN_K = 10

_PERMUTATION_BATCH = 200


def section_probe_dir(store: UserStore) -> Path:
    """``<data_root>/section_probe/``: everything the probe keeps (patch
    embeddings, journals). ``purge`` treats it as capture data."""
    return store.root / SECTION_PROBE_DIRNAME


def _block_means(patches: np.ndarray) -> np.ndarray | None:
    """Means of the blocks that fill whole segments, in track order, or None
    when the patches make fewer than two segments (one segment has no pair to
    compare, so a window that short cannot carry the index).

    Trailing patches that do not fill a segment are left out, of the observed
    statistic and of its permutations alike."""
    rows = np.asarray(patches, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError(f"patches must be a 2-D array (patches x dims), got shape {rows.shape}")
    n_segments = rows.shape[0] // (BLOCK_PATCHES * SEGMENT_BLOCKS)
    if n_segments < 2:
        return None
    n_blocks = n_segments * SEGMENT_BLOCKS
    used = rows[: n_blocks * BLOCK_PATCHES]
    return used.reshape(n_blocks, BLOCK_PATCHES, rows.shape[1]).mean(axis=1)


def _max_segment_distance(block_means: np.ndarray) -> np.ndarray:
    """Largest Euclidean distance between segment means, for a stack of block
    orderings: ``block_means`` is ``(..., n_blocks, dims)``, the result ``(...)``."""
    *lead, n_blocks, dims = block_means.shape
    segments = block_means.reshape(*lead, n_blocks // SEGMENT_BLOCKS, SEGMENT_BLOCKS, dims)
    segments = segments.mean(axis=-2)
    diff = segments[..., :, None, :] - segments[..., None, :, :]
    return np.sqrt((diff**2).sum(axis=-1)).max(axis=(-2, -1))


def _max_split_point_difference(block_means: np.ndarray) -> np.ndarray:
    """Largest split-point difference, for a stack of block orderings:
    max over cuts k = 1..n-1 of sqrt(k(n-k)/n) * ||mean(first k blocks) -
    mean(last n-k blocks)||. ``block_means`` is ``(..., n_blocks, dims)``, the
    result ``(...)``."""
    n = block_means.shape[-2]
    k = np.arange(1, n, dtype=np.float64)
    prefix = np.cumsum(block_means, axis=-2)[..., :-1, :]
    total = block_means.sum(axis=-2, keepdims=True)
    before = prefix / k[:, None]
    after = (total - prefix) / (n - k)[:, None]
    weight = np.sqrt(k * (n - k) / n)
    return (weight * np.sqrt(((before - after) ** 2).sum(axis=-1))).max(axis=-1)


def heterogeneity_statistic(patches: np.ndarray) -> float | None:
    """The largest distance between two ~20 s segment means of one track, or
    None when the patches make fewer than two segments. The radius test
    compares it with the median kNN radius; the permutation test runs on
    :func:`split_point_statistic`."""
    blocks = _block_means(patches)
    if blocks is None:
        return None
    return float(_max_segment_distance(blocks))


def split_point_statistic(patches: np.ndarray) -> float | None:
    """The largest split-point difference over one track's ~10 s blocks, or
    None when the patches make fewer than two segments."""
    blocks = _block_means(patches)
    if blocks is None:
        return None
    return float(_max_split_point_difference(blocks))


@dataclass(frozen=True)
class BlockPermutationTest:
    """``statistic`` is the split-point difference; ``segment_distance`` the
    largest segment-mean distance, for the radius test."""

    statistic: float
    p_value: float
    null_p95: float
    segment_distance: float


def block_permutation_test(
    patches: np.ndarray,
    *,
    n_permutations: int = HETEROGENEITY_PERMUTATIONS,
    rng: np.random.Generator | None = None,
) -> BlockPermutationTest | None:
    """The split-point statistic against its block-permutation null.

    ``p_value`` is ``(1 + #{null >= observed}) / (1 + n_permutations)``, so it
    is never 0 and the observed ordering counts as one of the draws.
    ``null_p95`` is the null's 95th percentile, printed in the report. None
    when the patches make fewer than two segments."""
    blocks = _block_means(patches)
    if blocks is None:
        return None
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")
    rng = rng if rng is not None else np.random.default_rng(0)
    observed = float(_max_split_point_difference(blocks))
    null = np.empty(n_permutations)
    for start in range(0, n_permutations, _PERMUTATION_BATCH):
        size = min(_PERMUTATION_BATCH, n_permutations - start)
        order = rng.permuted(np.tile(np.arange(blocks.shape[0]), (size, 1)), axis=1)
        null[start : start + size] = _max_split_point_difference(blocks[order])
    # Float tolerance: a reorder that ties the observed value in exact
    # arithmetic (the same blocks on each side of the cut, in another order)
    # can come out an ulp below it from the summation order.
    exceed = int((null >= observed * (1 - 1e-12)).sum())
    return BlockPermutationTest(
        statistic=observed,
        p_value=(1 + exceed) / (1 + n_permutations),
        null_p95=float(np.percentile(null, 95)),
        segment_distance=float(_max_segment_distance(blocks)),
    )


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


def median_knn_radius(track_means: np.ndarray, *, k: int = HETEROGENEITY_KNN_K) -> float:
    """Median, over tracks, of the Euclidean distance from a track's mean to its
    ``k``-th nearest other track. Needs more than ``k`` tracks."""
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
    """One track's index. ``flagged`` is the verdict H3 and criterion 4 use.
    ``statistic``, ``p_value`` and ``null_p95`` belong to the split-point
    permutation test; ``segment_distance`` is what the radius test compares."""

    statistic: float
    p_value: float
    null_p95: float
    segment_distance: float
    significant: bool
    exceeds_radius: bool

    @property
    def flagged(self) -> bool:
        return self.significant and self.exceeds_radius


def heterogeneity_index(
    tracks: Mapping[str, np.ndarray],
    *,
    knn_radius: float,
    n_permutations: int = HETEROGENEITY_PERMUTATIONS,
    q: float = HETEROGENEITY_Q,
    seed: int = 0,
) -> dict[str, HeterogeneityResult | None]:
    """The heterogeneity index for a set of tracks, each given as its patch
    matrix (hop-128 tiling). ``knn_radius`` is :func:`median_knn_radius` over
    the sample's full-track means.

    A track whose patches make fewer than two segments maps to None: it has no
    index, and under criterion 4 a window that short cannot pass. The
    Benjamini–Hochberg correction runs over the tracks that have one."""
    tests: dict[str, BlockPermutationTest] = {}
    results: dict[str, HeterogeneityResult | None] = {}
    for offset, track_id in enumerate(sorted(tracks)):
        test = block_permutation_test(
            tracks[track_id],
            n_permutations=n_permutations,
            rng=np.random.default_rng([seed, offset]),
        )
        if test is None:
            results[track_id] = None
        else:
            tests[track_id] = test
    discoveries = benjamini_hochberg({k: t.p_value for k, t in tests.items()}, q=q)
    for track_id, test in tests.items():
        results[track_id] = HeterogeneityResult(
            statistic=test.statistic,
            p_value=test.p_value,
            null_p95=test.null_p95,
            segment_distance=test.segment_distance,
            significant=track_id in discoveries,
            exceeds_radius=test.segment_distance > knn_radius,
        )
    return results
