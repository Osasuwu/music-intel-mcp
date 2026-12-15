"""Section probe (#312): the heterogeneity index (CONTEXT.md, *Track heterogeneity*).

Patches here stand for one track's patch embeddings on the hop-128 tiling: 5
patches make a ~10 s block, 2 blocks a ~20 s segment.
"""

from __future__ import annotations

import numpy as np
import pytest

from music_intel_mcp.section_probe import (
    benjamini_hochberg,
    block_permutation_test,
    heterogeneity_index,
    heterogeneity_statistic,
    median_knn_radius,
)


def _segments(*values: tuple[float, ...]) -> np.ndarray:
    """One 10-patch segment per value, every patch of it equal to that value."""
    return np.array([v for v in values for _ in range(10)], dtype=float)


def test_the_statistic_is_the_largest_distance_between_two_segment_means():
    patches = _segments((0.0, 0.0), (3.0, 4.0), (0.0, 1.0))

    assert heterogeneity_statistic(patches) == pytest.approx(5.0)


def test_patches_that_do_not_fill_a_segment_are_left_out():
    tail = np.full((9, 2), 100.0)  # 9 patches: not a whole 10-patch segment
    patches = np.vstack([_segments((0.0, 0.0), (3.0, 4.0)), tail])

    assert heterogeneity_statistic(patches) == pytest.approx(5.0)


def test_a_track_shorter_than_two_segments_has_no_index():
    assert heterogeneity_statistic(np.zeros((19, 4))) is None
    assert block_permutation_test(np.zeros((19, 4))) is None
    assert heterogeneity_statistic(np.zeros((20, 4))) == 0.0


def test_the_null_permutes_blocks_not_patches():
    # Blocks a a b b (a = 0, b = 1): the observed segments are (a a) and (b b),
    # distance 1. Of the 24 block orders, 8 pair a with a and b with b (distance
    # 1); the other 16 give two (a b) segments (distance 0). So P(null >= 1) is
    # 1/3. Shuffling single patches would mostly give small non-zero distances.
    patches = np.array([[0.0]] * 10 + [[1.0]] * 10)

    test = block_permutation_test(patches, n_permutations=6000, rng=np.random.default_rng(3))

    assert test.statistic == pytest.approx(1.0)
    assert test.p_value == pytest.approx(1 / 3, abs=0.02)
    assert test.null_p95 == pytest.approx(1.0)


def test_the_p_value_and_null_percentile_follow_the_block_order_distribution():
    # Eight blocks valued 0..7, in order: the observed segments are (0 1) (2 3)
    # (4 5) (6 7), distance 6.5 - 0.5 = 6. Over all 8! block orders the
    # distance is 6 in 2.86 % of them (3 of the 105 pairings) and 5.5 in the
    # next 5.71 %, worked out by enumeration. So p is ~0.0286 and the null's
    # 95th percentile is 5.5, below the null's maximum of 6.
    patches = np.repeat(np.arange(8, dtype=float), 5).reshape(-1, 1)

    test = block_permutation_test(patches, n_permutations=6000, rng=np.random.default_rng(5))

    assert test.statistic == pytest.approx(6.0)
    assert test.p_value == pytest.approx(3 / 105, abs=0.01)
    assert test.null_p95 == pytest.approx(5.5)


def test_the_observed_order_counts_as_one_permutation():
    # Every block equal: each permutation ties the observed 0, so every draw
    # counts as reaching it and p is exactly 1.
    test = block_permutation_test(np.ones((40, 3)), n_permutations=50)

    assert test.p_value == 1.0
    assert test.null_p95 == 0.0
    # A ramp's observed order beats its one random reorder, and p still does
    # not reach 0: (1 + 0) / (1 + 1).
    ramp = np.repeat(np.arange(40, dtype=float), 5).reshape(-1, 1)
    assert block_permutation_test(ramp, n_permutations=1).p_value == 0.5


def test_benjamini_hochberg_is_a_step_up_procedure():
    # m = 4, q = 0.05: rank thresholds 0.0125, 0.025, 0.0375, 0.05.
    assert benjamini_hochberg({"a": 0.01, "b": 0.02, "c": 0.03, "d": 0.5}) == {"a", "b", "c"}
    # m = 2: a (0.04) misses its own rank-1 threshold 0.025 but is kept because
    # b (0.045) passes rank 2's 0.05, and BH keeps every rank up to the last pass.
    assert benjamini_hochberg({"a": 0.04, "b": 0.045}) == {"a", "b"}
    assert benjamini_hochberg({"a": 0.2, "b": 0.3}) == set()


def test_the_knn_radius_is_the_median_distance_to_the_tenth_nearest_track():
    # Tracks at 0, 1, ..., 11 on a line. The 10th-nearest distances are
    # 10, 9, 8, 7, 6, 5, 5, 6, 7, 8, 9, 10, whose median is (7 + 8) / 2 = 7.5.
    means = np.arange(12, dtype=float).reshape(-1, 1)

    assert median_knn_radius(means) == pytest.approx(7.5)


def test_the_knn_radius_needs_more_tracks_than_neighbours():
    with pytest.raises(ValueError, match="more than 10"):
        median_knn_radius(np.arange(10, dtype=float).reshape(-1, 1))


def test_a_track_is_flagged_only_when_significant_and_beyond_the_radius():
    # A ramp over 40 blocks: the observed first and last segments are the
    # extremes, which a random block order almost never pairs up again.
    ramp = np.repeat(np.arange(40, dtype=float), 5).reshape(-1, 1)
    tracks = {"ramp": ramp, "flat": np.zeros((200, 1)), "short": np.zeros((19, 1))}

    near = heterogeneity_index(tracks, knn_radius=10.0, n_permutations=999)
    far = heterogeneity_index(tracks, knn_radius=50.0, n_permutations=999)

    assert near["short"] is None
    assert near["ramp"].statistic == pytest.approx(38.0)
    assert near["ramp"].significant is True
    assert near["ramp"].flagged is True
    assert far["ramp"].significant is True
    assert far["ramp"].exceeds_radius is False
    assert far["ramp"].flagged is False
    assert near["flat"].significant is False
    assert near["flat"].flagged is False
