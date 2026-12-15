"""Section probe (#312): the heterogeneity index (CONTEXT.md, *Track heterogeneity*).

Patches here stand for one track's patch embeddings on the hop-128 tiling: 5
patches make a ~10 s block, 2 blocks a ~20 s segment. The permutation test runs
on the split-point statistic, max over cuts k of sqrt(k(n-k)/n) * ||mean(blocks
before k) - mean(blocks after k)||; the radius test on the largest segment-mean
distance. The p-value oracles below were worked out by enumerating every block
order with exact fractions, independent of the module.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from music_intel_mcp.section_probe import (
    benjamini_hochberg,
    block_permutation_test,
    heterogeneity_index,
    heterogeneity_statistic,
    median_knn_radius,
    split_point_statistic,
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


def test_the_split_point_statistic_is_the_largest_weighted_difference_across_a_cut():
    # Blocks 0, 0, 3, 3 (one dimension). Cut after 2: sqrt(2*2/4) * |0 - 3| = 3.
    # Cuts after 1 and 3: sqrt(3/4) * 2 = 1.73. A 9-patch tail of 100s does not
    # fill a segment and is left out.
    middle = np.repeat([[0.0], [0.0], [3.0], [3.0]], 5, axis=0)
    assert split_point_statistic(np.vstack([middle, np.full((9, 1), 100.0)])) == pytest.approx(3.0)
    # Blocks 0, 0, 0, 4: the last cut wins, sqrt(3*1/4) * 4 = 2*sqrt(3); the
    # middle cut gives 2 and the first 4/3 * sqrt(3/4).
    last = np.repeat([[0.0], [0.0], [0.0], [4.0]], 5, axis=0)
    assert split_point_statistic(last) == pytest.approx(2 * np.sqrt(3))


def test_a_track_shorter_than_two_segments_has_no_index():
    assert heterogeneity_statistic(np.zeros((19, 4))) is None
    assert split_point_statistic(np.zeros((19, 4))) is None
    assert block_permutation_test(np.zeros((19, 4))) is None
    assert heterogeneity_statistic(np.zeros((20, 4))) == 0.0


def test_the_null_permutes_blocks_not_patches():
    # Blocks a a b b (a = 0, b = 1): the observed split after block 2 gives
    # sqrt(2*2/4) * 1 = 1. Of the 6 distinct block orders, a a b b and b b a a
    # reach 1; the other 4 peak at sqrt(3/4) * 2/3 = 0.577. So P(null >= 1) is
    # 1/3. Shuffling single patches would almost never keep ten 0s on one side
    # of a cut, so its p-value would be far smaller.
    patches = np.array([[0.0]] * 10 + [[1.0]] * 10)

    test = block_permutation_test(patches, n_permutations=6000, rng=np.random.default_rng(3))

    assert test.statistic == pytest.approx(1.0)
    assert test.segment_distance == pytest.approx(1.0)
    assert test.p_value == pytest.approx(1 / 3, abs=0.02)
    assert test.null_p95 == pytest.approx(1.0)


def test_the_p_value_and_null_percentile_follow_the_block_order_distribution():
    # Eight blocks valued 0..7, in order: the best cut is after block 4,
    # sqrt(4*4/8) * (5.5 - 1.5) = 4*sqrt(2). Over all 8! block orders it is
    # reached by the 2 * 4! * 4! orders with 0..3 on one side (1/35 of them) and
    # the next value, sqrt(30), covers the following 5.5 %. So p is ~0.0286 and
    # the null's 95th percentile is sqrt(30), below the null's maximum.
    # The segment-mean distance is (6 7) - (0 1) = 6.
    patches = np.repeat(np.arange(8, dtype=float), 5).reshape(-1, 1)

    test = block_permutation_test(patches, n_permutations=6000, rng=np.random.default_rng(5))

    assert test.statistic == pytest.approx(4 * np.sqrt(2))
    assert test.segment_distance == pytest.approx(6.0)
    assert test.p_value == pytest.approx(1 / 35, abs=0.01)
    assert test.null_p95 == pytest.approx(np.sqrt(30))


def test_reorders_that_tie_the_observed_value_exactly_count_as_reaching_it():
    # Uneven blocks v_i = i/3 + i^2/7, in order. In exact fractions the best
    # cut is after block 3 or 5 and 1/28 of all orders reach it (only the
    # within-side order differs). In floats some of those ties come out an ulp
    # low, and counting them as below the observed value would halve p.
    values = [float(Fraction(i, 3) + Fraction(i * i, 7)) for i in range(8)]
    patches = np.repeat(np.array(values), 5).reshape(-1, 1)

    test = block_permutation_test(patches, n_permutations=6000, rng=np.random.default_rng(11))

    assert test.p_value == pytest.approx(1 / 28, abs=0.008)


def test_two_unrelated_halves_are_flagged_and_a_stationary_track_is_not():
    # #312 acceptance criterion. Halves: six blocks at a, then six at b, |a - b|
    # = 1. Only the 2 of the C(12, 6) = 924 arrangements that keep each half on
    # one side reach the observed sqrt(3), so p is ~1/462. Stationary: patch
    # noise around one mean; its segment means still differ by more than the
    # radius, so only the block null keeps it unflagged.
    halves = np.vstack([np.zeros((30, 2)), np.tile([[0.6, 0.8]], (30, 1))])
    stationary = np.random.default_rng(1).normal(size=(60, 2))
    tracks = {"halves": halves, "stationary": stationary}

    result = heterogeneity_index(tracks, knn_radius=0.5, n_permutations=2000)

    assert result["halves"].statistic == pytest.approx(np.sqrt(3))
    assert result["halves"].p_value == pytest.approx(1 / 462, abs=0.002)
    assert result["halves"].flagged is True
    assert result["stationary"].exceeds_radius is True
    assert result["stationary"].significant is False
    assert result["stationary"].flagged is False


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
    # A ramp over 40 blocks: no reorder puts all the low blocks before the cut
    # as the observed order does. Its segment-mean distance is 38.5 - 0.5 = 38.
    ramp = np.repeat(np.arange(40, dtype=float), 5).reshape(-1, 1)
    tracks = {"ramp": ramp, "flat": np.zeros((200, 1)), "short": np.zeros((19, 1))}

    near = heterogeneity_index(tracks, knn_radius=10.0, n_permutations=999)
    far = heterogeneity_index(tracks, knn_radius=50.0, n_permutations=999)

    assert near["short"] is None
    assert near["ramp"].segment_distance == pytest.approx(38.0)
    assert near["ramp"].significant is True
    assert near["ramp"].flagged is True
    assert far["ramp"].significant is True
    assert far["ramp"].exceeds_radius is False
    assert far["ramp"].flagged is False
    assert near["flat"].significant is False
    assert near["flat"].flagged is False
