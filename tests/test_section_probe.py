"""Section probe (#312): the heterogeneity index (GLOSSARY.md, *Track heterogeneity*).

Patches here stand for one track's patch embeddings on the hop-128 tiling: 5
patches make a ~10 s block, 2 blocks a ~20 s segment. The index is the
section-gap test. The p-value and gap oracles below were worked out by hand from
the formulas in the domain doc (the arithmetic is in the comments), with the
normal tail taken from ``math.erfc``.
"""

from __future__ import annotations

import numpy as np
import pytest

from music_intel_mcp.section_probe import (
    HeterogeneityResult,
    WindowRetention,
    benjamini_hochberg,
    block_correlation,
    h3_min_tracks,
    heterogeneity_index,
    median_knn_radius,
    median_track_distance,
    section_gap_test,
    window_retention,
)


def _blocks(*values: float) -> np.ndarray:
    """One block of 5 equal one-dimensional patches per value."""
    return np.repeat(np.array(values, dtype=float), 5).reshape(-1, 1)


def _track(labels: str, *, gap: float, rho: float, seed: int, patches: int = 15) -> np.ndarray:
    """A noisy track of one ~30 s section per letter, in 64 dimensions. A and B
    lie ``gap`` apart, the noise has length ~1 and correlates as rho from patch
    to patch."""
    rng = np.random.default_rng(seed)
    n = len(labels) * patches
    noise = rng.normal(size=(n, 64)) / 8
    for i in range(1, n):
        noise[i] = rho * noise[i - 1] + np.sqrt(1 - rho**2) * noise[i]
    noise[:, 0] += np.repeat([gap * (letter == "B") for letter in labels], patches)
    return noise


def test_the_gap_and_p_value_of_two_sections_follow_the_noise_correction():
    # Sections (9 11 9 11) and (19 21 19 21), means 10 apart, residuals +-1.
    # Block variance 8 / 6 degrees of freedom; each mean of 4 blocks has 1/4 of
    # it, so the squared gap is 100 - 4/3 * 1/2 = 99.33. Error for yardstick 9:
    # sqrt(4 * 81 * 4/3 * 1/2 + 2 * (4/3)^2 * 1/4) = 14.73. Upper tail of
    # (99.33 - 81) / 14.73 is 0.1066, doubled for the two tests.
    test = section_gap_test(_blocks(9, 11, 9, 11, 19, 21, 19, 21), yardstick=9.0, correlation=0.0)

    assert test.edges == (0, 4, 8)
    assert test.gap == pytest.approx(9.96661, abs=1e-5)
    assert test.p_value == pytest.approx(0.213181, abs=1e-6)


def test_correlated_blocks_make_the_section_means_less_certain():
    # The same track at correlation 0.5. The mean of 4 blocks now has
    # (4 + 2 (3/2 + 2/4 + 1/8)) / 16 = 0.515625 of the block variance, and the
    # residuals 2 (4 - 4 * 0.515625) = 3.875 degrees of freedom.
    test = section_gap_test(_blocks(9, 11, 9, 11, 19, 21, 19, 21), yardstick=9.0, correlation=0.5)

    assert test.edges == (0, 4, 8)
    assert test.gap == pytest.approx(9.89298, abs=1e-5)
    assert test.p_value == pytest.approx(0.523358, abs=1e-6)


def test_sections_that_come_back_are_pooled():
    # A B A B, 2 blocks each. Between single sections the error is so wide that
    # 6 pairs give p > 1. The two As are closer than the yardstick and so are the
    # two Bs, so they pool: means of 4 blocks, block variance 8/4 = 2, squared
    # gap 100 - 2 * 1/2 = 99, error sqrt(4 * 81 * 2 / 2 + 2 * 4 / 4) = 18.06.
    test = section_gap_test(_blocks(9, 11, 19, 21, 9, 11, 19, 21), yardstick=9.0, correlation=0.0)

    assert test.edges == (0, 2, 4, 6, 8)
    assert test.gap == pytest.approx(np.sqrt(98))
    assert test.p_value == pytest.approx(0.318800, abs=1e-6)


def test_the_error_bar_counts_noise_across_the_difference_only_in_its_second_term():
    # Sections 10 apart along the first axis, all noise along the other two.
    # Block variance 8 / 6, squared gap 100 - 4/3 * 1/2 = 99.33. No variance
    # along the difference, so the yardstick term is 0; each noise axis has 4 / 6,
    # squares summing to 32/36, error sqrt(2 * 32/36 * 1/4) = 0.6667. Upper tail
    # of (99.33 - 98.01) / 0.6667 = 1.985 is 0.023572, doubled.
    noise = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    blocks = np.array([(x, *n) for x in (0, 10) for n in noise], dtype=float)

    test = section_gap_test(np.repeat(blocks, 5, axis=0), yardstick=9.9, correlation=0.0)

    assert test.edges == (0, 4, 8)
    assert test.p_value == pytest.approx(0.047144, abs=1e-6)


def test_pooled_sections_count_by_their_length():
    # A B A B A in lengths 2 2 4 2 2: the As have means 10, 11 and 13, the Bs 30
    # and 30. Pooled, A is 11.25 over 8 blocks and B 30 over 4. Block variance
    # 12 / 7, squared gap 18.75^2 - 12/7 * 3/8 = 350.92, error for yardstick 18
    # sqrt(4 * 324 * 12/7 * 3/8 + 2 * (12/7 * 3/8)^2) = 28.88. Upper tail of
    # (350.92 - 324) / 28.88 is 0.17563, doubled.
    track = _blocks(9, 11, 29, 31, 10, 12, 10, 12, 29, 31, 12, 14)

    test = section_gap_test(track, yardstick=18.0, correlation=0.0)

    assert test.edges == (0, 2, 4, 8, 10, 12)
    assert test.p_value == pytest.approx(0.351250, abs=1e-6)


def test_a_section_is_cut_when_it_saves_more_than_two_noise_units():
    # The step runs along the first axis, the noise along the other two.
    # Squared neighbour differences are 4 2 4 (2 + s^2) 4 2 4, median 4, so the
    # noise unit is 2 and a section costs 4. Cutting 4 + 4 blocks whose means lie
    # s apart saves 8 * s^2 / 4 = 2 s^2: worth it from s = sqrt(2) = 1.414.
    noise = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    def edges(step: float) -> tuple[int, ...]:
        blocks = np.array([(x, *n) for x in (0, step) for n in noise], dtype=float)
        patches = np.repeat(blocks, 5, axis=0)
        return section_gap_test(patches, yardstick=1.0, correlation=0.0).edges

    assert edges(1.40) == (0, 8)
    assert edges(1.43) == (0, 4, 8)


def test_a_slow_build_is_judged_by_its_far_ends():
    # Sections at 0, 8 and 16 with yardstick 14: every neighbour is within
    # it, so all three pool into one group and that test has nothing to say.
    # The ends do differ: squared gap 256 - 2, error sqrt(4 * 196 * 2 + 8) =
    # 39.70, upper tail of (254 - 196) / 39.70 is 0.0720, times 3 pairs, times 2.
    test = section_gap_test(_blocks(-1, 1, 7, 9, 15, 17), yardstick=14.0, correlation=0.0)

    assert test.edges == (0, 2, 4, 6)
    assert test.gap == pytest.approx(np.sqrt(254))
    assert test.p_value == pytest.approx(0.432047, abs=1e-6)


def test_patches_that_do_not_fill_a_segment_are_left_out():
    whole = _blocks(9, 11, 9, 11, 19, 21, 19, 21)
    tail = np.full((9, 1), 500.0)  # 9 patches: not a whole 10-patch segment

    assert section_gap_test(np.vstack([whole, tail]), yardstick=9.0, correlation=0.0) == (
        section_gap_test(whole, yardstick=9.0, correlation=0.0)
    )


def test_patches_that_are_not_finite_are_refused():
    broken = np.zeros((40, 3))
    broken[7, 1] = np.nan

    with pytest.raises(ValueError, match="finite"):
        section_gap_test(broken, yardstick=1.0, correlation=0.0)
    with pytest.raises(ValueError, match="finite"):
        block_correlation([np.zeros((40, 3)), broken])


def test_a_track_shorter_than_two_segments_has_no_index():
    assert section_gap_test(np.zeros((19, 4)), yardstick=1.0, correlation=0.0) is None
    # 20 patches are two segments: an index, and one uniform section.
    uniform = section_gap_test(np.zeros((20, 4)), yardstick=1.0, correlation=0.0)
    assert (uniform.p_value, uniform.gap, uniform.edges) == (1.0, 0.0, (0, 4))


def test_sections_without_any_noise_are_decided_by_the_gap_alone():
    # No residual, so no error bar: 3 apart is certainly more than 2 and
    # certainly not more than 4.
    clean = _blocks(0, 0, 0, 0, 3, 3, 3, 3)

    assert section_gap_test(clean, yardstick=2.0, correlation=0.0).p_value == 0.0
    assert section_gap_test(clean, yardstick=4.0, correlation=0.0).p_value == 1.0


@pytest.mark.parametrize("true", [0.0, 0.6])
def test_the_block_correlation_is_read_from_the_sample(true):
    # 200 tracks of 24 blocks whose noise correlates as `true` from block to
    # block. Every one has a second half far away: a change is not correlation.
    rng = np.random.default_rng(8)
    tracks = []
    for _ in range(200):
        blocks = rng.normal(size=(24, 32))
        for j in range(1, 24):
            blocks[j] = true * blocks[j - 1] + np.sqrt(1 - true**2) * blocks[j]
        blocks[12:, 0] += 40
        tracks.append(np.repeat(blocks, 5, axis=0))

    assert block_correlation(tracks) == pytest.approx(true, abs=0.1)


def test_the_step_over_a_boundary_is_not_block_correlation():
    # Sections of 4 blocks with residuals (-1 0 0 1) and (1 0 0 -1). Inside them
    # all neighbour products are 0. For 4 blocks correlated as c^lag, less their
    # mean, the expected product sum is (1 - c)(c^2 + 7c - 6) / 8, zero at
    # c = (sqrt(73) - 7) / 2 = 0.772. The product over the boundary, 1 of an
    # energy of 4, would push the estimate to its 0.90 ceiling.
    track = _blocks(-1, 0, 0, 1, 101, 100, 100, 99)

    assert block_correlation([track]) == pytest.approx((np.sqrt(73) - 7) / 2, abs=1e-3)


def test_the_block_correlation_is_a_median_capped_at_ninety_percent():
    # Sections (-2 -2 -1) and (1 2 2): residuals (-1 -1 2) / 3, neighbour products
    # -1/9 to an energy of 6/9, ratio -1/6. The model expects -(3 - c) / 3(3 + c)
    # for 3 blocks, which is -1/6 only at c = 1. Two such tracks of three decide
    # the median, one does not.
    ramp = _blocks(-2, -2, -1, 1, 2, 2)
    rng = np.random.default_rng(1)
    noisy = [np.repeat(rng.normal(size=(24, 64)), 5, axis=0) for _ in range(2)]

    assert block_correlation([ramp, ramp, noisy[0]]) == pytest.approx(0.90)
    assert block_correlation([ramp, *noisy]) == pytest.approx(0, abs=0.1)


def test_tracks_that_say_nothing_about_correlation_are_left_out():
    # No variation (0.1 is not exact in binary), too short, and cut into two
    # sections of 2 blocks, whose residuals are -1 +1 whatever the correlation.
    assert block_correlation([np.full((117, 8), 0.1), np.zeros((19, 3))]) == 0.0
    assert block_correlation([_blocks(-1, 1, 99, 101)]) == 0.0


def test_the_index_flags_changed_parts_and_not_a_uniform_or_drifting_track():
    # #312's acceptance criterion (two unrelated halves, a stationary track) and
    # the shapes the replaced index got wrong (PR #334): sections that come back,
    # and a track without sections whose patches are alike.
    shapes = {
        "halves": ("AAAABBBB", 3.0, 0.5),
        "returns": ("AABBAABB", 3.0, 0.5),
        "turns": ("ABABABAB", 3.0, 0.5),
        "break": ("AAAABAAA", 3.0, 0.5),
        "near": ("AAAABBBB", 0.6, 0.5),
        "uniform": ("AAAAAAAA", 0.0, 0.5),
        "drifting": ("AAAAAAAA", 0.0, 0.8),
    }
    tracks = {
        f"{name} {seed}": _track(labels, gap=gap, rho=rho, seed=seed)
        for name, (labels, gap, rho) in shapes.items()
        for seed in range(5)
    }

    index = heterogeneity_index(
        tracks, yardstick=1.0, correlation=block_correlation(tracks.values())
    )

    flagged = {name: sum(index[f"{name} {s}"].flagged for s in range(5)) for name in shapes}
    assert flagged == {
        "halves": 5,
        "returns": 5,
        "turns": 5,
        "break": 5,
        "near": 0,
        "uniform": 0,
        "drifting": 0,
    }


def test_the_index_corrects_for_the_number_of_tracks():
    # p = 0.2132 (first test above). Alone it passes q = 0.3; beside a track with
    # p = 1 its rank-1 threshold is 0.15. A track without an index is not counted.
    halves = _blocks(9, 11, 9, 11, 19, 21, 19, 21)
    short = np.zeros((19, 1))
    level = {"yardstick": 9.0, "correlation": 0.0, "q": 0.3}

    alone = heterogeneity_index({"halves": halves, "short": short}, **level)
    beside = heterogeneity_index({"halves": halves, "flat": _blocks(*[0] * 8)}, **level)

    assert alone["short"] is None
    assert alone["halves"].flagged is True
    assert beside["halves"].flagged is False
    assert beside["halves"].p_value == pytest.approx(0.213181, abs=1e-6)


def test_h3_needs_ten_heterogeneous_tracks_per_thirteen_hundred():
    # Owner's decision of 2026-12-22 on #312: 10 per 1,300. The floor is the 3
    # displaced tracks that H3's third condition counts.
    assert {n: h3_min_tracks(n) for n in (100, 390, 391, 1300, 1301, 2000)} == {
        100: 3,
        390: 3,
        391: 4,
        1300: 10,
        1301: 11,
        2000: 16,
    }


def _result(flagged: bool) -> HeterogeneityResult:
    return HeterogeneityResult(p_value=0.0, gap=1.0, edges=(0, 2, 4), flagged=flagged)


def test_a_window_keeps_a_flagged_track_when_its_own_gap_exceeds_the_yardstick():
    # "both" holds the change but is far from significant (p = 0.2132 at yardstick
    # 9): its gap of 9.97 is what counts. "one side" holds one section, "short"
    # is under two segments, "unflagged" is not asked.
    full = {"both": _result(True), "one side": _result(True), "short": _result(True)}
    full |= {"unflagged": _result(False), "no index": None}
    windows = {
        "both": _blocks(9, 11, 9, 11, 19, 21, 19, 21),
        "one side": _blocks(9, 11, 9, 11),
        "short": _blocks(0, 100, 0),
        "unflagged": _blocks(0, 0, 50, 50),
    }

    kept = window_retention(full, windows, yardstick=9.0, correlation=0.0)

    assert kept == WindowRetention(kept=1, flagged=3)
    assert window_retention(full, windows, yardstick=9.97, correlation=0.0).kept == 0


def test_criterion_4_asks_for_eighty_percent():
    assert WindowRetention(kept=28, flagged=35).passes is True
    assert WindowRetention(kept=27, flagged=35).passes is False
    assert WindowRetention(kept=0, flagged=0).passes is False


def test_benjamini_hochberg_is_a_step_up_procedure():
    # m = 4, q = 0.05: rank thresholds 0.0125, 0.025, 0.0375, 0.05.
    assert benjamini_hochberg({"a": 0.01, "b": 0.02, "c": 0.03, "d": 0.5}) == {"a", "b", "c"}
    # m = 2: a (0.04) misses its own rank-1 threshold 0.025 but is kept because
    # b (0.045) passes rank 2's 0.05, and BH keeps every rank up to the last pass.
    assert benjamini_hochberg({"a": 0.04, "b": 0.045}) == {"a", "b"}
    assert benjamini_hochberg({"a": 0.2, "b": 0.3}) == set()


def test_the_yardstick_is_the_median_distance_between_two_tracks():
    # Tracks at 0, 1, 3 and 10 on a line: distances 1, 2, 3, 7, 9, 10. The median
    # is (3 + 7) / 2 = 5, the mean 5.33.
    means = np.array([[0.0], [1.0], [3.0], [10.0]])

    assert median_track_distance(means) == pytest.approx(5.0)


def test_the_yardstick_needs_two_tracks():
    with pytest.raises(ValueError, match="at least 2"):
        median_track_distance(np.zeros((1, 3)))


def test_the_knn_radius_is_the_median_distance_to_the_tenth_nearest_track():
    # Tracks at 0, 1, ..., 10 and 30 on a line. The 10th-nearest distances are
    # 10, 9, 8, 7, 6, 5, 6, 7, 8, 9, 10 and 29: median 8, mean 9.5.
    means = np.array([*range(11), 30], dtype=float).reshape(-1, 1)

    assert median_knn_radius(means) == pytest.approx(8.0)


def test_the_knn_radius_needs_more_tracks_than_neighbours():
    with pytest.raises(ValueError, match="more than 10"):
        median_knn_radius(np.arange(10, dtype=float).reshape(-1, 1))
