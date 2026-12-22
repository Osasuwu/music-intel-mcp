"""Section probe report (#312): the decision rule of
``docs/domain/multi-user-pilot.md`` § *Window gate — decided by the section
probe*, applied to stored tracks. Expected values are worked out by hand in the
comments or follow from how a track was built."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from music_intel_mcp.section_probe import WindowRetention
from music_intel_mcp.section_probe_offline import (
    WINDOW_VARIANTS,
    ProbeEmbeddings,
    WindowEmbeddings,
    save_probe_track,
    variant_spans,
)
from music_intel_mcp.section_probe_report import (
    ProbeRows,
    Reading,
    VariantResult,
    adaptive_stop,
    communities,
    community_change,
    displaced,
    displaced_curve,
    displaced_limit,
    distance_matrix,
    format_window_report,
    h3_displacement,
    load_probe_rows,
    nearest,
    neighbour_overlap,
    pareto_front,
    passes,
    rise_per_doubling,
    split_halves,
    window_report,
    winner,
)


def _line(*x: float) -> np.ndarray:
    return np.array(x, dtype=float).reshape(-1, 1)


def _between(x: np.ndarray) -> np.ndarray:
    d = distance_matrix(x, x)
    np.fill_diagonal(d, np.inf)
    return d


# --------------------------------------------------------------------------- #
# the metrics


def test_a_track_is_displaced_when_it_is_farther_from_itself_than_from_its_neighbour():
    # Full means at 0, 1, 5: nearest neighbours 1, 1 and 4 away. The windows lie
    # 1.5, 1 (exactly as far, not farther) and 3 from their own full mean.
    full = _line(0, 1, 5)
    variant = _line(-1.5, 2, 8)

    assert displaced(variant, full, _between(full)).tolist() == [True, False, False]


def test_the_displaced_curve_falls_with_fewer_tracks():
    # 1,200 tracks 1 apart on a line, every window 1.5 from its own full mean:
    # all displaced. Among 300 of them the nearest is 1 away for a track with
    # chance 1 - (3/4)^2 = 0.44; at 1,000 with 1 - (1/6)^2 = 0.97.
    full = np.arange(1200, dtype=float).reshape(-1, 1)

    curve = displaced_curve(full + 1.5, full, _between(full), np.random.default_rng(0))

    assert set(curve) == {300, 1000, 1200}
    assert curve[1200] == 1.0
    assert curve[300] == pytest.approx(0.44, abs=0.03)
    assert curve[1000] == pytest.approx(0.97, abs=0.01)


def test_the_displaced_threshold_halves_when_the_share_still_rises():
    assert displaced_limit({300: 0.0, 1000: 0.020, 2000: 0.029}) == 0.05
    assert displaced_limit({300: 0.0, 1000: 0.020, 2000: 0.031}) == 0.025
    assert displaced_limit({300: 0.0, 1000: 0.020, 1284: 0.040}) is None


def test_the_rise_is_given_per_doubling_of_the_tracks():
    # 250 to 1,000 is two doublings.
    assert rise_per_doubling({250: 0.01, 500: 0.5, 1000: 0.05}) == pytest.approx(0.02)
    assert rise_per_doubling({300: 0.05}) is None


def test_neighbours_leave_the_track_itself_out():
    # On a line at 0, 1, 3, 7: the two nearest of each.
    d = distance_matrix(_line(0, 1, 3, 7), _line(0, 1, 3, 7))

    assert [sorted(row) for row in nearest(d, k=2).tolist()] == [[1, 2], [0, 2], [0, 1], [1, 2]]


def test_neighbour_overlap_is_the_mean_share_in_common():
    a = np.array([[1, 2], [0, 2], [3, 4]])
    b = np.array([[2, 1], [2, 5], [0, 1]])

    assert neighbour_overlap(a, b) == pytest.approx((1 + 0.5 + 0) / 3)


def test_communities_have_five_fifteen_and_thirty_tracks_on_average():
    # 60 tracks in 12 tight groups of 5, the groups in 4 clumps of 3 and the
    # clumps in 2 pairs: K = 60 / 5, 60 / 15 and 60 / 30.
    group, clump, pair = np.arange(60) // 5, np.arange(60) // 15, np.arange(60) // 30
    x = _line(*(np.arange(60) % 5 * 0.01 + group * 1.0 + clump * 20.0 + pair * 500.0))

    for method in ("ward", "average"):
        labels = communities(distance_matrix(x, x), method)
        for size, truth in ((5, group), (15, clump), (30, pair)):
            assert community_change(truth, labels[size]) == 0.0
            assert len(set(labels[size])) == 60 // size


def test_a_track_changed_when_its_community_is_not_the_matched_one():
    # Communities {0 1 2} {3 4} {5}. Renamed they are the same. In the second
    # clustering track 2 joined {3 4} and 5 stayed: 1 of 6 changed.
    before = np.array([0, 0, 0, 1, 1, 2])

    assert community_change(before, np.array([7, 7, 7, 3, 3, 5])) == 0.0
    assert community_change(before, np.array([7, 7, 3, 3, 3, 5])) == pytest.approx(1 / 6)
    # Merged into one: only one of the two old communities can be matched to it.
    assert community_change(np.array([0, 0, 0, 1, 1]), np.zeros(5, dtype=int)) == 2 / 5


def test_the_split_half_alternates_blocks_of_five_patches():
    # Blocks of value 1, 2, 3 and a rest of two patches of value 10. First half:
    # blocks 1 and 3, second: block 2 and the rest.
    track = _line(*[1] * 5, *[2] * 5, *[3] * 5, 10, 10)

    first, second = split_halves(track)

    assert first == pytest.approx([2.0])
    assert second == pytest.approx([(2 * 5 + 2 * 10) / 7])


def test_the_adaptive_window_stops_when_the_running_mean_has_settled():
    # Blocks 0 0 4 4 2 2 2 2. Running means after 2, 3, 4, 5, 6 blocks: 0, 4/3,
    # 2, 2, 2. Over the last two blocks it moved by 2 at block 4, by 2/3 at
    # block 5 and by 0 at block 6.
    track = _line(*np.repeat([0, 0, 4, 4, 2, 2, 2, 2], 5))

    assert adaptive_stop(track, tolerance=2.0) == 20
    assert adaptive_stop(track, tolerance=0.7) == 25
    assert adaptive_stop(track, tolerance=0.1) == 30


def test_an_adaptive_window_that_never_settles_is_the_whole_track():
    ramp = np.arange(43, dtype=float).reshape(-1, 1)

    assert adaptive_stop(ramp, tolerance=0.1) == 43


# --------------------------------------------------------------------------- #
# the rule


def _result(name: str = "A60", **changes) -> VariantResult:
    """A variant that passes everything."""
    base = VariantResult(
        name=name,
        hours_per_1000=10.0,
        hours_without_seek=10.0,
        curve={300: 0.0, 1000: 0.0, 1284: 0.01},
        random_displaced=0.0,
        overlap=0.6,
        of_ceiling=0.9,
        of_ceiling_in_f=0.9,
        random_of_ceiling=1.0,
        change={5: 0.3, 15: 0.3, 30: 0.3},
        change_ratio={5: 1.0, 15: 1.0, 30: 1.0},
        change_ratio_average=1.0,
        retention=WindowRetention(kept=9, flagged=10),
        heterogeneous_displaced=0,
        cosine_displaced=0.0,
        cosine_of_ceiling=0.9,
        gain_shift=0.0,
        ari=1.0,
    )
    return replace(base, **changes)


def _share(x: float) -> dict[int, float]:
    return {300: 0.0, 1000: 0.0, 1284: x}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"curve": _share(0.05)}, True),
        ({"curve": _share(0.051)}, False),
        ({"of_ceiling": 0.75}, True),
        ({"of_ceiling": 0.74}, False),
        ({"change_ratio": {5: 1.5, 15: 9.0, 30: 9.0}}, True),
        ({"change_ratio": {5: 1.51, 15: 1.0, 30: 1.0}}, False),
        ({"curve": {1000: 0.02, 2000: 0.04}}, False),  # rises by 2 pp: 2.5 % counts
    ],
)
def test_a_variant_needs_all_of_criteria_1_to_3(changes, expected):
    assert passes(_result(**changes), Reading()) is expected


def test_retention_counts_only_when_h3_holds():
    weak = _result(retention=WindowRetention(kept=7, flagged=10))

    assert passes(weak, Reading()) is True
    assert passes(weak, Reading(h3=True)) is False


def test_the_other_readings_use_their_own_numbers():
    assert passes(_result(of_ceiling_in_f=0.5), Reading()) is True
    assert passes(_result(of_ceiling_in_f=0.5), Reading(neighbours_in_f=True)) is False
    assert passes(_result(change_ratio_average=2.0), Reading()) is True
    assert passes(_result(change_ratio_average=2.0), Reading(average_linkage=True)) is False
    assert passes(_result(curve=_share(0.03)), Reading()) is True
    assert passes(_result(curve=_share(0.03)), Reading(displaced_max=0.025)) is False


def test_the_cheapest_passing_variant_wins():
    long = _result("A120", hours_per_1000=32.0, hours_without_seek=32.0)
    middle = _result("B60", hours_per_1000=16.6, hours_without_seek=33.8)
    short = _result("A30", hours_per_1000=8.0, hours_without_seek=8.0, of_ceiling=0.1)

    assert winner([long, middle, short], Reading()) == "B60"
    assert winner([long, middle, short], Reading(seek=False)) == "A120"
    assert winner([short], Reading()) == "full track"


def test_of_equally_long_windows_the_one_that_ends_first_wins():
    middle = _result("B60", hours_per_1000=16.60, hours_without_seek=33.8)
    start = _result("A60", hours_per_1000=16.65, hours_without_seek=16.65)

    assert winner([middle, start], Reading()) == "A60"


def test_only_the_chosen_adaptive_stop_competes():
    ten = _result("AD10", hours_per_1000=20.0)
    twenty = _result("AD20", hours_per_1000=12.0)

    assert winner([ten, twenty], Reading()) == "AD10"
    assert winner([ten, twenty], Reading(adaptive="AD20")) == "AD20"


def test_h3_needs_three_displaced_tracks_and_twice_as_many_as_the_spread_window():
    # (3 + 1) / (1 + 1) = 2; (3 + 1) / (2 + 1) < 2; two displaced are too few.
    assert h3_displacement(3, 1) is True
    assert h3_displacement(3, 2) is False
    assert h3_displacement(2, 0) is False


def test_the_pareto_front_drops_what_another_variant_beats_on_both():
    cheap = _result("A30", hours_per_1000=8.0, curve=_share(0.3))
    middle = _result("A60", hours_per_1000=16.0, curve=_share(0.1))
    beaten = _result("L30", hours_per_1000=16.0, curve=_share(0.2))
    best = _result("A120", hours_per_1000=32.0, curve=_share(0.0))

    assert pareto_front([best, beaten, middle, cheap]) == ["A30", "A60", "A120"]


# --------------------------------------------------------------------------- #
# over stored tracks


def _stored(
    rng: np.random.Generator,
    mean: np.ndarray,
    late: np.ndarray | None = None,
    noise: float = 0.02,
) -> ProbeEmbeddings:
    """A 164 s track on the hop-64 grid. ``late`` is added to
    everything after the first 125 s, where A120 does not look."""
    rows = mean + noise * rng.normal(size=(159, len(mean)))
    start = np.arange(159) * 1.024
    if late is not None:
        rows[start >= 125] += late
    windows = {}
    for name in WINDOW_VARIANTS:
        spans = variant_spans(name, 164.0)
        inside = np.zeros(159, dtype=bool)
        for a, b in spans:
            inside |= (start >= a - 1e-9) & (start + 2.048 <= b + 1e-9)
        index = np.flatnonzero(inside)
        windows[name] = WindowEmbeddings(index, rows[index] + 0.001, 1.0, spans)
    return ProbeEmbeddings({"track_rms": rows}, windows, {}, 164.0)


def _rows(stored: ProbeEmbeddings) -> ProbeRows:
    full = stored.modes["track_rms"]
    even = {k: w.patch_index % 2 == 0 for k, w in stored.windows.items()}
    return ProbeRows(
        track=full[::2],
        windows={k: w.embeddings[even[k]] for k, w in stored.windows.items()},
        window_index={k: w.patch_index[even[k]] // 2 for k, w in stored.windows.items()},
        mean64=full.mean(axis=0),
        duration_s=stored.duration_s,
    )


def test_a_stored_track_is_read_on_the_hop_128_tiling(tmp_path):
    stored = _stored(np.random.default_rng(0), np.zeros(4))
    save_probe_track(tmp_path / "t.npz", stored, {"decoded_duration_s": 164.0})

    rows = load_probe_rows(tmp_path / "t.npz")

    full = stored.modes["track_rms"]
    assert rows.track == pytest.approx(full[::2], abs=1e-4)
    assert rows.mean64 == pytest.approx(full.mean(axis=0), abs=1e-4)
    # B30 is 67 to 97 s: hop-64 rows 66 .. 92, the even ones are tiles 33 .. 46.
    assert rows.window_index["B30"].tolist() == list(range(33, 47))
    assert rows.windows["B30"] == pytest.approx(full[66:93:2] + 0.001, abs=1e-4)
    assert rows.duration_s == 164.0


@pytest.fixture(scope="module")
def tracks():
    # 300 tracks in 60 groups of 5. The first four groups change for good after
    # 125 s, each along its own axis and by more than two random tracks differ,
    # so a changed track still has its group as near neighbours. The last group is
    # uniform, but its windows' own gain puts them far off.
    rng = np.random.default_rng(5)
    centres = np.repeat(4 * rng.normal(size=(60, 6)), 5, axis=0)
    means = centres + rng.normal(size=(300, 6))
    tracks = []
    for i, mean in enumerate(means):
        late = 40 * np.eye(6)[i // 5] if i < 20 else None
        stored = _stored(rng, mean, late)
        if i >= 295:
            for window in stored.windows.values():
                window.embeddings = window.embeddings + 30 * np.eye(6)[0]
        tracks.append(_rows(stored))
    return tracks


@pytest.fixture(scope="module")
def report(tracks):
    short = replace(tracks[0], track=tracks[0].track[:1])
    return window_report([*tracks, short], draws=2)


def test_a_window_that_misses_a_late_change_is_displaced_and_does_not_keep_it(report):
    results = {r.name: r for r in report.results}

    assert (report.tracks, report.skipped, report.flagged) == (300, 1, 20)
    for name in ("A30", "A60", "A120"):
        assert results[name].displaced_share == pytest.approx(25 / 300)
        assert results[name].heterogeneous_displaced == 20
        assert results[name].retention == WindowRetention(kept=0, flagged=20)


def _neighbours(x: np.ndarray, among: np.ndarray) -> list[set[int]]:
    """Ten nearest by scikit-learn, the track itself dropped by its index."""
    _, index = NearestNeighbors(n_neighbors=11).fit(among).kneighbors(x)
    return [set([j for j in row if j != i][:10]) for i, row in enumerate(index.tolist())]


def _common(a: list[set[int]], b: list[set[int]]) -> float:
    return sum(len(x & y) for x, y in zip(a, b, strict=True)) / (10 * len(a))


def test_the_neighbour_overlap_is_given_as_a_share_of_the_split_half_ceiling(report, tracks):
    full = np.stack([t.track.mean(axis=0) for t in tracks])
    window = np.stack([t.windows["B60"].mean(axis=0) for t in tracks])
    # 80 patches: blocks 0, 2, .. 14 and 1, 3, .. 15.
    block = np.arange(80) // 5 % 2
    even, odd = (np.stack([t.track[block == h].mean(axis=0) for t in tracks]) for h in (0, 1))
    near_full = _neighbours(full, full)
    ceiling = _common(_neighbours(even, even), _neighbours(odd, odd))
    in_f = np.mean([_common(_neighbours(h, full), near_full) for h in (even, odd)])

    b60 = {r.name: r for r in report.results}["B60"]

    assert report.ceiling == pytest.approx(ceiling)
    assert b60.of_ceiling == pytest.approx(
        _common(_neighbours(window, window), near_full) / ceiling
    )
    assert b60.of_ceiling_in_f == pytest.approx(
        _common(_neighbours(window, full), near_full) / in_f
    )


def test_without_structure_inside_a_track_a_window_is_as_good_as_a_random_subset():
    # Independent patches: which ones a window takes does not matter, only how
    # many. So community change is about 1 x that of the random subset.
    rng = np.random.default_rng(2)
    tracks = [_rows(_stored(rng, rng.normal(size=6), noise=2.0)) for _ in range(300)]

    results = [r for r in window_report(tracks, draws=5).results if r.name in WINDOW_VARIANTS]

    assert min(r.change[5] for r in results) > 0.1
    assert [r.change_ratio[5] for r in results] == pytest.approx([1.0] * 8, abs=0.2)
    assert [r.change_ratio_average for r in results] == pytest.approx([1.0] * 8, abs=0.2)


def test_the_costs_are_the_seconds_of_the_window(report):
    results = {r.name: r for r in report.results}

    # Per 1,000 tracks of 164 s. B60 is 52 to 112 s, L30 ends at 154 s.
    assert results["A60"].hours_per_1000 == pytest.approx(60 / 3.6)
    assert results["B60"].hours_per_1000 == pytest.approx(60 / 3.6)
    assert results["B60"].hours_without_seek == pytest.approx(112 / 3.6)
    assert results["L30"].hours_without_seek == pytest.approx(154 / 3.6)
    assert report.full_hours_per_1000 == pytest.approx(164 / 3.6)


def test_the_window_gain_is_compared_with_the_track_gain_on_the_same_patches(report):
    # Every window's rows were shifted by 0.001 in each of 6 dimensions.
    for r in report.results:
        expected = 0.001 * np.sqrt(6) if r.name in WINDOW_VARIANTS else 0.0
        assert r.gain_shift == pytest.approx(expected, abs=1e-6)


def test_the_text_says_what_the_missing_controls_leave_open(report):
    text = format_window_report(report)

    assert "preliminary" in text  # 300 tracks
    assert "1 controls: not measured -- UNDECIDED" in text
    assert "A120: 20 displaced" in text
    assert text.isascii()


def test_too_few_tracks_give_no_conclusion():
    with pytest.raises(ValueError, match="no conclusion below 300"):
        window_report([])
