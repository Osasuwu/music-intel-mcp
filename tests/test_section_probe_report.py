"""Section probe report (#312): the decision rule of
``docs/domain/multi-user-pilot.md`` § *Window gate — decided by the section
probe*, applied to stored tracks. Expected values are worked out by hand in the
comments or follow from how a track was built."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from music_intel_mcp.section_probe import (
    WindowRetention,
    block_correlation,
    heterogeneity_index,
    median_track_distance,
)
from music_intel_mcp.section_probe_offline import (
    WINDOW_VARIANTS,
    ProbeEmbeddings,
    WindowEmbeddings,
    offline_track_path,
    save_probe_track,
    variant_spans,
)
from music_intel_mcp.section_probe_report import (
    Displacement,
    ProbeRows,
    Reading,
    VariantResult,
    WindowReport,
    adaptive_stop,
    closer_tracks,
    communities,
    community_change,
    displaced_share,
    displacement,
    distance_matrix,
    format_window_report,
    h3_displacement,
    load_offline_rows,
    load_probe_rows,
    nearest,
    neighbour_overlap,
    pareto_front,
    passes,
    same_recording,
    split_halves,
    window_report,
    winner,
)
from music_intel_mcp.store import UserStore


def _line(*x: float) -> np.ndarray:
    return np.array(x, dtype=float).reshape(-1, 1)


def _between(x: np.ndarray) -> np.ndarray:
    d = distance_matrix(x, x)
    np.fill_diagonal(d, np.inf)
    return d


# --------------------------------------------------------------------------- #
# the metrics


def test_a_track_is_displaced_when_other_tracks_are_closer_to_it_than_its_window():
    # Full means at 0, 1, 5: nearest neighbours 1, 1 and 4 away. The windows lie
    # 1.5, 1 (exactly as far, not farther) and 4.5 from their own full mean.
    full = _line(0, 1, 5)
    variant = _line(-1.5, 2, 9.5)

    assert closer_tracks(variant, full, _between(full)).tolist() == [1, 0, 1]


def test_the_displaced_share_of_a_smaller_sample():
    # A sample of 3 holds the track and 2 of the 4 others. With 1 closer track
    # it is among them with chance 1 - C(3, 2) / C(4, 2) = 1/2, with 2 closer
    # ones 1 - C(2, 2) / 6 = 5/6.
    closer = np.array([0, 1, 2, 4, 0])

    assert displaced_share(closer, 3) == pytest.approx((1 / 2 + 5 / 6 + 1) / 5)
    assert displaced_share(closer, 5) == pytest.approx(3 / 5)


def _one_closer(tracks: int, of: int) -> np.ndarray:
    """``tracks`` of ``of`` tracks have one closer track, the others none."""
    return (np.arange(of) < tracks).astype(int)


def test_below_2000_tracks_the_share_is_projected_with_its_last_rise():
    # Half the sample keeps one given track with chance 499/999.
    d = displacement(_one_closer(20, of=1000))

    assert set(d.curve) == {300, 1000}
    assert d.share == pytest.approx(0.020)
    assert d.rise == pytest.approx(0.020 * 500 / 999)
    assert d.at_rule_size == pytest.approx(0.020 + 0.020 * 500 / 999)
    assert d.limit == 0.025  # the rise is above 1 pp
    assert displacement(_one_closer(19, of=1000)).limit == 0.05
    # From 500 tracks 2,000 is two doublings.
    d = displacement(_one_closer(20, of=500))
    assert d.at_rule_size == pytest.approx(0.040 + 2 * 0.040 * 250 / 499)


def test_from_2000_tracks_on_the_share_is_measured():
    d = displacement(_one_closer(400, of=4000))

    assert set(d.curve) == {300, 1000, 2000, 4000}
    assert d.share == pytest.approx(0.1)
    assert d.at_rule_size == pytest.approx(0.1 * 1999 / 3999)
    assert d.rise == pytest.approx(0.1 * 1000 / 3999)


def test_the_displaced_share_has_a_wilson_interval():
    # 10 of 100, z = 1.96: the textbook interval is 5.5 % to 17.4 %.
    low, high = displacement(_one_closer(10, of=100)).interval

    assert (round(low, 3), round(high, 3)) == (0.055, 0.174)


def test_one_video_or_nearly_one_vector_is_one_recording():
    # On a line at 0, 1, 2, 3, 3.05, 9: the median nearest-neighbour distance is
    # 1, so 0.05 is a copy. Tracks 0 and 5 were matched to one video.
    full = _line(0, 1, 2, 3, 3.05, 9)

    pairs = same_recording(_between(full), ["v", None, None, "w", "x", "v"])

    assert np.argwhere(pairs).tolist() == [[0, 5], [3, 4], [4, 3], [5, 0]]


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


def _share(x: float, projected: float | None = None, rise: float = 0.0) -> Displacement:
    return Displacement({300: 0.0, 1284: x}, rise, x if projected is None else projected)


def _result(name: str = "A60", **changes) -> VariantResult:
    """A variant that passes everything."""
    base = VariantResult(
        name=name,
        hours_per_1000=10.0,
        hours_without_seek=10.0,
        displacement=_share(0.01),
        displacement_apart=_share(0.01),
        random_displaced=0.0,
        overlap=0.6,
        of_ceiling=0.9,
        of_ceiling_to_full=0.9,
        of_ceiling_in_f=0.9,
        random_of_ceiling=1.0,
        change={5: 0.3, 15: 0.3, 30: 0.3},
        change_ratio={5: 1.0, 15: 1.0, 30: 1.0},
        change_ratio_range=(0.9, 1.1),
        change_ratio_average=1.0,
        retention=WindowRetention(kept=9, flagged=10),
        heterogeneous_displaced=0,
        heterogeneous_displaced_apart=0,
        cosine_displaced=0.0,
        cosine_of_ceiling=0.9,
        track_gain_displaced=0.0,
        track_gain_of_ceiling=0.9,
        gain_shift=0.0,
        ari=1.0,
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"displacement": _share(0.01, projected=0.05)}, True),
        ({"displacement": _share(0.01, projected=0.051)}, False),
        ({"displacement": _share(0.01, projected=0.025, rise=0.011)}, True),
        ({"displacement": _share(0.01, projected=0.026, rise=0.011)}, False),
        ({"displacement": _share(0.01, projected=0.026, rise=0.010)}, True),
        ({"of_ceiling": 0.75}, True),
        ({"of_ceiling": 0.74}, False),
        ({"change_ratio": {5: 1.5, 15: 9.0, 30: 9.0}}, True),
        ({"change_ratio": {5: 1.51, 15: 1.0, 30: 1.0}}, False),
    ],
)
def test_a_variant_needs_all_of_criteria_1_to_3(changes, expected):
    assert passes(_result(**changes), Reading()) is expected


def test_retention_counts_only_when_h3_holds():
    weak = _result(retention=WindowRetention(kept=7, flagged=10))

    assert passes(weak, Reading()) is True
    assert passes(weak, Reading(h3=True)) is False


@pytest.mark.parametrize(
    ("changes", "reading"),
    [
        ({"displacement": _share(0.03)}, Reading(displaced_max=0.025)),
        ({"displacement_apart": _share(0.2)}, Reading(copies_apart=True)),
        ({"of_ceiling_to_full": 0.5}, Reading(ceiling_to_full=True)),
        ({"of_ceiling_in_f": 0.5}, Reading(neighbours_in_f=True)),
        ({"change_ratio_average": 2.0}, Reading(average_linkage=True)),
    ],
)
def test_the_other_readings_use_their_own_numbers(changes, reading):
    assert passes(_result(**changes), Reading()) is True
    assert passes(_result(**changes), reading) is False


def test_the_reading_at_the_stored_tracks_ignores_the_projection():
    result = _result(displacement=_share(0.04, projected=0.2, rise=0.05))

    assert passes(result, Reading()) is False
    assert passes(result, Reading(displaced_max=0.05)) is True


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
    cheap = _result("A30", hours_per_1000=8.0, displacement=_share(0.3))
    middle = _result("A60", hours_per_1000=16.0, displacement=_share(0.1))
    beaten = _result("L30", hours_per_1000=16.0, displacement=_share(0.2))
    best = _result("A120", hours_per_1000=32.0, displacement=_share(0.0))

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
        assert results[name].displacement.share == pytest.approx(25 / 300)
        assert results[name].track_gain_displaced == pytest.approx(20 / 300)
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

    to_full = np.mean([_common(_neighbours(h, h), near_full) for h in (even, odd)])

    b60 = {r.name: r for r in report.results}["B60"]

    assert report.ceiling == pytest.approx(ceiling)
    assert b60.of_ceiling == pytest.approx(
        _common(_neighbours(window, window), near_full) / ceiling
    )
    assert report.ceiling_to_full == pytest.approx(to_full)
    assert b60.of_ceiling_to_full == pytest.approx(b60.overlap / to_full)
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
    assert [r.of_ceiling / r.random_of_ceiling for r in results] == pytest.approx(
        [1.0] * 8, abs=0.2
    )
    assert all(
        r.change_ratio_range[0] < r.change_ratio[5] < r.change_ratio_range[1] for r in results
    )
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


def test_tracks_that_drift_make_the_start_worse_than_a_random_subset():
    # Every track moves by a vector of its own after its first minute, about as
    # far as two tracks are apart. A window over the first minute never sees it.
    rng = np.random.default_rng(3)
    tracks = []
    for _ in range(300):
        stored = _stored(rng, rng.normal(size=6), noise=0.5)
        moved = np.arange(159) * 1.024 >= 60
        shift = 2 * rng.normal(size=6)
        stored.modes["track_rms"][moved] += shift
        for w in stored.windows.values():
            w.embeddings[moved[w.patch_index]] += shift
        tracks.append(_rows(stored))

    results = {r.name: r for r in window_report(tracks, draws=2).results}

    assert results["A60"].change_ratio[5] > 2
    assert results["A60"].of_ceiling < 0.5 * results["A60"].random_of_ceiling


@pytest.fixture(scope="module")
def on_a_line():
    # 300 tracks of 60 s, 1.2 apart on a line, but the last one 50 off. The first
    # two blocks of each lie 1 higher than the rest, so the running mean after m
    # blocks is 2 / m above it and moves by 4 / (m (m - 2)) over two blocks.
    # Tracks 0 and 1 are one recording, 10 and 20 were matched to one video.
    x = 1.2 * np.arange(300.0)
    x[1], x[299] = x[0] + 0.01, x[298] + 50
    lead = np.where(np.arange(80) < 10, 1.0, 0.0)
    videos = {10: "same", 20: "same", 30: "other"}
    tracks = []
    for i, at in enumerate(x):
        track = np.stack([at + lead, np.full(80, 30.0)], axis=1)
        tracks.append(
            ProbeRows(
                track=track,
                windows={name: track * 1.5 for name in WINDOW_VARIANTS},
                window_index={name: np.arange(80) for name in WINDOW_VARIANTS},
                mean64=track.mean(axis=0) + [0.0, 0.25],
                duration_s=60.0,
                video=videos.get(i),
            )
        )
    return window_report(tracks, draws=1)


def test_the_adaptive_window_stops_by_the_median_neighbour_distance(on_a_line):
    # That distance is 1.2: 20, 10 and 5 % of it are reached at 6, 7 and 10
    # blocks, where the running mean moves by 1/6, 4/35 and 1/20.
    results = {r.name: r for r in on_a_line.results}

    for name, blocks in (("AD20", 6), ("AD10", 7), ("AD05", 10)):
        seconds = 60 * blocks * 5 / 80
        assert results[name].hours_per_1000 == pytest.approx(seconds / 3.6)
        assert results[name].hours_without_seek == pytest.approx(seconds / 3.6)


def test_overlapping_parts_of_a_window_are_paid_once(on_a_line):
    # On a 60 s track three windows of 30 s overlap.
    results = {r.name: r for r in on_a_line.results}
    seconds = np.zeros(6000, dtype=bool)
    for a, b in variant_spans("C3x30", 60.0):
        seconds[round(a * 100) : round(b * 100)] = True

    assert seconds.sum() < 6000 * 1.5
    assert results["C3x30"].hours_per_1000 == pytest.approx(seconds.sum() / 100 / 3.6, rel=1e-3)


def test_copies_of_a_recording_are_counted_and_left_out_in_the_other_reading(on_a_line):
    # AD10 lies 2/7 - 2/16 = 0.16 from its F: farther than the copy (0.01),
    # closer than any other track.
    ad10 = {r.name: r for r in on_a_line.results}["AD10"]

    assert (on_a_line.copies, on_a_line.one_video) == (4, 2)
    assert ad10.displacement.share == pytest.approx(2 / 300)
    assert ad10.displacement_apart.share == 0.0


def test_a_window_that_only_scales_the_vectors_keeps_every_cosine(on_a_line):
    a60 = {r.name: r for r in on_a_line.results}["A60"]

    assert a60.displacement.share > 0.9
    assert a60.cosine_displaced == 0.0


def test_the_hop_shift_is_the_distance_between_the_two_means(on_a_line):
    assert on_a_line.hop_shift == pytest.approx(0.25)


def test_heterogeneous_tracks_are_found_and_kept_as_the_index_says():
    # 60 of 300 tracks change half way, by 0 to 6 times the noise-free distance
    # of two tracks. At window gain the change is gone, so no window keeps it.
    rng = np.random.default_rng(4)
    tracks = []
    for i in range(300):
        stored = _stored(rng, rng.normal(size=6), noise=0.5)
        # Slow noise over ~20 s, so neighbouring blocks are correlated.
        slow = np.cumsum(rng.normal(size=(178, 6)), axis=0)
        stored.modes["track_rms"][1:] += 0.12 * (slow[20:] - slow[:-20])
        if i < 60:
            shift = rng.normal(size=6)
            late = np.arange(159) * 1.024 >= 60
            stored.modes["track_rms"][late] += shift / np.linalg.norm(shift) * i / 5
        tracks.append(_rows(stored))
    patches = {str(i): t.track for i, t in enumerate(tracks)}
    yardstick = median_track_distance(np.stack([t.track.mean(axis=0) for t in tracks]))
    correlation = block_correlation(patches.values())
    index = heterogeneity_index(patches, yardstick=yardstick, correlation=correlation)
    flagged = sum(r is not None and r.flagged for r in index.values())

    report = window_report(tracks, draws=1)

    assert 10 < flagged < 50 and correlation > 0.05
    assert report.flagged == flagged
    assert (report.yardstick, report.correlation) == pytest.approx((yardstick, correlation))
    kept = {r.name: r.retention for r in report.results}
    assert kept["A120"] == WindowRetention(kept=0, flagged=flagged)
    assert kept["AD05"].kept > 0  # the adaptive variant has track gain


# --------------------------------------------------------------------------- #
# the text


def _window_report(results: list[VariantResult], **changes) -> WindowReport:
    base = WindowReport(
        tracks=1284,
        skipped=0,
        full_hours_per_1000=60.0,
        copies=0,
        one_video=0,
        ceiling=0.8,
        ceiling_to_full=0.9,
        ceiling_cosine=0.8,
        split_half_distance=0.3,
        hop_shift=0.0,
        correlation=0.2,
        yardstick=2.6,
        flagged=38,
        hdbscan_noise=0.2,
        hdbscan_self_ari=0.8,
        results=results,
    )
    return replace(base, **changes)


def test_the_table_gives_each_reading_its_own_window():
    # Every variant but B60 fails the default reading or costs more, and each
    # cheap one passes under exactly one other reading.
    lost = WindowRetention(kept=1, flagged=10)
    cheap = {"hours_without_seek": 99.0, "retention": lost}
    results = [
        _result(
            "A30",
            hours_per_1000=1,
            displacement=_share(0.04, projected=0.06),
            displacement_apart=_share(0.06),
            **cheap,
        ),
        _result("L30", hours_per_1000=2, hours_without_seek=99.0, displacement=_share(0.2)),
        _result("B30", hours_per_1000=3, of_ceiling=0.5, of_ceiling_to_full=0.4, **cheap),
        _result("A60", hours_per_1000=4, change_ratio={5: 2.0, 15: 1.0, 30: 1.0}, **cheap),
        _result(
            "B60", hours_per_1000=16, displacement=_share(0.03), of_ceiling_to_full=0.7, **cheap
        ),
        _result("C3x20", hours_per_1000=18, displacement=_share(0.03), **cheap),
        _result("C3x30", hours_per_1000=20, hours_without_seek=99.0),
        _result("A120", hours_per_1000=32, hours_without_seek=32.0),
        _result("AD10", hours_per_1000=50, hours_without_seek=99.0),
        _result("AD05", hours_per_1000=5, hours_without_seek=99.0),
        _result("AD20", hours_per_1000=6, **cheap),
    ]
    table = {
        line[2:36].strip(): tuple(line[36:].split())
        for line in format_window_report(_window_report(results)).splitlines()
        if len(line) == 64
    }

    assert {k: v for k, v in table.items() if k.startswith(("def", "crit", "adap", "cost"))} == {
        "default reading": ("B60", "C3x30"),
        "criterion 1: stored tracks, 5 %": ("A30", "C3x30"),
        "criterion 1: stored tracks, 2.5 %": ("C3x30", "C3x30"),
        "criterion 1: copies apart": ("L30", "L30"),
        "criterion 2: ceiling against F": ("C3x20", "C3x30"),
        "criterion 2: among F vectors": ("B30", "C3x30"),
        "criterion 3: average linkage": ("A60", "C3x30"),
        "adaptive stop at 5 %": ("AD05", "AD05"),
        "adaptive stop at 20 %": ("AD20", "C3x30"),
        "cost without seek": ("A120", "A120"),
    }


def test_the_text_says_what_the_missing_controls_leave_open(report):
    text = format_window_report(report)

    assert "preliminary" in text  # 300 tracks
    assert "1 controls: not measured -- UNDECIDED" in text
    assert "A120: 20 displaced" in text
    assert text.isascii()


@pytest.mark.parametrize(
    ("flagged", "displaced_in_a", "waits"), [(38, 3, True), (38, 2, False), (5, 3, False)]
)
def test_the_text_says_whether_h3_waits_or_cannot_hold(flagged, displaced_in_a, waits):
    names = [*WINDOW_VARIANTS, "AD10", "AD05", "AD20"]
    results = [
        _result(n, heterogeneous_displaced=displaced_in_a if n == "A120" else 0) for n in names
    ]

    text = format_window_report(_window_report(results, flagged=flagged))

    assert ("=> H3 waits for the controls" in text) is waits
    assert ("H3 cannot hold" in text) is not waits


def test_a_damaged_file_is_counted_and_left_out(tmp_path):
    store = UserStore(tmp_path)
    stored = _stored(np.random.default_rng(0), np.zeros(4))
    good = offline_track_path(store, "good")
    save_probe_track(good, stored, {"decoded_duration_s": 164.0, "youtube_id": "v"})
    offline_track_path(store, "empty").write_bytes(b"")
    offline_track_path(store, "cut").write_bytes(good.read_bytes()[:500])
    offline_track_path(store, "text").write_text("not an archive")

    rows, unreadable = load_offline_rows(store)

    assert ([r.video for r in rows], unreadable) == (["v"], 3)


def test_too_few_tracks_give_no_conclusion():
    with pytest.raises(ValueError, match="no conclusion below 300"):
        window_report([])
