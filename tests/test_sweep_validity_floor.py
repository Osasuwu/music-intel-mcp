"""Fixture tests for the offline validity-floor sweep harness (#95, AC7).

Synthetic events only — no real history, no network, no live API. Covers the
four seams the harness adds on top of production code:

1. the floor-seam predicate matches production ``temporal._is_valid`` exactly
   at the production floor (and the ``ignore_skip`` variant only relaxes skip);
2. the validity cross-tab counts short/skip/both correctly;
3. a bucket below ``event_count_floor`` is attributed ``dropped:event_count_floor``,
   never ``absent`` (the silent-drop the harness must reconstruct itself);
4. the epoch-invariance guard trips when the epoch mask is perturbed between
   runs (decision ``77111ce0`` — filtering must never move an epoch boundary).

Plus the run itself (#315): each floor's results are on disk before the next floor starts.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from sweep_validity_floor import (
    EpochInvarianceViolation,
    _agreement_rate,
    _all_bucket_counts,
    _cross_tab,
    _epoch_signature,
    _evening_peak_survives,
    _filtered_map,
    _floor_candidate_table,
    _is_valid_at,
    _unfiltered_map,
)

from music_intel_mcp.models import EpochParams, PlayContext, TemporalParams, ValidationParams
from music_intel_mcp.temporal import _is_valid, derive_temporal_roots
from music_intel_mcp.validation import DatasetContext

# --------------------------------------------------------------------------- #
# 1. floor-seam equivalence with production _is_valid
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "context",
    [
        PlayContext(ms_played=29_999),
        PlayContext(ms_played=30_000),
        PlayContext(ms_played=None),
        PlayContext(skipped=True),
        PlayContext(skipped=None),
        PlayContext(skipped=False),
        None,
    ],
)
def test_is_valid_at_matches_production_at_default_floor(context):
    assert _is_valid_at(context, min_valid_ms=30_000) == _is_valid(context, min_valid_ms=30_000)


def test_is_valid_at_ignore_skip_only_relaxes_the_skip_predicate():
    # ms-floor test still applies under ignore_skip=True — only the skip test is bypassed.
    assert (
        _is_valid_at(PlayContext(ms_played=10_000), min_valid_ms=30_000, ignore_skip=True) is False
    )
    assert _is_valid_at(PlayContext(skipped=True), min_valid_ms=30_000, ignore_skip=True) is True
    assert (
        _is_valid_at(
            PlayContext(ms_played=10_000, skipped=True), min_valid_ms=30_000, ignore_skip=True
        )
        is False
    )


# --------------------------------------------------------------------------- #
# 2. validity cross-tab
# --------------------------------------------------------------------------- #


def _row(ms_played=None, skipped=None):
    context = (
        PlayContext(ms_played=ms_played, skipped=skipped)
        if (ms_played is not None or skipped is not None)
        else None
    )
    return ("cid", datetime(2025, 1, 1, tzinfo=UTC), context, "spotify_extended")


def test_cross_tab_separates_short_skip_and_both():
    rows = [
        _row(ms_played=50_000, skipped=False),  # kept
        _row(ms_played=10_000, skipped=False),  # short only
        _row(ms_played=50_000, skipped=True),  # skip only
        _row(ms_played=10_000, skipped=True),  # both
        _row(),  # no context -> kept
    ]
    tab = _cross_tab(rows, min_valid_ms=30_000)
    assert tab == {"kept": 2, "dropped_short_only": 1, "dropped_skip_only": 1, "dropped_both": 1}


def test_filtered_and_unfiltered_maps_agree_on_totals():
    rows = [
        _row(ms_played=50_000, skipped=False),
        _row(ms_played=10_000, skipped=False),
    ]
    filtered = _filtered_map(rows, min_valid_ms=30_000)
    unfiltered = _unfiltered_map(rows)
    assert sum(len(v) for v in filtered.values()) == 1
    assert sum(len(v) for v in unfiltered.values()) == 2


# --------------------------------------------------------------------------- #
# 3. count-floor attribution: dropped, not absent
# --------------------------------------------------------------------------- #

VP_OPEN = ValidationParams(
    N_THRESHOLD=2, T_THRESHOLD_DAYS=30, evidence_count_floor=1, confidence_floor=0.5
)
CTX = DatasetContext(n_unique_tracks=4, history_span_days=760)


def test_bucket_below_event_count_floor_is_attributed_dropped_not_absent():
    # Three plays in the same (weekday, winter, night) bucket for "root" — well
    # under a floor of 10, so derive_temporal_roots silently drops the bucket
    # (temporal.py's "silent precondition, not logged" continue) and the harness
    # must reconstruct the drop itself via _all_bucket_counts, not report "absent".
    times = [datetime(2025, 1, d, 2, tzinfo=UTC) for d in (6, 7, 8)]  # Mon-Wed
    members = {"root": ["track-a"]}
    filtered = {"track-a": times}
    params = TemporalParams(event_count_floor=10, lift_floor=1.3)
    result = derive_temporal_roots(
        members,
        filtered,
        params=params,
        epoch_params=EpochParams(),
        validation_params=VP_OPEN,
        dataset_ctx=CTX,
        epoch_plays=filtered,
    )
    table = _floor_candidate_table(
        members, filtered, result, params.event_count_floor, params.temporal_calendar
    )
    counts = _all_bucket_counts(members, filtered, params.temporal_calendar)
    assert counts  # the bucket exists...
    for key, count in counts.items():
        if count < params.event_count_floor:
            assert table[key]["verdict"] == "dropped:event_count_floor"
            assert table[key]["evidence_count"] == count


def test_agreement_rate_treats_missing_key_as_absent():
    key = ("root", ("night", "weekday", "winter"))
    table_a = {key: {"verdict": "root", "lift": 2.0, "evidence_count": 40}}
    table_b = {}
    rate, n = _agreement_rate(table_a, table_b)
    assert n == 1
    assert rate == 0.0  # "root" vs "absent" disagree

    rate2, n2 = _agreement_rate(table_a, table_a)
    assert n2 == 1
    assert rate2 == 1.0


# --------------------------------------------------------------------------- #
# 4. epoch-invariance guard
# --------------------------------------------------------------------------- #


def test_epoch_signature_stable_across_identical_epochs():
    from music_intel_mcp.models import Epoch

    e1 = Epoch(
        id="e1",
        range=(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 6, 1, tzinfo=UTC)),
        n_events=10,
    )
    e2 = Epoch(
        id="e2",
        range=(datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 6, 1, tzinfo=UTC)),
        n_events=10,
    )
    assert _epoch_signature([e1]) == _epoch_signature([e2])


def test_run_floors_aborts_when_epoch_mask_is_perturbed(monkeypatch):
    # Force derive_temporal_roots to return a perturbed epoch list on the second
    # floor config only, simulating filtering having shifted an epoch boundary
    # — the sweep must abort rather than silently accept the mismatch.
    import sweep_validity_floor as sweep

    members = {"root": ["track-a"]}
    times = [datetime(2025, 1, d, 2, tzinfo=UTC) for d in (6, 7, 8, 9, 10)]
    rows = [(t.isoformat(), t, None, "spotify_extended") for t in times]
    unfiltered = {"track-a": times}
    params_temporal = TemporalParams(event_count_floor=1, lift_floor=0.0)

    from music_intel_mcp.temporal import TemporalDerivation

    call_count = {"n": 0}
    real_derive = sweep.derive_temporal_roots

    def fake_derive(*args, **kwargs):
        result = real_derive(*args, **kwargs)
        call_count["n"] += 1
        if call_count["n"] == 2:
            from music_intel_mcp.models import Epoch

            perturbed = Epoch(
                id="perturbed",
                range=(datetime(2020, 1, 1, tzinfo=UTC), datetime(2020, 2, 1, tzinfo=UTC)),
                n_events=999,
            )
            return TemporalDerivation(
                outcome=result.outcome,
                epochs=[perturbed],
                epoch_presence=result.epoch_presence,
            )
        return result

    monkeypatch.setattr(sweep, "derive_temporal_roots", fake_derive)
    monkeypatch.setattr(sweep, "FLOOR_CONFIGS", [("a", 0, False), ("b", 30_000, False)])

    from music_intel_mcp.models import MethodParams

    params = MethodParams(temporal=params_temporal, epochs=EpochParams(), validation=VP_OPEN)

    with pytest.raises(EpochInvarianceViolation):
        sweep._run_floors(members, rows, unfiltered, CTX, params)


# --------------------------------------------------------------------------- #
# 5. evening-peak criterion tolerance (#98 CRITIC loopback)
# --------------------------------------------------------------------------- #


def _hist_with_peak_start(start: int) -> dict[str, int]:
    hist = {str(h): 1 for h in range(24)}
    for i in range(3):
        hist[str((start + i) % 24)] = 100
    return hist


def test_evening_peak_survives_exact_window():
    assert _evening_peak_survives(_hist_with_peak_start(16)) is True


def test_evening_peak_survives_within_one_hour_tolerance():
    # Real-data case that motivated the fix: true argmax at 17h, pre-registered
    # window at 16h — a 0.3% margin that the exact-match check couldn't survive.
    assert _evening_peak_survives(_hist_with_peak_start(17)) is True
    assert _evening_peak_survives(_hist_with_peak_start(15)) is True


def test_evening_peak_fails_outside_tolerance():
    assert _evening_peak_survives(_hist_with_peak_start(20)) is False


def test_evening_peak_fails_on_empty_histogram():
    assert _evening_peak_survives({str(h): 0 for h in range(24)}) is False


# --------------------------------------------------------------------------- #
# 6. rows on disk as the sweep goes (#315)
# --------------------------------------------------------------------------- #


@pytest.fixture
def small_sweep(monkeypatch, tmp_path):
    """The real CLI on 40 synthetic plays and three floors, with the upstream root given.
    Returns the arguments without ``--out``, and what each derivation found on disk:
    three calls in ``_run_floors``, then two (the halves) per floor in ``build_report``."""
    import sweep_validity_floor as sweep

    from music_intel_mcp.models import ListenEvent, TrackRef
    from music_intel_mcp.shared_store import canonical_track_id
    from music_intel_mcp.store import UserStore

    track = TrackRef(mbid="mbid-a", name="Track A", artist="Artist A")
    # Every other play is short, so that the floors differ: 40 valid plays at 0 ms, 20 above.
    events = [
        ListenEvent(
            track=track,
            played_at=datetime(2025, 1, 6 + i % 5, 2, i, tzinfo=UTC),
            source="spotify_extended",
            context=PlayContext(ms_played=200_000 if i % 2 else 1_000),
        )
        for i in range(40)
    ]
    data = tmp_path / "data"
    UserStore(root=data).replace_history(events)
    members = {"root": [canonical_track_id(track)]}
    monkeypatch.setattr(sweep, "_reconstruct_members", lambda *args: (members, {}, CTX, {}))
    monkeypatch.setattr(
        sweep, "FLOOR_CONFIGS", [("a", 0, False), ("b", 30_000, False), ("c", 60_000, False)]
    )
    on_disk = []
    real_derive = sweep.derive_temporal_roots

    def derive(*args, **kwargs):
        (path,) = tmp_path.rglob("sweep_floors.jsonl")
        lines = path.read_text(encoding="utf-8").splitlines()
        on_disk.append([json.loads(line) for line in lines])
        return real_derive(*args, **kwargs)

    monkeypatch.setattr(sweep, "derive_temporal_roots", derive)
    argv = ["--data-dir", str(data)]
    for flag in ("--ab-index", "--mb-index", "--shared-store-path"):
        argv += [flag, str(tmp_path / f"no{flag}")]
    return argv, on_disk


def test_a_floor_is_on_disk_before_the_next_one_starts(monkeypatch, tmp_path, small_sweep):
    import sweep_validity_floor as sweep

    argv, on_disk = small_sweep
    monkeypatch.setenv("EXP_CHANNELS_DIR", str(tmp_path))

    assert sweep.main(argv) == 0

    assert len(on_disk) == 9
    tables = on_disk[2]  # the third floor starts
    assert [row["floor"] for row in tables] == ["a", "b"]
    key = "root|night|weekday|winter"
    assert [row["candidate_table"][key]["evidence_count"] for row in tables] == [40, 20]
    entries = on_disk[7][3:]  # the third floor's entry of the report starts
    assert [(row["floor"], row["n_valid_plays"]) for row in entries] == [("a", 40), ("b", 20)]
    # Together a floor's two rows are its entry in the report, which lands in the run folder too.
    report = json.loads((tmp_path / "sweep_report.json").read_text(encoding="utf-8"))
    assert {"floor": "a", **report["floors"]["a"]} == {**tables[0], **entries[0]}


def test_outside_exp_run_out_is_required_and_the_rows_go_beside_it(
    monkeypatch, tmp_path, capsys, small_sweep
):
    import sweep_validity_floor as sweep

    argv, _on_disk = small_sweep
    monkeypatch.delenv("EXP_CHANNELS_DIR", raising=False)

    with pytest.raises(SystemExit):
        sweep.main(argv)
    assert "the following arguments are required: --out" in capsys.readouterr().err

    out = tmp_path / "reports" / "sweep.json"
    assert sweep.main([*argv, "--out", str(out)]) == 0
    assert set(json.loads(out.read_text(encoding="utf-8"))["floors"]) == {"a", "b", "c"}
    rows = (out.parent / "sweep_floors.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["floor"] for row in rows] == ["a", "b", "c", "a", "b", "c"]
