"""Honest-empty analyzer + generated_from correctness, and the end-to-end
audio stage (#63) wired through `analyze`."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from music_intel_mcp.analyzer import _group_and_seed, _is_user_initiated, _temporal_plays, analyze
from music_intel_mcp.audio import InMemoryAudioFeatureSource
from music_intel_mcp.automated_playback import AUTOMATED_PLAYBACK_SOURCE
from music_intel_mcp.identity import (
    IdentityResolver,
    InMemoryIsrcMbidIndex,
    InMemorySpotifyIsrcSource,
)
from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.models import (
    AudioParams,
    ListenEvent,
    MethodParams,
    PlayContext,
    RootProfile,
    SceneParams,
    TrackRef,
    ValidationParams,
)
from music_intel_mcp.scene import InMemoryTagSource
from music_intel_mcp.shared_store import AudioFeatures, InMemorySharedStore, TrackTag
from music_intel_mcp.store import AudioAnalysisRecord
from music_intel_mcp.timbre import TimbreSource

FIXED_NOW = datetime(2026, 6, 9, 12, 0, 0, tzinfo=UTC)

# Relaxed thresholds open the temporal gate on a small fixture (see test_audio).
AUDIO_METHOD_PARAMS = MethodParams(
    audio=AudioParams(min_cluster_size=5, min_samples=2),
    validation=ValidationParams(
        N_THRESHOLD=5, T_THRESHOLD_DAYS=5, evidence_count_floor=5, confidence_floor=0.5
    ),
)
EARLY = datetime(2025, 1, 20, tzinfo=UTC)
LATE = datetime(2025, 5, 20, tzinfo=UTC)


def _load(history_sample_path):
    lines = history_sample_path.read_text("utf-8").splitlines()
    return [ListenEvent.model_validate_json(ln) for ln in lines if ln.strip()]


def test_analyze_empty_input_is_honest_empty():
    profile = analyze([], user_id="u", generated_at=FIXED_NOW)
    assert isinstance(profile, RootProfile)
    assert profile.roots == []
    assert profile.tendencies == []
    assert profile.epochs == []
    assert profile.generated_from.n_events == 0
    assert profile.generated_from.n_unique_tracks == 0
    assert profile.generated_from.history_range is None
    assert profile.model_maturity == "proxy"


def test_generated_from_counts_match_fixture(history_sample_path):
    events = _load(history_sample_path)
    profile = analyze(events, user_id="test-user", generated_at=FIXED_NOW)
    gf = profile.generated_from
    assert gf.n_events == 5
    # 3 unique tracks: spotify AAA (x2), isrc USABC... (x2), mbid 1111... (x1)
    assert gf.n_unique_tracks == 3
    assert gf.data_sources == ["ifttt_csv", "lastfm"]
    assert gf.history_range is not None
    earliest, latest = gf.history_range
    assert earliest.year == 2025 and earliest.month == 1
    assert latest.month == 3
    assert gf.history_span_days == (latest - earliest).days
    # honest coverage: no enricher has run
    assert gf.coverage_per_category["audio"] == 0.0
    assert gf.coverage_per_category["temporal"] == 1.0


def test_snapshot_id_embeds_user_and_timestamp():
    profile = analyze([], user_id="test-user", generated_at=FIXED_NOW)
    assert profile.snapshot_id.startswith("test-user/")
    assert "2026-06-09" in profile.snapshot_id


# --------------------------------------------------------------------------- #
# Audio stage end-to-end (#63): events -> seed -> enrich -> cluster -> roots
# --------------------------------------------------------------------------- #


def _audio_events_and_source():
    """Two tight feature blobs over 12 MBID-bearing tracks; each track is played
    once in each history half (balanced -> high temporal stability)."""
    source: dict[str, AudioFeatures] = {}
    events: list[ListenEvent] = []
    for label, base in (("low", (78, 0.18, 0.22, 0.28)), ("high", (170, 0.88, 0.80, 0.83))):
        for i in range(6):
            mbid = f"{label}-{i}"
            bpm, energy, valence, dance = base
            source[mbid] = AudioFeatures(
                bpm=bpm + i * 0.4,
                energy=energy + i * 0.004,
                valence=valence + i * 0.004,
                danceability=dance + i * 0.004,
                acousticness=0.5,
                instrumentalness=0.1,
                source="synthetic",
            )
            track = TrackRef(mbid=mbid, name=f"{label} {i}", artist="A")
            for played_at in (EARLY, LATE):
                events.append(ListenEvent(track=track, played_at=played_at, source="lastfm"))
    return events, InMemoryAudioFeatureSource(source)


def test_analyze_runs_audio_stage_when_store_and_source_supplied():
    events, source = _audio_events_and_source()
    store = InMemorySharedStore()  # empty -> analyze seeds it from the events

    profile = analyze(
        events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        method_params=AUDIO_METHOD_PARAMS,
        shared_store=store,
        audio_source=source,
    )

    assert len(profile.roots) == 2
    assert {r.category for r in profile.roots} == {"audio"}
    assert {r.id for r in profile.roots} == {"r-audio-1", "r-audio-2"}
    # every track enriched -> full audio coverage, reflected in generated_from
    assert profile.generated_from.coverage_per_category["audio"] == 1.0
    # descriptor carries the four bands
    bands = {r.structural_descriptor["bpm_band"] for r in profile.roots}
    assert bands == {"low", "high"}


def test_analyze_without_audio_source_stays_honest_empty():
    events, _ = _audio_events_and_source()
    profile = analyze(events, user_id="test-user", generated_at=FIXED_NOW)
    assert profile.roots == []
    assert profile.generated_from.coverage_per_category["audio"] == 0.0


def test_analyze_surfaces_audio_enrichment_diagnostics(history_sample_path):
    """#87 AC-E: the enrichment buckets (enriched / missing_features / no_mbid)
    reach the persisted RootProfile so full-library MBID coverage and
    P(features|MBID) are measurable off a stored profile — not lost inside the
    analyzer. Mixed fixture: 1 MBID track the source covers (enriched), 1 MBID
    track it does not (missing_features), 1 name-only track (no_mbid)."""
    events = [
        ListenEvent(track=TrackRef(mbid="has", name="h", artist="A"), played_at=EARLY, source="s"),
        ListenEvent(track=TrackRef(mbid="gap", name="g", artist="A"), played_at=EARLY, source="s"),
        ListenEvent(track=TrackRef(name="n", artist="A"), played_at=EARLY, source="s"),
    ]
    source = InMemoryAudioFeatureSource(
        {"has": AudioFeatures(bpm=120, energy=0.5, valence=0.5, danceability=0.5, source="syn")}
    )

    profile = analyze(
        events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        shared_store=InMemorySharedStore(),
        audio_source=source,
    )

    diag = profile.generated_from.enrichment_diagnostics["audio"]
    assert diag == {"enriched": 1, "already_present": 0, "missing_features": 1, "no_mbid": 1}
    # MBID coverage and P(features|MBID) derive from the surfaced buckets.
    total = sum(diag.values())
    assert (total - diag["no_mbid"]) / total == 2 / 3  # 2 of 3 tracks carry an MBID


def test_analyze_without_enricher_reports_no_diagnostics():
    """Honest-empty: no audio source wired -> no audio diagnostics fabricated."""
    profile = analyze(
        [ListenEvent(track=TrackRef(mbid="m", name="n", artist="A"), played_at=EARLY, source="s")],
        user_id="test-user",
        generated_at=FIXED_NOW,
    )
    assert "audio" not in profile.generated_from.enrichment_diagnostics


# --------------------------------------------------------------------------- #
# P9 resolver -> analyze bridge (#87 AC-C): events carry only a spotify_id; the
# MBID the enricher joins on lives behind the identity waterfall. Without the
# bridge audio stays 0%; with it, the resolved MBID unblocks enrichment.
# --------------------------------------------------------------------------- #


def _spotify_only_audio_events_and_sources():
    """The `_audio_events_and_source` fixture, re-expressed as the real history
    shape: every event carries ONLY a spotify_id. The MBID (which the audio
    source is keyed by) is reachable only through spotify_id -> ISRC -> MBID, so
    a resolver is the sole path to enrichment."""
    features: dict[str, AudioFeatures] = {}
    spotify_to_isrc: dict[str, str] = {}
    isrc_to_mbid: dict[str, str] = {}
    events: list[ListenEvent] = []
    for label, base in (("low", (78, 0.18, 0.22, 0.28)), ("high", (170, 0.88, 0.80, 0.83))):
        for i in range(6):
            mbid, sid, isrc = f"{label}-{i}", f"S-{label}-{i}", f"I-{label}-{i}"
            spotify_to_isrc[sid] = isrc
            isrc_to_mbid[isrc] = mbid
            bpm, energy, valence, dance = base
            features[mbid] = AudioFeatures(
                bpm=bpm + i * 0.4,
                energy=energy + i * 0.004,
                valence=valence + i * 0.004,
                danceability=dance + i * 0.004,
                acousticness=0.5,
                instrumentalness=0.1,
                source="synthetic",
            )
            track = TrackRef(spotify_id=sid, name=f"{label} {i}", artist="A")
            for played_at in (EARLY, LATE):
                events.append(
                    ListenEvent(track=track, played_at=played_at, source="spotify_extended")
                )
    resolver = IdentityResolver(
        InMemoryIsrcMbidIndex(isrc_to_mbid),
        spotify_source=InMemorySpotifyIsrcSource(spotify_to_isrc),
    )
    return events, InMemoryAudioFeatureSource(features), resolver


def test_analyze_bridges_resolver_output_into_audio_enrichment():
    """With a resolver wired, spotify-only events are walked to their MBID and
    enriched — audio roots surface where the raw ingest identity had none."""
    events, source, resolver = _spotify_only_audio_events_and_sources()
    store = InMemorySharedStore()

    profile = analyze(
        events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        method_params=AUDIO_METHOD_PARAMS,
        shared_store=store,
        audio_source=source,
        resolver=resolver,
    )

    assert len(profile.roots) == 2
    assert {r.category for r in profile.roots} == {"audio"}
    assert profile.generated_from.coverage_per_category["audio"] == 1.0
    assert {r.structural_descriptor["bpm_band"] for r in profile.roots} == {"low", "high"}


def test_analyze_spotify_only_without_resolver_stays_honest_empty():
    """The control: the same spotify-only events, no resolver -> the raw
    ingest identity carries no MBID -> audio is honest-empty. Proves the bridge
    is the thing that unblocks enrichment, not the fixture."""
    events, source, _ = _spotify_only_audio_events_and_sources()
    profile = analyze(
        events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        method_params=AUDIO_METHOD_PARAMS,
        shared_store=InMemorySharedStore(),
        audio_source=source,
    )
    assert profile.roots == []
    assert profile.generated_from.coverage_per_category["audio"] == 0.0


def test_group_and_seed_rekeys_and_merges_by_resolved_mbid():
    """F7 key-space rebuild: events with *different* raw identities that resolve
    to the same MBID collapse onto one ``mbid:``-keyed group with merged plays,
    and the seeded record carries the resolved MBID for the enricher to join."""
    resolver = IdentityResolver(
        InMemoryIsrcMbidIndex({"I-1": "M-1"}),
        spotify_source=InMemorySpotifyIsrcSource({"S-1": "I-1"}),
    )
    events = [
        ListenEvent(
            track=TrackRef(spotify_id="S-1", name="n", artist="a"),
            played_at=EARLY,
            source="spotify_extended",
        ),
        ListenEvent(
            track=TrackRef(isrc="I-1", name="n", artist="a"),
            played_at=LATE,
            source="lastfm",
        ),
    ]
    store = InMemorySharedStore()

    plays, unique_ids = _group_and_seed(events, store, FIXED_NOW, resolver)

    assert unique_ids == ["mbid:M-1"]  # both raw ids rebuilt onto the MBID
    assert plays["mbid:M-1"] == [EARLY, LATE]  # plays merged, not two groups
    seeded = store.get_tracks(["mbid:M-1"])["mbid:M-1"]
    assert seeded.mbid == "M-1"


def test_group_and_seed_without_resolver_keeps_raw_identity():
    """No resolver -> the raw ingest identity is preserved unchanged (the
    honest-empty V0 path); a spotify-only event stays ``spotify:``-keyed."""
    events = [
        ListenEvent(
            track=TrackRef(spotify_id="S-1", name="n", artist="a"),
            played_at=EARLY,
            source="spotify_extended",
        )
    ]
    plays, unique_ids = _group_and_seed(events, InMemorySharedStore(), FIXED_NOW)
    assert unique_ids == ["spotify:S-1"]
    assert plays["spotify:S-1"] == [EARLY]


# --------------------------------------------------------------------------- #
# Scene stage end-to-end (#64): events -> seed -> tag-enrich -> NMF -> roots
# --------------------------------------------------------------------------- #

SCENE_METHOD_PARAMS = MethodParams(
    scene=SceneParams(K_grid_explored=[2]),
    validation=ValidationParams(
        N_THRESHOLD=5, T_THRESHOLD_DAYS=5, evidence_count_floor=5, confidence_floor=0.5
    ),
)
_SCENE_TAGS = {
    "metal": ["metal", "thrash", "heavy"],
    "jazz": ["jazz", "bebop", "swing"],
}


def _scene_events_and_source():
    """Two coherent tag blobs over 12 tracks; each played in both history halves."""
    mapping: dict[tuple[str, str], list[TrackTag]] = {}
    events: list[ListenEvent] = []
    for label, tags in _SCENE_TAGS.items():
        artist = f"{label}-band"
        for i in range(6):
            name = f"{label} {i}"
            mapping[(artist, name)] = [TrackTag(tag=t, weight=1.0, source="lastfm") for t in tags]
            track = TrackRef(mbid=f"{label}-{i}", name=name, artist=artist)
            for played_at in (EARLY, LATE):
                events.append(ListenEvent(track=track, played_at=played_at, source="lastfm"))
    return events, InMemoryTagSource(mapping)


def test_analyze_runs_scene_stage_when_store_and_tag_source_supplied():
    events, tag_source = _scene_events_and_source()
    store = InMemorySharedStore()

    profile = analyze(
        events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        method_params=SCENE_METHOD_PARAMS,
        shared_store=store,
        tag_source=tag_source,
    )

    assert len(profile.roots) == 2
    assert {r.category for r in profile.roots} == {"scene"}
    assert {r.id for r in profile.roots} == {"r-scene-1", "r-scene-2"}
    assert profile.generated_from.coverage_per_category["scene"] == 1.0
    # the chosen K is recorded back into method_params for provenance
    assert profile.method_params.scene.K_selected == 2


def test_analyze_does_not_mutate_caller_method_params():
    events, tag_source = _scene_events_and_source()
    analyze(
        events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        method_params=SCENE_METHOD_PARAMS,
        shared_store=InMemorySharedStore(),
        tag_source=tag_source,
    )
    # recording K_selected on the deep copy must not touch the module-level params
    assert SCENE_METHOD_PARAMS.scene.K_selected is None


def test_analyze_without_tag_source_stays_honest_empty_scene():
    events, _ = _scene_events_and_source()
    profile = analyze(events, user_id="test-user", generated_at=FIXED_NOW)
    assert profile.roots == []
    assert profile.generated_from.coverage_per_category["scene"] == 0.0


def test_analyze_runs_audio_and_scene_together():
    """Both enrichers wired → both categories surface in one profile, on the same
    seeded store."""
    audio_events, audio_source = _audio_events_and_source()
    scene_events, tag_source = _scene_events_and_source()
    params = MethodParams(
        audio=AudioParams(min_cluster_size=5, min_samples=2),
        scene=SceneParams(K_grid_explored=[2]),
        validation=ValidationParams(
            N_THRESHOLD=5, T_THRESHOLD_DAYS=5, evidence_count_floor=5, confidence_floor=0.5
        ),
    )
    store = InMemorySharedStore()

    profile = analyze(
        audio_events + scene_events,
        user_id="test-user",
        generated_at=FIXED_NOW,
        method_params=params,
        shared_store=store,
        audio_source=audio_source,
        tag_source=tag_source,
    )

    categories = {r.category for r in profile.roots}
    assert categories == {"audio", "scene"}
    # 24 tracks total; each enricher covers only its own 12 → honest 0.5 each
    assert profile.generated_from.coverage_per_category["audio"] == 0.5
    assert profile.generated_from.coverage_per_category["scene"] == 0.5


# --------------------------------------------------------------------------- #
# Local-timezone temporal-seed builder (#90 AC2/AC4, decision 498eb9d1).
# `_temporal_plays` reads played_at/context/source straight off the events (NOT
# the audio/scene `plays` map, already UTC-coerced) and returns two play maps,
# both keyed by resolved canonical id and holding naive *local wall-clock*
# datetimes: a validity-filtered map (feeds lift/buckets) and an unfiltered map
# (feeds epoch detection only).
# --------------------------------------------------------------------------- #

_KZ_TRACK = TrackRef(spotify_id="S", name="n", artist="a")


def test_spotify_extended_localized_by_conn_country_honors_dst_transition():
    """A KZ play straddling the 2024-03-01 UTC+6→+5 change bucketizes to a
    *different* local hour on each side — the whole point of a real IANA region
    (Asia/Almaty) over a frozen offset. 23:30 UTC → 05:30 (Feb, +6) vs 04:30
    (Apr, +5)."""
    feb = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 2, 15, 23, 30, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(conn_country="KZ"),
    )
    apr = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 15, 23, 30, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(conn_country="KZ"),
    )
    _filtered, unfiltered = _temporal_plays([feb, apr], None, {})
    times = sorted(unfiltered["spotify:S"])
    assert [t.hour for t in times] == [5, 4]
    # naive local wall-clock — the shift already applied, no tz left to re-apply
    assert all(t.tzinfo is None for t in times)


def test_ifttt_plays_are_left_unshifted():
    """IFTTT timestamps are already local wall-clock (source-scoped, #76) — the
    builder must NOT shift them, only strip any tz for cross-source comparability."""
    ev = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 2, 15, 23, 30),
        source="ifttt",
        context=None,
    )
    _filtered, unfiltered = _temporal_plays([ev], None, {})
    t = unfiltered["spotify:S"][0]
    assert (t.hour, t.minute) == (23, 30)
    assert t.tzinfo is None


def test_unmapped_conn_country_falls_back_to_user_modal_zone():
    """A spotify_extended play whose conn_country is null/unmapped is shifted by
    the user's *own* modal mapped zone (here KZ → Asia/Almaty), never raw UTC and
    never a hardcoded default."""
    kz = [
        ListenEvent(
            track=_KZ_TRACK,
            played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
            source="spotify_extended",
            context=PlayContext(conn_country="KZ"),
        )
        for _ in range(3)
    ]
    unknown = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 15, 23, 30, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(conn_country=None),
    )
    _filtered, unfiltered = _temporal_plays([*kz, unknown], None, {})
    # the unmapped play at Apr-15 23:30 UTC → Almaty (+5) → Apr-16 04:30, hour 4
    unknown_local = [t for t in unfiltered["spotify:S"] if (t.month, t.day) == (4, 16)]
    assert len(unknown_local) == 1
    assert unknown_local[0].hour == 4


def test_account_history_plays_are_utc_shifted_like_spotify_extended():
    """``spotify_account_history`` (#103) is honestly UTC-stamped like
    ``spotify_extended`` (its own docstring: verified against 8,197 real plays
    with zero drift) — it must be shifted, not treated as already-local
    wall-clock like ifttt. It carries no ``conn_country`` of its own, so it
    falls back to the user's modal mapped zone from their spotify_extended
    plays (here KZ -> Asia/Almaty)."""
    modal_seed = [
        ListenEvent(
            track=_KZ_TRACK,
            played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
            source="spotify_extended",
            context=PlayContext(conn_country="KZ"),
        )
        for _ in range(3)
    ]
    account_history_play = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 15, 23, 30, tzinfo=UTC),
        source="spotify_account_history",
        context=PlayContext(ms_played=1000),
    )
    _filtered, unfiltered = _temporal_plays([*modal_seed, account_history_play], None, {})
    # Apr-15 23:30 UTC -> Almaty (+5) -> Apr-16 04:30, hour 4 — same shift as a
    # spotify_extended play at the same instant would get.
    shifted = [t for t in unfiltered["spotify:S"] if (t.month, t.day) == (4, 16)]
    assert len(shifted) == 1
    assert shifted[0].hour == 4
    assert shifted[0].tzinfo is None


def test_no_mapped_rows_leaves_spotify_plays_in_raw_utc():
    """When the user has ZERO mapped rows there is no modal zone to borrow, so a
    spotify_extended play is left in raw UTC wall-clock rather than guessing."""
    ev = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 2, 15, 23, 30, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(conn_country="ZZ"),  # unmapped, and the only row
    )
    _filtered, unfiltered = _temporal_plays([ev], None, {})
    assert unfiltered["spotify:S"][0].hour == 23  # unshifted


def test_validity_filter_applies_to_filtered_map_only():
    """The dual maps diverge exactly on validity: the unfiltered map keeps every
    play (epoch detection), the filtered map drops <30s and skipped plays (lift)."""
    good = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(ms_played=200_000, conn_country="KZ"),
    )
    short = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 11, 12, 0, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(ms_played=1_000, conn_country="KZ"),
    )
    skipped = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 12, 12, 0, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(skipped=True, conn_country="KZ"),
    )
    filtered, unfiltered = _temporal_plays([good, short, skipped], None, {})
    assert len(unfiltered["spotify:S"]) == 3
    assert len(filtered["spotify:S"]) == 1


def test_temporal_plays_keys_by_resolved_mbid():
    """Grouping is by *resolved* canonical id, sharing the resolve cache with
    `_group_and_seed` so the dump is not re-walked."""
    resolver = IdentityResolver(
        InMemoryIsrcMbidIndex({"I-1": "M-1"}),
        spotify_source=InMemorySpotifyIsrcSource({"S-1": "I-1"}),
    )
    ev = ListenEvent(
        track=TrackRef(spotify_id="S-1", name="n", artist="a"),
        played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
        source="spotify_extended",
        context=PlayContext(conn_country="KZ"),
    )
    cache: dict = {}
    _filtered, unfiltered = _temporal_plays([ev], resolver, cache)
    assert list(unfiltered) == ["mbid:M-1"]
    assert cache  # populated for reuse by _group_and_seed


def test_temporal_plays_logs_unshifted_count_split_by_source(caplog):
    """AC4 observability: the count of unshifted plays is logged per source, so
    the IFTTT traveler-smear residual is visible."""
    events = [
        ListenEvent(
            track=_KZ_TRACK,
            played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
            source="spotify_extended",
            context=PlayContext(conn_country="KZ"),
        ),  # shifted
        ListenEvent(track=_KZ_TRACK, played_at=datetime(2024, 4, 10, 12, 0), source="ifttt"),
        ListenEvent(track=_KZ_TRACK, played_at=datetime(2024, 4, 11, 12, 0), source="ifttt"),
    ]
    with caplog.at_level(logging.INFO, logger="music_intel_mcp.analyzer"):
        _temporal_plays(events, None, {})
    msg = " ".join(r.getMessage() for r in caplog.records)
    # Both IFTTT plays are counted under their source; the shifted
    # spotify_extended play is not part of the unshifted split at all.
    assert "'ifttt': 2" in msg
    assert "spotify_extended" not in msg


# --------------------------------------------------------------------------- #
# #129: agent-originated plays excluded from taste analytics by default
# --------------------------------------------------------------------------- #


def test_is_user_initiated_driven_by_origin_tag_not_heuristic():
    """AC4: the predicate checks the exact source tag from #128's AC, no
    guessing based on duration/skip/context."""
    assert _is_user_initiated("spotify_extended") is True
    assert _is_user_initiated(AUTOMATED_PLAYBACK_SOURCE) is False


def test_group_and_seed_excludes_agent_originated_plays_by_default():
    """AC1: an automated-playback play contributes no evidence to the
    audio/scene seed set or play map by default."""
    events = [
        ListenEvent(
            track=TrackRef(spotify_id="S-1", name="n", artist="a"),
            played_at=EARLY,
            source=AUTOMATED_PLAYBACK_SOURCE,
        )
    ]
    plays, unique_ids = _group_and_seed(events, InMemorySharedStore(), FIXED_NOW)
    assert plays == {}
    assert unique_ids == []


def test_group_and_seed_opt_in_override_includes_agent_originated_plays():
    """AC2: the opt-in override (off by default) counts agent-originated
    plays when explicitly requested."""
    events = [
        ListenEvent(
            track=TrackRef(spotify_id="S-1", name="n", artist="a"),
            played_at=EARLY,
            source=AUTOMATED_PLAYBACK_SOURCE,
        )
    ]
    plays, unique_ids = _group_and_seed(
        events, InMemorySharedStore(), FIXED_NOW, exclude_agent_originated=False
    )
    assert unique_ids == ["spotify:S-1"]
    assert plays["spotify:S-1"] == [EARLY]


def test_temporal_plays_excludes_agent_originated_plays_by_default():
    """AC1: an automated-playback play is dropped from both the filtered and
    unfiltered temporal maps by default -- it's not organic listening signal
    for lift/buckets *or* epoch detection."""
    ev = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
        source=AUTOMATED_PLAYBACK_SOURCE,
        context=PlayContext(ms_played=200_000, conn_country="KZ"),
    )
    filtered, unfiltered = _temporal_plays([ev], None, {})
    assert filtered == {}
    assert unfiltered == {}


def test_temporal_plays_composes_origin_exclusion_with_validity_filter():
    """AC3: the composed case -- an automated-playback play that PASSES
    MIN_VALID_MS validity is still excluded from the filtered map by origin
    (default). With the origin override off, that same play's validity is
    still evaluated independently: a long automated play survives, a short
    one is dropped by `_is_valid` alone -- proving neither filter
    short-circuits the other."""
    long_agent_play = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 10, 12, 0, tzinfo=UTC),
        source=AUTOMATED_PLAYBACK_SOURCE,
        context=PlayContext(ms_played=200_000, conn_country="KZ"),
    )
    short_agent_play = ListenEvent(
        track=_KZ_TRACK,
        played_at=datetime(2024, 4, 11, 12, 0, tzinfo=UTC),
        source=AUTOMATED_PLAYBACK_SOURCE,
        context=PlayContext(ms_played=1_000, conn_country="KZ"),
    )

    # Default: origin exclusion wins regardless of validity -- neither play
    # reaches the filtered map, but validity-passing plays still populate
    # nothing at all (both maps empty, origin gate runs first).
    filtered, unfiltered = _temporal_plays([long_agent_play, short_agent_play], None, {})
    assert filtered == {}
    assert unfiltered == {}

    # Opt-in override off origin exclusion: validity now applies on its own
    # merits -- the long play survives, the short one is dropped by
    # `_is_valid` alone, proving the two filters compose independently.
    filtered, unfiltered = _temporal_plays(
        [long_agent_play, short_agent_play], None, {}, exclude_agent_originated=False
    )
    assert len(unfiltered["spotify:S"]) == 2  # both present pre-validity
    assert len(filtered["spotify:S"]) == 1  # only the long one is valid


def test_analyze_default_excludes_agent_originated_from_audio_evidence():
    """AC1 end-to-end: an automated-playback-only track contributes zero
    audio-stage evidence by default, even with a store+source wired."""
    events = [
        ListenEvent(
            track=TrackRef(spotify_id="S-1", name="n", artist="a"),
            played_at=EARLY,
            source=AUTOMATED_PLAYBACK_SOURCE,
        )
    ]
    store = InMemorySharedStore()
    audio_source = InMemoryAudioFeatureSource({})
    profile = analyze(
        events,
        user_id="u1",
        generated_at=FIXED_NOW,
        method_params=AUDIO_METHOD_PARAMS,
        shared_store=store,
        audio_source=audio_source,
    )
    assert profile.generated_from.n_unique_tracks == 1  # raw ingest count unaffected
    assert store.get_tracks(["spotify:S-1"]) == {}  # never seeded -- zero evidence


# --------------------------------------------------------------------------- #
# Timbre stage (#264): analyze() derives timbre roots from (root ∪ pool) ∩
# history at the current embedding version
# --------------------------------------------------------------------------- #


def _timbre_listen(spotify_id: str, *, source: str = "test") -> ListenEvent:
    return ListenEvent(
        track=TrackRef(spotify_id=spotify_id, name=spotify_id, artist="artist"),
        played_at=EARLY,
        source=source,
    )


def _timbre_record(track_id: str, embedding: list[float], tag: str) -> AudioAnalysisRecord:
    return AudioAnalysisRecord(
        track_id=track_id,
        embedding=embedding,
        tags={tag: 0.9},
        model_version=EMBEDDING_SPACE_VERSION,
    )


def _two_timbre_neighbourhoods() -> tuple[list[ListenEvent], list[AudioAnalysisRecord]]:
    """Six listened tracks in two tight embedding neighbourhoods, 3 + 3."""
    events = [_timbre_listen(f"a{i}") for i in range(3)] + [
        _timbre_listen(f"b{i}") for i in range(3)
    ]
    records = [
        _timbre_record(f"spotify:a{i}", [0.0 + 0.001 * i, 0.0], "genre---electronic")
        for i in range(3)
    ] + [
        _timbre_record(f"spotify:b{i}", [10.0 + 0.001 * i, 10.0], "genre---rock") for i in range(3)
    ]
    return events, records


# AC2: the profile carries timbre roots built from the selected records only.
# A pool record of a track this participant never played sits inside the
# electronic neighbourhood; had it been clustered, that root would hold 4
# tracks, not 3.
def test_analyze_derives_timbre_roots_from_history_records_only():
    events, records = _two_timbre_neighbourhoods()
    foreign = _timbre_record("spotify:other", [0.0005, 0.0], "genre---electronic")

    profile = analyze(
        events,
        user_id="u",
        generated_at=FIXED_NOW,
        timbre_source=TimbreSource(records=[foreign, *records]),
    )

    timbre = [root for root in profile.roots if root.category == "timbre"]
    sizes = {root.structural_descriptor["label"]: root.evidence.cluster_size for root in timbre}
    assert sizes == {"Electronic": 3, "Rock": 3}
    sampled = {s["track_id"] for root in timbre for s in root.evidence.sample_tracks}
    assert "spotify:other" not in sampled


# AC3: no record survives the intersection -> no timbre roots, and the reason
# is in quality_log (transparent rejection), with the counts behind it.
def test_analyze_logs_an_empty_timbre_intersection():
    events = [_timbre_listen("a0")]
    records = [
        _timbre_record("spotify:other", [0.0, 0.0], "genre---rock"),
        AudioAnalysisRecord(track_id="spotify:a0", embedding=[0.0, 0.0], tags={}),
    ]

    profile = analyze(
        events, user_id="u", generated_at=FIXED_NOW, timbre_source=TimbreSource(records=records)
    )

    assert [root for root in profile.roots if root.category == "timbre"] == []
    entry = next(e for e in profile.quality_log if e.category == "timbre")
    assert entry.failed_test == "empty_intersection"
    assert entry.details["candidates"] == 2
    assert entry.details["stale_version"] == 1
    assert entry.details["outside_history"] == 1
    assert entry.details["embedding_version"] == EMBEDDING_SPACE_VERSION


# Transparent rejection, the other way to get no timbre root: records were
# selected but HDBSCAN found no cluster among them.
def test_analyze_logs_timbre_records_that_formed_no_cluster():
    events = [_timbre_listen("a0"), _timbre_listen("a1")]
    records = [
        _timbre_record("spotify:a0", [0.0, 0.0], "genre---rock"),
        _timbre_record("spotify:a1", [5.0, 5.0], "genre---rock"),
    ]

    profile = analyze(
        events, user_id="u", generated_at=FIXED_NOW, timbre_source=TimbreSource(records=records)
    )

    assert [root for root in profile.roots if root.category == "timbre"] == []
    entry = next(e for e in profile.quality_log if e.category == "timbre")
    assert entry.failed_test == "no_clusters"
    assert entry.details["selected"] == 2
    assert entry.details["noise"] == 2


# AC4: timbre coverage lands where `music-intel purge` reads it, as a share of
# valid plays: 6 listened tracks, 5 with a current-version record -> 5/6.
def test_analyze_reports_timbre_coverage_in_generated_from():
    events, records = _two_timbre_neighbourhoods()

    profile = analyze(
        events,
        user_id="u",
        generated_at=FIXED_NOW,
        timbre_source=TimbreSource(records=records[1:]),
    )

    assert profile.generated_from.coverage_per_category["timbre"] == 5 / 6
    assert profile.generated_from.enrichment_diagnostics["timbre"] == {
        "candidates": 5,
        "stale_version": 0,
        "outside_history": 0,
        "other_window": 0,
        "selected": 5,
    }


def test_analyze_without_a_timbre_source_reports_no_timbre_coverage():
    events, _ = _two_timbre_neighbourhoods()

    profile = analyze(events, user_id="u", generated_at=FIXED_NOW)

    assert "timbre" not in profile.generated_from.coverage_per_category


# AC5: timbre roots are labelled proxy output, and so is the profile.
def test_analyze_labels_timbre_roots_proxy_preliminary():
    events, records = _two_timbre_neighbourhoods()

    profile = analyze(
        events, user_id="u", generated_at=FIXED_NOW, timbre_source=TimbreSource(records=records)
    )

    timbre = [root for root in profile.roots if root.category == "timbre"]
    assert len(timbre) == 2
    assert all(any("proxy / preliminary" in c for c in root.caveats) for root in timbre)
    assert profile.model_maturity == "proxy"


# #129 holds for timbre too: an automated-playback play is not this
# participant's listening, so its track is outside the timbre history.
def test_analyze_excludes_agent_originated_plays_from_timbre_history():
    events, records = _two_timbre_neighbourhoods()
    events = [*events[:5], _timbre_listen("b2", source=AUTOMATED_PLAYBACK_SOURCE)]

    profile = analyze(
        events, user_id="u", generated_at=FIXED_NOW, timbre_source=TimbreSource(records=records)
    )

    assert profile.generated_from.enrichment_diagnostics["timbre"]["outside_history"] == 1
    assert profile.generated_from.coverage_per_category["timbre"] == 1.0


# #269 D21: analyze() judges timbre roots against the run's own validation
# floors (method_params.validation), not the defaults. Each 3+3 cluster holds
# half the clustered tracks: it clears the default root floor (0.5) and fails
# a raised one.
def test_analyze_judges_timbre_roots_against_the_runs_validation_floors():
    events, records = _two_timbre_neighbourhoods()
    raised = MethodParams(
        validation=ValidationParams(
            coverage_floors={"root": 0.6, "tendency": 0.3, "artifact_suspect": 0.0}
        )
    )

    default = analyze(
        events, user_id="u", generated_at=FIXED_NOW, timbre_source=TimbreSource(records=records)
    )
    strict = analyze(
        events,
        user_id="u",
        generated_at=FIXED_NOW,
        method_params=raised,
        timbre_source=TimbreSource(records=records),
    )

    def passes(profile):
        return [r.validation_scores.coverage_pass for r in profile.roots if r.category == "timbre"]

    assert passes(default) == [True, True]
    assert passes(strict) == [False, False]
