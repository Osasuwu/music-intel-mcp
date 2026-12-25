"""V0 data schema — the canonical pydantic models.

Two cohesive concerns live here because both *are* the V0 contract every slice
reads and writes:

1. **Event schema** — source-agnostic listening event (`ListenEvent`). Track
   identity + timestamp + source tag + nullable play-context. Designed so the
   IFTTT extended-history source (which carries ms_played/skipped) and a thin
   Last.fm scrobble (which does not) both land without a schema rewrite.
2. **`RootProfile`** — the versioned artifact that *is* V0 output. Mirrors
   ``schemas/root_profile.v0.example.json`` (the canonical worked example);
   ``tests/test_models.py`` asserts the example validates against these models.

``method_params`` defaults live here as the single source of truth for the V0
threshold set. They are LOCKED for V0 (decision 8186bc56): validated accept-side
by synthetic fixtures and reject-side by the real run, but NOT empirically
calibrated — V0 produced zero real candidates to calibrate against (see #87).
Empirical calibration is deferred to V1 and is grill-gated.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------- #
# Event schema (source-agnostic listening event)
# --------------------------------------------------------------------------- #


class TrackRef(BaseModel):
    """Track identity. Every id is optional; identity resolution (#61) fills
    the waterfall spotify_id -> ISRC -> MBID. ``name``/``artist`` are the
    always-present human-readable fallback used when no id resolves."""

    model_config = ConfigDict(extra="forbid")

    spotify_id: str | None = None
    isrc: str | None = None
    mbid: str | None = None
    youtube_id: str | None = None
    name: str
    artist: str
    # Optional album title. Added for the Account Data explicit-signal layer
    # (#97) where the source carries it; back-compatible with pre-#97
    # history.jsonl lines and RootProfile sample tracks that omit it.
    album: str | None = None


class PlayContext(BaseModel):
    """Per-play context. Nullable as a whole (a scrobble source may omit it)
    and field-nullable within (a source may have ms_played but not skipped).

    ``incognito`` / ``conn_country`` are carried by the Spotify Extended Streaming
    History source (#89): the private-session flag and the ISO-3166 alpha-2
    country of the connection. Both are *carried, not yet acted on* — incognito is
    a lossless flag (no import-time filter, decision 83bd6f76) and conn_country is
    the raw input for local-timezone bucketize (wired in #90 via
    ``analyzer._temporal_plays`` + ``timezones.zone_for``, decision d2c1ff60).
    Every field stays independently nullable so the IFTTT and thin scrobble
    sources, which carry none of them, still validate."""

    model_config = ConfigDict(extra="forbid")

    ms_played: int | None = None
    skipped: bool | None = None
    incognito: bool | None = None
    conn_country: str | None = None


class ListenEvent(BaseModel):
    """One listening event from any source. The unit of the per-user history
    store (``data/history.jsonl``, one JSON object per line)."""

    model_config = ConfigDict(extra="forbid")

    track: TrackRef
    played_at: datetime
    source: str
    context: PlayContext | None = None


# --------------------------------------------------------------------------- #
# RootProfile — method_params (defaults = single source of truth for V0)
# --------------------------------------------------------------------------- #


class ValidationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    N_THRESHOLD: int = 1000
    T_THRESHOLD_DAYS: int = 180
    confidence_floor: float = 0.6
    temporal_stability_floor: float = 0.5
    evidence_count_floor: int = 50
    coverage_floors: dict[str, float] = Field(
        default_factory=lambda: {"root": 0.5, "tendency": 0.3, "artifact_suspect": 0.0}
    )


def _default_band_cutoffs() -> dict[str, tuple[float, float]]:
    # (low|mid, mid|high) cut points per clustered dim. v < lo -> low,
    # lo <= v < hi -> mid, v >= hi -> high. Placeholders; empirical calibration
    # deferred to V1 (0 audio clusters on V0 data — 0% MBID coverage; see #87).
    return {
        "bpm": (100.0, 140.0),
        "energy": (0.4, 0.66),
        "valence": (0.4, 0.66),
        "danceability": (0.4, 0.66),
    }


class AudioParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: str = "HDBSCAN"
    min_cluster_size: int = 50
    min_samples: int = 10
    # The full enrichment target — coverage = fraction of a cluster's tracks
    # carrying *every* one of these (drives evidence_coverage downgrade).
    feature_set: list[str] = Field(
        default_factory=lambda: [
            "bpm",
            "energy",
            "valence",
            "danceability",
            "acousticness",
            "instrumentalness",
        ]
    )
    # The dims that actually define the distance metric, the bands, and the raw
    # centroid. A track must carry all of these to enter clustering. Subset of
    # feature_set: the 2 it omits (acousticness/instrumentalness) are coverage
    # signal in V0, not yet cluster axes.
    cluster_features: list[str] = Field(
        default_factory=lambda: ["bpm", "energy", "valence", "danceability"]
    )
    band_cutoffs: dict[str, tuple[float, float]] = Field(default_factory=_default_band_cutoffs)
    sample_track_count: int = 5


class SceneParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: str = "NMF"
    K_selected: int | None = None
    K_grid_explored: list[int] = Field(default_factory=lambda: [3, 5, 8, 13])
    coherence_floor: float = 0.15
    tag_canonicalization: Any = None
    stop_tags_version: str = "v1"
    # Presentation counts (not thresholds): how many top tags drive the coherence
    # measure + descriptor, how many top artists to surface, how many sample
    # tracks per topic. Mirrors AudioParams.sample_track_count.
    coherence_top_n: int = 10
    top_artists_count: int = 5
    sample_track_count: int = 5


def _default_temporal_calendar() -> dict[str, Any]:
    return {
        "day_parts": {
            "morning": [6, 12],
            "day": [12, 18],
            "evening": [18, 23],
            "night": [23, 6],
        },
        "weekday_kind": {"weekday": [1, 5], "weekend": [6, 7]},
        "seasons": {
            "winter": [12, 2],
            "spring": [3, 5],
            "summer": [6, 8],
            "autumn": [9, 11],
        },
    }


class TemporalParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temporal_calendar: dict[str, Any] = Field(default_factory=_default_temporal_calendar)
    lift_floor: float = 1.3
    event_count_floor: int = 30


class EpochParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_days: int = 60
    step_days: int = 14
    ks_significance_threshold: float = 0.01


class MethodParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio: AudioParams = Field(default_factory=AudioParams)
    scene: SceneParams = Field(default_factory=SceneParams)
    temporal: TemporalParams = Field(default_factory=TemporalParams)
    epochs: EpochParams = Field(default_factory=EpochParams)
    validation: ValidationParams = Field(default_factory=ValidationParams)


# --------------------------------------------------------------------------- #
# RootProfile — top-level sections
# --------------------------------------------------------------------------- #


class GeneratedFrom(BaseModel):
    model_config = ConfigDict(extra="forbid")

    history_range: tuple[datetime, datetime] | None = None
    n_events: int = 0
    n_unique_tracks: int = 0
    history_span_days: int = 0
    data_sources: list[str] = Field(default_factory=list)
    coverage_per_category: dict[str, float] = Field(default_factory=dict)
    # Per-category enrichment bucket counts — the honest-measurement surface
    # (#87 AC-E). For "audio": how many considered tracks were enriched from the
    # source, already carried features, had an MBID the source lacked
    # (missing_features), or had no MBID to look up (no_mbid). Full-library MBID
    # coverage = (total - no_mbid) / total and P(features|MBID) both derive from
    # these — see GLOSSARY.md. Empty when no enricher ran (honest-empty), so a
    # missing category key means "not measured", never "measured zero".
    enrichment_diagnostics: dict[str, dict[str, int]] = Field(default_factory=dict)


class CategoryWeights(BaseModel):
    """Per-category 0..1 driver weight. Inert in V0 (recorded, unused —
    decision 7b3adb41). V0 default = {audio,temporal,scene}=1, others null.

    ``timbre`` defaults to 0.5, not 1.0 or null (#162): unlike audio/scene/
    temporal it has no ``Validator`` yet -- its roots' pass flags are computed
    against the floors (#269), but a failing root is not demoted -- so it is
    recorded as live but half-trusted until one exists."""

    model_config = ConfigDict(extra="forbid")

    audio: float | None = 1.0
    temporal: float | None = 1.0
    scene: float | None = 1.0
    timbre: float | None = 0.5
    career_phase: float | None = None
    lyrics: float | None = None
    structural: float | None = None
    context_chain: float | None = None


class TemporalStability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["evaluated", "not_evaluated"]
    score: float | None = None


class ValidationScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float
    temporal_stability: TemporalStability
    coverage_pass: bool
    confidence_pass: bool


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster_size: int
    cluster_share: float
    evidence_count: int
    sample_tracks: list[dict[str, Any]] = Field(default_factory=list)
    coverage: float


class Root(BaseModel):
    """A validated root. ``structural_descriptor`` is category-specific and
    free-form (the audio/scene/temporal pipelines each define their own shape);
    it is the machine-readable source of truth for what the root *is*."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: Literal["audio", "scene", "temporal", "timbre"]
    classification: Literal["root", "tendency"]
    structural_descriptor: dict[str, Any]
    evidence: Evidence
    validation_scores: ValidationScores
    epoch_presence: dict[str, float] = Field(default_factory=dict)
    actionability_hint: str | None = None
    curator_prose: str | None = None
    caveats: list[str] = Field(default_factory=list)


class Tendency(Root):
    """Structurally identical to ``Root`` plus ``failed_tests`` — separated by
    section for cheap downstream dispatch, not by flag."""

    failed_tests: list[str] = Field(default_factory=list)


class Epoch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    range: tuple[datetime, datetime]
    n_events: int
    change_point_in_significance: float | None = None
    dominant_roots: list[str] = Field(default_factory=list)


class QualityLogEntry(BaseModel):
    """A transparently-rejected candidate. Mandatory under the
    transparent-rejection invariant — nothing is silently dropped."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    category: str
    failed_test: str
    details: dict[str, Any] = Field(default_factory=dict)


class Analytics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    novelty_curve: Any = None
    cluster_share_over_time: Any = None


class RootProfile(BaseModel):
    """The V0 output artifact. Source of truth for every downstream consumer."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["v0"] = "v0"
    model_maturity: Literal["proxy", "full"] = "proxy"
    snapshot_id: str
    user_id: str
    generated_from: GeneratedFrom
    category_weights: CategoryWeights = Field(default_factory=CategoryWeights)
    method_params: MethodParams = Field(default_factory=MethodParams)
    roots: list[Root] = Field(default_factory=list)
    tendencies: list[Tendency] = Field(default_factory=list)
    epochs: list[Epoch] = Field(default_factory=list)
    quality_log: list[QualityLogEntry] = Field(default_factory=list)
    analytics: Analytics = Field(default_factory=Analytics)


# --------------------------------------------------------------------------- #
# Library — the Spotify Account Data explicit-preference layer (#97)
# --------------------------------------------------------------------------- #
#
# Distinct from ``history.jsonl`` (implicit listening events): this is the
# explicit-signal layer — what the user *told* Spotify they like/ban/follow, plus
# playlists and the Marquee segment strings. Persisted as a single current-state
# document ``data/library.json``; re-import replaces the file (idempotent). Grill
# decision 7e564052-f8e4-469e-a3d6-2182c26d11bb locked this schema.
#
# Identity discipline: track signals reuse ``TrackRef`` and store spotify_id +
# name/artist/album only — mbid/isrc stay None. Resolution is report-only and
# NEVER persisted here (decision dddc4d90: the identity cache is the single home
# for resolved MBIDs; a frozen library.json must not mask a grown index). Artist
# MBID resolution (spotify URI -> MBID, or explicitly unresolved for name-only
# Marquee entries) is implemented in ``artist_identity.py`` on the same
# report-only/never-persisted discipline (#102). Album MBID resolution remains
# out of scope — no issue filed for it yet.


class ArtistRef(BaseModel):
    """An artist the source names. ``uri`` is the Spotify artist URI when the
    source carries one (YourLibrary follows/bans do); Marquee does not, so that
    layer uses ``MarqueeEntry`` with a bare name instead."""

    model_config = ConfigDict(extra="forbid")

    name: str
    uri: str | None = None


class AlbumRef(BaseModel):
    """A saved album. ``artist`` and ``uri`` are carried when present; never
    resolved to an MBID — out of scope, no issue filed."""

    model_config = ConfigDict(extra="forbid")

    name: str
    artist: str | None = None
    uri: str | None = None


class PlaylistItem(BaseModel):
    """One track in a playlist with its per-item add timestamp. ``added_at`` is
    the source ``addedDate`` verbatim (date-only string in the export)."""

    model_config = ConfigDict(extra="forbid")

    track: TrackRef
    added_at: str | None = None


class Playlist(BaseModel):
    """A user playlist, stored losslessly. The Discover Weekly Archive is
    distinguished by ``name`` at query time — no schema flag (decision
    7e564052). Only ``spotify:track:`` items are kept; episodes/local tracks are
    drop-accounted at import, never silently dropped."""

    model_config = ConfigDict(extra="forbid")

    name: str
    items: list[PlaylistItem] = Field(default_factory=list)
    last_modified_date: str | None = None
    description: str | None = None
    number_of_followers: int | None = None


class MarqueeEntry(BaseModel):
    """A per-artist Marquee listener segment. The segment string is stored
    verbatim (e.g. "Super Listeners", "Previously Active") — not normalized to an
    enum, because the source vocabulary is Spotify-controlled and may drift. The
    source carries no artist URI, only a name."""

    model_config = ConfigDict(extra="forbid")

    artist_name: str
    segment: str


class LibraryHeader(BaseModel):
    """Provenance for a library import: which export produced it, when Spotify
    generated it (if the export states it), and when we imported it."""

    model_config = ConfigDict(extra="forbid")

    source: str
    exported_at: datetime | None = None
    imported_at: datetime | None = None


class Library(BaseModel):
    """The explicit-preference document (``data/library.json``). Liked tracks and
    banned artists are distinct fields — never merged into one signed list."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["v1"] = "v1"
    header: LibraryHeader
    liked_tracks: list[TrackRef] = Field(default_factory=list)
    banned_artists: list[ArtistRef] = Field(default_factory=list)
    followed_artists: list[ArtistRef] = Field(default_factory=list)
    saved_albums: list[AlbumRef] = Field(default_factory=list)
    playlists: list[Playlist] = Field(default_factory=list)
    marquee: list[MarqueeEntry] = Field(default_factory=list)
