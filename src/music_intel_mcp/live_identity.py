"""Live-capture identity waterfall (#139): AcoustID -> Spotify search -> ISRC
-> MBID -> MusicBrainz name search -> normalized name key.

The batch-import waterfall in ``identity.py`` (spotify_id -> ISRC -> MBID) stays
untouched — it resolves whatever identity a scrobble export already carries.
This module is the *live-capture* path: the OS media session only ever reports
a title/artist (and sometimes a spotify id), so the live path leads with an
audio fingerprint match and only falls through to string-based matching, which
is fragile (SoundCloud/regional titles have no AcoustID coverage, so the
fingerprint rung alone would silently under-resolve).

Bias: **fragmentation over false merge**. A low-score AcoustID match is treated
as no match (:data:`ACOUSTID_MIN_SCORE_DEFAULT`) rather than trusted, and the
normalized-name rung deliberately *keeps* Live/Remix/Radio Edit suffixes so
distinct recordings never collapse into one key — see :func:`normalize_track_name`.

Provenance (AC5): every resolution is paired with a :class:`ProvenanceSidecar`
(raw title/artist, source app id, capture timestamp, chromaprint fingerprint) so
a future identity-strategy change is a re-mapping job over the sidecars, never
a re-listen (CONTEXT.md invariant this issue adds).

Negative caching (AC6): a MusicBrainz-name-search or AcoustID miss is cached for
:data:`NEGATIVE_CACHE_TTL_DAYS` (~30 days). This is a deliberate, scoped revision
of the batch waterfall's persist-only-terminal-resolutions invariant (decision
dddc4d90) — that invariant still holds for the batch path; the live path caches
negatives because a live target is *repeatedly re-queried* (the same track plays
again) and the string-search legs are the ones actually costing network+ratelimit
budget on every repeat miss.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .identity import IsrcMbidIndex, SpotifyIsrcSource, disambiguate_mbids
from .models import ListenEvent
from .shared_store import canonical_track_id, encode_cache_key
from .store import resolve_data_root
from .youtube_music import _TOPIC_SUFFIX

LiveResolutionLevel = Literal[
    "history", "acoustid", "spotify_search", "isrc", "mbid", "mb_name", "youtube", "name"
]

# Bump whenever the live-path cache schema (this module's ``LiveResolvedIdentity``
# or the negative-cache record shape) changes, so stale on-disk entries are
# ignored rather than trusted. Namespaces ``identity/live/v<N>/`` the same way
# ``identity.IDENTITY_CACHE_SCHEMA_VERSION`` namespaces the batch cache.
IDENTITY_CACHE_SCHEMA_VERSION = 1

# Below this AcoustID confidence, the match is not trusted (fragmentation over
# false merge, AC3) and resolution falls through to the string chain.
ACOUSTID_MIN_SCORE_DEFAULT = 0.5

NEGATIVE_CACHE_TTL_DAYS = 30

_ACOUSTID_API_KEY_ENV = "ACOUSTID_API_KEY"
ACOUSTID_LOOKUP_URL = "https://api.acoustid.org/v2/lookup"

# Sentinel a guarded rung returns when its lookup raised (#326).
_FAILED = object()


# --------------------------------------------------------------------------- #
# Normalization (final fallback rung)
# --------------------------------------------------------------------------- #

_FEAT_RE = re.compile(r"\s*[\(\[]?\b(feat\.?|ft\.?|featuring)\b[^)\]]*[\)\]]?", re.IGNORECASE)
_OFFICIAL_VIDEO_RE = re.compile(r"\s*[\(\[]\s*official[^)\]]*[\)\]]", re.IGNORECASE)
_LYRICS_RE = re.compile(r"\s*[\(\[]\s*lyrics?\s*[\)\]]", re.IGNORECASE)
_REMASTER_RE = re.compile(r"\s*[\(\[-]\s*\d{4}\s*remaster(ed)?\s*[\)\]]?", re.IGNORECASE)
_DASH_RE = re.compile(r"[‐-―−]")
_QUOTE_RE = re.compile(r"[‘’“”]")
_WS_RE = re.compile(r"\s+")


def _clean(raw: str) -> str:
    text = _DASH_RE.sub("-", raw)
    text = _QUOTE_RE.sub("'", text)
    text = _FEAT_RE.sub("", text)
    text = _OFFICIAL_VIDEO_RE.sub("", text)
    text = _LYRICS_RE.sub("", text)
    text = _REMASTER_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text.casefold()


def normalize_track_name(title: str, artist: str) -> str:
    """Final-fallback name key for the live waterfall (AC4).

    Casefolds; strips feat./ft./featuring credits, "(Official Video)"-style
    tags, "[Lyrics]" tags, and ``(<year> Remaster[ed])`` suffixes; normalizes
    unicode dashes/quotes and collapses whitespace. Deliberately does **not**
    strip Live/Remix/Radio Edit (or similar) suffixes — those denote a
    genuinely different recording, and merging them would be a false merge
    (this project's stated bias is fragmentation over false merge).

    This is independent of :func:`~music_intel_mcp.shared_store.canonical_track_id`
    and its ``name:<title>\\x1f<artist>`` fallback rung — that function and any
    keys it has already produced are untouched (AC4); this is a *new*, separate
    key used only by the live waterfall's final rung.
    """
    return f"{_clean(title)}\x1f{_clean(artist)}"


# --------------------------------------------------------------------------- #
# Lookup sources — protocols
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AcoustIdMatch:
    score: float
    mbid: str | None


@runtime_checkable
class AcoustIdSource(Protocol):
    """chromaprint fingerprint -> candidate AcoustID/MBID matches."""

    def match(self, fingerprint: str, duration_s: float) -> list[AcoustIdMatch]: ...


@runtime_checkable
class SpotifySearchSource(Protocol):
    """title/artist -> best-guess spotify track id (the "Spotify search" leg)."""

    def search(self, *, title: str, artist: str) -> str | None: ...


@runtime_checkable
class MusicBrainzNameSearchSource(Protocol):
    """title/artist -> best-guess recording MBID (the MB name-search leg)."""

    def search(self, *, title: str, artist: str) -> str | None: ...


class InMemoryAcoustIdSource:
    """Dict-backed :class:`AcoustIdSource` for tests, keyed by fingerprint."""

    def __init__(self, mapping: dict[str, list[AcoustIdMatch]] | None = None) -> None:
        self._map = dict(mapping or {})
        self.calls: list[str] = []

    def match(self, fingerprint: str, duration_s: float) -> list[AcoustIdMatch]:
        self.calls.append(fingerprint)
        return list(self._map.get(fingerprint, []))


class InMemorySpotifySearchSource:
    def __init__(self, mapping: dict[tuple[str, str], str] | None = None) -> None:
        self._map = dict(mapping or {})
        self.calls: list[tuple[str, str]] = []

    def search(self, *, title: str, artist: str) -> str | None:
        self.calls.append((title, artist))
        return self._map.get((title, artist))


class InMemoryMusicBrainzNameSearchSource:
    def __init__(self, mapping: dict[tuple[str, str], str] | None = None) -> None:
        self._map = dict(mapping or {})
        self.calls: list[tuple[str, str]] = []

    def search(self, *, title: str, artist: str) -> str | None:
        self.calls.append((title, artist))
        return self._map.get((title, artist))


@runtime_checkable
class YoutubeHistoryIndex(Protocol):
    """title/artist -> youtube_id, built from this participant's own YouTube
    Music Takeout history (#170 AC4/AC5). A key with no unique id (nothing
    seen, or more than one distinct id under the same normalized key) must
    resolve to ``None`` — this rung never guesses."""

    def lookup(self, *, title: str, artist: str) -> str | None: ...


class InMemoryYoutubeHistoryIndex:
    """Dict-backed :class:`YoutubeHistoryIndex` for resolver-level tests,
    keyed by the raw (title, artist) passed to :meth:`lookup` -- mirrors
    :class:`InMemoryMusicBrainzNameSearchSource`. Ambiguity/normalization are
    :class:`TitleArtistYoutubeIndex`'s concern, not this test double's."""

    def __init__(self, mapping: dict[tuple[str, str], str] | None = None) -> None:
        self._map = dict(mapping or {})
        self.calls: list[tuple[str, str]] = []

    def lookup(self, *, title: str, artist: str) -> str | None:
        self.calls.append((title, artist))
        return self._map.get((title, artist))


class TitleArtistYoutubeIndex:
    """Production :class:`YoutubeHistoryIndex` built from this participant's
    imported Takeout ``ListenEvent``s that carry a ``youtube_id`` (#170 AC4).
    Keyed by :func:`normalize_track_name` so the same cleaning (feat./
    Official-Video/etc. stripping) applies on both the index-build side and
    the live-query side. A normalized key that maps to more than one distinct
    youtube_id across history is ambiguous and is dropped entirely rather
    than resolving to an arbitrary pick (AC4)."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self._map = mapping

    @classmethod
    def from_events(cls, events: Iterable[ListenEvent]) -> TitleArtistYoutubeIndex:
        seen: dict[str, set[str]] = {}
        for event in events:
            youtube_id = event.track.youtube_id
            if not youtube_id:
                continue
            key = normalize_track_name(event.track.name, event.track.artist)
            seen.setdefault(key, set()).add(youtube_id)
        mapping = {key: next(iter(ids)) for key, ids in seen.items() if len(ids) == 1}
        return cls(mapping)

    def lookup(self, *, title: str, artist: str) -> str | None:
        return self._map.get(normalize_track_name(title, artist))

    def __len__(self) -> int:
        return len(self._map)


@dataclass(frozen=True)
class HistoryMatch:
    """One own-history rung hit (#326). ``track_key`` is the history track's
    ``canonical_track_id`` -- the key timbre selection derives from history,
    so it is the alias winner. ``candidates`` counts the distinct history
    tracks that shared the name key (>1 means the most-played rule picked)."""

    spotify_id: str
    track_key: str
    candidates: int


class SpotifyHistoryIndex:
    """Own-history rung (#326 decision 2): normalized title/artist ->
    the participant's history track carrying a spotify id.

    When several history tracks share a name key (the same song on different
    releases), the one with the most valid plays (``temporal._is_valid``)
    wins; a tie goes to the lexicographically smaller key. A track is its
    ``canonical_track_id`` -- the key timbre selection counts plays under -- so
    two Spotify ids carrying one ISRC are one track and their plays add up;
    its ``spotify_id`` is the one with the most plays within it. Unlike
    :class:`TitleArtistYoutubeIndex` an ambiguous key is not dropped: every
    candidate is this participant's own play of the same title/artist, so any
    of them is a correct join, and the most-played is the one analysis
    weights most."""

    def __init__(self, mapping: dict[str, HistoryMatch]) -> None:
        self._map = mapping

    @classmethod
    def from_events(cls, events: Iterable[ListenEvent]) -> SpotifyHistoryIndex:
        from .temporal import _is_valid

        # name key -> history track (canonical key) -> spotify id -> valid plays
        plays: dict[str, dict[str, dict[str, int]]] = {}
        for event in events:
            spotify_id = event.track.spotify_id
            if not spotify_id:
                continue
            key = normalize_track_name(event.track.name, event.track.artist)
            ids = plays.setdefault(key, {}).setdefault(canonical_track_id(event.track), {})
            ids[spotify_id] = ids.get(spotify_id, 0) + (1 if _is_valid(event.context) else 0)
        mapping: dict[str, HistoryMatch] = {}
        for key, tracks in plays.items():
            track_key, ids = min(tracks.items(), key=lambda kv: (-sum(kv[1].values()), kv[0]))
            spotify_id = min(ids.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            mapping[key] = HistoryMatch(spotify_id, track_key, len(tracks))
        return cls(mapping)

    def lookup_key(self, name_key: str) -> HistoryMatch | None:
        return self._map.get(name_key)

    def lookup(self, *, title: str, artist: str) -> HistoryMatch | None:
        return self._map.get(normalize_track_name(title, artist))

    def __len__(self) -> int:
        return len(self._map)


class AcoustIdApiSource:
    """Production :class:`AcoustIdSource` over the AcoustID web API.

    ``httpx`` is imported lazily so the module stays importable without the
    dependency installed; tests mock it with ``respx`` (AC9 — no live AcoustID
    calls in CI). Reads the API key from ``ACOUSTID_API_KEY`` unless passed
    explicitly, declared in ``.env.example`` (AC7)."""

    def __init__(self, *, api_key: str | None = None, timeout: float = 15.0) -> None:
        self._api_key = api_key or os.environ.get(_ACOUSTID_API_KEY_ENV)
        self._timeout = timeout

    def match(self, fingerprint: str, duration_s: float) -> list[AcoustIdMatch]:
        if not self._api_key:
            raise RuntimeError(f"{_ACOUSTID_API_KEY_ENV} must be set to use AcoustIdApiSource.")
        import httpx

        resp = httpx.get(
            ACOUSTID_LOOKUP_URL,
            params={
                "client": self._api_key,
                "fingerprint": fingerprint,
                "duration": int(duration_s),
                "meta": "recordings",
            },
            timeout=self._timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        matches: list[AcoustIdMatch] = []
        for result in payload.get("results", []):
            score = float(result.get("score", 0.0))
            recordings = result.get("recordings") or [{}]
            for rec in recordings:
                matches.append(AcoustIdMatch(score=score, mbid=rec.get("id")))
        return matches


# --------------------------------------------------------------------------- #
# Negative cache (AC6) — MB/AcoustID misses on the live path only
# --------------------------------------------------------------------------- #


class LiveNegativeCache:
    """~30-day TTL miss cache for the live waterfall's network-backed rungs.

    Scoped revision of the batch identity cache's persist-only-terminal
    invariant (decision dddc4d90): the live path repeatedly re-queries the
    *same* track (a song plays again), so caching "MusicBrainz/AcoustID had no
    match for this" avoids re-spending rate-limited API budget on a repeat miss
    — but only for :data:`NEGATIVE_CACHE_TTL_DAYS`, since a since-grown source
    database may resolve it later. ``now`` is injectable for tests."""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        schema_version: int = IDENTITY_CACHE_SCHEMA_VERSION,
        ttl_days: int = NEGATIVE_CACHE_TTL_DAYS,
        now: object | None = None,
    ) -> None:
        self.root = resolve_data_root(root)
        self.schema_version = schema_version
        self.ttl_days = ttl_days
        self._now = now or (lambda: datetime.now(UTC))

    @property
    def cache_dir(self) -> Path:
        return self.root / "identity" / "live_negative" / f"v{self.schema_version}"

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{encode_cache_key(key)}.json"

    def get(self, key: str) -> bool:
        """True iff ``key`` has a still-live (unexpired) negative cache entry."""
        path = self._path(key)
        if not path.exists():
            return False
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(record["cached_at"])
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            return False
        return (self._now() - cached_at) <= timedelta(days=self.ttl_days)

    def put(self, key: str, *, reason: str) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        path.write_text(
            json.dumps({"cached_at": self._now().isoformat(), "reason": reason}),
            encoding="utf-8",
        )
        return path


# --------------------------------------------------------------------------- #
# Provenance sidecar (AC5)
# --------------------------------------------------------------------------- #


class ProvenanceSidecar(BaseModel):
    """Raw capture metadata stored alongside every live-capture embedding.

    Reversibility (CONTEXT.md invariant this issue adds): a future change to
    the identity strategy becomes a re-mapping job over these sidecars — no
    re-listening to the source audio required."""

    model_config = ConfigDict(extra="forbid")

    raw_title: str
    raw_artist: str
    app_id: str
    captured_at: str
    chromaprint_fingerprint: str | None = None


# --------------------------------------------------------------------------- #
# Resolved identity + resolver
# --------------------------------------------------------------------------- #


class LiveResolvedIdentity(BaseModel):
    """Outcome of one live-waterfall resolution. ``level`` is the rung reached
    (AC2). ``name_key`` is populated when the waterfall bottoms out at the
    normalized-name rung, and on an own-history hit (#326), whose capture keeps
    the ``name:`` key and is aliased to ``history_key``."""

    model_config = ConfigDict(extra="forbid")

    spotify_id: str | None = None
    isrc: str | None = None
    mbid: str | None = None
    youtube_id: str | None = None
    name: str
    artist: str
    level: LiveResolutionLevel
    name_key: str | None = None
    # #326: the own-history rung's alias winner (the history track's canonical
    # key); set only when ``level == "history"``.
    history_key: str | None = None
    # #326 decision 4 (S3): ``"<rung>: <ExceptionType>"`` per rung that raised
    # and was treated as a miss. Type name only -- AcoustID error URLs carry
    # the API key in ``client=``.
    rung_errors: list[str] = Field(default_factory=list)


class LiveIdentityResolver:
    """Own history -> AcoustID -> Spotify search -> ISRC -> MBID -> MB name
    search -> YouTube history -> name key.

    Every leg is optional except title/artist (always present from the OS media
    session) — an absent source simply skips its rung. ``min_acoustid_score``
    implements AC3: a low-confidence fingerprint match is discarded rather than
    trusted, and resolution falls through to the string chain.

    #326: a rung that raises is a miss for this capture -- recorded in
    ``rung_errors``, never negative-cached (an outage is not evidence of
    absence) -- and resolution continues with the next rung.
    """

    def __init__(
        self,
        *,
        acoustid_source: AcoustIdSource | None = None,
        spotify_search: SpotifySearchSource | None = None,
        spotify_isrc: SpotifyIsrcSource | None = None,
        isrc_index: IsrcMbidIndex | None = None,
        mb_name_search: MusicBrainzNameSearchSource | None = None,
        negative_cache: LiveNegativeCache | None = None,
        min_acoustid_score: float = ACOUSTID_MIN_SCORE_DEFAULT,
        youtube_history_index: YoutubeHistoryIndex | None = None,
        history_index: SpotifyHistoryIndex | None = None,
    ) -> None:
        self.history_index = history_index
        self.acoustid_source = acoustid_source
        self.spotify_search = spotify_search
        self.spotify_isrc = spotify_isrc
        self.isrc_index = isrc_index
        self.mb_name_search = mb_name_search
        self.negative_cache = negative_cache
        self.min_acoustid_score = min_acoustid_score
        self.youtube_history_index = youtube_history_index

    def lookup_youtube_history(self, *, title: str, artist: str) -> str | None:
        """Shared by rung 5.5 and the #170 AC6 alias/near-miss side lookup —
        both need the identical Topic-suffix strip before querying the same
        index, so the normalization lives here once."""
        if self.youtube_history_index is None:
            return None
        lookup_artist = artist
        if lookup_artist.endswith(_TOPIC_SUFFIX):
            lookup_artist = lookup_artist[: -len(_TOPIC_SUFFIX)]
        return self.youtube_history_index.lookup(title=title, artist=lookup_artist)

    def resolve(
        self,
        *,
        title: str,
        artist: str,
        fingerprint: str | None = None,
        duration_s: float = 0.0,
    ) -> LiveResolvedIdentity:
        mbid: str | None = None
        spotify_id: str | None = None
        isrc: str | None = None
        youtube_id: str | None = None
        level: LiveResolutionLevel = "name"
        rung_errors: list[str] = []

        def guarded(rung: str, call: Callable[[], Any]) -> Any:
            """Run one rung's lookup; an exception is a miss (``_FAILED``)."""
            try:
                return call()
            except Exception as exc:  # noqa: BLE001 - any rung failure falls through
                rung_errors.append(f"{rung}: {type(exc).__name__}")
                return _FAILED

        # Rung 0 (#326 decision 2): this participant's own history. A hit is
        # an exact join to a track analysis already weights, so the network
        # rungs are skipped. The record keeps its name key (S1); the caller
        # aliases it to ``history_key``.
        if self.history_index is not None:
            hit = guarded("history", lambda: self.history_index.lookup(title=title, artist=artist))
            if hit is not None and hit is not _FAILED:
                return LiveResolvedIdentity(
                    spotify_id=hit.spotify_id,
                    name=title,
                    artist=artist,
                    level="history",
                    name_key=normalize_track_name(title, artist),
                    history_key=hit.track_key,
                    rung_errors=rung_errors,
                )

        # Rung 1: AcoustID (high-score gated, AC3).
        if mbid is None and self.acoustid_source is not None and fingerprint:
            neg_key = f"acoustid:{fingerprint}"
            cached_miss = self.negative_cache is not None and self.negative_cache.get(neg_key)
            if not cached_miss:
                matches = guarded(
                    "acoustid", lambda: self.acoustid_source.match(fingerprint, duration_s)
                )
                if matches is not _FAILED:
                    best = max(matches, key=lambda m: m.score, default=None)
                    if best is not None and best.score >= self.min_acoustid_score and best.mbid:
                        mbid, level = best.mbid, "acoustid"
                    elif self.negative_cache is not None:
                        self.negative_cache.put(neg_key, reason="acoustid_no_high_score_match")

        # Rung 2: Spotify search.
        if mbid is None and self.spotify_search is not None:
            found_sid = guarded(
                "spotify_search", lambda: self.spotify_search.search(title=title, artist=artist)
            )
            if found_sid and found_sid is not _FAILED:
                spotify_id, level = found_sid, "spotify_search"

        # Rung 3: ISRC via the resolved spotify id.
        if mbid is None and spotify_id is not None and self.spotify_isrc is not None:
            found_isrc = guarded("isrc", lambda: self.spotify_isrc.lookup(spotify_id))
            if found_isrc and found_isrc is not _FAILED:
                isrc, level = found_isrc, "isrc"

        # Rung 4: MBID via the ISRC -> MBID index (the existing MB-dump index).
        if mbid is None and isrc is not None and self.isrc_index is not None:
            candidates = guarded("mbid", lambda: self.isrc_index.lookup_all(isrc))
            if candidates is not _FAILED:
                found_mbid = disambiguate_mbids(candidates)
                if found_mbid:
                    mbid, level = found_mbid, "mbid"

        # Rung 5: MusicBrainz name search (negative-cached, AC6).
        if mbid is None and self.mb_name_search is not None:
            neg_key = f"mbname:{title.casefold()}\x1f{artist.casefold()}"
            cached_miss = self.negative_cache is not None and self.negative_cache.get(neg_key)
            if not cached_miss:
                found_mbid = guarded(
                    "mb_name", lambda: self.mb_name_search.search(title=title, artist=artist)
                )
                if found_mbid is _FAILED:
                    pass
                elif found_mbid:
                    mbid, level = found_mbid, "mb_name"
                elif self.negative_cache is not None:
                    self.negative_cache.put(neg_key, reason="mb_name_search_miss")

        # Rung 5.5 (#170 AC4/AC5): this participant's own YouTube Music
        # Takeout history, title/artist keyed. YT Music's SMTC session reports
        # the auto-generated upload channel name ("<Artist> - Topic") as
        # artist; the Takeout-built index has no such suffix, so it is
        # stripped here before the lookup so both sides agree. A miss
        # (nothing seen, or an ambiguous key already dropped by the index
        # builder) falls through to the name-key rung same as any other miss.
        #
        # ``level == "name"`` guard added in a follow-up review pass (code
        # review on PR #196): without it, this rung fired whenever mbid was
        # still None -- which also holds for a spotify_search/isrc rung that
        # resolved without ever reaching an mbid -- and unconditionally
        # clobbered that already-reached level to "youtube", the same
        # "still counts as the rung reached" trap rung 6's guard below
        # exists to avoid.
        if mbid is None and level == "name" and self.youtube_history_index is not None:
            found_youtube_id = guarded(
                "youtube", lambda: self.lookup_youtube_history(title=title, artist=artist)
            )
            if found_youtube_id and found_youtube_id is not _FAILED:
                youtube_id, level = found_youtube_id, "youtube"

        # Rung 6: normalized name key (final fallback, AC4). Only overrides
        # ``level`` when nothing above matched — a rung that found a
        # spotify_id/isrc without reaching an mbid still counts as "the rung
        # reached" per AC2 and must not be reported as "name".
        name_key: str | None = None
        if mbid is None and level == "name":
            name_key = normalize_track_name(title, artist)

        return LiveResolvedIdentity(
            spotify_id=spotify_id,
            isrc=isrc,
            mbid=mbid,
            youtube_id=youtube_id,
            name=title,
            artist=artist,
            level=level,
            name_key=name_key,
            rung_errors=rung_errors,
        )
