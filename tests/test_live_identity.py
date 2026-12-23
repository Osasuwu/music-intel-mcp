"""Live-capture identity waterfall (#139): AcoustID -> Spotify search -> ISRC
-> MBID -> MusicBrainz name search -> normalized name key.

All sources are in-memory test doubles or respx-mocked HTTP — no live AcoustID/
Spotify/MusicBrainz calls (AC9). ``identity.py``'s existing batch waterfall is
untouched by this module; these tests only exercise the new live-capture path.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import respx

from music_intel_mcp.identity import InMemoryIsrcMbidIndex, InMemorySpotifyIsrcSource
from music_intel_mcp.live_identity import (
    ACOUSTID_LOOKUP_URL,
    AcoustIdApiSource,
    AcoustIdMatch,
    InMemoryAcoustIdSource,
    InMemoryMusicBrainzNameSearchSource,
    InMemorySpotifySearchSource,
    InMemoryYoutubeHistoryIndex,
    LiveIdentityResolver,
    LiveNegativeCache,
    ProvenanceSidecar,
    SpotifyHistoryIndex,
    TitleArtistYoutubeIndex,
    normalize_track_name,
)
from music_intel_mcp.models import ListenEvent, PlayContext, TrackRef
from music_intel_mcp.youtube_music import _TOPIC_SUFFIX

T0 = datetime(2026, 1, 1, tzinfo=UTC)


# --- AC4: normalization ----------------------------------------------------- #


@pytest.mark.parametrize(
    "title,artist,expected",
    [
        ("Song", "Artist", "song\x1fartist"),
        ("Song (feat. Other Artist)", "Artist", "song\x1fartist"),
        ("Song ft. Other", "Artist", "song\x1fartist"),
        ("Song featuring Other", "Artist", "song\x1fartist"),
        ("Song (Official Video)", "Artist", "song\x1fartist"),
        ("Song [Official Music Video]", "Artist", "song\x1fartist"),
        ("Song [Lyrics]", "Artist", "song\x1fartist"),
        ("Song (2011 Remaster)", "Artist", "song\x1fartist"),
        ("Song - 2011 Remastered", "Artist", "song\x1fartist"),
        ("Song – Title", "Artist", "song - title\x1fartist"),
        ("Song ‘quoted’", "Artist", "song 'quoted'\x1fartist"),
        ("Song   with   spaces", "Artist", "song with spaces\x1fartist"),
    ],
)
def test_normalize_track_name_strips_noise(title, artist, expected):
    assert normalize_track_name(title, artist) == expected


def test_normalize_track_name_keeps_live_remix_radio_edit():
    """Live/Remix/Radio Edit suffixes denote a different recording — must survive
    normalization (fragmentation over false merge)."""
    assert normalize_track_name("Song (Live)", "Artist") == "song (live)\x1fartist"
    assert normalize_track_name("Song (Remix)", "Artist") == "song (remix)\x1fartist"
    assert normalize_track_name("Song (Radio Edit)", "Artist") == "song (radio edit)\x1fartist"


def test_normalize_track_name_casefolds():
    assert normalize_track_name("SONG", "ARTIST") == normalize_track_name("song", "artist")


# --- AC2/AC3: waterfall order + AcoustID score gating ----------------------- #


def test_resolve_high_score_acoustid_wins_first_rung():
    acoustid = InMemoryAcoustIdSource({"fp1": [AcoustIdMatch(score=0.95, mbid="M-1")]})
    spotify_search = InMemorySpotifySearchSource({("Song", "Artist"): "SP-1"})
    resolver = LiveIdentityResolver(acoustid_source=acoustid, spotify_search=spotify_search)

    ident = resolver.resolve(title="Song", artist="Artist", fingerprint="fp1", duration_s=180)

    assert ident.level == "acoustid"
    assert ident.mbid == "M-1"
    assert spotify_search.calls == []  # short-circuited, later rungs untouched


def test_resolve_low_score_acoustid_falls_through_to_spotify_search():
    """AC3: fragmentation over false merge — a low-confidence AcoustID match is
    discarded, not trusted."""
    acoustid = InMemoryAcoustIdSource({"fp1": [AcoustIdMatch(score=0.2, mbid="M-wrong")]})
    spotify_search = InMemorySpotifySearchSource({("Song", "Artist"): "SP-1"})
    resolver = LiveIdentityResolver(acoustid_source=acoustid, spotify_search=spotify_search)

    ident = resolver.resolve(title="Song", artist="Artist", fingerprint="fp1", duration_s=180)

    assert ident.level == "spotify_search"
    assert ident.spotify_id == "SP-1"
    assert ident.mbid is None


def test_resolve_spotify_search_then_isrc_then_mbid():
    spotify_search = InMemorySpotifySearchSource({("Song", "Artist"): "SP-1"})
    spotify_isrc = InMemorySpotifyIsrcSource({"SP-1": "ISRC-1"})
    isrc_index = InMemoryIsrcMbidIndex({"ISRC-1": "M-1"})
    resolver = LiveIdentityResolver(
        spotify_search=spotify_search, spotify_isrc=spotify_isrc, isrc_index=isrc_index
    )

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "mbid"
    assert ident.mbid == "M-1"
    assert ident.isrc == "ISRC-1"
    assert ident.spotify_id == "SP-1"


def test_resolve_falls_through_to_mb_name_search():
    spotify_search = InMemorySpotifySearchSource()  # no match
    mb_name_search = InMemoryMusicBrainzNameSearchSource({("Song", "Artist"): "M-2"})
    resolver = LiveIdentityResolver(spotify_search=spotify_search, mb_name_search=mb_name_search)

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "mb_name"
    assert ident.mbid == "M-2"


def test_resolve_bottoms_out_at_normalized_name_key():
    resolver = LiveIdentityResolver()  # no sources configured at all

    ident = resolver.resolve(title="Song (feat. X)", artist="Artist")

    assert ident.level == "name"
    assert ident.mbid is None
    assert ident.name_key == normalize_track_name("Song (feat. X)", "Artist")


def test_resolve_without_fingerprint_skips_acoustid_rung():
    acoustid = InMemoryAcoustIdSource({"fp1": [AcoustIdMatch(score=0.95, mbid="M-1")]})
    resolver = LiveIdentityResolver(acoustid_source=acoustid)

    ident = resolver.resolve(title="Song", artist="Artist", fingerprint=None)

    assert acoustid.calls == []
    assert ident.level == "name"


# --- AC6: negative cache ----------------------------------------------------- #


def test_negative_cache_put_then_get_true_within_ttl(tmp_path: Path):
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    cache.put("mbname:song\x1fartist", reason="mb_name_search_miss")

    assert cache.get("mbname:song\x1fartist") is True


def test_negative_cache_expires_after_ttl(tmp_path: Path):
    clock = {"now": T0}
    cache = LiveNegativeCache(tmp_path, ttl_days=30, now=lambda: clock["now"])
    cache.put("mbname:song\x1fartist", reason="mb_name_search_miss")

    clock["now"] = T0 + timedelta(days=31)

    assert cache.get("mbname:song\x1fartist") is False


def test_negative_cache_miss_for_unknown_key(tmp_path: Path):
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    assert cache.get("mbname:never\x1fseen") is False


def test_resolver_skips_mb_name_search_on_cached_negative(tmp_path: Path):
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    cache.put("mbname:song\x1fartist", reason="mb_name_search_miss")
    mb_name_search = InMemoryMusicBrainzNameSearchSource({("Song", "Artist"): "M-2"})
    resolver = LiveIdentityResolver(mb_name_search=mb_name_search, negative_cache=cache)

    ident = resolver.resolve(title="Song", artist="Artist")

    assert mb_name_search.calls == []  # short-circuited by the cached miss
    assert ident.level == "name"


def test_resolver_caches_mb_name_search_miss(tmp_path: Path):
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    mb_name_search = InMemoryMusicBrainzNameSearchSource()  # no match
    resolver = LiveIdentityResolver(mb_name_search=mb_name_search, negative_cache=cache)

    resolver.resolve(title="Song", artist="Artist")

    assert cache.get("mbname:song\x1fartist") is True


def test_resolver_caches_acoustid_low_score_miss(tmp_path: Path):
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    acoustid = InMemoryAcoustIdSource({"fp1": [AcoustIdMatch(score=0.1, mbid="M-x")]})
    resolver = LiveIdentityResolver(acoustid_source=acoustid, negative_cache=cache)

    resolver.resolve(title="Song", artist="Artist", fingerprint="fp1", duration_s=180)

    assert cache.get("acoustid:fp1") is True


def test_an_acoustid_miss_does_not_stop_the_waterfall(tmp_path: Path):
    """With the length a real fingerprint has. The miss is cached under it, and
    a failing write or lookup there used to lose the whole capture."""
    fingerprint = "AQADtEmUaEkS" * 250
    acoustid = InMemoryAcoustIdSource()  # no match
    resolver = LiveIdentityResolver(
        acoustid_source=acoustid,
        mb_name_search=InMemoryMusicBrainzNameSearchSource({("Song", "Artist"): "M-2"}),
        negative_cache=LiveNegativeCache(tmp_path, now=lambda: T0),
    )

    for _ in range(2):
        ident = resolver.resolve(
            title="Song", artist="Artist", fingerprint=fingerprint, duration_s=120
        )
        assert (ident.mbid, ident.level, ident.rung_errors) == ("M-2", "mb_name", [])

    assert acoustid.calls == [fingerprint]  # the second time the miss was cached


def test_resolver_skips_acoustid_lookup_on_cached_negative(tmp_path: Path):
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    cache.put("acoustid:fp1", reason="acoustid_no_high_score_match")
    acoustid = InMemoryAcoustIdSource({"fp1": [AcoustIdMatch(score=0.95, mbid="M-1")]})
    resolver = LiveIdentityResolver(acoustid_source=acoustid, negative_cache=cache)

    ident = resolver.resolve(title="Song", artist="Artist", fingerprint="fp1", duration_s=180)

    assert acoustid.calls == []
    assert ident.level == "name"


# --- AC5: provenance sidecar -------------------------------------------------- #


def test_provenance_sidecar_round_trip():
    sidecar = ProvenanceSidecar(
        raw_title="Song (Official Video)",
        raw_artist="Artist",
        app_id="Spotify.exe",
        captured_at=T0.isoformat(),
        chromaprint_fingerprint="fp1",
    )

    payload = sidecar.model_dump()

    assert payload["raw_title"] == "Song (Official Video)"
    assert payload["chromaprint_fingerprint"] == "fp1"


def test_provenance_sidecar_fingerprint_optional():
    sidecar = ProvenanceSidecar(
        raw_title="Song", raw_artist="Artist", app_id="Spotify.exe", captured_at=T0.isoformat()
    )
    assert sidecar.chromaprint_fingerprint is None


# --- AC7/AC9: AcoustID API source, mocked --------------------------------- #


def test_acoustid_api_source_requires_api_key(monkeypatch):
    monkeypatch.delenv("ACOUSTID_API_KEY", raising=False)
    source = AcoustIdApiSource(api_key=None)

    with pytest.raises(RuntimeError):
        source.match("fp1", 180.0)


def test_acoustid_api_source_parses_results():
    source = AcoustIdApiSource(api_key="test-key")

    with respx.mock(assert_all_called=False) as router:
        router.get(ACOUSTID_LOOKUP_URL).respond(
            json={
                "status": "ok",
                "results": [
                    {"score": 0.93, "id": "r1", "recordings": [{"id": "M-1"}]},
                    {"score": 0.4, "id": "r2", "recordings": [{"id": "M-2"}]},
                ],
            }
        )
        matches = source.match("fp1", 180.0)

    assert AcoustIdMatch(score=0.93, mbid="M-1") in matches
    assert AcoustIdMatch(score=0.4, mbid="M-2") in matches


# --- #170 AC4/AC5: history-backed youtube rung ------------------------------- #


def test_resolve_falls_through_to_youtube_history_rung():
    youtube_index = InMemoryYoutubeHistoryIndex({("Song", "Artist"): "yt-1"})
    resolver = LiveIdentityResolver(youtube_history_index=youtube_index)

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "youtube"
    assert ident.youtube_id == "yt-1"
    assert ident.mbid is None
    assert ident.name_key is None  # rung 6 must not also fire


def test_resolve_youtube_rung_strips_topic_suffix_from_smtc_artist():
    """AC5: YT Music's SMTC session reports the auto-generated channel name
    ("<Artist> - Topic") as artist; the Takeout-built index has no such
    suffix, so the live-side lookup must strip it before comparing."""
    youtube_index = InMemoryYoutubeHistoryIndex({("Song", "Artist"): "yt-1"})
    resolver = LiveIdentityResolver(youtube_history_index=youtube_index)

    ident = resolver.resolve(title="Song", artist=f"Artist{_TOPIC_SUFFIX}")

    assert ident.level == "youtube"
    assert ident.youtube_id == "yt-1"
    assert youtube_index.calls == [("Song", "Artist")]


def test_resolve_youtube_rung_inert_when_no_index_given():
    resolver = LiveIdentityResolver()  # no youtube_history_index at all

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "name"
    assert ident.youtube_id is None


def test_resolve_youtube_rung_only_reached_after_mb_name_search_misses():
    mb_name_search = InMemoryMusicBrainzNameSearchSource({("Song", "Artist"): "M-2"})
    youtube_index = InMemoryYoutubeHistoryIndex({("Song", "Artist"): "yt-1"})
    resolver = LiveIdentityResolver(
        mb_name_search=mb_name_search, youtube_history_index=youtube_index
    )

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "mb_name"
    assert ident.mbid == "M-2"
    assert youtube_index.calls == []  # short-circuited, rung never reached


def test_resolve_youtube_rung_does_not_clobber_an_already_resolved_level():
    """code review on PR #196: rung 5.5's guard only checked ``mbid is
    None``, not ``level == "name"`` (unlike rung 6's guard immediately
    below it). A track that already resolved via Spotify search (rung 2,
    which sets ``level`` without ever reaching ``mbid``) but also happens
    to match this participant's youtube-history index must keep its
    ``spotify_search`` level -- rung 5.5 is a fallback, reached only when
    nothing above it matched, same as rung 6. Overwriting it to
    ``"youtube"`` here would make live_pipeline.py's AC6 alias/near-miss
    block (gated on ``level not in ("youtube", "name")``) skip a
    score-gated capture it should have journaled."""
    spotify_search = InMemorySpotifySearchSource({("Song", "Artist"): "sp-1"})
    youtube_index = InMemoryYoutubeHistoryIndex({("Song", "Artist"): "yt-1"})
    resolver = LiveIdentityResolver(
        spotify_search=spotify_search, youtube_history_index=youtube_index
    )

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "spotify_search"
    assert ident.spotify_id == "sp-1"
    assert ident.mbid is None


def test_resolve_youtube_rung_ambiguous_key_resolves_to_nothing():
    """AC4: an unresolvable (no match at all, not a picked-arbitrarily match)
    lookup falls through to the final name-key rung same as any other miss."""
    youtube_index = InMemoryYoutubeHistoryIndex()  # simulates an ambiguous key
    resolver = LiveIdentityResolver(youtube_history_index=youtube_index)

    ident = resolver.resolve(title="Song", artist="Artist")

    assert ident.level == "name"
    assert ident.youtube_id is None
    assert ident.name_key == normalize_track_name("Song", "Artist")


def test_youtube_history_index_from_events_builds_normalized_lookup():
    events = [
        ListenEvent(
            track=TrackRef(name="Song (Official Video)", artist="Artist", youtube_id="yt-1"),
            played_at=T0,
            source="youtube_music_takeout",
        )
    ]

    index = TitleArtistYoutubeIndex.from_events(events)

    assert index.lookup(title="Song", artist="Artist") == "yt-1"


def test_youtube_history_index_from_events_skips_events_without_youtube_id():
    events = [
        ListenEvent(
            track=TrackRef(name="Song", artist="Artist", youtube_id=None),
            played_at=T0,
            source="youtube_music_takeout",
        )
    ]

    index = TitleArtistYoutubeIndex.from_events(events)

    assert index.lookup(title="Song", artist="Artist") is None


def test_youtube_history_index_from_events_ambiguous_key_drops_out():
    """AC4: two distinct youtube ids under the same normalized title/artist
    key means the key can't disambiguate -- resolves to nothing rather than
    an arbitrary pick."""
    events = [
        ListenEvent(
            track=TrackRef(name="Song", artist="Artist", youtube_id="yt-1"),
            played_at=T0,
            source="youtube_music_takeout",
        ),
        ListenEvent(
            track=TrackRef(name="Song", artist="Artist", youtube_id="yt-2"),
            played_at=T0,
            source="youtube_music_takeout",
        ),
    ]

    index = TitleArtistYoutubeIndex.from_events(events)

    assert index.lookup(title="Song", artist="Artist") is None


# --- #326: own-history rung + rung errors fall through ----------------------- #


def _sp_event(spotify_id: str, *, title="Song", artist="Artist", skipped=None, isrc=None):
    return ListenEvent(
        track=TrackRef(name=title, artist=artist, spotify_id=spotify_id, isrc=isrc),
        played_at=T0,
        source="spotify_extended",
        context=PlayContext(skipped=skipped) if skipped is not None else None,
    )


def test_resolve_history_rung_hits_first_and_skips_network_rungs():
    """#326 decision 2: a title/artist already in the participant's history
    resolves to that history track with no network rung called."""
    index = SpotifyHistoryIndex.from_events([_sp_event("S1", title="Song (feat. X)")])
    spotify_search = InMemorySpotifySearchSource({("Song", "Artist"): "SP-other"})
    acoustid = InMemoryAcoustIdSource({"fp1": [AcoustIdMatch(score=0.95, mbid="M-1")]})
    resolver = LiveIdentityResolver(
        history_index=index, spotify_search=spotify_search, acoustid_source=acoustid
    )

    ident = resolver.resolve(title="Song", artist="Artist", fingerprint="fp1", duration_s=180)

    assert ident.level == "history"
    assert ident.spotify_id == "S1"
    assert ident.history_key == "spotify:S1"
    assert ident.name_key == normalize_track_name("Song", "Artist")
    assert spotify_search.calls == [] and acoustid.calls == []


def test_history_index_most_valid_plays_wins_then_smaller_key():
    events = [
        _sp_event("S-b"),
        _sp_event("S-b"),
        _sp_event("S-a"),
        # skipped plays are not valid plays and must not outvote S-b
        _sp_event("S-a", skipped=True),
        _sp_event("S-a", skipped=True),
        # a tie between two other ids goes to the lexicographically smaller key
        _sp_event("S-y", title="Other"),
        _sp_event("S-x", title="Other"),
    ]

    index = SpotifyHistoryIndex.from_events(events)

    match = index.lookup(title="Song", artist="Artist")
    assert (match.spotify_id, match.track_key, match.candidates) == ("S-b", "spotify:S-b", 2)
    assert index.lookup(title="Other", artist="Artist").spotify_id == "S-x"
    assert index.lookup(title="Nope", artist="Artist") is None


def test_history_index_track_key_is_the_history_canonical_key():
    """The alias winner must be the key timbre selection derives from history
    (canonical_track_id), which prefers isrc over spotify."""
    index = SpotifyHistoryIndex.from_events([_sp_event("S1", isrc="ISRC-1")])

    assert index.lookup(title="Song", artist="Artist").track_key == "isrc:ISRC-1"


def test_history_index_counts_plays_per_history_track_not_per_spotify_id():
    """Two Spotify ids carrying one ISRC are one history track (the canonical
    key timbre selection uses): their plays add up and they are one candidate,
    so 2+2 plays outvote another track's 3."""
    events = [
        _sp_event("S-a", isrc="ISRC-1"),
        _sp_event("S-a", isrc="ISRC-1"),
        _sp_event("S-b", isrc="ISRC-1"),
        _sp_event("S-b", isrc="ISRC-1"),
        _sp_event("S-c"),
        _sp_event("S-c"),
        _sp_event("S-c"),
    ]

    match = SpotifyHistoryIndex.from_events(events).lookup(title="Song", artist="Artist")

    assert (match.track_key, match.spotify_id, match.candidates) == ("isrc:ISRC-1", "S-a", 2)


class _RaisingSpotifySearch:
    def search(self, *, title: str, artist: str) -> str | None:
        raise RuntimeError("https://api.example/?client=SECRET-KEY failed")


class _RaisingAcoustId:
    def match(self, fingerprint: str, duration_s: float) -> list[AcoustIdMatch]:
        raise ConnectionError("https://api.acoustid.org/v2/lookup?client=SECRET-KEY")


def test_resolve_rung_error_falls_through_and_is_recorded_without_message(tmp_path: Path):
    """#326 decision 4 (S3): a raising rung is a miss for this capture, the
    next rung runs, and only the exception type is kept -- AcoustID error
    URLs carry the API key."""
    cache = LiveNegativeCache(tmp_path, now=lambda: T0)
    mb_name_search = InMemoryMusicBrainzNameSearchSource({("Song", "Artist"): "M-2"})
    resolver = LiveIdentityResolver(
        acoustid_source=_RaisingAcoustId(),
        spotify_search=_RaisingSpotifySearch(),
        mb_name_search=mb_name_search,
        negative_cache=cache,
    )

    ident = resolver.resolve(title="Song", artist="Artist", fingerprint="fp1", duration_s=180)

    assert ident.level == "mb_name"
    assert ident.mbid == "M-2"
    assert ident.rung_errors == ["acoustid: ConnectionError", "spotify_search: RuntimeError"]
    assert "SECRET" not in ident.model_dump_json()
    # an error is not a miss: no negative-cache entry, so the next play retries
    assert cache.get("acoustid:fp1") is False
