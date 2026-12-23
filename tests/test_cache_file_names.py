"""Every file cache takes a key of any length and script.

Cache files used to be named by the percent-encoded key alone. An AcoustID miss
is keyed by the whole fingerprint, thousands of characters, and a Cyrillic
letter takes six, so such a key could be neither written nor looked up: the
``OSError`` lost a live capture and stopped a batch run.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from music_intel_mcp.artist_identity import ArtistIdentityCache, ResolvedArtist
from music_intel_mcp.identity import IdentityCache, ResolvedIdentity
from music_intel_mcp.live_identity import LiveNegativeCache
from music_intel_mcp.section_probe_offline import offline_track_path
from music_intel_mcp.shared_store import MetadataCache, TrackMetadataRecord
from music_intel_mcp.store import UserStore

T0 = datetime(2026, 1, 1, tzinfo=UTC)

PATHS = {
    "metadata": lambda root, key: MetadataCache(root)._path(key),
    "identity": lambda root, key: IdentityCache(root)._path(key),
    "artist_identity": lambda root, key: ArtistIdentityCache(root)._path(key),
    "live_negative": lambda root, key: LiveNegativeCache(root)._path(key),
    "section_probe": lambda root, key: offline_track_path(UserStore(root=root), key),
}

KEYS = [
    "acoustid:" + "AQADtEmUaEkS" * 250 + "a",
    "acoustid:" + "AQADtEmUaEkS" * 250 + "b",
    "name:" + "группа крови " * 10 + "\x1fкино",
    "name:" + "группа крови " * 10 + "\x1fддт",
    "name:光\x1f宇多田ヒカル",
    "name:光\x1f椎名林檎",
    "spotify:AbCdEfGhIj1234567890AB",
    "spotify:abcdefghij1234567890ab",
    "name:broken \ud83c\x1fa",  # half a surrogate pair, as a cut-off title has
]


@pytest.mark.parametrize("cache", PATHS)
def test_a_cache_gives_every_key_its_own_short_file_name(tmp_path, cache):
    """Compared case-folded, because Windows is. 120 characters leave 140 of
    Windows' default 260 for the folders above."""
    names = [PATHS[cache](tmp_path, key).name for key in KEYS]

    assert len({name.casefold() for name in names}) == len(KEYS)
    assert max(len(name) for name in names) <= 120


def _metadata(root: Path, key: str, value: str) -> tuple[Path, object]:
    record = TrackMetadataRecord(track_id=key, name=value, artist="a", fetched_at=T0)
    return MetadataCache(root).write(record), record


def _identity(root: Path, key: str, value: str) -> tuple[Path, object]:
    record = ResolvedIdentity(input_key=key, mbid=value, name="n", artist="a", level="mbid")
    return IdentityCache(root).put(record), record


def _artist(root: Path, key: str, value: str) -> tuple[Path, object]:
    record = ResolvedArtist(input_key=key, mbid=value, name="n", level="mbid")
    return ArtistIdentityCache(root).put(record), record


def _negative(root: Path, key: str, value: str) -> tuple[Path, object]:
    return LiveNegativeCache(root, now=lambda: T0).put(key, reason=value), True


WRITE = {
    "metadata": _metadata,
    "identity": _identity,
    "artist_identity": _artist,
    "live_negative": _negative,
}
READ = {
    "metadata": lambda root, key: MetadataCache(root).read(key),
    "identity": lambda root, key: IdentityCache(root).get(key),
    "artist_identity": lambda root, key: ArtistIdentityCache(root).get(key),
    "live_negative": lambda root, key: LiveNegativeCache(root, now=lambda: T0).get(key),
}


@pytest.mark.parametrize("cache", WRITE)
def test_a_cache_reads_back_what_it_wrote_under_a_long_key(tmp_path, cache):
    long_key, other_long_key = KEYS[0], KEYS[1]
    _, stored = WRITE[cache](tmp_path, long_key, "v1")

    assert READ[cache](tmp_path, long_key) == stored
    assert not READ[cache](tmp_path, other_long_key)


@pytest.mark.parametrize("cache", WRITE)
def test_an_entry_under_the_old_name_is_read_and_updated_in_place(tmp_path, cache):
    """What the caches on disk hold today must not turn into a miss, nor leave a
    stale twin behind that a reader listing the folder would still count."""
    key = "name:кино\x1fa b"
    path, stored = WRITE[cache](tmp_path, key, "v1")
    old = path.rename(path.with_name("name%3A%D0%BA%D0%B8%D0%BD%D0%BE%1Fa%20b.json"))

    assert READ[cache](tmp_path, key) == stored

    written, updated = WRITE[cache](tmp_path, key, "v2")
    assert written == old
    assert list(old.parent.glob("*.json")) == [old]
    assert READ[cache](tmp_path, key) == updated


def test_a_section_probe_track_under_the_old_name_is_found(tmp_path):
    store = UserStore(root=tmp_path)
    new = offline_track_path(store, "spotify:aaa")
    assert new.suffix == ".npz"  # section_threshold_pass.py lists *.npz

    old = new.with_name("spotify%3Aaaa.npz")
    old.parent.mkdir(parents=True)
    old.write_bytes(b"")

    assert offline_track_path(store, "spotify:aaa") == old
