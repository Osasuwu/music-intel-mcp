"""No import wipes what is stored because it read nothing (#339).

``import-spotify``, ``import-youtube`` and ``import-account`` replace the rows
they own, so "the export holds nothing" and "the export was not found, or its
format changed" must not end the same way. A missing source is an error in every
import command; a source that is there but yields nothing, while the store holds
rows it would replace, is refused unless ``--allow-empty`` says it is meant.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from music_intel_mcp.cli import build_parser, main
from music_intel_mcp.models import (
    AlbumRef,
    ArtistRef,
    Library,
    LibraryHeader,
    ListenEvent,
    MarqueeEntry,
    Playlist,
    PlaylistItem,
    TrackRef,
)
from music_intel_mcp.store import UserStore


def _import_commands() -> list[str]:
    """Every ``import-*`` subcommand, read from the parser, so a new importer is
    covered without anyone adding it here."""
    subparsers = next(
        a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction)
    )
    return sorted(name for name in subparsers.choices if name.startswith("import-"))


REPLACING_COMMANDS = ("import-account", "import-spotify", "import-youtube")
"""The importers that replace rows instead of appending, so the ones that take
``--allow-empty``."""


def _play(source: str, name: str) -> ListenEvent:
    return ListenEvent(
        track=TrackRef(name=name, artist="Artist", spotify_id=f"id{name}"),
        played_at=datetime(2024, 1, 1, tzinfo=UTC),
        source=source,
    )


def _library() -> Library:
    track = TrackRef(name="Liked", artist="Artist", spotify_id="liked1")
    return Library(
        header=LibraryHeader(
            source="spotify_account_data", imported_at=datetime(2026, 1, 1, tzinfo=UTC)
        ),
        liked_tracks=[track],
        banned_artists=[ArtistRef(name="Banned")],
        followed_artists=[ArtistRef(name="Followed")],
        saved_albums=[AlbumRef(name="Saved")],
        playlists=[Playlist(name="Mix", items=[PlaylistItem(track=track)])],
        marquee=[MarqueeEntry(artist_name="Artist", segment="Super Listeners")],
    )


def _seed(root: Path) -> dict[str, bytes]:
    store = UserStore(root=root)
    store.append_events(
        [_play("ifttt", "A"), _play("spotify_extended", "B"), _play("youtube_music", "C")]
    )
    store.write_library(_library())
    return _stored(root)


def _stored(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (root / "history.jsonl", root / "library.json")}


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _run(command: str, source: Path, root: Path, *flags: str) -> int:
    return main([command, "--from", str(source), "--data-dir", str(root), *flags])


# --- a missing source is an error in every import command ----------------- #


@pytest.mark.parametrize("kind", ["absent", "empty-dir"])
@pytest.mark.parametrize(
    ("command", "flags"),
    [(command, ()) for command in _import_commands()]
    + [(command, ("--allow-empty",)) for command in REPLACING_COMMANDS],
)
def test_a_missing_source_is_an_error_and_touches_nothing(command, kind, flags, tmp_path, capsys):
    """``--allow-empty`` is about an export that says "nothing", never about one
    that is not there, so a mistyped path cannot wipe anything even with it."""
    root = tmp_path / "root"
    before = _seed(root)
    source = tmp_path / "export"
    if kind == "empty-dir":
        source.mkdir()

    assert _run(command, source, root, *flags) == 2

    assert _stored(root) == before
    out = capsys.readouterr().out
    assert out.startswith("error: ")
    assert str(source) in out


# --- a source that yields nothing does not replace stored rows ------------- #


def _rowless_source(command: str, directory: Path) -> Path:
    """An export that is there and parses, but holds no row the importer takes:
    the shape a changed export format leaves."""
    if command == "import-spotify":
        _write(directory / "Streaming_History_Audio_2024.json", [{"ts": "2024-01-01T00:00:00Z"}])
        return directory
    if command == "import-youtube":
        _write(directory / "watch-history.json", [{"header": "YouTube Musik", "title": "x"}])
        return directory / "watch-history.json"
    _write(
        directory / "YourLibrary.json",
        {"tracks": [], "albums": [], "artists": [], "bannedArtists": []},
    )
    _write(directory / "Playlist1.json", {"playlists": []})
    _write(directory / "Marquee.json", [])
    return directory


@pytest.mark.parametrize("command", REPLACING_COMMANDS)
def test_an_import_that_read_nothing_keeps_the_stored_rows(command, tmp_path, capsys):
    root = tmp_path / "root"
    before = _seed(root)
    source = _rowless_source(command, tmp_path / "export")

    assert _run(command, source, root) == 2

    assert _stored(root) == before
    out = capsys.readouterr().out
    assert out.startswith("error: ")
    assert "--allow-empty" in out


def test_a_rowless_spotify_import_keeps_ifttt_plays_too(tmp_path):
    """It replaces IFTTT's thinner rows as well, so a store that has only those
    is as exposed as one with an earlier export."""
    root = tmp_path / "root"
    UserStore(root=root).append_events([_play("ifttt", "A")])
    source = _rowless_source("import-spotify", tmp_path / "export")

    assert _run("import-spotify", source, root) == 2

    assert [e.source for e in UserStore(root=root).load_history()] == ["ifttt"]


def test_allow_empty_drops_only_the_rows_the_import_owns(tmp_path):
    """The deliberate wipe: the same rowless exports, meant this time."""
    root = tmp_path / "root"
    _seed(root)

    source = _rowless_source("import-spotify", tmp_path / "spotify")
    assert _run("import-spotify", source, root, "--allow-empty") == 0
    assert [e.source for e in UserStore(root=root).load_history()] == ["youtube_music"]

    source = _rowless_source("import-youtube", tmp_path / "youtube")
    assert _run("import-youtube", source, root, "--allow-empty") == 0
    assert UserStore(root=root).load_history() == []

    source = _rowless_source("import-account", tmp_path / "account")
    assert _run("import-account", source, root, "--allow-empty") == 0
    library = UserStore(root=root).load_library()
    assert library.liked_tracks == []
    assert library.playlists == []


@pytest.mark.parametrize("command", REPLACING_COMMANDS)
def test_a_rowless_import_into_a_store_with_nothing_to_lose_succeeds(command, tmp_path):
    """The refusal is about losing rows, so with none at stake there is none."""
    root = tmp_path / "root"
    UserStore(root=root).append_events([_play("other_source", "Z")])
    source = _rowless_source(command, tmp_path / "export")

    assert _run(command, source, root) == 0

    assert [e.source for e in UserStore(root=root).load_history()] == ["other_source"]


# --- import-account: one part of the export missing ------------------------ #


def _account_export(directory: Path) -> Path:
    track = {"artist": "New", "album": "Al", "track": "New", "uri": "spotify:track:new1"}
    artist = {"name": "New", "uri": "spotify:artist:new1"}
    _write(
        directory / "YourLibrary.json",
        {"tracks": [track], "albums": [], "artists": [artist], "bannedArtists": [artist]},
    )
    _write(
        directory / "Playlist1.json",
        {"playlists": [{"name": "New", "items": [{"track": {"trackUri": "spotify:track:new1"}}]}]},
    )
    _write(directory / "Marquee.json", [{"artistName": "New", "segment": "Light Listeners"}])
    return directory


@pytest.mark.parametrize(
    ("missing", "names_lost"),
    [
        (
            "YourLibrary.json",
            ["liked_tracks=1", "saved_albums=1", "followed_artists=1", "banned_artists=1"],
        ),
        ("Playlist1.json", ["playlists=1"]),
        ("Marquee.json", ["marquee=1"]),
    ],
)
def test_import_account_refuses_an_export_missing_a_stored_part(
    missing, names_lost, tmp_path, capsys
):
    """The library is replaced whole, so an export without one of its files would
    drop that part of the library while the rest imports fine."""
    root = tmp_path / "root"
    before = _seed(root)
    source = _account_export(tmp_path / "export")
    (source / missing).unlink()

    assert _run("import-account", source, root) == 2

    assert _stored(root) == before
    out = capsys.readouterr().out
    assert [name for name in names_lost if name not in out] == []


@pytest.mark.parametrize(
    ("file", "old", "new", "part"),
    [
        ("YourLibrary.json", '"tracks"', '"likedTracks"', "liked_tracks"),
        ("YourLibrary.json", '"track"', '"trackName"', "liked_tracks"),
        ("Playlist1.json", '"playlists"', '"lists"', "playlists"),
        ("Playlist1.json", '"items"', '"tracks"', "playlists"),
        ("Playlist1.json", '"trackUri"', '"uri"', "playlists"),
        ("Marquee.json", '"artistName"', '"name"', "marquee"),
    ],
)
def test_import_account_refuses_a_stored_part_whose_key_was_renamed(
    file, old, new, part, tmp_path, capsys
):
    """A renamed key, of the part or inside its rows, is a part the export did
    not answer for, not an empty one: taken as read it would replace the stored
    rows with nothing, or with blank ones."""
    root = tmp_path / "root"
    before = _seed(root)
    source = _account_export(tmp_path / "export")
    text = (source / file).read_text(encoding="utf-8")
    assert old in text
    (source / file).write_text(text.replace(old, new), encoding="utf-8")

    assert _run("import-account", source, root) == 2

    assert _stored(root) == before
    assert f"({part}=1)" in capsys.readouterr().out


def test_import_account_refuses_a_marquee_file_that_is_not_a_list(tmp_path, capsys):
    root = tmp_path / "root"
    before = _seed(root)
    source = _account_export(tmp_path / "export")
    _write(source / "Marquee.json", {})

    assert _run("import-account", source, root) == 2

    assert _stored(root) == before
    assert "(marquee=1)" in capsys.readouterr().out


def test_import_account_takes_an_export_missing_a_part_that_was_never_stored(tmp_path, capsys):
    """Nothing is lost, so it goes through, and says which part it did not get."""
    root = tmp_path / "root"
    UserStore(root=root).write_library(_library().model_copy(update={"marquee": []}))
    source = _account_export(tmp_path / "export")
    (source / "Marquee.json").unlink()

    assert _run("import-account", source, root) == 0

    assert [t.name for t in UserStore(root=root).load_library().liked_tracks] == ["New"]
    assert "not in a known format: ['marquee']" in capsys.readouterr().out


def test_import_account_takes_an_explicitly_empty_part_as_the_answer(tmp_path):
    """Unbanning the last artist is a real change: the export lists the key with
    nothing in it, and the import follows."""
    root = tmp_path / "root"
    _seed(root)
    source = _account_export(tmp_path / "export")
    library = json.loads((source / "YourLibrary.json").read_text(encoding="utf-8"))
    library["bannedArtists"] = []
    _write(source / "YourLibrary.json", library)

    assert _run("import-account", source, root) == 0

    stored = UserStore(root=root).load_library()
    assert stored.banned_artists == []
    assert [t.name for t in stored.liked_tracks] == ["New"]
