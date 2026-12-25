"""Is a YouTube result this track, in this version, by this artist (#371)?
Rule: ``docs/domain/multi-user-pilot.md``, *Which video is the track*. Every
name here is made up."""

from __future__ import annotations

import pytest

from music_intel_mcp.models import TrackRef
from music_intel_mcp.youtube_match import mismatch


def _why(name: str, title: str | None, *, artist: str = "The Bandits", channel: str = "Bandits"):
    return mismatch(TrackRef(name=name, artist=artist), title, channel)


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("Old Harbour", "The Bandits - Old Harbour (Official Video)"),
        ("Old Harbour (feat. Someone) - 2011 Remaster", "Old Harbour"),
        ("Old Harbour feat. Someone", "Old Harbour"),
        ("Don't Go & Stay", "Dont Go and Stay"),
        ("Café Øre", "cafe ore"),
        ("B.O.X", "BOX [Lyrics]"),
        ("(Intro)", "Intro"),
        ("???", "The Bandits - ???"),
        ("港の歌", "【MV】港の歌フル"),
    ],
)
def test_the_same_name_written_another_way_is_the_track(name, title):
    assert _why(name, title) is None


@pytest.mark.parametrize(
    ("name", "title"),
    [
        ("Old Harbour", "The Bandits - New Bridge"),
        ("Harbour", "Harbours"),  # whole words only
        ("Harbour", "Pearlharbour"),
        ("(Intro)", "The Bandits - New Bridge"),
        ("???", "The Bandits - !!!"),
        ("港の歌", "海の歌"),
        ("Old Harbour", None),
        # the name is only a part of a longer one
        ("Harbour", "The Bandits - Harbour of Glass"),
        ("Harbour", "The Bandits - Old Harbour (Official Video)"),
    ],
)
def test_another_song_is_rejected(name, title):
    assert _why(name, title) == ("no title" if title is None else "other title")


def test_the_artist_part_of_the_title_does_not_stand_for_a_song_named_after_the_artist():
    assert _why("The Bandits", "The Bandits - New Bridge") == "other title"
    assert _why("The Bandits", "The Bandits - The Bandits") is None
    assert _why("The Bandits", "The Bandits (Official Audio)") is None
    assert _why("The Bandits", "New Bridge (The Bandits)") == "other title"
    # and the song's own name does not name the artist
    assert _why("The Bandits", "The Bandits", channel="Some Singer") == "artist not named"


@pytest.mark.parametrize(
    "title",
    [
        "Harbour of Glass / Harbour",
        "Harbour ft. Someone Else",
        "The Bandits Harbour 1987 Remastered HD",
        "Harbour 港",
    ],
)
def test_words_that_do_not_make_a_longer_name_are_allowed_beside_it(title):
    assert _why("Harbour", title) is None


def test_the_part_or_remixer_in_the_track_name_must_be_in_the_title():
    assert _why("Seasons - Spring", "The Bandits - Seasons - Winter") == "other part or version"
    assert _why("Seasons - Spring", "The Bandits - Seasons: Spring") is None
    assert _why("Harbour (Ann Remix)", "Harbour (Bob Remix)") == "other part or version"
    # a guest or a source is often left out
    assert _why('Harbour (feat. Ann) - From "The Pier"', "Harbour") is None


@pytest.mark.parametrize(
    ("title", "version"),
    [
        ("Old Harbour (Bandits cover)", "cover"),
        ("Old Harbour | Karaoke", "karaoke"),
        ("Old Harbour (a cappella)", "acapella"),
        ("Old Harbour (en vivo)", "live"),
        ("Old Harbour (Instrumental)", "instrumental"),
        ("Old Harbour (Live at the Pier)", "live"),
        ("Old Harbour [Someone Remix]", "remix"),
        ("Old Harbour (sped up)", "changed speed"),
        ("Old Harbour slowed + reverb", "changed speed"),
        ("Old Harbour - acoustic", "acoustic"),
        ("Old Harbour (Demo)", "demo"),
        ("Old Harbour 歌ってみた", "cover"),
        ("Old Harbour カバー", "cover"),
    ],
)
def test_another_version_is_rejected_unless_the_track_is_that_version(title, version):
    assert _why("Old Harbour", title) == f"other version ({version})"
    suffix = title.removeprefix("Old Harbour").strip(" -|")
    assert _why(f"Old Harbour - {suffix}", title) is None
    # and the track of that version does not take the plain recording
    assert _why(f"Old Harbour - {suffix}", "Old Harbour") == f"other version ({version})"


def test_version_words_in_the_song_or_artist_name_mark_no_version():
    assert _why("Live Wire", "The Bandits - Live Wire") is None
    assert _why("Live Wire", "The Bandits - Live Wire (Live)") == "other version (live)"
    assert _why("Old Harbour", "Old Harbour by Demo Crew", artist="Demo Crew") is None


def test_a_channel_of_covers_or_karaoke_marks_the_video():
    title = "The Bandits - Old Harbour"
    assert _why("Old Harbour", title, channel="Karaoke Hits") == "other version (karaoke)"
    assert _why("Old Harbour", title, channel="Piano Covers") == "other version (cover)"
    # labels and halls have these words too
    assert _why("Old Harbour", title, channel="Live Acoustic Records") is None


@pytest.mark.parametrize(
    ("artist", "title", "channel"),
    [
        ("The Bandits", "Old Harbour", "Bandits - Topic"),
        ("Night Owl", "Old Harbour", "NightOwlVEVO"),
        ("The Night Owl", "Old Harbour", "TheNightOwlVEVO"),
        ("ND Music", "Old Harbour", "ND Music"),
        ("Night Owl", "Old Harbour by Night Owl", "Some Uploader"),
        ("Night Owl, Second Name", "Old Harbour", "Night Owl"),
        ("Night Owl", "Old Harbour", "Release - Topic"),
    ],
)
def test_the_artist_is_found_in_the_title_or_the_channel(artist, title, channel):
    assert _why("Old Harbour", title, artist=artist, channel=channel) is None


@pytest.mark.parametrize("channel", ["Some Singer", "Some Singer - Topic", None])
def test_a_result_that_names_the_artist_nowhere_is_rejected(channel):
    assert _why("Old Harbour", "Old Harbour", artist="Night Owl", channel=channel) == (
        "artist not named"
    )


def test_an_accent_does_not_end_a_word():
    assert _why("Old Bridge", "Old Bridge", artist="Ha", channel="Hárbour") == "artist not named"


def test_half_of_a_duo_is_not_the_duo():
    assert _why("Old Harbour", "Old Harbour", artist="Ann & Bob", channel="Ann Smith") == (
        "artist not named"
    )
