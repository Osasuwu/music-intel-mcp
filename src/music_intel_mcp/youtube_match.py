"""Is a YouTube result this track, in this version, by this artist? (#371)

The search's duration check alone let through other songs by the same artist
and covers of the same length. A wrong recording stays in the data unnoticed,
while a rejected track is still recorded by replay, so a doubtful result is
rejected.
"""

from __future__ import annotations

import re
import unicodedata

from .models import TrackRef

PLACEHOLDER_CHANNEL = "Release - Topic"
"""The channel YouTube puts label uploads on when it has no artist channel."""

# Words that mark another recording of a song, by the version they mean.
_VERSION_WORDS = {
    "cover": "cover",
    "covers": "cover",
    "covered": "cover",
    "кавер": "cover",
    "karaoke": "karaoke",
    "караоке": "karaoke",
    "instrumental": "instrumental",
    "acapella": "acapella",
    "live": "live",
    "unplugged": "live",
    "remix": "remix",
    "rmx": "remix",
    "ремикс": "remix",
    "mashup": "remix",
    "bootleg": "remix",
    "sped": "changed speed",
    "spedup": "changed speed",
    "slowed": "changed speed",
    "nightcore": "changed speed",
    "reverb": "changed speed",
    "8d": "8d",
    "acoustic": "acoustic",
    "demo": "demo",
}
# The same for scripts written without spaces, found anywhere in the text.
_UNSPACED_VERSION_WORDS = {
    "歌ってみた": "cover",
    "カバー": "cover",
    "カラオケ": "karaoke",
    "ライブ": "live",
}

# "&" is "and"; the letters have no accent for NFKD to take off.
_LETTERS = str.maketrans({"&": " and ", "ł": "l", "ø": "o", "đ": "d", "æ": "ae", "œ": "oe"})
_BRACKETED = re.compile(r"[(\[（【][^)\]）】]*[)\]）】]")
_SUFFIX = re.compile(r"\s[-–—]\s")
_FEATURED = re.compile(r"\s(?:feat|ft|featuring)\b\.?\s", re.IGNORECASE)
_SEGMENTS = re.compile(r"\s[-–—|]\s|\s?[:：]\s")
_UNSPACED_SCRIPT = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]")


def mismatch(track: TrackRef, title: str | None, channel: str | None) -> str | None:
    """Why the video is not ``track``, or ``None`` when it is."""
    if not title:
        return "no title"
    name = _core_name(track.name)
    segments = _without_artist_segment(title, track.artist)
    if not _contains(segments, name):
        return "other title"
    wanted = _versions(_remove(track.name, name))
    found = _versions(_remove(_remove(segments, name), track.artist))
    if wanted != found:
        extra = sorted(wanted ^ found)
        return f"other version ({', '.join(extra)})"
    if channel != PLACEHOLDER_CHANNEL and not _names_artist(track.artist, title, channel or ""):
        return "artist not named"
    return None


def _words(text: str) -> list[str]:
    """Case, accents, punctuation and apostrophes do not tell names apart."""
    text = re.sub(r"['’‘`´]", "", text.casefold()).translate(_LETTERS)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+", text)


def _core_name(name: str) -> str:
    """The name without bracketed parts, a " - …" suffix and featured artists."""
    core = _FEATURED.split(_SUFFIX.split(_BRACKETED.sub(" ", name))[0])[0].strip()
    return core if _words(core) else name


def _find(words: list[str], target: str) -> tuple[int, int] | None:
    """The run of whole words that spells ``target`` ("B.O.B" is "BOB")."""
    for start in range(len(words)):
        spelled = ""
        for end in range(start, len(words)):
            spelled += words[end]
            if spelled == target:
                return start, end + 1
            if not target.startswith(spelled):
                break
    return None


def _contains(text: str, name: str) -> bool:
    target = "".join(_words(name))
    if not target:  # a name of symbols alone
        return name.strip() in text
    if _UNSPACED_SCRIPT.search(name):
        return target in "".join(_words(text))
    return _find(_words(text), target) is not None


def _remove(text: str, name: str) -> str:
    """``text`` as words, without the first mention of ``name``."""
    words = _words(text)
    target = "".join(_words(name))
    if _UNSPACED_SCRIPT.search(name):
        return " ".join(words).replace(target, " ", 1)
    span = _find(words, target) if target else None
    return " ".join(words if span is None else words[: span[0]] + words[span[1] :])


def _versions(text: str) -> set[str]:
    # the same folding for the table's keys: it splits voiced kana
    joined = "".join(_words(text))
    found = {_VERSION_WORDS[w] for w in _words(text) if w in _VERSION_WORDS}
    return found | {v for k, v in _UNSPACED_VERSION_WORDS.items() if "".join(_words(k)) in joined}


def _without_artist_segment(title: str, artist: str) -> str:
    """The title without its "Artist - " part, so that a song named after its
    artist is not found in the artist's own name."""
    segments = _SEGMENTS.split(title)
    for i, segment in enumerate(segments):
        if len(segments) > 1 and _words(segment) == _words(artist):
            return " - ".join(segments[:i] + segments[i + 1 :])
    return title


def _names_artist(artist: str, title: str, channel: str) -> bool:
    handle = re.sub(r"(?i)(vevo|official|music)$", "", channel.strip())
    for name in (artist, re.split(r"[,;&]", artist)[0]):
        name = re.sub(r"(?i)^the\s+", "", name.strip())
        if name and any(_contains(text, name) for text in (title, channel, handle)):
            return True
    return False
