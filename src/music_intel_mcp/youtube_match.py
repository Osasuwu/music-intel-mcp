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
    "tribute": "cover",
    "кавер": "cover",
    "karaoke": "karaoke",
    "караоке": "karaoke",
    "минусовка": "karaoke",
    "instrumental": "instrumental",
    "piano": "instrumental",
    "acapella": "acapella",
    "cappella": "acapella",
    "live": "live",
    "vivo": "live",
    "concert": "live",
    "концерт": "live",
    "unplugged": "live",
    "remix": "remix",
    "remixed": "remix",
    "remixes": "remix",
    "rmx": "remix",
    "ремикс": "remix",
    "mashup": "remix",
    "bootleg": "remix",
    "speed": "changed speed",
    "slow": "changed speed",
    "sped": "changed speed",
    "spedup": "changed speed",
    "slowed": "changed speed",
    "nightcore": "changed speed",
    "reverb": "changed speed",
    "reverbed": "changed speed",
    "8d": "8d",
    "acoustic": "acoustic",
    "акустика": "acoustic",
    "demo": "demo",
}
# The same for scripts written without spaces, found anywhere in the text.
_UNSPACED_VERSION_WORDS = {
    "歌ってみた": "cover",
    "カバー": "cover",
    "カラオケ": "karaoke",
    "ライブ": "live",
}

# On a channel's name only these say what its videos are: live and acoustic
# are also in the names of labels.
_CHANNEL_VERSIONS = {"cover", "karaoke"}
# Words that may stand beside a name without making it another song's name.
# fmt: off
_NEUTRAL_WORDS = {
    "a", "an", "and", "at", "by", "from", "in", "of", "on", "the", "with", "official",
    "video", "audio", "music", "lyric", "lyrics", "clip", "mv", "pv", "hd", "hq", "4k",
    "uhd", "visualizer", "visualiser", "remaster", "remastered", "original", "version",
    "edit", "mix", "radio", "single", "album", "extended", "full", "explicit", "clean",
    "mono", "stereo", "soundtrack", "ost", "theme", "bonus", "track", "song", "new",
    "years", "year", "anniversary", "deluxe", "edition", "feat", "ft", "featuring", "prod",
    "game", "ver",
}
# fmt: on

# "&" is "and"; the letters have no accent for NFKD to take off.
_LETTERS = str.maketrans({"&": " and ", "ł": "l", "ø": "o", "đ": "d", "æ": "ae", "œ": "oe"})
_BRACKETED = re.compile(r"[(\[（【][^)\]）】]*[)\]）】]")
_SUFFIX = re.compile(r"\s[-–—]\s")
_FEATURED = re.compile(r"\s(?:feat|ft|featuring)\b\.?\s", re.IGNORECASE)
_SOURCE_OR_GUEST = re.compile(r"\s(?:feat|ft|featuring|from)\s")
# Where one part of a title ends: a spaced or long dash, or any symbol that is
# not used inside names.
_PARTS = re.compile(r"\s[-‐–]\s|[^\w\s'’.,&!?*+‐–-]|''")
_UNSPACED_SCRIPT = re.compile(r"[\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff]")


def mismatch(track: TrackRef, title: str | None, channel: str | None) -> str | None:
    """Why the video is not ``track``, or ``None`` when it is."""
    if not title:
        return "no title"
    name = _core_name(track.name)
    if not _contains(title, name):
        return "other title"
    wanted = _versions(_remove(track.name, name))
    found = _versions(_remove(_remove(title, name), track.artist))
    found |= _versions(_remove(channel or "", track.artist)) & _CHANNEL_VERSIONS
    if wanted != found:
        extra = sorted(wanted ^ found)
        return f"other version ({', '.join(extra)})"
    if _continues(title, name, track.artist):
        return "other title"
    if not _names_part(track.name, name, title):
        return "other part or version"
    # a name that holds the artist's own does not name the artist
    rest = _remove(title, name) if _contains(name, _bare(track.artist)) else title
    if channel != PLACEHOLDER_CHANNEL and not _names_artist(track.artist, rest, channel or ""):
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


def _continues(title: str, name: str, artist: str) -> bool:
    """Whether the name is only the start or the middle of a longer one ("Stay"
    in "Stay With Me"): every part of the title that has it has other words
    too. For a song named after its artist, any other words in the title count:
    the name may be there as the artist's. Scripts without spaces are not
    checked."""
    if _UNSPACED_SCRIPT.search(name) or not _words(name):
        return False
    parts = _PARTS.split(_FEATURED.sub(" | ", f"{title} "))
    beside = [
        [
            w
            for w in _other_words(_remove(_remove(p, name), artist))
            if not _UNSPACED_SCRIPT.search(w)
        ]
        for p in parts
        if _contains(p, name)
    ]
    if _words(_bare(name)) == _words(_bare(artist)):
        return bool(_other_words(_remove(_remove(title, name), artist)))
    return bool(beside) and all(beside)


def _names_part(full_name: str, name: str, title: str) -> bool:
    """Whether the title has a word of what the core name left out, such as
    the movement or the remixer, when that says anything."""
    left_out = _SOURCE_OR_GUEST.split(f" {_remove(full_name, name)} ")[0]
    words = _other_words(left_out)
    return not words or any(_contains(title, w) for w in words)


def _other_words(text: str) -> list[str]:
    """The words that are neither neutral, a version nor a number."""
    return [
        w
        for w in _words(text)
        if w not in _NEUTRAL_WORDS and w not in _VERSION_WORDS and not w.isdigit()
    ]


def _bare(artist: str) -> str:
    return re.sub(r"(?i)^the\s+", "", artist.strip())


def _names_artist(artist: str, title: str, channel: str) -> bool:
    handle = re.sub(r"(?i)(vevo|official|music)$", "", channel.strip())
    for name in (artist, _bare(artist), _bare(re.split(r"[,;]", artist)[0])):
        if name and any(_contains(text, name) for text in (title, channel, handle)):
            return True
    return False
