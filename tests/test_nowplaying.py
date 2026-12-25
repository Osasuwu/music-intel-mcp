"""Tests for now-playing detection (#124 AC4): SMTC seam + identity wiring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from music_intel_mcp import nowplaying as np_module
from music_intel_mcp.identity import (
    IdentityResolver,
    InMemoryIsrcMbidIndex,
    InMemorySpotifyIsrcSource,
)
from music_intel_mcp.live_identity import (
    InMemoryMusicBrainzNameSearchSource,
    LiveIdentityResolver,
    SpotifyHistoryIndex,
)
from music_intel_mcp.models import ListenEvent, TrackRef
from music_intel_mcp.nowplaying import (
    InMemoryNowPlayingSource,
    NowPlayingInfo,
    SmtcNowPlayingSource,
    _app_stem,
    _classify_app,
    _select_now_playing,
    _SmtcCandidate,
    resolve_now_playing,
)
from tests._fake_smtc import FakeSession, install


# AC4: track correctly identified via now-playing metadata -> identity waterfall.
def test_resolve_now_playing_walks_the_identity_waterfall() -> None:
    source = InMemoryNowPlayingSource(
        NowPlayingInfo(
            title="Around the World",
            artist="Daft Punk",
            app_id="Spotify.exe",
            process_id=4242,
            spotify_id="1pKYYY0dkg23sQQXi0Q5zN",
        )
    )
    resolver = IdentityResolver(
        InMemoryIsrcMbidIndex({"FRDM19700001": "mbid-around-the-world"}),
        spotify_source=InMemorySpotifyIsrcSource({"1pKYYY0dkg23sQQXi0Q5zN": "FRDM19700001"}),
    )

    identified = resolve_now_playing(source, resolver)

    assert identified is not None
    now_playing, identity = identified
    assert now_playing.process_id == 4242
    assert identity.resolved
    assert identity.mbid == "mbid-around-the-world"
    assert identity.name == "Around the World"
    assert identity.artist == "Daft Punk"


def test_resolve_now_playing_none_when_nothing_playing() -> None:
    source = InMemoryNowPlayingSource(None)
    resolver = IdentityResolver(InMemoryIsrcMbidIndex())

    assert resolve_now_playing(source, resolver) is None


# #138 AC1/AC2/AC4: session selection now enumerates every SMTC session (not
# just get_current_session()'s single guess), filters to the app-id
# allowlist, and picks the Playing one deterministically.
def _candidate(
    *, title: str, artist: str, app_id: str, is_playing: bool, spotify_id: str | None = None
) -> _SmtcCandidate:
    return _SmtcCandidate(
        info=NowPlayingInfo(title=title, artist=artist, app_id=app_id, spotify_id=spotify_id),
        is_playing=is_playing,
    )


def test_select_now_playing_finds_playing_session_behind_non_media_foreground_app() -> None:
    # Spotify is Playing in the background; some unrelated non-media app (not
    # even SMTC-visible, so not modeled here) holds OS foreground focus.
    # get_sessions() must still surface the Spotify session (get_current_session()
    # would not, since it guesses based on the OS's own foreground notion).
    candidates = [
        _candidate(title="Discovery", artist="Daft Punk", app_id="Spotify.exe", is_playing=True),
    ]
    resolver = LiveIdentityResolver()

    result = _select_now_playing(candidates, resolver=resolver)

    assert result is not None
    assert result.title == "Discovery"


def test_select_now_playing_drops_unresolvable_browser_session() -> None:
    # A browser tab playing something that isn't identifiable through the
    # waterfall (e.g. a podcast, a call) must never be captured — a browser's
    # AUMID can't distinguish it from a music tab, so resolvability is the gate.
    candidates = [
        _candidate(title="Episode 42", artist="Some Podcast", app_id="chrome.exe", is_playing=True),
    ]
    resolver = LiveIdentityResolver()

    assert _select_now_playing(candidates, resolver=resolver) is None


def test_select_now_playing_admits_resolvable_browser_session() -> None:
    # A browser session IS admitted once its track resolves past bare-name level
    # via the live waterfall's text-only rungs (#145) — pre-capture there is no
    # fingerprint yet, so this exercises the mb_name rung, not AcoustID.
    candidates = [
        _candidate(
            title="Around the World",
            artist="Daft Punk",
            app_id="chrome.exe",
            is_playing=True,
        ),
    ]
    resolver = LiveIdentityResolver(
        mb_name_search=InMemoryMusicBrainzNameSearchSource(
            {("Around the World", "Daft Punk"): "mbid-around-the-world"}
        ),
    )

    result = _select_now_playing(candidates, resolver=resolver)

    assert result is not None
    assert result.title == "Around the World"


def test_select_now_playing_admits_browser_session_matching_own_history() -> None:
    # #326: the own-history rung is a text rung too; a browser tab playing a
    # title/artist the participant has played is admitted with no network rung.
    candidates = [
        _candidate(title="Song", artist="Artist", app_id="chrome.exe", is_playing=True),
    ]
    history = SpotifyHistoryIndex.from_events(
        [
            ListenEvent(
                track=TrackRef(name="Song", artist="Artist", spotify_id="S1"),
                played_at=datetime(2026, 1, 1, tzinfo=UTC),
                source="spotify_extended",
            )
        ]
    )
    resolver = LiveIdentityResolver(history_index=history)

    result = _select_now_playing(candidates, resolver=resolver)

    assert result is not None
    assert result.title == "Song"


# #145 AC2: the gate runs on every 5s poll, so a session-lifetime admission
# memo keyed by (title, artist, app_id) must keep the waterfall from being
# walked more than once per unique track per session.
def test_select_now_playing_admission_memo_avoids_repeat_resolver_calls() -> None:
    candidates = [
        _candidate(
            title="Around the World",
            artist="Daft Punk",
            app_id="chrome.exe",
            is_playing=True,
        ),
    ]
    mb_name_search = InMemoryMusicBrainzNameSearchSource(
        {("Around the World", "Daft Punk"): "mbid-around-the-world"}
    )
    resolver = LiveIdentityResolver(mb_name_search=mb_name_search)
    memo: dict[tuple[str, str, str], bool] = {}

    _select_now_playing(candidates, resolver=resolver, admission_memo=memo)
    _select_now_playing(candidates, resolver=resolver, admission_memo=memo)

    assert len(mb_name_search.calls) == 1


# #145 AC3: rejected browser candidates are a transparent rejection, not a
# silent drop — recorded via a caller-supplied sink so SmtcNowPlayingSource
# can persist it as a JSONL breadcrumb without _select_now_playing knowing
# about file I/O.
def test_select_now_playing_reports_drop_breadcrumb_on_rejection() -> None:
    candidates = [
        _candidate(title="Episode 42", artist="Some Podcast", app_id="chrome.exe", is_playing=True),
    ]
    resolver = LiveIdentityResolver()
    drops: list[NowPlayingInfo] = []

    result = _select_now_playing(candidates, resolver=resolver, on_drop=drops.append)

    assert result is None
    assert len(drops) == 1
    assert drops[0].title == "Episode 42"
    assert drops[0].artist == "Some Podcast"


# Review finding on PR #147 (#145): on_drop must fire once per fresh
# rejection, not on every poll of a memo-cached rejection — else
# smtc_drops.jsonl grows unbounded for a single persistently-rejected track.
def test_select_now_playing_reports_drop_once_for_memo_cached_rejection() -> None:
    candidates = [
        _candidate(title="Episode 42", artist="Some Podcast", app_id="chrome.exe", is_playing=True),
    ]
    resolver = LiveIdentityResolver()
    memo: dict[tuple[str, str, str], bool] = {}
    drops: list[NowPlayingInfo] = []

    _select_now_playing(candidates, resolver=resolver, admission_memo=memo, on_drop=drops.append)
    _select_now_playing(candidates, resolver=resolver, admission_memo=memo, on_drop=drops.append)

    assert len(drops) == 1


def test_select_now_playing_ignores_non_allowlisted_app() -> None:
    candidates = [
        _candidate(title="Some Notification", artist="", app_id="explorer.exe", is_playing=True),
    ]
    resolver = LiveIdentityResolver()

    assert _select_now_playing(candidates, resolver=resolver) is None


def test_select_now_playing_ignores_non_playing_session() -> None:
    candidates = [
        _candidate(title="Discovery", artist="Daft Punk", app_id="Spotify.exe", is_playing=False),
    ]
    resolver = LiveIdentityResolver()

    assert _select_now_playing(candidates, resolver=resolver) is None


def test_select_now_playing_prefers_spotify_when_multiple_sessions_playing() -> None:
    # Deterministic tie-break: Spotify wins over any other allowlisted app
    # when both are simultaneously Playing (#138 AC4) — no recency heuristic,
    # SMTC exposes no reliable activity timestamp.
    candidates = [
        _candidate(
            title="Episode 1",
            artist="Podcast",
            app_id="chrome.exe",
            is_playing=True,
        ),
        _candidate(title="Discovery", artist="Daft Punk", app_id="Spotify.exe", is_playing=True),
    ]
    resolver = LiveIdentityResolver(
        mb_name_search=InMemoryMusicBrainzNameSearchSource({("Episode 1", "Podcast"): "mbid-2"}),
    )

    result = _select_now_playing(candidates, resolver=resolver)

    assert result is not None
    assert result.app_id == "Spotify.exe"


def test_select_now_playing_first_playing_when_no_spotify_among_ties() -> None:
    # No recency signal exists, so when two non-Spotify allowlisted sessions
    # are both Playing, enumeration order breaks the tie.
    candidates = [
        _candidate(
            title="First",
            artist="A",
            app_id="chrome.exe",
            is_playing=True,
        ),
        _candidate(
            title="Second",
            artist="B",
            app_id="msedge.exe",
            is_playing=True,
        ),
    ]
    resolver = LiveIdentityResolver(
        mb_name_search=InMemoryMusicBrainzNameSearchSource(
            {("First", "A"): "mbid-a", ("Second", "B"): "mbid-b"}
        ),
    )

    result = _select_now_playing(candidates, resolver=resolver)

    assert result is not None
    assert result.title == "First"


# Real-world multi-profile Chromium AUMIDs (e.g. "MSEdge.UserData.Profile2")
# have no "!" separator and multiple dot segments, so Path(name).stem only
# strips the last segment ("MSEdge.UserData") instead of collapsing to the
# bare process stem ("msedge"). Confirmed live: a real Edge SMTC session was
# silently dropped at classification and never reached the resolvability gate.
def test_app_stem_handles_multi_segment_browser_aumid() -> None:
    assert _app_stem("MSEdge.UserData.Profile2") == "msedge"


def test_classify_app_recognizes_multi_segment_edge_aumid_as_browser() -> None:
    assert _classify_app("MSEdge.UserData.Profile2") == "browser"


# AC1: per-process capture needs the right PID scoped to the target app.
@dataclass
class _FakeProcInfo:
    pid: int
    name: str | None
    ppid: int | None = None


class _PsutilError(Exception):
    pass


class _FakePsutilProcess:
    def __init__(self, ppid: int | None) -> None:
        self._ppid = ppid

    def ppid(self) -> int:
        if self._ppid is None:
            raise _PsutilError("no parent")
        return self._ppid


def _fake_psutil(monkeypatch: pytest.MonkeyPatch, procs: list[_FakeProcInfo]) -> None:
    class _Proc:
        def __init__(self, info: _FakeProcInfo) -> None:
            self.info = {"pid": info.pid, "name": info.name}
            self._ppid = info.ppid

    class _FakePsutilModule:
        Error = _PsutilError

        @staticmethod
        def process_iter(_fields):
            return [_Proc(p) for p in procs]

        @staticmethod
        def Process(pid):
            for p in procs:
                if p.pid == pid:
                    return _FakePsutilProcess(p.ppid)
            raise _PsutilError(f"no such pid {pid}")

    monkeypatch.setitem(__import__("sys").modules, "psutil", _FakePsutilModule)


def test_process_id_for_app_strips_exe_extension_and_matches_display_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_psutil(
        monkeypatch,
        [_FakeProcInfo(pid=100, name="Spotify.exe", ppid=1)],
    )

    pid = np_module._process_id_for_app("SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify")

    assert pid == 100


def test_process_id_for_app_picks_ancestor_most_process_among_siblings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Three sibling Spotify.exe processes (typical of the UWP-packaged build):
    # 100 is the root (its parent, 1, is not itself a match), 200 and 300 are
    # its descendants. Only the ancestor-most match maximizes process-tree
    # coverage for PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE.
    _fake_psutil(
        monkeypatch,
        [
            _FakeProcInfo(pid=200, name="Spotify.exe", ppid=100),
            _FakeProcInfo(pid=100, name="Spotify.exe", ppid=1),
            _FakeProcInfo(pid=300, name="Spotify.exe", ppid=100),
        ],
    )

    pid = np_module._process_id_for_app("Spotify")

    assert pid == 100


def test_process_id_for_app_matches_multi_segment_browser_aumid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: _process_id_for_app used to compute its own stem via
    # Path(name).stem, which only strips the LAST dot segment and left
    # "msedge.userdata" for a real multi-profile Edge AUMID -- matching no
    # real psutil process and silently disabling WASAPI capture for exactly
    # the browser sessions #145's admission-gate fix was meant to admit.
    _fake_psutil(
        monkeypatch,
        [_FakeProcInfo(pid=100, name="msedge.exe", ppid=1)],
    )

    pid = np_module._process_id_for_app("MSEdge.UserData.Profile2")

    assert pid == 100


def test_process_id_for_app_none_when_no_match(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_psutil(monkeypatch, [_FakeProcInfo(pid=1, name="explorer.exe", ppid=None)])

    assert np_module._process_id_for_app("Spotify") is None


def test_process_id_for_app_skips_access_denied_processes_with_none_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # psutil.process_iter(["pid", "name"]) sets "name" to None (not a missing
    # key) for protected processes it can't read (AccessDenied/ZombieProcess --
    # e.g. PID 4 "System", "Registry", "Secure System" are always present on
    # Windows). Path(None) must not be reached.
    _fake_psutil(
        monkeypatch,
        [
            _FakeProcInfo(pid=4, name=None, ppid=0),
            _FakeProcInfo(pid=100, name="Spotify.exe", ppid=1),
        ],
    )

    pid = np_module._process_id_for_app("Spotify")

    assert pid == 100


class _FlakySpotifySearch:
    """Raises on the first call (a transient network failure), answers after."""

    def __init__(self) -> None:
        self.calls = 0

    def search(self, *, title: str, artist: str) -> str | None:
        self.calls += 1
        if self.calls == 1:
            raise TimeoutError("network down")
        return "SP-1"


def test_select_now_playing_retries_a_rejection_caused_by_a_rung_error() -> None:
    """#326 review: a rung error falls through to level name, a rejection. It
    says nothing about the tab, so it must not be memoized for the session --
    a poll after the cooldown resolves again and admits the tab -- while the
    drop breadcrumb still fires once, not on every poll of the outage."""
    candidates = [
        _candidate(title="Song", artist="Artist", app_id="chrome.exe", is_playing=True),
    ]
    search = _FlakySpotifySearch()
    resolver = LiveIdentityResolver(spotify_search=search)
    memo: dict[tuple[str, str, str], bool | float] = {}
    drops: list[NowPlayingInfo] = []
    now = [1000.0]

    first = _select_now_playing(
        candidates,
        resolver=resolver,
        admission_memo=memo,
        on_drop=drops.append,
        clock=lambda: now[0],
    )
    now[0] += np_module.RUNG_ERROR_RETRY_S
    second = _select_now_playing(
        candidates,
        resolver=resolver,
        admission_memo=memo,
        on_drop=drops.append,
        clock=lambda: now[0],
    )

    assert first is None
    assert second is not None and second.title == "Song"
    assert len(drops) == 1


class _DownSpotifySearch:
    def __init__(self) -> None:
        self.calls = 0

    def search(self, *, title: str, artist: str) -> str | None:
        self.calls += 1
        raise TimeoutError("network down")


def test_select_now_playing_reports_an_outage_rejection_once_but_keeps_retrying() -> None:
    """#326 round 2: during an outage the tab is re-resolved once per
    cooldown, not on every 5 s poll -- each retry may spend Spotify's whole
    backoff and stall the poll thread."""
    candidates = [
        _candidate(title="Song", artist="Artist", app_id="chrome.exe", is_playing=True),
    ]
    search = _DownSpotifySearch()
    resolver = LiveIdentityResolver(spotify_search=search)
    memo: dict[tuple[str, str, str], bool | float] = {}
    drops: list[NowPlayingInfo] = []
    retry = np_module.RUNG_ERROR_RETRY_S

    for t in (0.0, 5.0, retry - 1.0, retry, retry + 5.0, 2 * retry):
        _select_now_playing(
            candidates,
            resolver=resolver,
            admission_memo=memo,
            on_drop=drops.append,
            clock=lambda t=t: t,
        )

    assert search.calls == 3
    assert len(drops) == 1


def _smtc(monkeypatch, tmp_path, *sessions: FakeSession) -> tuple[SmtcNowPlayingSource, list[str]]:
    """The production source over ``sessions``, and every process lookup it makes."""
    install(monkeypatch, list(sessions))
    lookups: list[str] = []

    def lookup(app_id: str) -> int | None:
        lookups.append(app_id)
        return 40 + len(lookups) if len(lookups) > 1 else None

    monkeypatch.setattr(np_module, "_process_id_for_app", lookup)
    source = SmtcNowPlayingSource(
        identity_resolver=LiveIdentityResolver(),
        replay_browser=lambda: None,
        drop_log_path=tmp_path / "drops.jsonl",
    )
    return source, lookups


def test_the_apps_process_is_looked_up_once_per_track(monkeypatch, tmp_path):
    """#368: a capture asks every second. A lookup that found nothing is repeated."""
    session = FakeSession("Spotify.exe", "One", "Artist")
    source, lookups = _smtc(monkeypatch, tmp_path, session)

    assert [source.current().process_id for _ in range(3)] == [None, 42, 42]

    session.show("Two", "Artist")

    assert (source.current().title, source.current().process_id) == ("Two", 43)
    assert len(lookups) == 3


@pytest.mark.parametrize(("refusals", "answers"), [(2, True), (3, False)])
def test_a_media_session_that_refuses_a_call_is_asked_three_times(
    monkeypatch, tmp_path, refusals, answers
):
    session = FakeSession("Spotify.exe", "One", "Artist")
    source, _ = _smtc(monkeypatch, tmp_path, session)
    monkeypatch.setattr(np_module.time, "sleep", lambda _s: None)
    session.refusals = refusals

    if answers:
        assert source.current().title == "One"
    else:
        with pytest.raises(OSError, match="changing tracks"):
            source.current()


def test_a_dropped_track_is_written_down_once(monkeypatch, tmp_path):
    sessions = [FakeSession("MSEdge", "Song", "Artist"), FakeSession("MSEdge.App", "Talk", "Host")]
    source, _ = _smtc(monkeypatch, tmp_path, *sessions)

    assert [source.current() for _ in range(3)] == [None] * 3

    lines = (tmp_path / "drops.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["title"] for line in lines] == ["Song", "Talk"]


def test_one_app_playing_two_things_at_once_is_not_recorded():
    """#368: a browser tab and an installed web app share a process tree, so a
    capture would hold both sounds under one name."""

    def playing(title: str, app_id: str) -> _SmtcCandidate:
        info = NowPlayingInfo(title=title, artist="Artist", app_id=app_id)
        return _SmtcCandidate(info=info, is_playing=True)

    web_app, tab = playing("Song", "MSEdge.UserData.Default"), playing("Talk", "MSEdge")
    other = playing("Tune", "Firefox")
    everything = LiveIdentityResolver(
        history_index=SpotifyHistoryIndex.from_events(
            ListenEvent(
                played_at="2026-01-01T00:00:00+00:00",
                source="spotify_extended",
                track=TrackRef(spotify_id=title, name=title, artist="Artist"),
            )
            for title in ("Song", "Talk", "Tune")
        )
    )

    assert _select_now_playing([web_app], resolver=everything) is web_app.info
    drops = []
    both = [web_app, tab, other]
    assert _select_now_playing(both, resolver=everything, on_drop=drops.append) is other.info
    assert drops == [web_app.info, tab.info]


def test_await_drains_an_operation_that_is_not_a_coroutine():
    """A WinRT operation is awaitable but not a coroutine; before Python 3.14
    ``asyncio.run`` refuses it, and the tray reported no track at all."""
    from music_intel_mcp.nowplaying import _await

    class Operation:
        def __await__(self):
            yield
            return "manager"

    assert _await(Operation()) == "manager"
