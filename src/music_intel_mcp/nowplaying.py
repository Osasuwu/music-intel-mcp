"""Now-playing detection for the live-capture spike (#124 AC4).

Uses Windows System Media Transport Controls (SMTC) via the ``winsdk`` package
rather than Spotify Web API user-authorized OAuth: this codebase's Spotify
integration (``spotify_api.py``) only implements the client-credentials flow,
and SMTC gives both the track metadata *and* the source app/process in one
OS-level call with no new auth flow to build.

Two identity resolvers are involved, deliberately kept apart (#145): the
pre-capture browser-admission gate (``SmtcNowPlayingSource`` /
``_is_resolvable``) walks the richer, AcoustID-first
:class:`~music_intel_mcp.live_identity.LiveIdentityResolver` waterfall to
decide whether a candidate browser tab is even worth capturing, while
``resolve_now_playing`` — a separate, out-of-scope-for-#145 function — feeds
whatever identity SMTC exposes into the older spotify_id -> ISRC -> MBID
waterfall (:class:`~music_intel_mcp.identity.IdentityResolver`) so the played
track is matched the same way every other track in this codebase is. They
share a same-named ``resolver`` parameter by coincidence, not by design
relationship.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from .identity import IdentityResolver, ResolvedIdentity
from .live_identity import LiveIdentityResolver
from .models import TrackRef
from .store import resolve_data_root

# #145 AC3: rejected browser SMTC candidates are a transparent rejection, not
# a silent drop — appended here (JSONL, mirrors store.py's append-only
# convention) so a wrong admission call is debuggable after the fact.
DEFAULT_DROP_LOG_FILENAME = "smtc_drops.jsonl"

# App-id allowlist (#138): only these app "stems" (AUMID suffix / exe name,
# lowercased, extension-stripped — same normalization as _process_id_for_app)
# are ever captured. A browser's AUMID identifies the browser process, not the
# tab/site, so a browser candidate additionally needs the resolvability gate
# below (see _select_now_playing) — see docs/domain/live-capture-pipeline.md.
DEFAULT_SPOTIFY_APP_STEM = "spotify"
DEFAULT_BROWSER_APP_STEMS = frozenset({"chrome", "msedge", "firefox", "brave", "opera", "vivaldi"})

AppClass = Literal["spotify", "browser", "other"]


@dataclass
class NowPlayingInfo:
    """What SMTC (or a test double) reports about the currently playing track."""

    title: str
    artist: str
    app_id: str
    process_id: int | None = None
    spotify_id: str | None = None


def track_key(info: NowPlayingInfo) -> tuple[str, str, str]:
    """Same track still playing: title, artist and source app, known before any
    identity resolution."""
    return (info.title, info.artist, info.app_id)


@runtime_checkable
class NowPlayingSource(Protocol):
    def current(self) -> NowPlayingInfo | None: ...


class InMemoryNowPlayingSource:
    """Fixed-value :class:`NowPlayingSource` for tests."""

    def __init__(self, info: NowPlayingInfo | None) -> None:
        self._info = info

    def current(self) -> NowPlayingInfo | None:
        return self._info


class SmtcNowPlayingSource:
    """Production :class:`NowPlayingSource` backed by the Windows SMTC session
    manager (``winsdk.windows.media.control``). Imports ``winsdk`` lazily so
    the module stays importable (and this class merely unusable) off Windows
    or without the package installed.

    Enumerates *all* sessions (#138) rather than trusting
    ``get_current_session()``'s single-session guess — a music session behind
    a non-media foreground app (e.g. a browser tab holding focus) is otherwise
    invisible. Selection across the enumerated, allowlisted, Playing
    candidates is delegated to :func:`_select_now_playing`, which needs
    ``identity_resolver`` to gate ambiguous browser-AUMID candidates.

    ``replay_browser`` answers, at every read, which browser a running Spotify
    replay plays in (:func:`~music_intel_mcp.replay_presence.
    running_replay_browser`): what plays there is the replay, not the
    listener (#361).
    """

    def __init__(
        self,
        *,
        identity_resolver: LiveIdentityResolver,
        replay_browser: Callable[[], str | None],
        drop_log_path: str | Path | None = None,
    ) -> None:
        self._identity_resolver = identity_resolver
        self._replay_browser = replay_browser
        self._admission_memo: dict[tuple[str, str, str], bool | float] = {}
        self._dropped: set[tuple[str, str, str]] = set()
        self._last: NowPlayingInfo | None = None
        self._drop_log_path = (
            Path(drop_log_path)
            if drop_log_path is not None
            else resolve_data_root(None) / DEFAULT_DROP_LOG_FILENAME
        )

    def _log_drop(self, info: NowPlayingInfo) -> None:
        if track_key(info) in self._dropped:
            return
        self._dropped.add(track_key(info))
        self._drop_log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"title": info.title, "artist": info.artist, "app_id": info.app_id}
        with self._drop_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload) + "\n")

    def current(self) -> NowPlayingInfo | None:
        for _ in range(_SESSION_READ_ATTEMPTS - 1):
            try:
                return self._current()
            except OSError:
                # The media session of an app that is changing tracks can
                # refuse a call for a moment.
                time.sleep(_SESSION_READ_RETRY_S)
        return self._current()

    def _current(self) -> NowPlayingInfo | None:
        from winsdk.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionManager as SessionManager,
        )
        from winsdk.windows.media.control import (
            GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
        )

        manager = _await(SessionManager.request_async())
        candidates = []
        for session in manager.get_sessions():
            props = _await(session.try_get_media_properties_async())
            playback_info = session.get_playback_info()
            app_id = session.source_app_user_model_id
            info = NowPlayingInfo(
                title=props.title or "",
                artist=props.artist or "",
                app_id=app_id,
            )
            is_playing = (
                playback_info is not None
                and playback_info.playback_status == PlaybackStatus.PLAYING
            )
            candidates.append(_SmtcCandidate(info=info, is_playing=is_playing))

        info = _select_now_playing(
            candidates,
            resolver=self._identity_resolver,
            admission_memo=self._admission_memo,
            on_drop=self._log_drop,
            replay_browser=self._replay_browser(),
        )
        # A capture asks every second whether its track still plays (#368), and
        # finding a process means walking all of them: once per track.
        known = self._last
        if (
            info is None
            or known is None
            or known.process_id is None
            or track_key(known) != track_key(info)
        ):
            known = info and replace(info, process_id=_process_id_for_app(info.app_id))
        self._last = known
        return known


_SESSION_READ_ATTEMPTS = 3
_SESSION_READ_RETRY_S = 0.1


def _await(async_op):
    """Synchronously drain a WinRT ``IAsyncOperation`` (winsdk has no bundled
    sync helper); used only by the production SMTC path.

    The operation is awaited inside a coroutine because ``asyncio.run`` takes
    any awaitable only since Python 3.14. On 3.11-3.13 it raises ValueError for
    this one, and the collector never saw a track there."""
    import asyncio

    async def drain():
        return await async_op

    return asyncio.run(drain())


@dataclass
class _SmtcCandidate:
    """One enumerated SMTC session, pre-selection (#138)."""

    info: NowPlayingInfo
    is_playing: bool


def _app_stem(app_id: str) -> str:
    """Normalize an SMTC ``source_app_user_model_id`` to a comparable "stem":
    strip the AUMID's ``Package!App`` suffix (or bare exe name) down to its
    lowercased, extension-free display name — the same normalization
    :func:`_process_id_for_app` uses to match psutil process names.

    Real multi-profile Chromium AUMIDs (e.g. ``MSEdge.UserData.Profile2``)
    have no ``!`` separator and multiple dot segments, so ``Path.stem``
    (which only strips the last segment) leaves ``msedge.userdata`` instead
    of the bare process stem. Take the first dot segment instead — this
    still collapses a plain ``chrome.exe`` to ``chrome``."""
    name = app_id.rsplit("!", 1)[-1]
    return Path(name).name.split(".", 1)[0].lower()


def _classify_app(
    app_id: str,
    *,
    spotify_stem: str = DEFAULT_SPOTIFY_APP_STEM,
    browser_stems: frozenset[str] = DEFAULT_BROWSER_APP_STEMS,
) -> AppClass:
    stem = _app_stem(app_id)
    if stem == spotify_stem:
        return "spotify"
    if stem in browser_stems:
        return "browser"
    return "other"


RUNG_ERROR_RETRY_S = 300.0
"""Cooldown before a browser tab rejected by a rung error is re-resolved
(#326 round 2): retrying on every read would re-run Spotify's backoff
each time against a throttled or failing API."""


def _is_resolvable(
    candidate: _SmtcCandidate,
    resolver: LiveIdentityResolver,
    admission_memo: dict[tuple[str, str, str], bool | float],
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """A browser SMTC session's ``app_id`` can't distinguish a music tab from
    any other tab (e.g. a podcast, a video call) playing audio in the same
    browser — so browser candidates are only admitted if their track actually
    resolves through the identity waterfall to something more specific than a
    bare name match. This gate runs pre-capture (no PCM yet), so it only ever
    reaches the waterfall's text rungs (own history since #326, spotify_search,
    mb_name) — the ``fingerprint=None`` AcoustID rung is a no-op here (#145).
    A title/artist the participant has played before admits the tab: their
    own history is evidence it is music. See
    docs/domain/live-capture-pipeline.md for why an allowlist alone can't do
    this.

    ``admission_memo`` caches the verdict per ``(title, artist, app_id)`` for
    the session's lifetime (#145 AC2) — this gate runs on every read (a 5 s
    poll, or once a second during a capture), not once per track, so without
    memoization the same browser track would walk the waterfall repeatedly.

    A rejection caused by a rung error (#326: the waterfall falls through to
    the name level) says nothing about the tab, so it is not memoized as a
    verdict: the key holds the ``clock()`` time after which it is resolved
    again (:data:`RUNG_ERROR_RETRY_S` from now). Until then the tab stays
    rejected without a resolver call, and the caller, seeing the key,
    reports the drop only once."""
    key = track_key(candidate.info)
    cached = admission_memo.get(key)
    if isinstance(cached, bool):
        return cached
    if cached is not None and clock() < cached:
        return False
    identity = resolver.resolve(
        title=candidate.info.title,
        artist=candidate.info.artist,
        fingerprint=None,
    )
    verdict = identity.level != "name"
    if identity.rung_errors and not verdict:
        admission_memo[key] = clock() + RUNG_ERROR_RETRY_S
    else:
        admission_memo[key] = verdict
    return verdict


def _select_now_playing(
    candidates: list[_SmtcCandidate],
    *,
    resolver: LiveIdentityResolver,
    admission_memo: dict[tuple[str, str, str], bool | float] | None = None,
    on_drop: Callable[[NowPlayingInfo], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    replay_browser: str | None = None,
    spotify_stem: str = DEFAULT_SPOTIFY_APP_STEM,
    browser_stems: frozenset[str] = DEFAULT_BROWSER_APP_STEMS,
) -> NowPlayingInfo | None:
    """Pick one track out of every enumerated SMTC session (#138).

    Filters to allowlisted (Spotify or a known browser), currently-``Playing``
    candidates; browser candidates are additionally gated on identity
    resolvability. Ties (multiple simultaneously-Playing candidates) prefer
    Spotify, else the first Playing candidate in enumeration order — SMTC
    exposes no reliable recency signal, so no recency heuristic is used.

    ``admission_memo`` defaults to a fresh, call-scoped dict when omitted
    (as every pre-#145-AC2 caller does) — only a caller holding one memo
    across repeated calls (:class:`SmtcNowPlayingSource`) gets the
    once-per-session memoization.

    ``on_drop`` is called with a rejected browser candidate's
    :class:`NowPlayingInfo` (#145 AC3) — a transparent-rejection hook so a
    caller can persist a breadcrumb without this function knowing about file
    I/O. Never called for the memo's cached rejections (only the resolver
    call site knows it's a fresh verdict) — see
    :class:`SmtcNowPlayingSource` for the JSONL sink.

    ``replay_browser`` is the app stem of the browser a replay plays in
    (#361). Its sessions are left out before the gate, with no drop recorded.

    An app with two sessions playing at once (a browser tab and an installed
    web app) is left out too: capture is per process tree, so it would record
    both under one name (#368). Each of them is a drop at every call; the
    caller's sink keeps one line per track.
    """
    if admission_memo is None:
        admission_memo = {}
    playing_per_app = Counter(_app_stem(c.info.app_id) for c in candidates if c.is_playing)
    allowlisted = []
    for candidate in candidates:
        if not candidate.is_playing:
            continue
        if _app_stem(candidate.info.app_id) == replay_browser:
            continue
        app_class = _classify_app(
            candidate.info.app_id, spotify_stem=spotify_stem, browser_stems=browser_stems
        )
        if app_class == "other":
            continue
        if playing_per_app[_app_stem(candidate.info.app_id)] > 1:
            if on_drop is not None:
                on_drop(candidate.info)
            continue
        if app_class == "browser":
            was_cached = track_key(candidate.info) in admission_memo
            if not _is_resolvable(candidate, resolver, admission_memo, clock):
                if on_drop is not None and not was_cached:
                    on_drop(candidate.info)
                continue
        allowlisted.append((app_class, candidate))

    for app_class, candidate in allowlisted:
        if app_class == "spotify":
            return candidate.info
    if allowlisted:
        return allowlisted[0][1].info
    return None


def _process_id_for_app(app_id: str) -> int | None:
    """Best-effort PID lookup for an SMTC ``source_app_user_model_id``, used to
    scope WASAPI per-process loopback capture.

    The AUMID suffix (e.g. ``Spotify`` from ``SpotifyAB.SpotifyMusic_...!Spotify``)
    is the app's display name, not its exe filename — psutil reports
    ``Spotify.exe``, so comparison strips the extension. UWP-packaged apps (like
    the Store Spotify build) also run as several sibling ``Spotify.exe``
    processes rather than one; loopback capture uses
    ``PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`` (_wasapi_loopback.py),
    which only covers the target PID's own descendants, so the ancestor-most
    match (the one whose parent isn't itself a match) is picked to maximize
    tree coverage.
    """
    import psutil

    stem = _app_stem(app_id)

    matches = [
        proc.info["pid"]
        for proc in psutil.process_iter(["pid", "name"])
        if Path(proc.info.get("name") or "").stem.lower() == stem
    ]
    if not matches:
        return None

    match_set = set(matches)
    for pid in matches:
        try:
            ppid = psutil.Process(pid).ppid()
        except psutil.Error:
            continue
        if ppid not in match_set:
            return pid
    return matches[0]


def resolve_now_playing(
    source: NowPlayingSource, resolver: IdentityResolver
) -> tuple[NowPlayingInfo, ResolvedIdentity] | None:
    """Read the current track from ``source`` and resolve it through
    ``resolver``'s identity waterfall. ``None`` when nothing is playing."""
    now_playing = source.current()
    if now_playing is None:
        return None
    track = TrackRef(
        spotify_id=now_playing.spotify_id,
        name=now_playing.title,
        artist=now_playing.artist,
    )
    identity = resolver.resolve(track)
    return now_playing, identity
