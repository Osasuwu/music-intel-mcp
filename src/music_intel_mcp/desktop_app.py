"""System-tray desktop shell for the continuous capture loop (#136).

Wraps :func:`~music_intel_mcp.continuous_capture.run_continuous_capture` in a
background thread behind a ``pystray`` icon so a non-technical user can
start collection with a double-click and stop it from the tray menu, instead
of a terminal invocation (``music-intel capture-loop``). This is the narrow
live-capture-supervision UI the "Engine-first scope" invariant carves out —
not a general product UI, which stays out of V0/V1 per GLOSSARY.md.

Opt-in ``desktop`` extra (``pystray`` + ``Pillow``); this module is never
imported by the core pipeline, only by its own console-script entry point
(``music-intel-desktop``), so the extras stay off the default install.
"""

from __future__ import annotations

import argparse
import os
import shutil
import threading
from collections.abc import Sequence

from dotenv import find_dotenv, load_dotenv

from .continuous_capture import run_continuous_capture
from .identity import MusicBrainzIsrcIndex
from .live_identity import (
    AcoustIdApiSource,
    LiveIdentityResolver,
    LiveNegativeCache,
    SpotifyHistoryIndex,
    TitleArtistYoutubeIndex,
)
from .store import PoolNotConfiguredError, UserStore, open_user_store

_CAPTURE_DURATION_S = 120.0  # #139 AC1: ~120s capture window
_POLL_INTERVAL_S = 5.0


def _build_live_resolver(store: UserStore) -> LiveIdentityResolver:
    """Mirrors ``cli.py``'s ``_build_live_resolver``: every network-backed
    rung is gated on its own credential, so a missing key skips that rung
    instead of crashing the tray loop. The #170 AC4/AC5 youtube-history rung
    is always local (built from this participant's own imported Takeout
    history), so it wires in unconditionally alongside the other local
    rungs. So does the #326 own-history rung, built from the same history
    load."""
    from .spotify_api import SpotifyApiIsrcSource, SpotifySearchApiSource

    acoustid_source = AcoustIdApiSource() if os.environ.get("ACOUSTID_API_KEY") else None
    spotify_search = None
    spotify_isrc = None
    if os.environ.get("SPOTIFY_CLIENT_ID") and os.environ.get("SPOTIFY_CLIENT_SECRET"):
        isrc_source = SpotifyApiIsrcSource()
        spotify_search = SpotifySearchApiSource(isrc_source=isrc_source)
        spotify_isrc = isrc_source

    events = store.load_history()

    return LiveIdentityResolver(
        history_index=SpotifyHistoryIndex.from_events(events),
        acoustid_source=acoustid_source,
        spotify_search=spotify_search,
        spotify_isrc=spotify_isrc,
        isrc_index=MusicBrainzIsrcIndex(),
        negative_cache=LiveNegativeCache(root=store.root),
        youtube_history_index=TitleArtistYoutubeIndex.from_events(events),
    )


def rung_summary(resolver: LiveIdentityResolver, *, fpcalc_on_path: bool) -> str:
    """One line naming the waterfall rungs that can fire and, for each one
    that cannot, why (#326): a tray missing every credential and ``fpcalc``
    ran only the name rung for months with nothing on screen to say so."""
    isrc_index = resolver.isrc_index
    if isrc_index is None:
        isrc_on = False
    elif isinstance(isrc_index, MusicBrainzIsrcIndex):
        isrc_on = isrc_index.available_path() is not None
    else:
        isrc_on = True
    if resolver.acoustid_source is None:
        acoustid_off: str | None = "no ACOUSTID_API_KEY"
    elif not fpcalc_on_path:
        acoustid_off = "fpcalc not on PATH"
    else:
        acoustid_off = None
    rungs: list[tuple[str, str | None]] = [
        ("history", None if resolver.history_index else "no Spotify history"),
        ("acoustid", acoustid_off),
        ("spotify", None if resolver.spotify_search is not None else "no Spotify credentials"),
        ("isrc→mbid", None if isrc_on else "no MusicBrainz ISRC index"),
        ("youtube", None if resolver.youtube_history_index else "no YouTube history"),
    ]
    on = [name for name, why in rungs if why is None]
    off = [f"{name} ({why})" for name, why in rungs if why is not None]
    summary = "rungs on: " + (", ".join(on) if on else "none")
    if off:
        summary += "; off: " + ", ".join(off)
    return summary


class _Status:
    """Thread-safe last-status string the tray menu polls to render its title."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._text = "starting..."
        self._rungs = "rungs: starting..."

    def set(self, text: str) -> None:
        with self._lock:
            self._text = text

    def get(self) -> str:
        with self._lock:
            return self._text

    def set_rungs(self, text: str) -> None:
        with self._lock:
            self._rungs = text

    def get_rungs(self) -> str:
        with self._lock:
            return self._rungs


def _run_loop(stop_event: threading.Event, status: _Status, store: UserStore) -> None:
    from .capture import WasapiProcessLoopbackCapture
    from .inference import DiscogsEffnetOnnxModel, MtgJamendoClassifier
    from .live_pipeline import DISCARDED_OUTCOMES
    from .nowplaying import DEFAULT_DROP_LOG_FILENAME, SmtcNowPlayingSource
    from .replay_presence import running_replay_browser

    def capture_factory(now_playing):
        return WasapiProcessLoopbackCapture(target_pid=now_playing.process_id)

    def on_result(now_playing, result) -> None:
        if result is None or result.outcome in DISCARDED_OUTCOMES:
            status.set(f"skipped: {now_playing.artist} - {now_playing.title}")
        else:
            status.set(f"captured: {now_playing.artist} - {now_playing.title}")

    def on_error(now_playing, exc: Exception) -> None:
        status.set(f"error on '{now_playing.title if now_playing else 'now playing'}': {exc}")

    # Startup (resolver, model files) sits inside the guard too: a missing
    # model must reach the tray status, not kill this thread silently.
    try:
        live_resolver = _build_live_resolver(store)
        embedding_model = DiscogsEffnetOnnxModel()
        classifier = MtgJamendoClassifier()
        status.set_rungs(
            rung_summary(live_resolver, fpcalc_on_path=shutil.which("fpcalc") is not None)
        )
        status.set("listening for now-playing...")
        run_continuous_capture(
            now_playing_source=SmtcNowPlayingSource(
                identity_resolver=live_resolver,
                replay_browser=lambda: running_replay_browser(store.root),
                drop_log_path=store.root / DEFAULT_DROP_LOG_FILENAME,
            ),
            live_identity_resolver=live_resolver,
            capture_factory=capture_factory,
            embedding_model=embedding_model,
            classifier=classifier,
            store=store,
            capture_duration_s=_CAPTURE_DURATION_S,
            poll_interval_s=_POLL_INTERVAL_S,
            stop_event=stop_event,
            on_result=on_result,
            on_error=on_error,
        )
    except Exception as exc:  # noqa: BLE001 -- the tray stays alive to show it
        status.set(f"stopped: fatal error ({exc})")


def _build_icon_image(color: str):
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 56, 56), fill=color)
    return image


def main(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point (``music-intel-desktop``).

    ``--data-dir`` (#165 AC1) opens a per-participant :class:`UserStore` rooted
    there instead of the process-cwd default, so a phone-only participant's
    transient per-participant root -- history, analyses, Spotify token,
    consent -- stays separate from any other root on the same machine.
    """
    import pystray

    parser = argparse.ArgumentParser(prog="music-intel-desktop")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="data root (default: $MUSIC_INTEL_DATA_DIR or ./data)",
    )
    parser.add_argument(
        "--pool-dir",
        default=None,
        help="node-level analysis pool (default: $MUSIC_INTEL_POOL_DIR, else no pool)",
    )
    args = parser.parse_args(argv)
    # #326: the same dotenv load as ``cli.main`` -- credentials, the data root
    # and the MusicBrainz index path set there must reach the tray too. The
    # host environment wins over the file.
    load_dotenv(find_dotenv(usecwd=True), override=False)
    try:
        store = open_user_store(args.data_dir, args.pool_dir)
    except PoolNotConfiguredError as exc:
        print(f"error: {exc}")
        return 2

    stop_event = threading.Event()
    status = _Status()

    worker = threading.Thread(target=_run_loop, args=(stop_event, status, store), daemon=True)
    worker.start()

    def on_quit(icon, _item) -> None:
        stop_event.set()
        icon.stop()

    icon = pystray.Icon(
        "music-intel",
        icon=_build_icon_image("#2b67c6"),
        title="music-intel — audio collector",
        menu=pystray.Menu(
            pystray.MenuItem(lambda _item: status.get(), None, enabled=False),
            pystray.MenuItem(lambda _item: status.get_rungs(), None, enabled=False),
            pystray.MenuItem("Quit", on_quit),
        ),
    )
    icon.run()
    worker.join(timeout=5.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
