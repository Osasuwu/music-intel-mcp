"""Continuous local capture loop (#136) — turns the one-shot #124 spike into
a supervised collector that keeps running until stopped.

Wraps :func:`~music_intel_mcp.live_pipeline.run_live_capture_spike` per
detected track change: polls a :class:`~music_intel_mcp.nowplaying.NowPlayingSource`
on an interval, skips re-capturing a track that's still playing, ends a capture
as soon as its track is over (#368), and isolates
any per-track failure (capture/inference/store) behind ``on_error`` so one bad
track never kills an unattended session — the loop logs and keeps
polling rather than raising. ``stop_event`` (a plain ``threading.Event``) is
the cooperative shutdown seam a tray "Quit" action or a test drives.

The one exception to "isolate and keep polling": a
:class:`~music_intel_mcp.inference.RssCeilingExceededError` after a successful
inference is journaled via ``on_error`` like any other failure, but then stops
the loop rather than continuing (#160 AC2) — memory growth past the configured
ceiling is a signal to stop, not a per-track fluke to shrug off.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from .capture import LoopbackSource
from .inference import (
    PEAK_RSS_CEILING_MB,
    AudioEmbeddingModel,
    ClassifierModel,
    RssCeilingExceededError,
    check_rss_ceiling,
)
from .live_identity import LiveIdentityResolver
from .live_pipeline import LiveCaptureResult, live_capture_journal_path, run_live_capture_spike
from .nowplaying import NowPlayingInfo, NowPlayingSource, track_key
from .store import UserStore


def run_continuous_capture(
    *,
    now_playing_source: NowPlayingSource,
    live_identity_resolver: LiveIdentityResolver,
    capture_factory: Callable[[NowPlayingInfo], LoopbackSource],
    embedding_model: AudioEmbeddingModel,
    classifier: ClassifierModel,
    store: UserStore,
    capture_duration_s: float = 120.0,
    poll_interval_s: float = 5.0,
    stop_event: threading.Event | None = None,
    on_result: Callable[[NowPlayingInfo, LiveCaptureResult | None], None] | None = None,
    on_error: Callable[[NowPlayingInfo | None, Exception], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rss_ceiling_mb: float = PEAK_RSS_CEILING_MB,
    rss_reader: Callable[[], float] | None = None,
    journal_path: Path | None = None,
) -> None:
    """Poll forever (until ``stop_event`` is set) capturing each new track once.

    ``capture_factory`` builds a fresh :class:`LoopbackSource` per detected
    track (the real backend needs the track's resolved ``process_id`` at
    construction time, which can change between tracks even for the same app).

    ``journal_path`` defaults to :func:`~music_intel_mcp.live_pipeline.live_capture_journal_path`
    for ``store`` — a silent/short organic capture (#179) is journaled there.

    ``on_error`` gets ``None`` for the track when now-playing itself could not
    be read.
    """
    stop_event = stop_event or threading.Event()
    last_key: tuple[str, str, str] | None = None
    if journal_path is None:
        journal_path = live_capture_journal_path(store)

    while not stop_event.is_set():
        try:
            now_playing = now_playing_source.current()
        except OSError as exc:
            # A media session that refuses a call for a while (#368) must not
            # end the collector.
            if on_error is not None:
                on_error(None, exc)
            sleep(poll_interval_s)
            continue
        if now_playing is None:
            last_key = None
        else:
            key = track_key(now_playing)
            if key == last_key or now_playing.process_id is None:
                pass
            else:
                last_key = key
                try:
                    capture = capture_factory(now_playing)
                    result = run_live_capture_spike(
                        duration_s=capture_duration_s,
                        now_playing_source=now_playing_source,
                        now_playing=now_playing,
                        live_identity_resolver=live_identity_resolver,
                        capture=capture,
                        embedding_model=embedding_model,
                        classifier=classifier,
                        store=store,
                        journal_path=journal_path,
                    )
                    check_rss_ceiling(ceiling_mb=rss_ceiling_mb, rss_reader=rss_reader)
                except RssCeilingExceededError as exc:
                    # unlike a generic per-track error, a ceiling breach must stop
                    # the loop, not just be isolated and continue (#160 AC2).
                    if on_error is not None:
                        on_error(now_playing, exc)
                    return
                except Exception as exc:  # noqa: BLE001 -- handed to on_error
                    # must survive to keep polling (#136) — an unattended session
                    # shouldn't die on one bad track.
                    if on_error is not None:
                        on_error(now_playing, exc)
                else:
                    if on_result is not None:
                        on_result(now_playing, result)
                    if result is not None and result.outcome == "interrupted":
                        # Look at once: the next track is already playing, or
                        # this one still is and has only begun again (#368).
                        last_key = None
                        continue

        sleep(poll_interval_s)
