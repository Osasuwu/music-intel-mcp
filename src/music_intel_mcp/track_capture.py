"""Captures whole tracks from the Spotify desktop app, one recording per track
(the friends' collector, #265).

The owner's loop (``continuous_capture.py``) reads the title once and then
records 120 s, whatever plays by then. For a base that other people fill, a
record has to be the track it is named after, so here the recording follows
the track:

- it begins only when one playing track gives way to another. A track that is
  resumed, or already plays when the app starts, began at an unknown place;
- it ends when the title changes or the playback stops, and what was read last
  is dropped, because it may belong to the next track;
- under :data:`WINDOW_S` nothing is kept, over :data:`MAX_TRACK_S` neither:
  that is a podcast or a mix, not a track.

Only the Spotify app is looked at. The titles of other programs, browsers
included, are never read. Audio stays in memory and is dropped when the track
ends.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from .capture import LoopbackSource, WasapiProcessLoopbackCapture
from .inference import EMBEDDING_SPACE_VERSION, DiscogsEffnetOnnxModel, _mel_patches
from .live_identity import ProvenanceSidecar, normalize_track_name
from .replay_capture import RMS_SILENCE_THRESHOLD, _rms
from .shared_base import EMBEDDING_DIMS
from .store import CaptureWindow, UserStore, record_filename

log = logging.getLogger(__name__)

WINDOW_S = 120.0
"""What is embedded and sent: the track's first 120 s, as in replay."""
BLOCK_S = 20.48
"""Ten mel patches. An embedding of each block of the track stays on this PC,
so that another window (#312) can be put together without listening again."""
MAX_TRACK_S = 15 * 60.0
TAIL_S = 3.0
"""Dropped at the end: a title change is seen up to a poll late."""
READ_S = 1.0
POLL_S = 1.0
MAX_GAP_S = 5.0
"""The longest pause between two tracks that still counts as one giving way to
the other."""
_MAX_EMPTY_READS = 3
_PATCH_BATCH = 8


@dataclass(frozen=True)
class PlayingTrack:
    title: str
    artist: str
    app_id: str


class Playback(Protocol):
    def playing(self) -> PlayingTrack | None:
        """The track that sounds now, or ``None``: paused, stopped, no app."""

    def open_capture(self, track: PlayingTrack) -> LoopbackSource | None:
        """The sound of that track's app, not started yet."""


Embed = Callable[[np.ndarray, int], tuple[np.ndarray, float]]
"""``embed(pcm, sample_rate) -> (embedding, input_rms)``."""


class NotRecorded(Exception):
    """This track gives no record. The message is the reason, in one word or
    two; it goes to the log, which names no tracks."""


@dataclass(frozen=True)
class RecordedTrack:
    window: np.ndarray
    sample_rate: int
    blocks: list[np.ndarray]


def _block_embedding(pcm: np.ndarray, sample_rate: int, embed: Embed) -> np.ndarray:
    """A silent block has no embedding: a row of NaN keeps its place."""
    if _rms(pcm) < RMS_SILENCE_THRESHOLD:
        return np.full(EMBEDDING_DIMS, np.nan)
    return embed(pcm, sample_rate)[0]


def record_track(
    capture: LoopbackSource, still_playing: Callable[[], bool], embed: Embed
) -> RecordedTrack:
    """Record until the track is over. Raises :class:`NotRecorded` when what
    was recorded is not a whole window of one track."""
    window: np.ndarray | None = None
    blocks: list[np.ndarray] = []
    chunks: list[np.ndarray] = []  # all of it until the window is cut, then the uncut rest
    total = 0  # samples read since the start
    cut = 0  # samples already embedded as blocks
    empty_reads = 0
    rate = 0

    capture.start()
    try:
        while True:
            frame = capture.read(READ_S)
            rate = frame.sample_rate
            if not still_playing():
                break
            if len(frame.samples) < READ_S * rate / 2:
                # The app says it plays and gives no sound: it is muted by
                # Windows, or plays on another device.
                empty_reads += 1
                if total or empty_reads == _MAX_EMPTY_READS:
                    break
                continue
            chunks.append(frame.samples)
            total += len(frame.samples)
            if total > MAX_TRACK_S * rate:
                raise NotRecorded("too long")

            sure = total - int(TAIL_S * rate)
            if window is None:
                if sure < WINDOW_S * rate:
                    continue
                window = np.concatenate(chunks)[: int(WINDOW_S * rate)]
                # Before any embedding, which scales the volume away.
                if _rms(window) < RMS_SILENCE_THRESHOLD:
                    raise NotRecorded("too quiet")
            block = int(BLOCK_S * rate)
            while sure - cut >= block:
                rest = np.concatenate(chunks)
                blocks.append(_block_embedding(rest[:block], rate, embed))
                chunks = [rest[block:]]
                cut += block
    finally:
        capture.stop()

    if not total:
        raise NotRecorded("no sound")
    if window is None:
        raise NotRecorded("too short")
    return RecordedTrack(window, rate, blocks)


def blocks_path(store: UserStore, key: str) -> Path:
    return store.root / "track_blocks" / record_filename(key, ".npz")


class TrackCollector:
    """Watches the player and turns every whole track into an analysis file."""

    def __init__(
        self,
        *,
        playback: Playback,
        store: UserStore,
        embed: Embed,
        fingerprint: Callable[[np.ndarray, int], tuple[list[int], float]],
        active: Callable[[], bool],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._playback = playback
        self._store = store
        self._embed = embed
        self._fingerprint = fingerprint
        self._active = active
        self._clock = clock
        self._last: PlayingTrack | None = None
        self._last_seen = 0.0

    def poll(self) -> str | None:
        """Look at the player once; when a new track has just begun, stay with
        it to its end. Returns what became of that track, for the log."""
        track = self._playback.playing()
        if track is None:
            return None
        began = (
            self._last is not None
            and track != self._last
            and self._clock() - self._last_seen <= MAX_GAP_S
        )
        self._last, self._last_seen = track, self._clock()
        if not began:
            return None
        try:
            return self._collect(track)
        except NotRecorded as exc:
            return str(exc)

    def _still(self, track: PlayingTrack) -> bool:
        if not self._active() or self._playback.playing() != track:
            return False
        self._last_seen = self._clock()
        return True

    def _collect(self, track: PlayingTrack) -> str:
        key = f"name:{normalize_track_name(track.title, track.artist)}"
        if self._store.has_audio_analysis(key):
            raise NotRecorded("already here")
        capture = self._playback.open_capture(track)
        if capture is None:
            raise NotRecorded("no process")
        recorded = record_track(capture, lambda: self._still(track), self._embed)
        if not self._active():
            raise NotRecorded("paused")
        self._save(key, track, recorded)
        return "recorded"

    def _save(self, key: str, track: PlayingTrack, recorded: RecordedTrack) -> None:
        embedding, input_rms = self._embed(recorded.window, recorded.sample_rate)
        self._write_blocks(key, recorded.blocks)
        try:
            values, duration_s = self._fingerprint(recorded.window, recorded.sample_rate)
            self._store.write_fingerprint(track_id=key, fingerprint=values, duration_s=duration_s)
        except Exception:
            # The embedding is worth keeping without it.
            log.exception("no fingerprint")
        # Last: the outbox takes a record as soon as this file is there.
        self._store.write_audio_analysis(
            track_id=key,
            embedding=embedding,
            tags={},  # the classifier's reading of the embedding, made where it is needed
            provenance=ProvenanceSidecar(
                raw_title=track.title,
                raw_artist=track.artist,
                app_id=track.app_id,
                captured_at=datetime.now(UTC).isoformat(),
            ),
            model_version=EMBEDDING_SPACE_VERSION,
            input_rms=input_rms,
            # Within a poll and the helper's start, so a second or two.
            window=CaptureWindow("live", window_start_s=0.0, window_len_s=WINDOW_S),
        )

    def _write_blocks(self, key: str, blocks: list[np.ndarray]) -> None:
        path = blocks_path(self._store, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            track_id=key,
            embeddings=np.asarray(blocks, dtype=np.float16),
            block_len_s=BLOCK_S,
            model_version=EMBEDDING_SPACE_VERSION,
        )


class SmallBatchEmbedder:
    """:meth:`DiscogsEffnetOnnxModel.embed`, a few patches at a time: the same
    vector, without the memory peak of a whole window in one batch on a PC
    that is not ours."""

    def __init__(self, model: DiscogsEffnetOnnxModel) -> None:
        self._model = model

    def __call__(self, pcm: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
        patches, input_rms = _mel_patches(pcm, sample_rate)
        rows = [
            self._model.embed_patches(patches[start : start + _PATCH_BATCH])
            for start in range(0, len(patches), _PATCH_BATCH)
        ]
        return np.concatenate(rows).mean(axis=0), input_rms


class SpotifyDesktop:
    """:class:`Playback` of the Spotify app on Windows."""

    def playing(self) -> PlayingTrack | None:
        for attempt in range(3):
            try:
                return self._playing()
            except OSError:
                # The media session of an app that is changing tracks can
                # refuse a call for a moment.
                if attempt == 2:
                    raise
                time.sleep(0.1)
        return None

    def _playing(self) -> PlayingTrack | None:
        from .nowplaying import _await, _classify_app

        from winsdk.windows.media.control import (  # isort: skip
            GlobalSystemMediaTransportControlsSessionManager as SessionManager,
            GlobalSystemMediaTransportControlsSessionPlaybackStatus as PlaybackStatus,
        )

        manager = _await(SessionManager.request_async())
        for session in manager.get_sessions():
            app_id = session.source_app_user_model_id
            if _classify_app(app_id) != "spotify":
                continue
            state = session.get_playback_info()
            if state is None or state.playback_status != PlaybackStatus.PLAYING:
                continue
            properties = _await(session.try_get_media_properties_async())
            if properties is None or not properties.title or not properties.artist:
                continue
            return PlayingTrack(properties.title, properties.artist, app_id)
        return None

    def open_capture(self, track: PlayingTrack) -> LoopbackSource | None:
        from .nowplaying import _process_id_for_app

        process_id = _process_id_for_app(track.app_id)
        return None if process_id is None else WasapiProcessLoopbackCapture(target_pid=process_id)
