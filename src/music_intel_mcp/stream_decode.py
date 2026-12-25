"""YouTube stream-decode capture (#170 AC1) — post-pilot follow-up.

The pilot's live capture path (``capture.py``) listens to loopback audio from
a playing desktop app. A YouTube Music participant instead needs the audio
decoded directly from a ``youtube_id`` — no playback device involved. This
module is the decode-side counterpart to ``capture.LoopbackSource``: a
``StreamDecodeSource`` Protocol seam with a real yt-dlp-backed implementation
and an in-memory fake, mirroring that module's
``LoopbackSource``/``FakeLoopbackCapture``/``WasapiProcessLoopbackCapture``
triad so ``run_stream_decode_capture`` below is fully testable without
network access or yt-dlp installed.

``yt-dlp`` is an optional dependency (AC1): imported lazily inside
``YtDlpStreamDecodeSource.decode`` (mirrors ``live_identity.py``'s
``AcoustIdApiSource.match`` lazy ``httpx`` import) so the module — and the
package as a whole — stays importable without it. Its absence surfaces as
``YtDlpNotInstalledError`` only when ``decode`` is actually called, not at
import time.
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .capture import AudioFrame
from .inference import (
    EMBEDDING_SPACE_VERSION,
    AudioEmbeddingModel,
    ClassifierModel,
    InferenceResult,
    run_inference,
)
from .live_pipeline import LiveCaptureOutcome
from .models import TrackRef
from .replay_capture import (
    RMS_SILENCE_THRESHOLD,
    ReplayJournalEntry,
    _rms,
    append_replay_journal_entry,
    read_journal_lines,
)
from .shared_store import canonical_track_id
from .store import CaptureWindow, UserStore


class YtDlpNotInstalledError(RuntimeError):
    """Raised by :meth:`YtDlpStreamDecodeSource.decode` when ``yt-dlp`` is not
    installed — the branch degrades (a catchable error at call time) rather
    than breaking the package (#170 AC1)."""


class VideoUnavailableError(RuntimeError):
    """Raised by a :class:`StreamDecodeSource` when the video itself cannot be
    had: removed, private, region-locked, age-gated or members-only (#170 AC2).
    Final: a later run does not offer the track again. Which failures count is
    :func:`is_video_gone`'s call (#341)."""


class StreamDecodeFailedError(RuntimeError):
    """Raised by a :class:`StreamDecodeSource` when this attempt failed and says
    nothing final about the video (#341): ffmpeg could not read the stream, a
    bot check, a rate limit, the network. A later run offers the track again.
    Not a :class:`VideoUnavailableError`, so a caller cannot take one for the
    other."""


# Checked first: YouTube words a rate limit and a captcha as "Video unavailable.
# This content isn't available, try again later", which holds a gone marker too.
_TEMPORARY_MARKERS = ("try again later", "captcha")

_GONE_MARKERS = (
    "private video",
    "video unavailable",
    "video is unavailable",
    "video is not available",
    "has been removed",
    "no longer available",
    "available in your country",
    "confirm your age",
    "join this channel",
)


def is_video_gone(reason: str | None) -> bool:
    """Whether a decode failure's text says the video itself cannot be had.

    One classifier for a fresh failure and for a journal line, so ``unavailable``
    lines written before #341, which mixed both kinds, are read by the same
    rule. yt-dlp gives no error code, only YouTube's own text. A text that
    matches nothing is temporary: a wrong "temporary" costs one more attempt a
    run, a wrong "gone" loses the track."""
    text = (reason or "").casefold()
    if any(marker in text for marker in _TEMPORARY_MARKERS):
        return False
    return any(marker in text for marker in _GONE_MARKERS)


_URL_RE = re.compile(r"https?://\S+")


def redact_urls(text: str) -> str:
    """``text`` with every http(s) URL replaced by ``<url>``. A signed
    googlevideo stream URL carries the requester's IP address and a
    signature, so it stays out of journals and reports (#312 offline run)."""
    return _URL_RE.sub("<url>", text)


def missing_stream_decode_tools() -> list[str]:
    """The tools ``YtDlpStreamDecodeSource`` needs that this machine lacks:
    ``yt-dlp`` (the ``stream-decode`` extra) and ``ffmpeg`` on PATH. Empty when
    both are present. A command checks this before its first track, so a
    missing tool stops the run with a message instead of failing every track."""
    missing = []
    if importlib.util.find_spec("yt_dlp") is None:
        missing.append("yt-dlp")
    if shutil.which("ffmpeg") is None:
        missing.append("ffmpeg")
    return missing


@dataclass
class DecodedStream(AudioFrame):
    """A video's decoded audio, with the length YouTube gives for the video;
    ``None`` when it gives none. :func:`decode_rejection` compares the two."""

    video_duration_s: float | None = None


@runtime_checkable
class StreamDecodeSource(Protocol):
    """decode seam every stream-decode backend (real or fake) implements —
    mirrors ``capture.py``'s ``LoopbackSource`` Protocol."""

    def decode(self, youtube_id: str) -> DecodedStream: ...


class FakeStreamDecodeSource:
    """Test double for :class:`StreamDecodeSource` — synthesizes a stereo
    sine tone instead of touching yt-dlp/network, mirroring ``capture.py``'s
    ``FakeLoopbackCapture``."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 2,
        duration_s: float = 1.0,
        frequency_hz: float = 440.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.duration_s = duration_s
        self.frequency_hz = frequency_hz
        self.decoded_youtube_ids: list[str] = []

    def decode(self, youtube_id: str) -> DecodedStream:
        self.decoded_youtube_ids.append(youtube_id)
        n = max(0, int(self.duration_s * self.sample_rate))
        t = np.arange(n) / self.sample_rate
        tone = (0.1 * np.sin(2 * np.pi * self.frequency_hz * t)).astype(np.float32)
        samples = np.repeat(tone.reshape(-1, 1), self.channels, axis=1)
        return DecodedStream(samples=samples, sample_rate=self.sample_rate)


class YtDlpStreamDecodeSource:
    """Real :class:`StreamDecodeSource` backend — resolves ``youtube_id`` to a
    direct audio-stream URL via yt-dlp, then decodes it to stereo PCM locally
    via an ``ffmpeg`` subprocess (decision ``29743073``: decode runs locally
    beside the desktop app; yt-dlp is never vendored, only its extraction
    step used). ``yt_dlp`` is imported lazily inside :meth:`decode` (mirrors
    ``live_identity.py``'s ``AcoustIdApiSource.match`` lazy ``httpx`` import)
    so the module stays importable without the dependency installed; not
    unit-tested against a real video — exercised only in the live smoke
    session, same caveat as ``capture.py``'s
    ``WasapiProcessLoopbackCapture``."""

    def __init__(self, *, sample_rate: int = 44100, channels: int = 2) -> None:
        self.sample_rate = sample_rate
        self.channels = channels

    def decode(self, youtube_id: str) -> DecodedStream:
        try:
            import yt_dlp
        except ImportError as exc:
            raise YtDlpNotInstalledError(
                "yt-dlp is not installed -- stream-decode capture is "
                "unavailable for this branch. Install it with "
                "`pip install yt-dlp` to enable YouTube stream decoding."
            ) from exc

        ydl_opts = {
            "format": "bestaudio/best",
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        url = f"https://www.youtube.com/watch?v={youtube_id}"
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except yt_dlp.utils.DownloadError as exc:
            reason = f"{youtube_id}: {redact_urls(str(exc))}"
            if is_video_gone(reason):
                raise VideoUnavailableError(reason) from exc
            raise StreamDecodeFailedError(reason) from exc
        stream_url = info["url"]

        try:
            samples = _decode_stream_to_pcm(
                stream_url, sample_rate=self.sample_rate, channels=self.channels
            )
        except (subprocess.CalledProcessError, FileNotFoundError, ValueError) as exc:
            # Caught so one bad stream is journaled instead of crashing the
            # batch (PR #196). ValueError: a stream that drops mid-transfer can
            # leave ffmpeg exiting 0 with a buffer cut inside a sample, which
            # the reshape refuses. None of these says the video is gone: in the
            # first offline run (#312) 409 of 527 failures were googlevideo
            # answering 403 in bursts, and those videos decoded later (#341).
            raise StreamDecodeFailedError(
                f"{youtube_id}: ffmpeg decode failed: {_describe_decode_failure(exc)}"
            ) from exc
        return DecodedStream(
            samples=samples,
            sample_rate=self.sample_rate,
            video_duration_s=info.get("duration"),
        )


def _describe_decode_failure(exc: Exception) -> str:
    """A journal-safe description of an ffmpeg failure: the exit code and
    ffmpeg's last stderr line, URLs redacted. ``str()`` of a
    ``CalledProcessError`` would print the whole command, signed URL and all,
    and say nothing about why ffmpeg failed."""
    if isinstance(exc, subprocess.CalledProcessError):
        stderr = exc.stderr or b""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        lines = [line.strip() for line in stderr.splitlines() if line.strip()]
        tail = f": {redact_urls(lines[-1])}" if lines else ""
        return f"exit status {exc.returncode}{tail}"
    if isinstance(exc, FileNotFoundError):
        return "ffmpeg not found on PATH"
    return f"truncated stream ({redact_urls(str(exc))})"


def _decode_stream_to_pcm(stream_url: str, *, sample_rate: int, channels: int) -> np.ndarray:
    """``ffmpeg`` subprocess: decode the extracted stream URL to raw
    interleaved float32 PCM, reshaped to :class:`AudioFrame`'s
    ``(n_samples, channels)`` contract. Part of the real, not-unit-tested
    ``YtDlpStreamDecodeSource`` backend (see its docstring)."""
    cmd = [
        "ffmpeg",
        "-i",
        stream_url,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    return raw.reshape(-1, channels)


SHORT_DECODE_TOLERANCE_S = 2.0
"""How far a decode may fall short of its video. 1,284 decodes of the first
offline run (#312) were at most 1.03 s shorter than YouTube's own length."""


def decode_rejection(
    frame: AudioFrame, video_duration_s: float | None
) -> tuple[LiveCaptureOutcome, str] | None:
    """The outcome and reason of a decode that must not be analysed, or None
    (#341). Runs on the PCM as decoded, before any gain (INVARIANTS.md, silence
    gate).

    ``short``: the stream stopped early, since ffmpeg can exit 0 on one; a later
    run may get the whole track. Checked first, so a cut inside a silent intro
    is not taken for a silent track. ``silent``: below the replay's own silence
    gate; final, since the same video decodes to the same silence."""
    decoded_s = frame.samples.shape[0] / frame.sample_rate
    if decoded_s == 0:
        return "short", "decoded no audio"
    if video_duration_s is not None and video_duration_s - decoded_s > SHORT_DECODE_TOLERANCE_S:
        return "short", f"decoded {decoded_s:.1f} s of a {video_duration_s:.1f} s video"
    level = _rms(frame.samples)
    if not level >= RMS_SILENCE_THRESHOLD:  # not `<`: a NaN level is refused too
        return "silent", f"decoded RMS {level:.4g} below {RMS_SILENCE_THRESHOLD}"
    return None


@dataclass(frozen=True)
class StreamDecodeCaptureResult:
    """Outcome of one :func:`run_stream_decode_capture` attempt. Distinct from
    ``live_pipeline.LiveCaptureResult`` -- that dataclass requires a resolved
    ``LiveResolvedIdentity`` from a live "now playing" OS signal, which does
    not apply to this queue-driven decode path (#170 AC2)."""

    track_id: str
    inference: InferenceResult | None
    analysis_path: Path | None
    outcome: LiveCaptureOutcome


def _journal_stream_decode(
    journal_path: Path | None,
    *,
    track_id: str,
    outcome: LiveCaptureOutcome,
    reason: str | None,
    now: datetime,
) -> None:
    if journal_path is None:
        return
    timestamp = now.isoformat()
    append_replay_journal_entry(
        journal_path,
        ReplayJournalEntry(
            track_id=track_id,
            outcome=outcome,
            started_at=timestamp,
            ended_at=timestamp,
            reason=reason,
        ),
    )


STREAM_DECODE_WINDOW = CaptureWindow("stream_decode", window_start_s=0.0, window_len_s=None)
"""#313: stream decode embeds the whole track, from its start to its end."""


def run_stream_decode_capture(
    *,
    track_id: str,
    youtube_id: str,
    source: StreamDecodeSource,
    embedding_model: AudioEmbeddingModel,
    classifier: ClassifierModel,
    store: UserStore,
    journal_path: Path | None = None,
    on_capture_analyzed: Callable[..., None] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> StreamDecodeCaptureResult:
    """#170 AC2: one journal line per decode attempt.

    Dedup-checks ``store.has_audio_analysis`` first (mirrors #163's pool/root
    exclusion) so an already-analyzed track is skipped without decoding at
    all. A failed decode is journaled rather than propagated; the caller sees a
    result, not an exception, so a batch driver can move on to the next queue
    item: ``"unavailable"`` for a video that is gone
    (:class:`VideoUnavailableError`), ``"decode_failed"`` for an attempt that
    failed (:class:`StreamDecodeFailedError`, #341). A decode that
    :func:`decode_rejection` refuses is journaled and not analysed.

    Which outcomes a later run offers again is
    :func:`journaled_final_track_ids`' rule. Nothing is retried within a run
    (decision ``20c86c53``: #166's in-loop requeue does not apply here)."""

    def rejected(outcome: LiveCaptureOutcome, reason: str | None) -> StreamDecodeCaptureResult:
        _journal_stream_decode(
            journal_path, track_id=track_id, outcome=outcome, reason=reason, now=now()
        )
        return StreamDecodeCaptureResult(
            track_id=track_id, inference=None, analysis_path=None, outcome=outcome
        )

    if store.has_audio_analysis(track_id):
        return rejected("skipped", None)

    try:
        frame = source.decode(youtube_id)
    except (VideoUnavailableError, StreamDecodeFailedError) as exc:
        outcome = "unavailable" if isinstance(exc, VideoUnavailableError) else "decode_failed"
        return rejected(outcome, str(exc))
    rejection = decode_rejection(frame, frame.video_duration_s)
    if rejection is not None:
        return rejected(*rejection)
    inference = run_inference(
        frame.samples,
        sample_rate=frame.sample_rate,
        embedding_model=embedding_model,
        classifier=classifier,
    )

    analysis_path = store.write_audio_analysis(
        track_id=track_id,
        embedding=inference.embedding,
        tags=inference.tags,
        model_version=EMBEDDING_SPACE_VERSION,
        input_rms=inference.input_rms,
        window=STREAM_DECODE_WINDOW,  # #313: the whole decoded track
    )
    if on_capture_analyzed is not None:
        # #201 AC1/AC2: passive observer of an accepted decode -- the
        # stream-decode window probe rides here so it re-uses this PCM and
        # this embedding as its whole-track leg instead of costing a second
        # decode (mirrors replay_capture.run_replay_capture's identical hook
        # for the loopback leg).
        on_capture_analyzed(
            track_id=track_id,
            pcm=frame.samples,
            sample_rate=frame.sample_rate,
            embedding=inference.embedding,
            tags=inference.tags,
        )
    _journal_stream_decode(journal_path, track_id=track_id, outcome="ok", reason=None, now=now())
    return StreamDecodeCaptureResult(
        track_id=track_id,
        inference=inference,
        analysis_path=analysis_path,
        outcome="ok",
    )


def stream_decode_journal_path(store: UserStore) -> Path:
    """Separate from ``replay_capture.replay_journal_path`` (decode-side, not
    loopback-side) so ``summarize_replay_journal``'s ``"requeued"`` handling
    -- meaningless here, since this path never requeues within a run (see
    :func:`process_stream_decode_queue`) -- never mixes with the loopback
    replay journal's own attempts."""
    return store.root / "stream_decode_journal.jsonl"


def process_stream_decode_queue(
    *,
    queue: list[TrackRef],
    source: StreamDecodeSource,
    embedding_model: AudioEmbeddingModel,
    classifier: ClassifierModel,
    store: UserStore,
    journal_path: Path | None = None,
    on_capture_analyzed: Callable[..., None] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[StreamDecodeCaptureResult]:
    """#170 AC9: drive ``queue`` end-to-end through
    :func:`run_stream_decode_capture`, one call per track. No requeue logic
    here -- unlike ``replay_capture.process_replay_queue``'s silent/short
    requeue for the loopback path (decision ``20c86c53``: does not apply to
    stream decode). A *future* queue leaves out the tracks
    :func:`journaled_final_track_ids` names and offers the failed ones last
    (:func:`journaled_failed_attempts`), one attempt per run. A track with no
    ``youtube_id`` was never a decode candidate and is skipped without a
    journal entry."""
    results: list[StreamDecodeCaptureResult] = []
    for track in queue:
        if track.youtube_id is None:
            continue
        results.append(
            run_stream_decode_capture(
                track_id=canonical_track_id(track),
                youtube_id=track.youtube_id,
                source=source,
                embedding_model=embedding_model,
                classifier=classifier,
                store=store,
                journal_path=journal_path,
                on_capture_analyzed=on_capture_analyzed,
                now=now,
            )
        )
    return results


def journaled_outcome(entry: dict) -> str:
    """The outcome of one decode journal line. A temporary failure written as
    ``"unavailable"`` before #341 reads as ``"decode_failed"``."""
    if entry["outcome"] == "unavailable" and not is_video_gone(entry.get("reason")):
        return "decode_failed"
    return entry["outcome"]


def summarize_stream_decode_journal(journal_path: Path) -> dict[str, int]:
    """Per-outcome counts of the decode journal (:func:`journaled_outcome`)."""
    return dict(Counter(journaled_outcome(e) for e in read_journal_lines(journal_path)))


def journaled_final_track_ids(journal_path: Path) -> set[str]:
    """The ``track_id``s an earlier run settled, not to be offered again (#170
    AC2): the video is gone, or its audio is silent. They go to the queue
    selector as ``settled``."""
    return {
        e["track_id"]
        for e in read_journal_lines(journal_path)
        if journaled_outcome(e) in ("unavailable", "silent")
    }


def journaled_failed_attempts(journal_path: Path) -> dict[str, int]:
    """How often each track failed in a way a later run tries again. The queue
    selector offers the tracks with fewer failures first, so one that always
    fails never takes a place under the cap from a track not tried yet."""
    return dict(
        Counter(
            e["track_id"]
            for e in read_journal_lines(journal_path)
            if journaled_outcome(e) in ("decode_failed", "short")
        )
    )
