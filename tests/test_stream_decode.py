"""YouTube stream-decode capture (#170 AC1).

Pure in-memory tests against ``FakeStreamDecodeSource`` (mirrors
``test_capture.py``'s convention for ``LoopbackSource``/``FakeLoopbackCapture``).
The real ``YtDlpStreamDecodeSource`` backend is exercised only in the live
smoke session -- same caveat as ``WasapiProcessLoopbackCapture``
(``capture.py``) and the ONNX model classes (``inference.py``) -- except for
its optional-dependency-absence branch, which *is* unit-tested here via a
simulated ``ImportError`` (no real yt-dlp call happens either way).
"""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
import types

import numpy as np
import pytest

from music_intel_mcp.inference import ClassifierResult, InMemoryClassifier, InMemoryEmbeddingModel
from music_intel_mcp.models import TrackRef
from music_intel_mcp.shared_store import canonical_track_id
from music_intel_mcp.store import UserStore
from music_intel_mcp.stream_decode import (
    DecodedStream,
    FakeStreamDecodeSource,
    StreamDecodeFailedError,
    VideoUnavailableError,
    YtDlpNotInstalledError,
    YtDlpStreamDecodeSource,
    journaled_failed_attempts,
    journaled_final_track_ids,
    missing_stream_decode_tools,
    process_stream_decode_queue,
    run_stream_decode_capture,
)


def test_fake_stream_decode_source_yields_a_stereo_audio_frame():
    source = FakeStreamDecodeSource()

    frame = source.decode("yt-abc123")

    assert frame.samples.ndim == 2
    assert frame.samples.shape[1] == 2
    assert frame.samples.dtype == np.float32


# --- AC1: the decode -> run_inference seam must not downmix -------------- #
# run_inference's own frontend (inference._mel_patches) already reduces
# stereo to mono internally -- the seam this orchestration owns must hand it
# the stereo PCM unreduced, not pre-mix it away before the call.


class _ChannelRecordingEmbeddingModel:
    def __init__(self, vector: np.ndarray) -> None:
        self._vector = vector
        self.received_pcm: np.ndarray | None = None

    def embed(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
        self.received_pcm = pcm
        return self._vector


def test_run_stream_decode_capture_feeds_run_inference_the_stereo_pcm_unreduced(tmp_path):
    embedding_model = _ChannelRecordingEmbeddingModel(np.array([1.0, 2.0]))
    tags = {"genre---rock": 0.9}

    result = run_stream_decode_capture(
        track_id="youtube:yt-abc123",
        youtube_id="yt-abc123",
        source=FakeStreamDecodeSource(channels=2),
        embedding_model=embedding_model,
        classifier=InMemoryClassifier(ClassifierResult(tags=tags)),
        store=UserStore(root=tmp_path),
    )

    assert embedding_model.received_pcm is not None
    assert embedding_model.received_pcm.shape == (16000, 2)
    assert np.array_equal(result.inference.embedding, [1.0, 2.0])
    assert result.inference.tags == tags


# --- AC1: yt-dlp is optional -- its absence degrades the branch rather ---- #
# than breaking the package. The module itself must stay importable without
# yt-dlp installed (proven simply by every test above collecting/running
# without yt-dlp on this machine); only calling decode() without it should
# fail, with a clear, catchable error rather than a raw ImportError leaking
# out of yt-dlp's internals.


def test_ytdlp_source_degrades_with_a_clear_error_when_ytdlp_is_not_installed(monkeypatch):
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "yt_dlp" or name.startswith("yt_dlp."):
            raise ImportError("No module named 'yt_dlp'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    source = YtDlpStreamDecodeSource()

    with pytest.raises(YtDlpNotInstalledError):
        source.decode("yt-abc123")


# --- code review on PR #196: an ffmpeg decode failure after a successful --- #
# yt-dlp extraction was previously uncaught -- it must be a failure the batch
# journals (StreamDecodeFailedError since #341), not a crash.


class _FakeYoutubeDL:
    def __init__(self, opts) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def extract_info(self, url, download=False):
        return {"url": "https://example.invalid/stream"}


def test_ytdlp_source_raises_decode_failed_when_ffmpeg_decode_fails(monkeypatch):
    fake_yt_dlp = types.ModuleType("yt_dlp")
    fake_yt_dlp.YoutubeDL = _FakeYoutubeDL
    fake_utils = types.ModuleType("yt_dlp.utils")
    fake_utils.DownloadError = type("DownloadError", (Exception,), {})
    fake_yt_dlp.utils = fake_utils
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp)

    def _raise_called_process_error(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    monkeypatch.setattr(subprocess, "run", _raise_called_process_error)
    source = YtDlpStreamDecodeSource()

    with pytest.raises(StreamDecodeFailedError):
        source.decode("yt-abc123")


def _install_fake_yt_dlp(monkeypatch, youtube_dl=None):
    fake_yt_dlp = types.ModuleType("yt_dlp")
    fake_yt_dlp.YoutubeDL = youtube_dl or _FakeYoutubeDL
    fake_utils = types.ModuleType("yt_dlp.utils")
    fake_utils.DownloadError = type("DownloadError", (Exception,), {})
    fake_yt_dlp.utils = fake_utils
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp)
    return fake_utils.DownloadError


def test_ffmpeg_failure_reason_names_ffmpegs_error_without_the_stream_url(monkeypatch):
    """#312 offline run: the reason journaled for an ffmpeg failure carried the
    whole command -- a signed stream URL with the requester's IP -- and not
    ffmpeg's own error. It now carries the exit status and ffmpeg's last
    stderr line, URLs redacted."""
    _install_fake_yt_dlp(monkeypatch)
    stderr = (
        b"ffmpeg version 9.1\n"
        b"[https @ 0x1] HTTP error 403 Forbidden\n"
        b"https://rr1.googlevideo.com/videoplayback?ip=1.2.3.4: "
        b"Server returned 403 Forbidden (access denied)\n"
    )

    def _fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(3436169992, cmd, output=b"", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", _fail)

    with pytest.raises(StreamDecodeFailedError) as info:
        YtDlpStreamDecodeSource().decode("yt-abc123")

    assert str(info.value) == (
        "yt-abc123: ffmpeg decode failed: exit status 3436169992: "
        "<url> Server returned 403 Forbidden (access denied)"
    )


def test_extractor_failure_reason_redacts_urls(monkeypatch):
    download_error = None

    class _FailingYoutubeDL(_FakeYoutubeDL):
        def extract_info(self, url, download=False):
            raise download_error("ERROR: unable to fetch https://www.youtube.com/x?ip=1.2.3.4 now")

    download_error = _install_fake_yt_dlp(monkeypatch, _FailingYoutubeDL)

    with pytest.raises(StreamDecodeFailedError) as info:
        YtDlpStreamDecodeSource().decode("yt-abc123")

    assert str(info.value) == "yt-abc123: ERROR: unable to fetch <url> now"


@pytest.mark.parametrize(
    ("has_yt_dlp", "has_ffmpeg", "missing"),
    [
        (True, True, []),
        (False, True, ["yt-dlp"]),
        (True, False, ["ffmpeg"]),
        (False, False, ["yt-dlp", "ffmpeg"]),
    ],
)
def test_missing_stream_decode_tools_names_each_absent_tool(
    monkeypatch, has_yt_dlp, has_ffmpeg, missing
):
    import importlib.util
    import shutil

    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "yt_dlp":
            return object() if has_yt_dlp else None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "C:/bin/ffmpeg.exe" if has_ffmpeg and name == "ffmpeg" else None,
    )

    assert missing_stream_decode_tools() == missing


def test_ytdlp_source_raises_decode_failed_when_stream_is_truncated(monkeypatch):
    """code review on PR #196: a ``googlevideo`` stream URL that expires or
    drops mid-transfer can leave ffmpeg exiting 0 with a truncated stdout
    buffer -- one whose byte count isn't an exact multiple of
    ``channels * 4`` (float32). ``_decode_stream_to_pcm``'s
    ``raw.reshape(-1, channels)`` raises ``ValueError`` in that case, which
    must degrade through the same StreamDecodeFailedError contract as every
    other ffmpeg failure, not crash the batch."""
    fake_yt_dlp = types.ModuleType("yt_dlp")
    fake_yt_dlp.YoutubeDL = _FakeYoutubeDL
    fake_utils = types.ModuleType("yt_dlp.utils")
    fake_utils.DownloadError = type("DownloadError", (Exception,), {})
    fake_yt_dlp.utils = fake_utils
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_yt_dlp)

    class _TruncatedCompletedProcess:
        # 3 float32 samples (12 bytes) is not a multiple of channels=2 --
        # reshape(-1, 2) raises ValueError, simulating a stream cut short
        # mid-transfer that ffmpeg still exited 0 for.
        stdout = b"\x00" * 12

    def _return_truncated_stdout(cmd, **kwargs):
        return _TruncatedCompletedProcess()

    monkeypatch.setattr(subprocess, "run", _return_truncated_stdout)
    source = YtDlpStreamDecodeSource()

    with pytest.raises(StreamDecodeFailedError):
        source.decode("yt-abc123")


# --- AC2: one journal line per decode attempt; extractor failure for a ----- #
# removed/private/region-locked video journals outcome "unavailable" and is
# not re-queued; already-analyzed tracks are skipped without decoding.


class _UnavailableStreamDecodeSource:
    """Fake source simulating a removed/private/region-locked video -- the
    real ``YtDlpStreamDecodeSource`` raises the same ``VideoUnavailableError``
    from a caught ``yt_dlp.utils.DownloadError`` (not exercised here, same
    live-smoke-only caveat as the rest of the real backend)."""

    def decode(self, youtube_id: str) -> None:
        raise VideoUnavailableError(f"{youtube_id}: Video unavailable")


def test_run_stream_decode_capture_journals_ok_and_writes_analysis(tmp_path):
    store = UserStore(root=tmp_path)
    journal_path = tmp_path / "journal.jsonl"
    source = FakeStreamDecodeSource(channels=2)
    vector = np.array([1.0, 2.0, 3.0])
    embedding_model = InMemoryEmbeddingModel(vector)
    classifier = InMemoryClassifier(ClassifierResult(tags={"genre---rock": 0.9}))

    result = run_stream_decode_capture(
        track_id="youtube:abc123",
        youtube_id="abc123",
        source=source,
        embedding_model=embedding_model,
        classifier=classifier,
        store=store,
        journal_path=journal_path,
    )

    assert result.outcome == "ok"
    assert store.has_audio_analysis("youtube:abc123")
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["track_id"] == "youtube:abc123"
    assert entry["outcome"] == "ok"


# #194: the stream-decode path runs through the same run_inference/_mel_patches
# pipeline as replay/live capture, so its records must carry the same
# model_version/input_rms provenance -- otherwise a stream-decode record is
# indistinguishable from a genuinely stale pre-fix record.
def test_run_stream_decode_capture_writes_model_version_and_input_rms(tmp_path):
    from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION

    store = UserStore(root=tmp_path)
    journal_path = tmp_path / "journal.jsonl"
    source = FakeStreamDecodeSource(channels=2)
    embedding_model = InMemoryEmbeddingModel(np.array([1.0, 2.0, 3.0]))
    classifier = InMemoryClassifier(ClassifierResult(tags={"genre---rock": 0.9}))

    result = run_stream_decode_capture(
        track_id="youtube:abc123",
        youtube_id="abc123",
        source=source,
        embedding_model=embedding_model,
        classifier=classifier,
        store=store,
        journal_path=journal_path,
    )

    payload = json.loads(result.analysis_path.read_text(encoding="utf-8"))
    assert payload["model_version"] == EMBEDDING_SPACE_VERSION
    assert payload["input_rms"] == pytest.approx(result.inference.input_rms)


def test_run_stream_decode_capture_journals_unavailable_on_extractor_failure(tmp_path):
    store = UserStore(root=tmp_path)
    journal_path = tmp_path / "journal.jsonl"
    source = _UnavailableStreamDecodeSource()
    classifier = InMemoryClassifier(ClassifierResult(tags={}))

    result = run_stream_decode_capture(
        track_id="youtube:gone",
        youtube_id="gone",
        source=source,
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=classifier,
        store=store,
        journal_path=journal_path,
    )

    assert result.outcome == "unavailable"
    assert not store.has_audio_analysis("youtube:gone")
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["track_id"] == "youtube:gone"
    assert entry["outcome"] == "unavailable"


def test_run_stream_decode_capture_skips_already_analyzed_track_without_decoding(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(track_id="youtube:known", embedding=np.array([1.0]), tags={})
    journal_path = tmp_path / "journal.jsonl"

    class _SpyStreamDecodeSource:
        def __init__(self) -> None:
            self.called = False

        def decode(self, youtube_id: str):
            self.called = True
            raise AssertionError("decode should not be called for an already-analyzed track")

    source = _SpyStreamDecodeSource()

    result = run_stream_decode_capture(
        track_id="youtube:known",
        youtube_id="known",
        source=source,
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=store,
        journal_path=journal_path,
    )

    assert result.outcome == "skipped"
    assert source.called is False
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["outcome"] == "skipped"


# --- AC2: "not re-queued" -- a journaled-unavailable track_id must not be -- #
# offered again as a replay-queue candidate on a later run.


def test_a_decoded_track_is_not_journaled_final_and_a_gone_one_is(tmp_path):
    journal_path = tmp_path / "journal.jsonl"
    store = UserStore(root=tmp_path)
    run_stream_decode_capture(
        track_id="youtube:gone",
        youtube_id="gone",
        source=_UnavailableStreamDecodeSource(),
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=store,
        journal_path=journal_path,
    )
    run_stream_decode_capture(
        track_id="youtube:ok1",
        youtube_id="ok1",
        source=FakeStreamDecodeSource(),
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=store,
        journal_path=journal_path,
    )

    ids = journaled_final_track_ids(journal_path)

    assert ids == {"youtube:gone"}


# --- #341: a temporary failure is not a gone video. The messages are yt-dlp's -- #
# own (YouTube's playability reason, prefixed by yt-dlp) and ffmpeg's.

_FFMPEG_403 = "ffmpeg decode failed: exit status 3436169992: Server returned 403 Forbidden"
_OLD_FFMPEG = (
    "ffmpeg decode failed: Command '['ffmpeg', '-i', '<url> returned non-zero exit status 1."
)

_TEMPORARY_REASONS = [
    "ERROR: [youtube] v: Sign in to confirm you\u2019re not a bot. Use --cookies",
    "ERROR: [youtube] v: Video unavailable. This content isn't available, try again later. "
    "The current session has been rate-limited by YouTube for up to an hour.",
    "ERROR: [youtube] v: Video unavailable. YouTube is requiring a captcha challenge "
    "before playback",
    "ERROR: [youtube] v: Unable to download webpage: <urlopen error timed out>",
    "ERROR: [youtube] v: Requested format is not available. Use --list-formats",
    "ERROR: some message nobody has seen yet",
]
_GONE_REASONS = [
    "ERROR: [youtube] v: Video unavailable",
    "ERROR: [youtube] v: This video is not available",
    "ERROR: [youtube] v: This video is unavailable",
    "ERROR: [youtube] v: This video is no longer available because the uploader has closed "
    "their YouTube account",
    "ERROR: [youtube] v: This video has been removed by the uploader",
    "ERROR: [youtube] v: Private video. Sign in if you've been granted access to this video",
    "ERROR: [youtube] v: The uploader has not made this video available in your country",
    "ERROR: [youtube] v: Sign in to confirm your age. This video may be inappropriate",
    "ERROR: [youtube] v: Join this channel to get access to members-only content like this video",
]


def _capture_from_real_source(tmp_path, *, track_id: str = "youtube:v"):
    return run_stream_decode_capture(
        track_id=track_id,
        youtube_id="v",
        source=YtDlpStreamDecodeSource(),
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=UserStore(root=tmp_path),
        journal_path=tmp_path / "journal.jsonl",
    )


@pytest.mark.parametrize(
    ("message", "outcome", "final"),
    [(m, "decode_failed", set()) for m in _TEMPORARY_REASONS]
    + [(m, "unavailable", {"youtube:v"}) for m in _GONE_REASONS],
)
def test_only_a_video_known_to_be_gone_is_final(tmp_path, monkeypatch, message, outcome, final):
    class _FailingYoutubeDL(_FakeYoutubeDL):
        def extract_info(self, url, download=False):
            raise download_error(message)

    download_error = _install_fake_yt_dlp(monkeypatch, _FailingYoutubeDL)

    result = _capture_from_real_source(tmp_path)

    assert result.outcome == outcome
    entry = json.loads((tmp_path / "journal.jsonl").read_text(encoding="utf-8"))
    assert (entry["outcome"], entry["reason"]) == (outcome, f"v: {message}")
    assert journaled_final_track_ids(tmp_path / "journal.jsonl") == final


def test_a_stream_ffmpeg_could_not_read_is_offered_again(tmp_path, monkeypatch):
    _install_fake_yt_dlp(monkeypatch)

    def _fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"Server returned 403 Forbidden")

    monkeypatch.setattr(subprocess, "run", _fail)

    result = _capture_from_real_source(tmp_path)

    assert result.outcome == "decode_failed"
    assert journaled_final_track_ids(tmp_path / "journal.jsonl") == set()


def test_old_journal_lines_are_classified_by_their_reason(tmp_path):
    """Before #341 every failure was written ``unavailable``."""
    reasons = [_FFMPEG_403, _OLD_FFMPEG, *_TEMPORARY_REASONS, None, *_GONE_REASONS]
    path = tmp_path / "journal.jsonl"
    path.write_text(
        "".join(
            json.dumps({"track_id": f"youtube:{i}", "outcome": "unavailable", "reason": r}) + "\n"
            for i, r in enumerate(reasons)
        ),
        encoding="utf-8",
    )

    gone = {f"youtube:{i}" for i, r in enumerate(reasons) if r in _GONE_REASONS}
    assert len(gone) == 9
    assert journaled_final_track_ids(path) == gone


def test_failed_attempts_count_the_lines_a_later_run_offers_again(tmp_path):
    """Old ``unavailable`` lines of a temporary failure count too."""
    path = tmp_path / "journal.jsonl"
    lines = [
        ("youtube:a", "decode_failed", "x"),
        ("youtube:a", "unavailable", _FFMPEG_403),
        ("youtube:b", "short", "x"),
        ("youtube:c", "unavailable", _GONE_REASONS[0]),
        ("youtube:d", "silent", None),
        ("youtube:e", "ok", None),
        ("youtube:f", "skipped", None),
    ]
    path.write_text(
        "".join(json.dumps({"track_id": t, "outcome": o, "reason": r}) + "\n" for t, o, r in lines),
        encoding="utf-8",
    )

    assert journaled_failed_attempts(path) == {"youtube:a": 2, "youtube:b": 1}


class _SamplesSource:
    """Decodes every id to the given samples."""

    def __init__(self, samples: np.ndarray) -> None:
        self._samples = samples

    def decode(self, youtube_id: str) -> DecodedStream:
        return DecodedStream(samples=self._samples, sample_rate=16000)


@pytest.mark.parametrize(
    ("level", "outcome", "analysed", "final"),
    [
        (0.0, "silent", False, {"youtube:v"}),
        (0.0099, "silent", False, {"youtube:v"}),
        (float("nan"), "silent", False, {"youtube:v"}),
        (0.0101, "ok", True, set()),
    ],
)
def test_a_decode_below_the_silence_gate_is_final_and_not_analysed(
    tmp_path, level, outcome, analysed, final
):
    """#341: the gate the replay applies (RMS 0.01), on the PCM as decoded."""
    store = UserStore(root=tmp_path)
    observed: list[str] = []

    result = run_stream_decode_capture(
        track_id="youtube:v",
        youtube_id="v",
        source=_SamplesSource(np.full((16000, 2), level, dtype=np.float32)),
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=store,
        journal_path=tmp_path / "journal.jsonl",
        on_capture_analyzed=lambda **kw: observed.append(kw["track_id"]),
    )

    assert result.outcome == outcome
    assert json.loads((tmp_path / "journal.jsonl").read_text("utf-8"))["outcome"] == outcome
    assert store.has_audio_analysis("youtube:v") is analysed
    assert observed == (["youtube:v"] if analysed else [])
    assert journaled_final_track_ids(tmp_path / "journal.jsonl") == final


@pytest.mark.parametrize(
    ("video_s", "decoded_s", "amp", "outcome"),
    [
        (200, 5.0, 0.2, "short"),
        (10, 7.9, 0.2, "short"),
        (10, 8.1, 0.2, "ok"),
        (None, 5.0, 0.2, "ok"),  # YouTube gave no duration: nothing to compare
        (10, 0.0, 0.2, "short"),
        (None, 0.0, 0.2, "short"),
        (200, 5.0, 0.0, "short"),  # a cut inside a silent intro is not a silent track
    ],
)
def test_a_decode_shorter_than_its_video_is_not_analysed_and_is_offered_again(
    tmp_path, monkeypatch, video_s, decoded_s, amp, outcome
):
    """#341: ffmpeg can exit 0 on a stream that stopped early."""

    class _TimedYoutubeDL(_FakeYoutubeDL):
        def extract_info(self, url, download=False):
            info = super().extract_info(url, download)
            return info if video_s is None else {**info, "duration": video_s}

    _install_fake_yt_dlp(monkeypatch, _TimedYoutubeDL)
    pcm = np.full((round(decoded_s * 44100), 2), amp, dtype=np.float32)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout=pcm.tobytes(), stderr=b""),
    )

    result = _capture_from_real_source(tmp_path)

    assert result.outcome == outcome
    assert json.loads((tmp_path / "journal.jsonl").read_text("utf-8"))["outcome"] == outcome
    assert UserStore(root=tmp_path).has_audio_analysis("youtube:v") is (outcome == "ok")
    assert journaled_final_track_ids(tmp_path / "journal.jsonl") == set()


def test_journaled_final_track_ids_empty_when_journal_missing(tmp_path):
    ids = journaled_final_track_ids(tmp_path / "does_not_exist.jsonl")

    assert ids == set()


# --- AC9: one participant's queue runs end-to-end -- a batch driver that ---- #
# walks a list[TrackRef] queue through run_stream_decode_capture once per
# track, with no live API calls (FakeStreamDecodeSource only) and no
# requeue logic (unlike replay_capture.process_replay_queue's silent/short
# requeue for the loopback path -- AC2's "not re-queued" semantics for an
# "unavailable" outcome are enforced by excluding that track_id from a
# *future* queue selection, not by an in-loop retry here).


def test_process_stream_decode_queue_journals_and_writes_analysis_for_each_track(tmp_path):
    store = UserStore(root=tmp_path)
    journal_path = tmp_path / "journal.jsonl"
    queue = [
        TrackRef(name="Track One", artist="Artist A", youtube_id="yt1"),
        TrackRef(name="Track Two", artist="Artist B", youtube_id="yt2"),
    ]
    source = FakeStreamDecodeSource(channels=2)
    embedding_model = InMemoryEmbeddingModel(np.array([1.0, 2.0]))
    classifier = InMemoryClassifier(ClassifierResult(tags={"genre---rock": 0.9}))

    results = process_stream_decode_queue(
        queue=queue,
        source=source,
        embedding_model=embedding_model,
        classifier=classifier,
        store=store,
        journal_path=journal_path,
    )

    assert [r.outcome for r in results] == ["ok", "ok"]
    for track in queue:
        assert store.has_audio_analysis(canonical_track_id(track))
    lines = journal_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_process_stream_decode_queue_decodes_exactly_the_queued_ids_no_live_calls(tmp_path):
    store = UserStore(root=tmp_path)
    queue = [
        TrackRef(name="Track One", artist="Artist A", youtube_id="yt1"),
        TrackRef(name="Track Two", artist="Artist B", youtube_id="yt2"),
    ]
    source = FakeStreamDecodeSource(channels=2)

    process_stream_decode_queue(
        queue=queue,
        source=source,
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=store,
        journal_path=tmp_path / "journal.jsonl",
    )

    assert source.decoded_youtube_ids == ["yt1", "yt2"]


def test_process_stream_decode_queue_skips_tracks_with_no_youtube_id_without_journaling(tmp_path):
    store = UserStore(root=tmp_path)
    journal_path = tmp_path / "journal.jsonl"
    queue = [TrackRef(name="No Youtube", artist="Artist C", spotify_id="s1")]

    results = process_stream_decode_queue(
        queue=queue,
        source=FakeStreamDecodeSource(),
        embedding_model=InMemoryEmbeddingModel(np.array([1.0])),
        classifier=InMemoryClassifier(ClassifierResult(tags={})),
        store=store,
        journal_path=journal_path,
    )

    assert results == []
    assert not journal_path.exists()
