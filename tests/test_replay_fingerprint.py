"""Replay capture stores a raw chromaprint fingerprint for accepted captures (#270).

Identity still comes from the queue; the fingerprint is near-duplicate
evidence written beside the analysis record (pool when configured), where
``near-dup scan`` reads it through ``UserStore.read_fingerprint``. A failing or
missing ``fpcalc`` never discards the capture; the failure is journaled.
"""

from __future__ import annotations

import json

import numpy as np

from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.chromaprint_fpcalc import FpcalcNotFoundError
from music_intel_mcp.inference import ClassifierResult, InMemoryClassifier, InMemoryEmbeddingModel
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_capture import replay_journal_path, run_replay_capture
from music_intel_mcp.shared_store import canonical_track_id
from music_intel_mcp.store import UserStore

_EMPTY = np.zeros((0, 1), dtype=np.float32)
_FP = [11, 22, 33, 44]


def _tone(n: int = 800) -> np.ndarray:
    t = np.arange(n) / 16000
    return (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)


class _Capture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = list(frames)

    def start(self) -> None: ...

    def read(self, duration_s: float) -> AudioFrame:
        samples = self._frames.pop(0) if self._frames else _EMPTY
        return AudioFrame(samples=samples, sample_rate=16000)

    def stop(self) -> None: ...


class _Driver:
    def play(self, track: TrackRef) -> None: ...

    def pause(self) -> None: ...


class _Fpcalc:
    """Records each call; returns ``_FP`` or raises ``error``."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[tuple[np.ndarray, int]] = []

    def __call__(self, pcm: np.ndarray, sample_rate: int) -> tuple[list[int], float]:
        self.calls.append((pcm, sample_rate))
        if self.error is not None:
            raise self.error
        return list(_FP), 0.05


def _track() -> TrackRef:
    return TrackRef(mbid="M-1", spotify_id="S-1", name="Around the World", artist="Daft Punk")


def _run(store: UserStore, fpcalc: _Fpcalc, frames: list[np.ndarray] | None = None, **kw):
    return run_replay_capture(
        track=_track(),
        duration_s=0.05,
        capture=_Capture(frames if frames is not None else [_tone()] * 10),
        driver=_Driver(),
        store=store,
        embedding_model=InMemoryEmbeddingModel(vector=np.array([0.1], dtype=np.float32)),
        classifier=InMemoryClassifier(result=ClassifierResult(tags={"g": 0.9})),
        journal_path=replay_journal_path(store),
        capture_route="per_app_output",
        max_window_s=0.05,
        poll_interval_s=0.01,
        max_silence_wait_s=0.02,
        raw_fingerprint_fn=fpcalc,
        **kw,
    )


def _journal(store: UserStore) -> list[dict]:
    lines = replay_journal_path(store).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


# --- AC1: the fingerprint of the captured PCM lands where near-dup reads ---- #


def test_accepted_capture_writes_fingerprint_of_its_pcm_to_the_pool(tmp_path):
    store = UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")
    fpcalc = _Fpcalc()
    seen: dict = {}

    outcome = _run(store, fpcalc, on_capture_analyzed=lambda **kw: seen.update(kw))

    assert outcome.outcome == "ok"
    # computed from exactly the PCM that was analysed, at its sample rate
    assert len(fpcalc.calls) == 1
    pcm, sr = fpcalc.calls[0]
    np.testing.assert_array_equal(pcm, seen["pcm"])
    assert sr == seen["sample_rate"]
    # in the pool, beside the pool analysis record, and readable by near-dup
    pool_fp = store.pool_fingerprint_path(outcome.track_id)
    assert pool_fp is not None and pool_fp.exists()
    assert outcome.analysis_path is not None
    assert outcome.analysis_path.parent.parent == pool_fp.parent.parent
    assert not store.fingerprint_path(outcome.track_id).exists()
    assert store.read_fingerprint(outcome.track_id) == _FP


def test_accepted_capture_without_a_pool_writes_fingerprint_in_the_root(tmp_path):
    store = UserStore(root=tmp_path)

    outcome = _run(store, _Fpcalc())

    assert outcome.outcome == "ok"
    assert store.fingerprint_path(outcome.track_id).exists()
    assert store.read_fingerprint(outcome.track_id) == _FP


def test_a_discarded_capture_is_not_fingerprinted(tmp_path):
    store = UserStore(root=tmp_path)
    fpcalc = _Fpcalc()

    outcome = _run(store, fpcalc, frames=[np.zeros((800, 1), dtype=np.float32)] * 10)

    assert outcome.outcome == "silent"
    assert fpcalc.calls == []
    assert not store.fingerprints_dir.exists()


# --- AC2: identity from the queue, never from the fingerprint ---------------- #


def test_fingerprint_never_changes_the_record_key(tmp_path):
    store = UserStore(root=tmp_path)

    outcome = _run(store, _Fpcalc())

    key = canonical_track_id(_track())
    assert outcome.track_id == key
    assert store.has_audio_analysis(key)
    payload = json.loads(store.fingerprint_path(key).read_text(encoding="utf-8"))
    assert payload["track_id"] == key
    assert [e["track_id"] for e in _journal(store)] == [key]


# --- AC3: fpcalc failure keeps the capture, and is journaled ----------------- #


def test_missing_fpcalc_still_accepts_the_capture_and_journals_the_failure(tmp_path):
    store = UserStore(root=tmp_path)

    outcome = _run(store, _Fpcalc(error=FpcalcNotFoundError("'fpcalc' not found on PATH")))

    assert outcome.outcome == "ok"
    assert store.has_audio_analysis(outcome.track_id)
    assert store.read_fingerprint(outcome.track_id) is None
    (entry,) = _journal(store)
    assert entry["outcome"] == "ok"
    assert entry["fingerprint_error"] == "FpcalcNotFoundError: 'fpcalc' not found on PATH"


def test_fpcalc_error_still_accepts_the_capture_and_journals_the_failure(tmp_path):
    store = UserStore(root=tmp_path)

    outcome = _run(store, _Fpcalc(error=RuntimeError("fpcalc exited 2: bad wav")))

    assert outcome.outcome == "ok"
    assert store.has_audio_analysis(outcome.track_id)
    (entry,) = _journal(store)
    assert entry["fingerprint_error"] == "RuntimeError: fpcalc exited 2: bad wav"


def test_a_successful_fingerprint_journals_no_failure(tmp_path):
    store = UserStore(root=tmp_path)

    _run(store, _Fpcalc())

    (entry,) = _journal(store)
    assert entry["outcome"] == "ok"
    assert entry["fingerprint_error"] is None


# --- AC4: no participant data in the pool sidecar ----------------------------- #


def test_pool_fingerprint_carries_no_participant_data(tmp_path):
    store = UserStore(root=tmp_path / "participants" / "p1", pool_root=tmp_path / "pool")

    outcome = _run(store, _Fpcalc(), account="replay-account@example.test")

    path = store.pool_fingerprint_path(outcome.track_id)
    assert path is not None
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload) == {"track_id", "fingerprint", "duration_s"}
    text = path.read_text(encoding="utf-8")
    for participant_value in ("p1", "participants", "replay-account", "per_app_output"):
        assert participant_value not in text
