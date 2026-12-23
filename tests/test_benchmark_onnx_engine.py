"""Unit tests for the onnxruntime/librosa engine benchmark (#123).

Synthetic data only, no network, no real ONNX model download/inference —
those are exercised once manually as the E2E smoke run (see PR body), not by
this suite. Covers the pure-Python pieces: percentile math, deterministic
clip-duration sampling, the sustainability verdict, and the mel-spectrogram
patch shape (librosa itself is a local computation, no network involved, but
lives in the optional ``onnx-bench`` extra so its test is skipped when that
extra isn't installed).
"""

from __future__ import annotations

import json

import pytest
from benchmark_onnx_engine import (
    N_MELS,
    PATCH_FRAMES,
    PEAK_RSS_CEILING_MB,
    REALTIME_RATIO_CEILING,
    ClipResult,
    build_report,
    percentile,
    sample_clip_durations,
    synthetic_clip,
)

# --------------------------------------------------------------------------- #
# percentile
# --------------------------------------------------------------------------- #


def test_percentile_median_odd_count():
    assert percentile([1.0, 3.0, 2.0], 50) == 2.0


def test_percentile_p95_matches_known_interpolation():
    values = [float(i) for i in range(1, 101)]  # 1..100
    # k = (100-1) * 0.95 = 94.05 -> interpolate between index 94 (95.0) and 95 (96.0)
    assert percentile(values, 95) == pytest.approx(95.05)


def test_percentile_single_value():
    assert percentile([42.0], 50) == 42.0
    assert percentile([42.0], 95) == 42.0


def test_percentile_empty_raises():
    with pytest.raises(ValueError):
        percentile([], 50)


# --------------------------------------------------------------------------- #
# sample_clip_durations
# --------------------------------------------------------------------------- #


def test_sample_clip_durations_deterministic_per_seed():
    a = sample_clip_durations(50, seed=7)
    b = sample_clip_durations(50, seed=7)
    assert a == b


def test_sample_clip_durations_varies_by_seed():
    a = sample_clip_durations(50, seed=1)
    b = sample_clip_durations(50, seed=2)
    assert a != b


def test_sample_clip_durations_count_and_positivity():
    durations = sample_clip_durations(50, seed=0)
    assert len(durations) == 50
    assert all(d > 0 for d in durations)


# --------------------------------------------------------------------------- #
# synthetic_clip
# --------------------------------------------------------------------------- #


def test_synthetic_clip_shape_and_bounds():
    np = pytest.importorskip("numpy")
    wave, sample_rate = synthetic_clip(2.0, seed=0, sample_rate=44_100)
    assert sample_rate == 44_100
    assert wave.shape == (int(2.0 * 44_100),)
    assert wave.dtype == np.float32
    assert float(np.max(np.abs(wave))) <= 1.0 + 1e-6


def test_synthetic_clip_deterministic_per_seed():
    wave_a, _ = synthetic_clip(1.0, seed=3)
    wave_b, _ = synthetic_clip(1.0, seed=3)
    assert (wave_a == wave_b).all()


def test_synthetic_clip_not_silent():
    np = pytest.importorskip("numpy")
    wave, _ = synthetic_clip(1.0, seed=0)
    assert np.abs(wave).mean() > 0.01


# --------------------------------------------------------------------------- #
# waveform_to_patches (librosa lives in the optional onnx-bench extra)
# --------------------------------------------------------------------------- #


def test_waveform_to_patches_shape():
    pytest.importorskip("librosa")
    from benchmark_onnx_engine import SAMPLE_RATE, waveform_to_patches

    wave, sample_rate = synthetic_clip(3.0, seed=0, sample_rate=SAMPLE_RATE)
    patches = waveform_to_patches(wave, sample_rate)
    assert patches.ndim == 3
    assert patches.shape[1] == PATCH_FRAMES
    assert patches.shape[2] == N_MELS
    assert patches.shape[0] >= 1


def test_waveform_to_patches_resamples_when_needed():
    pytest.importorskip("librosa")
    from benchmark_onnx_engine import waveform_to_patches

    wave, sample_rate = synthetic_clip(1.0, seed=0, sample_rate=44_100)
    patches = waveform_to_patches(wave, sample_rate)
    assert patches.shape[1:] == (PATCH_FRAMES, N_MELS)


# --------------------------------------------------------------------------- #
# build_report / sustainability verdict
# --------------------------------------------------------------------------- #


def _clips(latencies_and_durations: list[tuple[float, float]]) -> list[ClipResult]:
    return [ClipResult(duration_s=d, latency_s=lat) for lat, d in latencies_and_durations]


def test_build_report_sustainable_when_fast_and_light():
    clips = _clips([(0.05, 120.0), (0.06, 90.0), (0.07, 180.0)])
    report = build_report(clips, peak_rss_mb=500.0, models={})
    assert report.sustainable is True
    assert report.n_clips == 3
    assert report.peak_rss_mb == 500.0


def test_build_report_not_sustainable_when_latency_exceeds_ceiling():
    # shortest clip is 90s; p95 latency needs to exceed ratio ceiling * 90s
    slow_latency = REALTIME_RATIO_CEILING * 90.0 + 1.0
    clips = _clips([(slow_latency, 90.0), (slow_latency, 90.0), (slow_latency, 90.0)])
    report = build_report(clips, peak_rss_mb=500.0, models={})
    assert report.sustainable is False


def test_build_report_not_sustainable_when_memory_exceeds_ceiling():
    clips = _clips([(0.05, 120.0), (0.06, 90.0)])
    report = build_report(clips, peak_rss_mb=PEAK_RSS_CEILING_MB + 1.0, models={})
    assert report.sustainable is False


def test_build_report_computes_p50_p95_mean():
    clips = _clips([(0.10, 100.0), (0.20, 100.0), (0.30, 100.0), (0.40, 100.0)])
    report = build_report(clips, peak_rss_mb=100.0, models={})
    assert report.p50_latency_s == pytest.approx(percentile([0.10, 0.20, 0.30, 0.40], 50))
    assert report.p95_latency_s == pytest.approx(percentile([0.10, 0.20, 0.30, 0.40], 95))
    assert report.mean_latency_s == pytest.approx(0.25)


# #160 AC3: the benchmark and the runtime must share one constant for the RSS
# ceiling, not two independently-maintained copies. Checked via `is` (identity),
# not `==` — an independently redefined literal would still be equal in value
# but is exactly the drift this AC exists to prevent.
def test_peak_rss_ceiling_mb_is_shared_with_inference_module():
    from music_intel_mcp.inference import PEAK_RSS_CEILING_MB as inference_ceiling

    assert PEAK_RSS_CEILING_MB is inference_ceiling


# #175: build_sessions must reuse the shared low_memory_onnx_session_options()
# (inference.py) rather than an independently-drifting SessionOptions of its
# own -- mirrors the PEAK_RSS_CEILING_MB single-constant invariant above.
def test_build_sessions_reuses_shared_low_memory_session_options(monkeypatch, tmp_path):
    import onnxruntime as ort
    from benchmark_onnx_engine import build_sessions

    captured: list[object] = []

    class _CapturingSession:
        def __init__(self, path, sess_options=None, providers=None):
            captured.append(sess_options)

    monkeypatch.setattr(ort, "InferenceSession", _CapturingSession)
    embedding_path = tmp_path / "embedding.onnx"
    classifier_path = tmp_path / "classifier.onnx"

    build_sessions(embedding_path, classifier_path)

    assert len(captured) == 2
    for opts in captured:
        assert opts.enable_cpu_mem_arena is False
        assert opts.enable_mem_pattern is False
        assert opts.intra_op_num_threads == 1


def test_report_to_dict_round_trips_fields():
    clips = _clips([(0.05, 120.0), (0.06, 90.0)])
    report = build_report(clips, peak_rss_mb=321.0, models={"embedding": {"url": "x"}})
    data = report.to_dict()
    assert data["n_clips"] == 2
    assert data["peak_rss_mb"] == 321.0
    assert data["models"] == {"embedding": {"url": "x"}}
    assert len(data["clips"]) == 2
    assert data["clips"][0] == {"duration_s": 120.0, "latency_s": 0.05}


# --------------------------------------------------------------------------- #
# rows on disk as the run goes (#315)
# --------------------------------------------------------------------------- #


@pytest.fixture
def faked_chain(monkeypatch, tmp_path):
    """The real CLI and clip loop with the models, the clips and the inference faked. Returns
    what each clip found on disk when it started."""
    import benchmark_onnx_engine as bench

    on_disk = []

    def clip(duration_s, *, seed):
        (path,) = tmp_path.rglob("clips.jsonl")
        lines = path.read_text(encoding="utf-8").splitlines()
        on_disk.append([json.loads(line) for line in lines])
        return None, 16_000

    monkeypatch.setattr(
        bench, "ensure_model", lambda spec, cache_dir: (cache_dir, f"sha of {spec['name']}")
    )
    monkeypatch.setattr(bench, "build_sessions", lambda *paths: (None, None))
    monkeypatch.setattr(bench, "synthetic_clip", clip)
    monkeypatch.setattr(bench, "waveform_to_patches", lambda wave, sample_rate: None)
    monkeypatch.setattr(bench, "run_chain", lambda *args: None)
    return on_disk


def test_provenance_and_each_clip_are_on_disk_before_the_next_clip(
    monkeypatch, tmp_path, faked_chain
):
    import benchmark_onnx_engine as bench

    monkeypatch.setenv("EXP_CHANNELS_DIR", str(tmp_path))

    assert bench.main(["--n-clips", "50"]) == 0

    assert len(faked_chain) == 50
    provenance, *clips = faked_chain[2]  # the third clip starts
    assert provenance["models"]["embedding"]["sha256"] == "sha of discogs-effnet-bsdynamic-1"
    assert [clip["index"] for clip in clips] == [0, 1]
    assert all(clip["peak_rss_mb"] > 0 for clip in clips)
    report = json.loads((tmp_path / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["models"] == provenance["models"]
    assert report["clips"][:2] == [
        {"duration_s": clip["duration_s"], "latency_s": clip["latency_s"]} for clip in clips
    ]


def test_outside_exp_run_out_is_required_and_the_clips_go_beside_it(
    monkeypatch, tmp_path, capsys, faked_chain
):
    import benchmark_onnx_engine as bench

    monkeypatch.delenv("EXP_CHANNELS_DIR", raising=False)

    with pytest.raises(SystemExit):
        bench.main([])
    assert "the following arguments are required: --out" in capsys.readouterr().err

    out = tmp_path / "reports" / "bench.json"
    assert bench.main(["--n-clips", "50", "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["n_clips"] == 50
    rows = (out.parent / "clips.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 51  # the provenance and the clips
