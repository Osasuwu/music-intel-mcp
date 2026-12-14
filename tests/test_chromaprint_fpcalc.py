"""fpcalc-backed chromaprint fingerprinting (#139 AC1/AC7).

``fpcalc`` itself is never actually invoked here (AC9 — no reliance on a real
external binary in CI); ``subprocess.run`` is monkeypatched with a fake that
mimics its ``-json`` output shape.
"""

from __future__ import annotations

import contextlib
import subprocess

import numpy as np
import pytest

from music_intel_mcp.chromaprint_fpcalc import (
    FpcalcNotFoundError,
    compute_fingerprint,
    compute_raw_fingerprint,
)


def _sine_pcm(seconds: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
    t = np.linspace(0, seconds, int(sample_rate * seconds), endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    return tone.astype(np.float32).reshape(-1, 1)


def test_compute_fingerprint_parses_fpcalc_json(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )

    def fake_run(cmd, **kwargs):
        assert cmd[0] == "fpcalc"
        assert cmd[1] == "-json"
        return subprocess.CompletedProcess(
            cmd, 0, stdout='{"duration": 12, "fingerprint": "AQAA...FAKE"}', stderr=""
        )

    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.subprocess.run", fake_run)

    fingerprint, duration = compute_fingerprint(_sine_pcm(), 44100)

    assert fingerprint == "AQAA...FAKE"
    assert duration == 12.0


def test_compute_fingerprint_raises_when_fpcalc_missing(monkeypatch):
    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: None)

    with pytest.raises(FpcalcNotFoundError):
        compute_fingerprint(_sine_pcm(), 44100)


def test_compute_fingerprint_raises_on_nonzero_exit(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        compute_fingerprint(_sine_pcm(), 44100)


def test_compute_fingerprint_raises_on_unparseable_output(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="not json", stderr=""),
    )

    with pytest.raises(RuntimeError, match="unparseable"):
        compute_fingerprint(_sine_pcm(), 44100)


def test_compute_raw_fingerprint_parses_fpcalc_raw_json(monkeypatch):
    """AC1: the raw uint32 array is fetched with a *second*, separate fpcalc
    invocation (``-raw -json``), never reused from the compressed-string call
    (#140 docs/domain/near-duplicate-reconciliation.md, "Offline fingerprint
    comparison" — evidence-only, never
    identity, so it must not share the AcoustID-facing compressed encoding)."""
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )

    def fake_run(cmd, **kwargs):
        assert cmd[0] == "fpcalc"
        assert cmd[1] == "-raw"
        assert cmd[2] == "-json"
        return subprocess.CompletedProcess(
            cmd, 0, stdout='{"duration": 12, "fingerprint": [1, 2, 3, 4]}', stderr=""
        )

    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.subprocess.run", fake_run)

    fingerprint, duration = compute_raw_fingerprint(_sine_pcm(), 44100)

    assert fingerprint == [1, 2, 3, 4]
    assert duration == 12.0


def test_compute_raw_fingerprint_raises_when_fpcalc_missing(monkeypatch):
    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: None)

    with pytest.raises(FpcalcNotFoundError):
        compute_raw_fingerprint(_sine_pcm(), 44100)


def test_compute_raw_fingerprint_raises_on_nonzero_exit(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        compute_raw_fingerprint(_sine_pcm(), 44100)


def test_compute_raw_fingerprint_raises_on_unparseable_output(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="not json", stderr=""),
    )

    with pytest.raises(RuntimeError, match="unparseable"):
        compute_raw_fingerprint(_sine_pcm(), 44100)


@pytest.mark.parametrize("fn", ["compute_fingerprint", "compute_raw_fingerprint"])
def test_fpcalc_runs_without_a_console_window_on_windows(monkeypatch, fn):
    # The collector runs under pythonw; a console child without
    # CREATE_NO_WINDOW opens a foreground terminal on every track.
    import music_intel_mcp.chromaprint_fpcalc as fp

    monkeypatch.setattr("music_intel_mcp._proc.sys.platform", "win32")
    monkeypatch.setattr(fp.shutil, "which", lambda _name: "fpcalc")
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(
            cmd, 0, stdout='{"duration": 12, "fingerprint": [1, 2]}', stderr=""
        )

    monkeypatch.setattr(fp.subprocess, "run", fake_run)
    with contextlib.suppress(Exception):  # only the spawn flags matter here
        getattr(fp, fn)(_sine_pcm(), 44100)
    assert seen["creationflags"] & 0x08000000
