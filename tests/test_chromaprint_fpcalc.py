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
            cmd, 0, stdout=b'{"duration": 0.0, "fingerprint": "AQAA...FAKE"}', stderr=b""
        )

    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.subprocess.run", fake_run)

    fingerprint, duration = compute_fingerprint(_sine_pcm(3.0), 44100)

    assert fingerprint == "AQAA...FAKE"
    # Not fpcalc's own figure: reading a pipe it does not know the length and says 0.
    assert duration == 3.0


def test_fpcalc_gets_the_audio_on_stdin_and_never_as_a_file(monkeypatch, tmp_path):
    """The collector promises that audio is never stored, temp files included."""
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs["input"], list(tmp_path.rglob("*"))))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=b'{"duration": 0.0, "fingerprint": [7]}', stderr=b""
        )

    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.subprocess.run", fake_run)
    pcm = np.array([[0.5, -0.5], [2.0, -2.0], [0.0, 1.0]], dtype=np.float32)

    compute_raw_fingerprint(pcm, 48000)

    [(cmd, audio, files)] = calls
    # Interleaved little-endian int16, clipped at full scale.
    assert np.frombuffer(audio, "<i2").tolist() == [16383, -16383, 32767, -32767, 0, 32767]
    assert cmd[3:] == ["-format", "s16le", "-rate", "48000", "-channels", "2", "-"]
    assert files == []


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
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        compute_fingerprint(_sine_pcm(), 44100)


def test_compute_fingerprint_raises_on_unparseable_output(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=b"not json", stderr=b""),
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
            cmd, 0, stdout=b'{"duration": 0.0, "fingerprint": [1, 2, 3, 4]}', stderr=b""
        )

    monkeypatch.setattr("music_intel_mcp.chromaprint_fpcalc.subprocess.run", fake_run)

    fingerprint, duration = compute_raw_fingerprint(_sine_pcm(), 44100)

    assert fingerprint == [1, 2, 3, 4]
    assert duration == 1.0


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
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"boom"),
    )

    with pytest.raises(RuntimeError, match="boom"):
        compute_raw_fingerprint(_sine_pcm(), 44100)


def test_compute_raw_fingerprint_raises_on_unparseable_output(monkeypatch):
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.shutil.which", lambda _name: "/usr/bin/fpcalc"
    )
    monkeypatch.setattr(
        "music_intel_mcp.chromaprint_fpcalc.subprocess.run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=b"not json", stderr=b""),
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
            cmd, 0, stdout=b'{"duration": 0.0, "fingerprint": [1, 2]}', stderr=b""
        )

    monkeypatch.setattr(fp.subprocess, "run", fake_run)
    with contextlib.suppress(Exception):  # only the spawn flags matter here
        getattr(fp, fn)(_sine_pcm(), 44100)
    assert seen["creationflags"] & 0x08000000
