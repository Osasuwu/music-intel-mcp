"""Chromaprint fingerprinting via the ``fpcalc`` CLI (#139 AC1/AC7).

The live-capture path needs a chromaprint fingerprint computed from the PCM
this process just captured. ``fpcalc`` (the reference Chromaprint command-line
tool, same one the AcoustID ecosystem is built around) reads it as raw 16-bit
samples from its standard input, so the audio never touches the disk, not even
as a temporary file (:class:`~music_intel_mcp.capture.RingBufferSink` is
in-memory only). There isn't a well-documented Python chromaprint binding to
trust instead; ``scripts/setup_collector.ps1`` fetches the binary, and the
packaged app carries its own (``resources.py``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

import numpy as np

from ._proc import no_window_flags
from .resources import fpcalc_command

_FPCALC_TIMEOUT_S = 30.0


class FpcalcNotFoundError(RuntimeError):
    """Raised when the ``fpcalc`` binary isn't on PATH (AC7's setup script installs it)."""


def _run_fpcalc(
    pcm: np.ndarray, sample_rate: int, options: list[str], fpcalc_path: str | None
) -> dict[str, Any]:
    """``fpcalc``'s JSON answer for ``pcm``, a float32 ``(n_samples, channels)``
    array in [-1, 1]. ``duration`` is the PCM's own length: read from a pipe,
    ``fpcalc`` cannot know it and reports 0."""
    command = fpcalc_path if fpcalc_path is not None else fpcalc_command()
    if shutil.which(command) is None:
        raise FpcalcNotFoundError(
            f"'{command}' not found on PATH — run the collector setup script "
            "to fetch it (#139 AC7)."
        )
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    samples_i16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    raw_input = ["-format", "s16le", "-rate", str(sample_rate), "-channels", str(channels), "-"]
    result = subprocess.run(
        [command, *options, *raw_input],
        input=samples_i16.tobytes(),
        capture_output=True,
        timeout=_FPCALC_TIMEOUT_S,
        check=False,
        creationflags=no_window_flags(),
    )
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"fpcalc exited {result.returncode}: {stderr}")
    try:
        payload = json.loads(result.stdout)
        return {"fingerprint": payload["fingerprint"], "duration": pcm.shape[0] / sample_rate}
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RuntimeError(f"fpcalc produced unparseable output: {result.stdout!r}") from exc


def compute_fingerprint(
    pcm: np.ndarray, sample_rate: int, *, fpcalc_path: str | None = None
) -> tuple[str, float]:
    """Chromaprint fingerprint + duration (seconds) for captured PCM (AC1).

    Raises :class:`FpcalcNotFoundError` if ``fpcalc`` isn't installed, and
    ``RuntimeError`` if it exits non-zero or emits unparseable output.
    """
    payload = _run_fpcalc(pcm, sample_rate, ["-json"], fpcalc_path)
    return payload["fingerprint"], payload["duration"]


def compute_raw_fingerprint(
    pcm: np.ndarray, sample_rate: int, *, fpcalc_path: str | None = None
) -> tuple[list[int], float]:
    """Raw uint32 chromaprint array + duration (seconds) for captured PCM (#140 AC1).

    A second, separate ``fpcalc`` call (``-raw -json``) from
    :func:`compute_fingerprint`'s compressed-string call — the raw array is
    evidence for offline near-duplicate comparison only, never an AcoustID
    identity lookup key (docs/domain/near-duplicate-reconciliation.md, "Offline
    fingerprint comparison").

    Raises :class:`FpcalcNotFoundError` if ``fpcalc`` isn't installed, and
    ``RuntimeError`` if it exits non-zero or emits unparseable output.
    """
    payload = _run_fpcalc(pcm, sample_rate, ["-raw", "-json"], fpcalc_path)
    return list(payload["fingerprint"]), payload["duration"]
