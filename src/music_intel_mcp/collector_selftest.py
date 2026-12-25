"""Self-test of the packaged collector (``music-intel-collector --self-test``).

The collector is built from parts that fail only at run time: a frozen
interpreter with lazily imported native modules, a helper exe, ``fpcalc`` and
downloaded models. This walks each part once with a synthetic signal and
writes one JSON report, so a build that would install fine and then record
nothing is caught by CI, and by the app itself on a friend's PC.

What it cannot check: a real capture. Per-process loopback needs an audio
endpoint and a program that plays through it, which a CI runner has not. The
``loopback_helper`` check proves only that the helper starts and answers with
its protocol header.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from ._proc import no_window_flags
from .chromaprint_fpcalc import compute_raw_fingerprint
from .inference import EMBEDDING_SPACE_VERSION, DiscogsEffnetOnnxModel
from .model_files import ensure_model_files, missing_model_files
from .resources import is_packaged, loopback_helper_path, models_dir
from .shared_base import EMBEDDING_DIMS, encode_embedding
from .track_capture import SmallBatchEmbedder

_SAMPLE_RATE = 44100
_SECONDS = 30


def _test_signal() -> np.ndarray:
    """Stereo chords that change every two seconds: enough structure for
    chromaprint and the model, the same on every machine."""
    t = np.arange(_SAMPLE_RATE * 2) / _SAMPLE_RATE
    roots = [220.0, 246.94, 261.63, 293.66, 329.63]
    bars = []
    for i in range(_SECONDS // 2):
        root = roots[i % len(roots)]
        bars.append(sum(np.sin(2 * np.pi * root * ratio * t) for ratio in (1.0, 1.25, 1.5)) / 10)
    mono = np.concatenate(bars)
    return np.stack([mono, mono * 0.8], axis=1).astype(np.float32)


def _check_fingerprint(pcm: np.ndarray) -> dict[str, Any]:
    fingerprint, duration_s = compute_raw_fingerprint(pcm, _SAMPLE_RATE)
    # Windows ends a text-mode pipe at the first 0x1A byte, so a short answer
    # means that fpcalc did not get the whole signal. 30 s give 221 values.
    if len(fingerprint) < 200:
        raise RuntimeError(f"only {len(fingerprint)} fingerprint values for {_SECONDS} s")
    return {"values": len(fingerprint), "duration_s": duration_s}


def _check_models(directory: Path, *, download: bool) -> dict[str, Any]:
    if download:
        ensure_model_files(directory)
    missing = [spec.name for spec in missing_model_files(directory)]
    if missing:
        raise RuntimeError("missing or not the pinned file: " + ", ".join(missing))
    return {"directory": str(directory)}


def _check_inference(pcm: np.ndarray, directory: Path) -> dict[str, Any]:
    import psutil

    model = DiscogsEffnetOnnxModel(model_path=directory / "discogs-effnet-bsdynamic-1.onnx")
    embedding, _ = SmallBatchEmbedder(model)(pcm, _SAMPLE_RATE)
    encode_embedding(embedding)  # refuses a wrong shape and values that are not finite
    # Friends embed a few patches at a time, the owner a whole window at once.
    # Their vectors go into one base, so the two ways must give the same one.
    difference = float(np.abs(embedding - model.embed(pcm, _SAMPLE_RATE)).max())
    if difference > 1e-3:
        raise RuntimeError(f"embedding in small batches differs by {difference}")
    memory = psutil.Process().memory_info()
    return {
        "model_version": EMBEDDING_SPACE_VERSION,
        "dims": EMBEDDING_DIMS,
        "norm": round(float(np.linalg.norm(embedding)), 4),
        "batch_difference": difference,
        "peak_memory_mb": round(getattr(memory, "peak_wset", memory.rss) / 1e6),
    }


def _check_loopback_helper() -> dict[str, Any]:
    helper = loopback_helper_path()
    if not helper.is_file():
        raise RuntimeError(f"not found: {helper}")
    proc = subprocess.run(
        [str(helper), str(os.getpid()), "1"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=60,
        check=False,
        creationflags=no_window_flags(),
    )
    if len(proc.stdout) < 16:
        raise RuntimeError(f"no protocol header (exit code {proc.returncode})")
    status, rate, channels, bits = struct.unpack("<IIII", proc.stdout[:16])
    return {
        "status": f"0x{status:08X}",
        "format": [rate, channels, bits],
        "pcm_bytes": len(proc.stdout) - 16,
    }


def _check_media_session() -> dict[str, Any]:
    from .nowplaying import _await

    from winsdk.windows.media.control import (  # isort: skip
        GlobalSystemMediaTransportControlsSessionManager as SessionManager,
    )

    manager = _await(SessionManager.request_async())
    return {"sessions": len(list(manager.get_sessions()))}


def _check_window() -> dict[str, Any]:
    import tkinter

    root = tkinter.Tk()
    try:
        return {"tk": root.tk.call("info", "patchlevel")}
    finally:
        root.destroy()


def _check_tray() -> dict[str, Any]:
    import pystray
    from PIL import Image

    pystray.Icon("music-intel-self-test", icon=Image.new("RGBA", (64, 64)))
    return {}


def run_self_test(*, download_models: bool, directory: Path | None = None) -> dict[str, Any]:
    """Run every check, whatever the others return. ``ok`` is true only when
    all of them passed."""
    directory = directory if directory is not None else models_dir()
    pcm = _test_signal()
    checks: dict[str, Callable[[], dict[str, Any]]] = {
        "fingerprint": lambda: _check_fingerprint(pcm),
        "models": lambda: _check_models(directory, download=download_models),
        "inference": lambda: _check_inference(pcm, directory),
        "loopback_helper": _check_loopback_helper,
        "media_session": _check_media_session,
        "tray": _check_tray,
        "window": _check_window,
    }
    results: dict[str, dict[str, Any]] = {}
    for name, check in checks.items():
        try:
            results[name] = {"ok": True, **check()}
        except Exception as exc:  # noqa: BLE001 -- reported as this check's result
            results[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "ok": all(result["ok"] for result in results.values()),
        "app_version": __version__,
        "packaged": is_packaged(),
        "platform": platform.platform(),
        "checks": results,
    }


def write_self_test_report(path: Path, *, download_models: bool) -> bool:
    """The packaged exe has no console, so the report goes to a file."""
    report = run_self_test(download_models=download_models)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return bool(report["ok"])
