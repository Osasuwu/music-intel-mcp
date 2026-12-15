"""Backfill of the window fields on old audio-analysis records (#313).

Records written before #313 do not say which part of the track they embed,
how it was gained, or where the audio came from, so a full decoded track and
the first 120 s of a replay sit in one group. :func:`backfill_window_fields`
fills those fields in place, from what this root already knows:

- a **root** record with a ``capture_route`` was written by replay (#276: only
  replay writes that key);
- a record whose track has an ``ok`` line in this root's **replay journal** or
  **stream-decode journal** came from that path (the earliest ``ok`` line wins
  when a track has both: records are first-write-wins). This is how **pool**
  records, which carry no ``capture_route`` (``446d7d0a``), are placed;
- any other record is marked ``unknown``.

The gain mode follows the record's embedding space: every space with
``rms-norm`` in its version normalised the window's RMS (``_normalize_rms``);
an older space gets no gain mode.

It never touches the embedding, the tags or any other key, and a record that
already has a ``capture_source`` is left alone, so a second run is a no-op.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .replay_capture import DEFAULT_REPLAY_WINDOW_S, replay_journal_path
from .store import GAIN_WINDOW_RMS, CaptureWindow, UserStore
from .stream_decode import STREAM_DECODE_WINDOW, stream_decode_journal_path

RMS_NORM_MARKER = "rms-norm"
"""Embedding-space versions that contain this normalised the window's RMS."""


@dataclass
class WindowBackfillReport:
    """What one :func:`backfill_window_fields` run did."""

    filled: dict[str, int] = field(default_factory=dict)
    """Records filled, per capture source."""
    already_set: int = 0
    unreadable_journal_lines: int = 0


def _earliest_ok(path: Path, report: WindowBackfillReport) -> dict[str, str]:
    """``track_id -> started_at`` of the earliest ``ok`` line in a journal."""
    earliest: dict[str, str] = {}
    if not path.exists():
        return earliest
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            track_id, outcome, started = entry["track_id"], entry["outcome"], entry["started_at"]
        except (json.JSONDecodeError, KeyError, TypeError):
            report.unreadable_journal_lines += 1
            continue
        if outcome != "ok":
            continue
        if track_id not in earliest or started < earliest[track_id]:
            earliest[track_id] = started
    return earliest


def _record_files(store: UserStore) -> Iterator[Path]:
    for directory in (store.audio_analysis_dir, store.pool_audio_analysis_dir):
        if directory is not None and directory.exists():
            yield from sorted(directory.glob("*.json"))


def _window_for(
    payload: dict[str, Any], replay_ok: dict[str, str], decode_ok: dict[str, str]
) -> CaptureWindow:
    version = payload.get("model_version") or ""
    gain = GAIN_WINDOW_RMS if RMS_NORM_MARKER in version else None
    track_id = payload["track_id"]
    replay = payload.get("capture_route") is not None or track_id in replay_ok
    decode = track_id in decode_ok
    if replay and decode and payload.get("capture_route") is None:
        replay = replay_ok[track_id] <= decode_ok[track_id]
        decode = not replay
    if replay:
        return CaptureWindow(
            "replay", window_start_s=0.0, window_len_s=DEFAULT_REPLAY_WINDOW_S, gain_mode=gain
        )
    if decode:
        return CaptureWindow(
            "stream_decode",
            window_start_s=STREAM_DECODE_WINDOW.window_start_s,
            window_len_s=STREAM_DECODE_WINDOW.window_len_s,
            gain_mode=gain,
        )
    return CaptureWindow("unknown", window_start_s=None, window_len_s=None, gain_mode=gain)


def _replace_json(path: Path, payload: dict[str, Any]) -> None:
    """Rewrite ``path`` atomically: a crash leaves the old file, never half a one."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def backfill_window_fields(store: UserStore) -> WindowBackfillReport:
    """Fill the #313 window fields on every root and pool record of ``store``
    that has none (see the module docstring for where each value comes from)."""
    report = WindowBackfillReport()
    replay_ok = _earliest_ok(replay_journal_path(store), report)
    decode_ok = _earliest_ok(stream_decode_journal_path(store), report)
    for path in _record_files(store):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("capture_source") is not None:
            report.already_set += 1
            continue
        window = _window_for(payload, replay_ok, decode_ok)
        payload.update(window.as_fields())
        _replace_json(path, payload)
        report.filled[window.capture_source] = report.filled.get(window.capture_source, 0) + 1
    return report
