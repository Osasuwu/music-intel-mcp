"""Migration of analysis and fingerprint files to one name per track (#340).

The old names replaced every run of characters outside ``[A-Za-z0-9._-]`` with
``_``, so all ``name:`` keys written fully in a non-Latin script shared
``name_.json``. Each file names its track inside, so it can be renamed from its
own content; the file is moved, never rewritten.

What a collision already cost cannot be restored: the second track's capture was
journaled "already analysed" and its audio discarded.
:func:`migrate_record_filenames` counts those lines, and the tracks behind them
that still have no analysis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .live_pipeline import ALREADY_ANALYSED, live_capture_journal_path
from .store import UserStore, legacy_record_filename, record_filename


@dataclass
class RecordFilenameReport:
    """What one :func:`migrate_record_filenames` run did and found."""

    renamed: int = 0
    conflicts: list[Path] = field(default_factory=list)
    """Files left under their old name: their track has one under the new name."""
    collision_skips: int = 0
    """Journal lines of captures skipped because of another track's file."""
    tracks_without_analysis: int = 0
    """Distinct tracks behind those lines; each still has no analysis."""
    unreadable_journal_lines: int = 0


def migrate_record_filenames(store: UserStore) -> RecordFilenameReport:
    """Rename every analysis and fingerprint file of ``store``, root and pool,
    to :func:`~.store.record_filename`. Idempotent: a file that already has its
    name is left alone."""
    report = RecordFilenameReport()
    for directory in (
        store.audio_analysis_dir,
        store.fingerprints_dir,
        store.pool_audio_analysis_dir,
        store.pool_fingerprints_dir,
    ):
        if directory is None or not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            track_id = json.loads(path.read_text(encoding="utf-8"))["track_id"]
            target = directory / record_filename(track_id)
            if path == target:
                continue
            if target.exists():
                report.conflicts.append(path)
                continue
            path.rename(target)
            report.renamed += 1
    _count_collision_skips(store, report)
    return report


def _count_collision_skips(store: UserStore, report: RecordFilenameReport) -> None:
    """Count the "already analysed" journal lines that were a collision: the
    track has no analysis, and another stored track's old file name was the one
    the check looked at (the track's own, or its alias winner's). Worked out
    from the keys, so it gives the same answer after the rename."""
    journal = live_capture_journal_path(store)
    if not journal.exists():
        return
    records = store.list_audio_analyses() + store.list_pool_audio_analyses()
    old_names = {legacy_record_filename(r.track_id) for r in records}
    collided: dict[str, bool] = {}
    with journal.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                track_id, reason = entry["track_id"], entry["reason"]
            except (json.JSONDecodeError, KeyError, TypeError):
                report.unreadable_journal_lines += 1
                continue
            if reason != ALREADY_ANALYSED:
                continue
            if track_id not in collided:
                checked = {
                    legacy_record_filename(key)
                    for key in (track_id, store.resolve_track_key(track_id))
                }
                collided[track_id] = bool(checked & old_names) and not store.has_audio_analysis(
                    track_id
                )
            report.collision_skips += collided[track_id]
    report.tracks_without_analysis = sum(collided.values())
