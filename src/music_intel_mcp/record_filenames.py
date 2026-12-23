"""Migration of analysis and fingerprint files to one name per track (#340).

The old names replaced every run of characters outside ``[A-Za-z0-9._-]`` with
``_``, so all ``name:`` keys written fully in a non-Latin script shared
``name_.json``. Each file names its track inside, so it can be renamed from its
own content; the file is moved, never rewritten.

What a collision already cost cannot be restored: the second track's capture was
journaled "already analysed" and its audio discarded.
:func:`migrate_record_filenames` counts those lines, and the tracks behind them
that still have no analysis. The count is a lower bound: the journal has a line
per skip only since #326.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .live_pipeline import ALREADY_ANALYSED, ANALYSED, live_capture_journal_path
from .store import UserStore, legacy_record_filename, record_filename, stored_track_id


@dataclass
class RecordFilenameReport:
    """What one :func:`migrate_record_filenames` run did and found."""

    renamed: int = 0
    conflicts: list[Path] = field(default_factory=list)
    """Files left under their old name: their track has one under the new name."""
    unreadable: list[Path] = field(default_factory=list)
    """Files that name no track inside: damaged, or cut off while written."""
    collision_skips: int = 0
    """Journal lines of captures skipped because of another track's file."""
    tracks_without_analysis: int = 0
    """Distinct tracks behind those lines that still have no analysis."""
    unreadable_journal_lines: int = 0


def migrate_record_filenames(store: UserStore) -> RecordFilenameReport:
    """Rename every analysis and fingerprint file of ``store``, root and pool,
    to :func:`~.store.record_filename`. Idempotent: a file that already has its
    name is left alone."""
    report = RecordFilenameReport()
    analysed: set[str] = set()
    for directory in (
        store.audio_analysis_dir,
        store.fingerprints_dir,
        store.pool_audio_analysis_dir,
        store.pool_fingerprints_dir,
    ):
        if directory is None or not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            track_id = stored_track_id(path)
            if track_id is None:
                report.unreadable.append(path)
                continue
            if directory in (store.audio_analysis_dir, store.pool_audio_analysis_dir):
                analysed.add(track_id)
            target = directory / record_filename(track_id)
            if path == target:
                continue
            if target.exists():
                report.conflicts.append(path)
                continue
            path.rename(target)
            report.renamed += 1
    _count_collision_skips(store, analysed, report)
    return report


def _count_collision_skips(
    store: UserStore, analysed: set[str], report: RecordFilenameReport
) -> None:
    """Count the "already analysed" journal lines that were a collision: another
    track's old file had the name the check looked at (the track's own, or its
    alias winner's), and the track itself was not analysed at that point, because
    it has no analysis now or the journal has it analysed only later. Worked out
    from the keys, so a repeated run gives the same answer."""
    journal = live_capture_journal_path(store)
    if not journal.exists():
        return
    holders: dict[str, set[str]] = {}
    for key in analysed:
        holders.setdefault(legacy_record_filename(key), set()).add(key)

    skips: dict[str, int] = {}  # per track, not yet known to be a collision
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
            if reason == ALREADY_ANALYSED:
                skips[track_id] = skips.get(track_id, 0) + 1
            elif reason == ANALYSED and _name_was_taken(store, track_id, holders):
                report.collision_skips += skips.pop(track_id, 0)

    for track_id, count in skips.items():
        if _name_was_taken(store, track_id, holders) and not store.has_audio_analysis(track_id):
            report.collision_skips += count
            report.tracks_without_analysis += 1


def _name_was_taken(store: UserStore, track_id: str, holders: dict[str, set[str]]) -> bool:
    """Whether a file the dedup check opened for this track under the old names
    was another track's."""
    keys = {track_id, store.resolve_track_key(track_id)}
    return any(holders.get(legacy_record_filename(key), set()) - keys for key in keys)
