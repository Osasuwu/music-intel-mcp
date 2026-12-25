"""CLI `replay-journal-summary` entrypoint (#166 AC5) -- the weekly-checkpoint
per-outcome count printout, wired into the argparse surface. Journal read/count
logic is covered in ``test_replay_capture.py``; this file exercises the CLI
wiring and report printing.
"""

from __future__ import annotations

from music_intel_mcp.cli import main
from music_intel_mcp.replay_capture import (
    ReplayJournalEntry,
    append_replay_journal_entry,
    replay_journal_path,
)
from music_intel_mcp.store import UserStore
from music_intel_mcp.stream_decode import stream_decode_journal_path


def test_replay_journal_summary_prints_per_outcome_counts(tmp_path, capsys):
    store = UserStore(root=tmp_path)
    path = replay_journal_path(store)
    for outcome in ("ok", "silent", "ok"):
        append_replay_journal_entry(
            path,
            ReplayJournalEntry(
                track_id="mbid:abc",
                outcome=outcome,
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:02:00+00:00",
            ),
        )

    rc = main(["replay-journal-summary", "--data-dir", str(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "3 attempts" in out
    assert "ok: 2" in out
    assert "silent: 1" in out


def test_replay_journal_summary_excludes_requeue_bookkeeping_from_attempt_count(tmp_path, capsys):
    """A requeue writes a "requeued" bookkeeping entry on top of the original
    silent/short outcome entry for the *same* physical capture attempt --
    counting it as an additional attempt overstates the weekly-checkpoint
    total (issue #166 AC5 review finding)."""
    store = UserStore(root=tmp_path)
    path = replay_journal_path(store)
    for outcome in ("silent", "requeued", "ok"):
        append_replay_journal_entry(
            path,
            ReplayJournalEntry(
                track_id="mbid:abc",
                outcome=outcome,
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:02:00+00:00",
            ),
        )

    rc = main(["replay-journal-summary", "--data-dir", str(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "2 attempts" in out
    assert "ok: 1" in out
    assert "silent: 1" in out
    assert "requeued: 1" in out


def test_replay_journal_summary_does_not_count_yielded_as_an_attempt(tmp_path, capsys):
    """#269 L7: a yielded attempt is discarded and replayed later, so the track
    gets a second attempt on the same queue entry; counting ``yielded`` too
    inflates the weekly denominator by one per yield. The ``set_aside`` line
    (#359) only says such a track is not replayed again in this run."""
    store = UserStore(root=tmp_path)
    path = replay_journal_path(store)
    for outcome in ("silent", "yielded", "requeued", "set_aside", "ok"):
        append_replay_journal_entry(
            path,
            ReplayJournalEntry(
                track_id="mbid:abc",
                outcome=outcome,
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:02:00+00:00",
            ),
        )

    rc = main(["replay-journal-summary", "--data-dir", str(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "2 attempts" in out
    assert "yielded: 1" in out
    assert "set_aside: 1" in out


def test_replay_journal_summary_excludes_run_stop_line_from_attempt_count(tmp_path, capsys):
    """The per-run `__run__` / `run_stopped` line (#279) records why a run
    ended, not a capture attempt -- counting it overstates the total by one
    per run (AutoCraft Opus review of PR #292)."""
    store = UserStore(root=tmp_path)
    path = replay_journal_path(store)
    for track_id, outcome in (("mbid:a", "ok"), ("mbid:b", "silent"), ("__run__", "run_stopped")):
        append_replay_journal_entry(
            path,
            ReplayJournalEntry(
                track_id=track_id,
                outcome=outcome,
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:02:00+00:00",
            ),
        )

    rc = main(["replay-journal-summary", "--data-dir", str(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "replay journal: 2 attempts" in out
    assert "run_stopped: 1" in out


def test_replay_journal_summary_handles_missing_journal(tmp_path, capsys):
    rc = main(["replay-journal-summary", "--data-dir", str(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "no attempts recorded" in out


def test_replay_journal_summary_counts_stream_decode_unavailable_separately_from_replay_failures(
    tmp_path, capsys
):
    """#170 AC2 (code review on PR #196): stream-decode journal entries
    (YouTube Music participants) were never read by the weekly checkpoint --
    a stream-decode "unavailable" outcome must be surfaced in its own
    section, distinct from loopback replay-capture "silent"/"short" failures,
    not silently dropped from the report."""
    store = UserStore(root=tmp_path)
    append_replay_journal_entry(
        replay_journal_path(store),
        ReplayJournalEntry(
            track_id="mbid:abc",
            outcome="silent",
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:02:00+00:00",
        ),
    )
    append_replay_journal_entry(
        stream_decode_journal_path(store),
        ReplayJournalEntry(
            track_id="youtube:gone",
            outcome="unavailable",
            started_at="2026-01-01T00:00:00+00:00",
            ended_at="2026-01-01T00:02:00+00:00",
            reason="gone: Video unavailable",
        ),
    )

    rc = main(["replay-journal-summary", "--data-dir", str(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "replay journal: 1 attempts" in out
    assert "silent: 1" in out
    assert "stream-decode journal: 1 attempts" in out
    assert "unavailable: 1" in out


def test_replay_journal_summary_counts_an_old_temporary_failure_as_decode_failed(tmp_path, capsys):
    """#341: before it, every failed decode was written ``unavailable``."""
    path = stream_decode_journal_path(UserStore(root=tmp_path))
    for reason in ("v: Video unavailable", "ffmpeg decode failed: Server returned 403 Forbidden"):
        append_replay_journal_entry(
            path,
            ReplayJournalEntry(
                track_id="youtube:v",
                outcome="unavailable",
                started_at="2026-01-01T00:00:00+00:00",
                ended_at="2026-01-01T00:02:00+00:00",
                reason=reason,
            ),
        )

    assert main(["replay-journal-summary", "--data-dir", str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert "stream-decode journal: 2 attempts" in out
    assert "  unavailable: 1\n" in out
    assert "  decode_failed: 1\n" in out
