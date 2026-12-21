"""#326 decision 7 end to end: ``music-intel analyze`` links existing ``name:``
collector records to history before timbre selection, runs the #178
crosswalk when the MusicBrainz ISRC index is configured and says it skipped
it otherwise, and prints the link counts."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pytest

import music_intel_mcp.cli as cli
from music_intel_mcp.cli import main
from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.live_identity import normalize_track_name
from music_intel_mcp.models import ListenEvent, TrackRef
from music_intel_mcp.store import UserStore, load_aliases


@pytest.fixture(autouse=True)
def _no_mb_index_env(monkeypatch):
    monkeypatch.delenv("MUSICBRAINZ_ISRC_INDEX", raising=False)
    monkeypatch.delenv("MUSICBRAINZ_DUMP_DIR", raising=False)


def _collector_participant(tmp_path):
    """Three played tracks: two analysed under their history key, the third
    only by the passive collector under its ``name:`` key."""
    root, pool = tmp_path / "root", tmp_path / "pool"
    store = UserStore(root=root, pool_root=pool)
    store.append_events(
        [
            ListenEvent(
                track=TrackRef(spotify_id=f"t{i}", name=f"Song {i}", artist="Band"),
                played_at=datetime(2026, 1, 1, tzinfo=UTC),
                source="test",
            )
            for i in range(3)
        ]
    )
    for i, track_id in enumerate(
        ["spotify:t0", "spotify:t1", f"name:{normalize_track_name('Song 2', 'Band')}"]
    ):
        store.write_audio_analysis(
            track_id=track_id,
            embedding=[float(i), 0.0],
            tags={},
            model_version=EMBEDDING_SPACE_VERSION,
        )
    return root, pool


def test_analyze_links_a_name_record_into_timbre_coverage(tmp_path, capsys):
    root, pool = _collector_participant(tmp_path)

    rc = main(["analyze", "--data-dir", str(root), "--pool-dir", str(pool)])

    out = capsys.readouterr().out
    assert rc == 0
    assert "timbre=1.00" in out
    assert "linked=1 ambiguous_resolved=0 unmatched=0" in out


def test_analyze_without_an_mb_index_says_the_crosswalk_was_skipped(tmp_path, capsys):
    root, pool = _collector_participant(tmp_path)

    main(["analyze", "--data-dir", str(root), "--pool-dir", str(pool)])

    assert "crosswalk: skipped" in capsys.readouterr().out
    assert load_aliases(root / "aliases.jsonl") == {}


def test_analyze_with_an_mb_index_runs_the_crosswalk(tmp_path, capsys):
    root, pool = _collector_participant(tmp_path)
    index = tmp_path / "isrc_to_mbid.tsv"
    index.write_text("ISRC2\tmbid-2\n", encoding="utf-8")
    (root / "spotify_isrc_cache.jsonl").write_text(
        '{"spotify_id": "t2", "isrc": "ISRC2"}\n', encoding="utf-8"
    )

    rc = main(
        ["analyze", "--data-dir", str(root), "--pool-dir", str(pool), "--mb-index", str(index)]
    )

    out = capsys.readouterr().out
    assert rc == 0
    assert "crosswalk: wrote 1 alias(es)" in out
    assert load_aliases(root / "aliases.jsonl") == {"spotify:t2": "mbid:mbid-2"}
    # The name: record reaches the same key through both hops.
    assert "timbre=1.00" in out


def test_analyze_crosswalk_never_overrides_a_pool_capture_alias(tmp_path, capsys):
    """The tray already joined spotify:t2 to the key its capture was stored
    under (a frozen pool alias). A root crosswalk alias for the same loser
    would win in resolve_track_key and silently re-route it."""
    root, pool = _collector_participant(tmp_path)
    store = UserStore(root=root, pool_root=pool)
    store.append_analysis_alias("spotify:t2", "isrc:ISRC2", tier="collector_spotify_search")
    index = tmp_path / "isrc_to_mbid.tsv"
    index.write_text("ISRC2\tmbid-2\n", encoding="utf-8")
    (root / "spotify_isrc_cache.jsonl").write_text(
        '{"spotify_id": "t2", "isrc": "ISRC2"}\n', encoding="utf-8"
    )

    rc = main(
        ["analyze", "--data-dir", str(root), "--pool-dir", str(pool), "--mb-index", str(index)]
    )

    assert rc == 0
    assert "crosswalk: wrote 0 alias(es)" in capsys.readouterr().out
    assert load_aliases(root / "aliases.jsonl") == {}
    assert store.resolve_track_key("spotify:t2") == "isrc:ISRC2"


def test_crosswalk_command_never_overrides_a_pool_capture_alias(tmp_path, capsys):
    """#326 review: the standalone ``crosswalk`` command must honour the same
    frozen pool aliases as the analyze step, or a later manual run re-routes
    the tray's spotify:t2 -> isrc:ISRC2 join through a root alias."""
    root, pool = _collector_participant(tmp_path)
    store = UserStore(root=root, pool_root=pool)
    store.append_analysis_alias("spotify:t2", "isrc:ISRC2", tier="collector_spotify_search")
    index = tmp_path / "isrc_to_mbid.tsv"
    index.write_text("ISRC2\tmbid-2\n", encoding="utf-8")
    (root / "spotify_isrc_cache.jsonl").write_text(
        '{"spotify_id": "t2", "isrc": "ISRC2"}\n', encoding="utf-8"
    )

    rc = main(
        ["crosswalk", "--data-dir", str(root), "--pool-dir", str(pool), "--mb-index", str(index)]
    )

    assert rc == 0
    assert "crosswalk: wrote 0 alias(es)" in capsys.readouterr().out
    assert load_aliases(root / "aliases.jsonl") == {}
    assert store.resolve_track_key("spotify:t2") == "isrc:ISRC2"


def test_cli_live_resolver_wires_the_own_history_rung(tmp_path, monkeypatch):
    for name in ("ACOUSTID_API_KEY", "SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    root, _pool = _collector_participant(tmp_path)
    args = argparse.Namespace(data_dir=root, pool_dir=None, mb_index=None)

    resolver = cli._build_live_resolver(args)

    identity = resolver.resolve(title="Song 1", artist="Band", fingerprint=None, duration_s=None)
    assert (identity.level, identity.history_key) == ("history", "spotify:t1")
