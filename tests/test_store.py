"""Per-user store: history load + profile snapshot round-trip."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

import pytest

from music_intel_mcp.analyzer import analyze
from music_intel_mcp.models import TrackRef
from music_intel_mcp.shared_store import canonical_track_id
from music_intel_mcp.store import UserStore, resolve_pool_root


def test_load_history_parses_fixture(tmp_path, history_sample_path):
    shutil.copy(history_sample_path, tmp_path / "history.jsonl")
    store = UserStore(root=tmp_path)
    events = store.load_history()
    assert len(events) == 5
    assert events[0].track.spotify_id == "spotify:track:AAA"
    assert events[0].context.skipped is False
    assert events[2].context is None  # lastfm scrobble, no play-context


def test_load_history_missing_file_is_empty(tmp_path):
    assert UserStore(root=tmp_path).load_history() == []


def test_profile_snapshot_round_trips(tmp_path, history_sample_path):
    shutil.copy(history_sample_path, tmp_path / "history.jsonl")
    store = UserStore(root=tmp_path)
    events = store.load_history()
    profile = analyze(events, user_id="test-user")

    path = store.write_profile(profile)
    assert path.exists()
    # write -> read -> re-validate is lossless
    reloaded = store.read_profile(path)
    assert reloaded == profile
    # latest_profile finds it
    assert store.latest_profile() == profile


def test_snapshot_filename_is_filesystem_safe(tmp_path):
    store = UserStore(root=tmp_path)
    profile = analyze(
        [], user_id="test-user", generated_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    )
    # snapshot_id carries '/' and ':' (illegal in a Windows filename); the
    # assertion below is only meaningful while the input has both.
    assert "/" in profile.snapshot_id
    assert ":" in profile.snapshot_id
    # Pre-create the subdirectory an unsanitized '/' would route into, so a
    # regression fails on the path assertion, not on write_text's
    # FileNotFoundError for a missing parent (#232).
    (store.profiles_dir / "test-user").mkdir(parents=True)

    path = store.write_profile(profile)

    assert path == store.profiles_dir / "test-user_2026-01-02T03_04_05_00_00.json"
    assert path.is_file()


def test_env_var_sets_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_INTEL_DATA_DIR", str(tmp_path / "envdata"))
    store = UserStore()
    assert store.root == tmp_path / "envdata"


# #263 AC1: the pool resolves from --pool-dir, then MUSIC_INTEL_POOL_DIR, else
# no pool; an empty value at either level counts as unset.
def test_resolve_pool_root_flag_wins_over_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_INTEL_POOL_DIR", str(tmp_path / "envpool"))
    assert resolve_pool_root(str(tmp_path / "flagpool")) == tmp_path / "flagpool"


def test_resolve_pool_root_falls_back_to_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_INTEL_POOL_DIR", str(tmp_path / "envpool"))
    assert resolve_pool_root(None) == tmp_path / "envpool"


def test_resolve_pool_root_is_none_when_neither_is_set(monkeypatch):
    monkeypatch.delenv("MUSIC_INTEL_POOL_DIR", raising=False)
    assert resolve_pool_root(None) is None


def test_resolve_pool_root_treats_empty_values_as_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSIC_INTEL_POOL_DIR", str(tmp_path / "envpool"))
    assert resolve_pool_root("") == tmp_path / "envpool"
    monkeypatch.setenv("MUSIC_INTEL_POOL_DIR", "")
    assert resolve_pool_root(None) is None
    assert resolve_pool_root("") is None


def test_replace_history_overwrites_not_appends(tmp_path):
    from datetime import UTC, datetime

    from music_intel_mcp.models import ListenEvent, TrackRef

    store = UserStore(root=tmp_path)
    e1 = ListenEvent(
        track=TrackRef(spotify_id="A", name="a", artist="x"),
        played_at=datetime(2025, 1, 1, tzinfo=UTC),
        source="ifttt",
    )
    e2 = ListenEvent(
        track=TrackRef(spotify_id="B", name="b", artist="y"),
        played_at=datetime(2025, 2, 1, tzinfo=UTC),
        source="ifttt",
    )
    store.append_events([e1])
    store.replace_history([e2])  # replaces, does not append
    reloaded = store.load_history()
    assert reloaded == [e2]


# AC5 (#124): live-capture inference output is written to the LOCAL store
# only. UserStore never talks to Supabase/SharedStore, so this write path is
# structurally local-only, not just conventionally so.
def test_write_audio_analysis_writes_under_local_root(tmp_path):
    import numpy as np

    store = UserStore(root=tmp_path)
    path = store.write_audio_analysis(
        track_id="mbid-around-the-world",
        embedding=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        tags={"genre---electronic": 0.9},
    )

    assert path.exists()
    assert path.is_relative_to(tmp_path)
    payload = path.read_text(encoding="utf-8")
    assert "genre---electronic" in payload
    assert "0.1" in payload


def test_write_audio_analysis_sanitizes_track_id(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.write_audio_analysis(track_id="spotify:track:AAA/BBB", embedding=[0.1], tags={})
    assert path.parent == store.root / "audio_analysis"
    assert "/" not in path.name and "\\" not in path.name


# AC5 (#139): every live-capture embedding is paired with a provenance sidecar
# (raw title/artist, source app id, capture timestamp, chromaprint fingerprint)
# so a future identity-strategy change is a re-mapping job over sidecars, never
# a re-listen.
def test_write_audio_analysis_persists_provenance_sidecar(tmp_path):
    from music_intel_mcp.live_identity import ProvenanceSidecar

    store = UserStore(root=tmp_path)
    provenance = ProvenanceSidecar(
        raw_title="Song (Official Video)",
        raw_artist="Artist",
        app_id="Spotify.exe",
        captured_at="2026-01-01T00:00:00+00:00",
        chromaprint_fingerprint="fp1",
    )
    path = store.write_audio_analysis(
        track_id="mbid-1", embedding=[0.1], tags={}, provenance=provenance
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["provenance"]["raw_title"] == "Song (Official Video)"
    assert payload["provenance"]["chromaprint_fingerprint"] == "fp1"


def test_write_audio_analysis_provenance_optional(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.write_audio_analysis(track_id="mbid-1", embedding=[0.1], tags={})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["provenance"] is None


# #194 AC6/AC7: model_version must round-trip through BOTH storage branches --
# previously it was accepted as a kwarg but only ever written on the pool
# branch, so a root-only record had no way to tell which embedding-space
# version produced it.
def test_write_audio_analysis_root_persists_and_reads_back_model_version(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.write_audio_analysis(
        track_id="mbid-1", embedding=[0.1], tags={}, model_version="discogs-effnet-bsdynamic-1"
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["model_version"] == "discogs-effnet-bsdynamic-1"

    records = store.list_audio_analyses()
    assert records[0].model_version == "discogs-effnet-bsdynamic-1"


# #194 AC9: the applied-gain scalar (pre-normalization RMS) is recorded
# alongside the analysis on both branches so a downstream consumer can tell
# how much the front-end normalizer scaled a given capture.
def test_write_audio_analysis_root_persists_and_reads_back_input_rms(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.write_audio_analysis(track_id="mbid-1", embedding=[0.1], tags={}, input_rms=0.037)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["input_rms"] == pytest.approx(0.037)

    records = store.list_audio_analyses()
    assert records[0].input_rms == pytest.approx(0.037)


def test_write_audio_analysis_pool_persists_and_reads_back_input_rms(tmp_path):
    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")
    store.write_audio_analysis(
        track_id="mbid-1",
        embedding=[0.1],
        tags={},
        model_version="discogs-effnet-bsdynamic-1",
        input_rms=0.037,
    )

    records = store.list_pool_audio_analyses()
    assert records[0].input_rms == pytest.approx(0.037)


# #125 AC1: a reader for the local store so per-user clustering can consume
# every persisted per-track embedding, not just write them.
def test_list_audio_analyses_reads_back_every_persisted_record(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(track_id="b", embedding=[0.4, 0.5], tags={"genre---rock": 0.8})
    store.write_audio_analysis(track_id="a", embedding=[0.1, 0.2], tags={"genre---jazz": 0.6})

    records = store.list_audio_analyses()

    assert [r.track_id for r in records] == ["a", "b"]  # sorted, deterministic
    assert records[0].embedding == [0.1, 0.2]
    assert records[0].tags == {"genre---jazz": 0.6}


def test_list_audio_analyses_missing_dir_is_empty(tmp_path):
    assert UserStore(root=tmp_path).list_audio_analyses() == []


def test_list_audio_analyses_sorts_by_track_id_not_filename(tmp_path):
    # "spotify:track:Z" sanitizes to "spotify_track_Z" (filename order: Z after A),
    # but "b" (raw track_id) sorts before "spotify:track:Z" only by track_id,
    # not by the sanitized filename — glob's filename order would put "b.json"
    # before "spotify_track_Z.json" too, so instead pick ids where sanitization
    # flips relative order: "A/Z" -> "A_Z" vs "A0" stays "A0" (raw '/' < '0' in
    # ASCII, but sanitized '_' > '0'), so filename-order and track_id-order disagree.
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(track_id="A0", embedding=[0.1], tags={})
    store.write_audio_analysis(track_id="A/Z", embedding=[0.2], tags={})

    records = store.list_audio_analyses()

    assert [r.track_id for r in records] == ["A/Z", "A0"]  # raw track_id order


# #126 AC2: concurrent-duplicate race — pinned first-write-wins, no averaging,
# no data loss. A second writer for the same track_id must not clobber the
# first writer's payload, and must not raise.
def test_write_audio_analysis_first_write_wins_on_duplicate_track_id(tmp_path):
    store = UserStore(root=tmp_path)
    first_path = store.write_audio_analysis(
        track_id="mbid-dup", embedding=[0.1], tags={"genre---rock": 1.0}
    )
    second_path = store.write_audio_analysis(
        track_id="mbid-dup", embedding=[0.9], tags={"genre---jazz": 1.0}
    )

    assert first_path == second_path
    payload = json.loads(first_path.read_text(encoding="utf-8"))
    assert payload["tags"] == {"genre---rock": 1.0}
    assert payload["embedding"] == [0.1]


def test_write_audio_analysis_first_write_wins_under_thread_concurrency(tmp_path):
    import threading

    store = UserStore(root=tmp_path)
    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def _write(tag_value: float) -> None:
        try:
            barrier.wait()
            store.write_audio_analysis(
                track_id="mbid-race", embedding=[tag_value], tags={"genre---x": tag_value}
            )
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=_write, args=(v,)) for v in (1.0, 2.0)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    path = store.audio_analysis_path("mbid-race")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["embedding"] in ([1.0], [2.0])  # exactly one writer's payload, never a mix


# #158 AC4: a one-shot migration renames bare-key audio-analysis files
# (written before the canonical_track_id prefix contract existed) to their
# prefixed form. Bare keys carry no type tag of their own, so the migration
# classifies each by format (MBID uuid / ISRC / 22-char Spotify id / else a
# name-key rebuilt from the provenance sidecar's raw title+artist).
def test_migrate_audio_analysis_keys_renames_bare_mbid_key(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"
    old_path = store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={})

    report = migrate_audio_analysis_keys(store)

    assert report.migrated == [(bare, f"mbid:{bare}")]
    assert not old_path.exists()
    new_path = store.audio_analysis_path(f"mbid:{bare}")
    assert new_path.exists()
    assert json.loads(new_path.read_text(encoding="utf-8"))["track_id"] == f"mbid:{bare}"


def test_migrate_audio_analysis_keys_renames_bare_isrc_key(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "USRC17607839"
    store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={})

    report = migrate_audio_analysis_keys(store)

    assert report.migrated == [(bare, f"isrc:{bare}")]
    assert store.audio_analysis_path(f"isrc:{bare}").exists()


def test_migrate_audio_analysis_keys_renames_bare_spotify_id_key(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "AbCdEfGhIj1234567890AB"  # 22-char base62 spotify id shape
    assert len(bare) == 22
    store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={})

    report = migrate_audio_analysis_keys(store)

    assert report.migrated == [(bare, f"spotify:{bare}")]
    assert store.audio_analysis_path(f"spotify:{bare}").exists()


def test_migrate_audio_analysis_keys_renames_bare_name_key_using_provenance(tmp_path):
    from music_intel_mcp.live_identity import ProvenanceSidecar
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    old_name_key = "song title\x1fthe artist"  # pre-#158 name_key normalization
    store.write_audio_analysis(
        track_id=old_name_key,
        embedding=[0.1],
        tags={},
        provenance=ProvenanceSidecar(
            raw_title="Song Title (Official Video)",
            raw_artist="The Artist",
            app_id="Spotify.exe",
            captured_at="2026-01-01T00:00:00+00:00",
        ),
    )

    report = migrate_audio_analysis_keys(store)

    # normalize_track_name() strips "(Official Video)" noise -- the migrated
    # key must match what a fresh live capture of the same track would
    # compute today (live_pipeline.py's #158 AC1 fix), not a plain casefold
    # of the raw provenance title (which would reintroduce the noise).
    expected_new_id = "name:song title\x1fthe artist"
    assert report.migrated == [(old_name_key, expected_new_id)]
    assert store.audio_analysis_path(expected_new_id).exists()


def test_migrate_audio_analysis_keys_is_idempotent(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"
    store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={})

    first = migrate_audio_analysis_keys(store)
    second = migrate_audio_analysis_keys(store)

    assert first.migrated == [(bare, f"mbid:{bare}")]
    assert second.migrated == []
    assert second.conflicts == []


def test_migrate_audio_analysis_keys_reports_conflicts_without_overwriting(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"
    old_path = store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={"old": 1.0})
    # A post-#158 write already claimed the canonical prefixed key.
    store.write_audio_analysis(track_id=f"mbid:{bare}", embedding=[0.9], tags={"new": 1.0})

    report = migrate_audio_analysis_keys(store)

    assert report.migrated == []
    assert report.conflicts == [(bare, f"mbid:{bare}")]
    # Neither file was touched -- old bare file preserved, new file untouched.
    assert old_path.exists()
    assert json.loads(old_path.read_text(encoding="utf-8"))["tags"] == {"old": 1.0}
    new_path = store.audio_analysis_path(f"mbid:{bare}")
    assert json.loads(new_path.read_text(encoding="utf-8"))["tags"] == {"new": 1.0}


def test_migrate_audio_analysis_keys_leaves_every_canonical_key_alone(tmp_path):
    """A ``youtube:`` record used to be taken for a bare key and re-keyed to
    ``name:`` from its provenance, which lost the YouTube id (#340 review)."""
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    refs = [
        TrackRef(name="Song", artist="Artist", **{field: "x1"})
        for field in ("mbid", "isrc", "spotify_id", "youtube_id")
    ]
    keys = sorted(canonical_track_id(r) for r in [*refs, TrackRef(name="Song", artist="Artist")])
    for key in keys:
        store.write_audio_analysis(
            track_id=key,
            embedding=[0.1],
            tags={},
            provenance={"raw_title": "Song", "raw_artist": "Artist"},
        )

    report = migrate_audio_analysis_keys(store)

    assert (report.migrated, report.conflicts) == ([], [])
    assert [r.track_id for r in store.list_audio_analyses()] == keys


def test_migrate_audio_analysis_keys_sees_a_prefixed_record_under_its_old_name(tmp_path):
    """The file names are migrated after the keys, so on a real store the
    prefixed record still has its pre-#340 name when the bare one is looked at."""
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "USRC17607839"
    old = store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={})
    prefixed = store.audio_analysis_dir / f"isrc_{bare}.json"
    prefixed.write_text(
        json.dumps({"track_id": f"isrc:{bare}", "embedding": [0.9]}), encoding="utf-8"
    )

    report = migrate_audio_analysis_keys(store)

    assert report.conflicts == [(bare, f"isrc:{bare}")]
    assert sorted(store.audio_analysis_dir.iterdir()) == sorted([old, prefixed])


def test_migrate_audio_analysis_keys_never_overwrites_another_tracks_file(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    bare = "USRC17607839"
    store.write_audio_analysis(track_id=bare, embedding=[0.1], tags={})
    taken = store.audio_analysis_path(f"isrc:{bare}")
    taken.write_text(json.dumps({"track_id": "isrc:other", "embedding": [0.9]}), encoding="utf-8")

    report = migrate_audio_analysis_keys(store)

    assert report.conflicts == [(bare, f"isrc:{bare}")]
    assert json.loads(taken.read_text(encoding="utf-8"))["track_id"] == "isrc:other"


def test_migrate_audio_analysis_keys_missing_dir_returns_empty_report(tmp_path):
    from music_intel_mcp.store import migrate_audio_analysis_keys

    store = UserStore(root=tmp_path)
    report = migrate_audio_analysis_keys(store)
    assert report.migrated == []
    assert report.conflicts == []


# #161 AC1: pool records hold exactly key + embedding + tags + model_version --
# no provenance field at all (not even null), since a pool is shared across
# participants and provenance (raw_title/app_id/captured_at) would make it a
# re-identifiable copy of one participant's play list.
def test_write_audio_analysis_with_pool_writes_exact_schema_no_provenance(tmp_path):
    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")
    path = store.write_audio_analysis(
        track_id="mbid-1",
        embedding=[0.1, 0.2],
        tags={"genre---rock": 0.9},
        model_version="discogs-effnet-bsdynamic-1",
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload.keys()) == {"track_id", "embedding", "tags", "model_version", "input_rms"}
    assert payload["model_version"] == "discogs-effnet-bsdynamic-1"


# #161 AC2: with a pool configured, new analyses land in the pool -- not the
# participant root -- and has_audio_analysis reports a hit off the pool write.
def test_write_audio_analysis_with_pool_never_touches_participant_root(tmp_path):
    participant_root = tmp_path / "participant"
    pool_root = tmp_path / "pool"
    store = UserStore(root=participant_root, pool_root=pool_root)

    assert store.has_audio_analysis("mbid-1") is False
    store.write_audio_analysis(track_id="mbid-1", embedding=[0.1], tags={})

    assert store.has_audio_analysis("mbid-1") is True
    assert [p.name[:7] for p in (pool_root / "audio_analysis").iterdir()] == ["mbid-1."]
    assert not (participant_root / "audio_analysis").exists()


# #161 AC2: pool-first lookup -- a track analyzed via one participant's store
# dedupes for a second participant's store sharing the same pool, even though
# it never touched that second participant's own (transient) root.
def test_has_audio_analysis_consults_pool_first_across_participants(tmp_path):
    pool_root = tmp_path / "pool"
    store_a = UserStore(root=tmp_path / "participant-a", pool_root=pool_root)
    store_b = UserStore(root=tmp_path / "participant-b", pool_root=pool_root)

    store_a.write_audio_analysis(track_id="mbid-shared", embedding=[0.1], tags={})

    assert store_b.has_audio_analysis("mbid-shared") is True


# #161 AC4: pool writes keep first-write-wins semantics -- same guarantee as
# root writes (#126 AC2), now shared via UserStore._write_record.
def test_write_audio_analysis_pool_first_write_wins_on_duplicate_track_id(tmp_path):
    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")
    first_path = store.write_audio_analysis(
        track_id="mbid-dup", embedding=[0.1], tags={"genre---rock": 1.0}
    )
    second_path = store.write_audio_analysis(
        track_id="mbid-dup", embedding=[0.9], tags={"genre---jazz": 1.0}
    )

    assert first_path == second_path
    payload = json.loads(first_path.read_text(encoding="utf-8"))
    assert payload["tags"] == {"genre---rock": 1.0}
    assert payload["embedding"] == [0.1]


# #161 AC4: pool file mtimes must not be used by any reader -- a pool record
# written long ago (simulated via os.utime) must still be reported as present.
def test_has_audio_analysis_pool_hit_ignores_file_mtime(tmp_path):
    import os
    import time

    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")
    path = store.write_audio_analysis(track_id="mbid-old", embedding=[0.1], tags={})
    ancient = time.time() - 60 * 60 * 24 * 365 * 5  # 5 years ago
    os.utime(path, (ancient, ancient))

    assert store.has_audio_analysis("mbid-old") is True


# #140 AC1: raw chromaprint arrays live in a sidecar directory beside
# whichever audio_analysis/ the record actually landed in (root or pool) --
# never inside the AudioAnalysisRecord/pool-record schema itself
# (docs/domain/near-duplicate-reconciliation.md, "Post-CRITIC refinements" --
# #161's exact schema stays untouched).
def test_write_fingerprint_writes_sidecar_under_local_root(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.write_fingerprint(track_id="mbid-1", fingerprint=[1, 2, 3], duration_s=12.0)

    assert path.exists()
    assert path.is_relative_to(tmp_path)
    assert path.parent.name == "fingerprints"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload == {"track_id": "mbid-1", "fingerprint": [1, 2, 3], "duration_s": 12.0}


def test_write_fingerprint_sanitizes_track_id(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.write_fingerprint(track_id="mbid:abc/def", fingerprint=[1], duration_s=1.0)

    # Exact sanitized path: ":" and "/" both collapse to "_" and the file stays
    # a direct child of fingerprints/ (a bare `"/" not in path.name` holds for
    # any Path and would pass with the sanitizer removed). The rest is the
    # start of the key's SHA-256 (#340), a literal because stored files are found
    # by it: another hash or length would orphan every one of them.
    name = "mbid_abc_def.ed515ee09dd71770794442e2f3b5ae21.json"
    assert path == tmp_path / "fingerprints" / name
    assert path.exists()


def test_read_fingerprint_round_trips(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_fingerprint(track_id="mbid-1", fingerprint=[1, 2, 3], duration_s=12.0)

    assert store.read_fingerprint("mbid-1") == [1, 2, 3]


def test_read_fingerprint_takes_the_pools_before_the_roots(tmp_path):
    root_only = UserStore(root=tmp_path / "root")
    pooled = UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")
    root_only.write_fingerprint(track_id="mbid-1", fingerprint=[1], duration_s=1.0)
    pooled.write_fingerprint(track_id="mbid-1", fingerprint=[2], duration_s=1.0)

    assert pooled.read_fingerprint("mbid-1") == [2]


def test_read_fingerprint_missing_returns_none(tmp_path):
    store = UserStore(root=tmp_path)
    assert store.read_fingerprint("mbid-missing") is None


def test_write_fingerprint_first_write_wins_on_duplicate_track_id(tmp_path):
    store = UserStore(root=tmp_path)
    first = store.write_fingerprint(track_id="mbid-dup", fingerprint=[1], duration_s=1.0)
    second = store.write_fingerprint(track_id="mbid-dup", fingerprint=[9, 9], duration_s=9.0)

    assert first == second
    assert store.read_fingerprint("mbid-dup") == [1]


# #140: with a pool configured, the fingerprint sidecar follows the analysis
# to the pool -- never the (transient) participant root -- mirroring
# write_audio_analysis's #161 AC2 pool-exclusive-write behavior.
def test_write_fingerprint_with_pool_never_touches_participant_root(tmp_path):
    participant_root = tmp_path / "participant"
    pool_root = tmp_path / "pool"
    store = UserStore(root=participant_root, pool_root=pool_root)

    store.write_fingerprint(track_id="mbid-1", fingerprint=[1, 2], duration_s=5.0)

    assert [p.name[:7] for p in (pool_root / "fingerprints").iterdir()] == ["mbid-1."]
    assert not (participant_root / "fingerprints").exists()


def test_read_fingerprint_consults_pool_first_across_participants(tmp_path):
    pool_root = tmp_path / "pool"
    store_a = UserStore(root=tmp_path / "participant-a", pool_root=pool_root)
    store_b = UserStore(root=tmp_path / "participant-b", pool_root=pool_root)

    store_a.write_fingerprint(track_id="mbid-shared", fingerprint=[7], duration_s=3.0)

    assert store_b.read_fingerprint("mbid-shared") == [7]


# #128 AC1: automated-playback mode is off by default; enabling it requires an
# explicit, separately-recorded consent action distinct from #127's
# MUSIC_INTEL_BACKFILL_PLAYLIST_ENABLED env-var opt-in.
def test_automated_playback_consent_is_off_by_default(tmp_path):
    assert UserStore(root=tmp_path).has_automated_playback_consent("automated-playback") is False


def test_grant_automated_playback_consent_persists_it(tmp_path):
    store = UserStore(root=tmp_path)
    path = store.grant_automated_playback_consent(
        grantor="alice", granted_at="2026-01-01T00:00:00Z", scope="automated-playback"
    )

    assert path.exists()
    assert store.has_automated_playback_consent("automated-playback") is True
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["grantor"] == "alice"
    assert payload["timestamp"] == "2026-01-01T00:00:00Z"
    assert payload["scope"] == "automated-playback"


# #128 AC3: consent is revocable at any time.
def test_revoke_automated_playback_consent_removes_it(tmp_path):
    store = UserStore(root=tmp_path)
    store.grant_automated_playback_consent(
        grantor="alice", granted_at="2026-01-01T00:00:00Z", scope="automated-playback"
    )

    store.revoke_automated_playback_consent()

    assert store.has_automated_playback_consent("automated-playback") is False


def test_revoke_automated_playback_consent_is_a_noop_when_never_granted(tmp_path):
    store = UserStore(root=tmp_path)
    store.revoke_automated_playback_consent()  # must not raise
    assert store.has_automated_playback_consent("automated-playback") is False


# #165 AC3: the pre-#165 bare {"granted_at": ...} shape carries no grantor or
# scope -- silently treating it as valid consent would let an old file grant
# a broader authorization than anyone actually recorded, so it must be
# rejected with a clear message rather than read as if still valid.
def test_old_format_consent_file_is_rejected_with_clear_message(tmp_path):
    from music_intel_mcp.store import ConsentFormatError

    store = UserStore(root=tmp_path)
    store.automated_playback_consent_path.parent.mkdir(parents=True, exist_ok=True)
    store.automated_playback_consent_path.write_text(
        json.dumps({"granted_at": "2026-01-01T00:00:00Z"}), encoding="utf-8"
    )

    with pytest.raises(ConsentFormatError) as excinfo:
        store.has_automated_playback_consent("automated-playback")

    # "Clear" means actionable: the message names the stale file and the exact
    # re-grant command (the `automated-playback-consent` subcommand's
    # --grant/--grantor/--scope flags in cli.py), not just "old format" (#232).
    message = str(excinfo.value)
    assert str(store.automated_playback_consent_path) in message
    assert "`automated-playback-consent --grant --grantor ... --scope ...`" in message


def test_automated_playback_consent_is_independent_of_backfill_playlist_opt_in(
    tmp_path, monkeypatch
):
    # "distinct from S6's playlist opt-in" (#128 issue body) -- setting the
    # unrelated #127 env flag must not itself grant automated-playback consent.
    monkeypatch.setenv("MUSIC_INTEL_BACKFILL_PLAYLIST_ENABLED", "true")
    assert UserStore(root=tmp_path).has_automated_playback_consent("automated-playback") is False


# --- #140 AC5: resolve_key / has_audio_analysis alias-awareness --------- #
# Narrowed scope (decision ce94e03c-acf1-4533-99cf-2fbbca36b3c4): resolve_key
# is wired only into has_audio_analysis for this issue -- the replay queue
# selector and pool-history intersection are deferred.


def _write_alias_line(
    path, *, loser: str, winner: str, tier: str = "fingerprint+embedding"
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"loser": loser, "winner": winner, "tier": tier}) + "\n")


def test_resolve_key_returns_key_unchanged_when_no_alias():
    from music_intel_mcp.store import resolve_key

    assert resolve_key("spotify:solo", pool_aliases={}, root_aliases={}) == "spotify:solo"


def test_resolve_key_follows_root_alias_chain():
    from music_intel_mcp.store import resolve_key

    root_aliases = {"name:dup|artist": "spotify:dup"}
    resolved = resolve_key("name:dup|artist", pool_aliases={}, root_aliases=root_aliases)
    assert resolved == "spotify:dup"


def test_resolve_key_root_alias_takes_precedence_over_pool_alias():
    """#170 AC7 (decision 7a40049d): participant-root aliases must win over
    pool aliases at each hop -- inverted from the pre-#170 pool-first
    behavior this test used to assert."""
    from music_intel_mcp.store import resolve_key

    pool_aliases = {"name:dup|artist": "mbid:pool-winner"}
    root_aliases = {"name:dup|artist": "spotify:root-winner"}
    resolved = resolve_key("name:dup|artist", pool_aliases=pool_aliases, root_aliases=root_aliases)
    assert resolved == "spotify:root-winner"


def test_resolve_key_guards_against_cycles():
    from music_intel_mcp.store import resolve_key

    root_aliases = {"a": "b", "b": "a"}
    # Must terminate and return one of the chain's keys, not loop forever.
    assert resolve_key("a", pool_aliases={}, root_aliases=root_aliases) in {"a", "b"}


def test_resolve_key_cycle_guard_stops_at_first_revisit_not_just_max_chain():
    """A 3-key cycle discriminates the seen-set guard from bare max_chain
    exhaustion: stopping on the first revisited key lands on "c" here, while
    merely looping until max_chain runs out (parity of 64 hops mod 3) would
    land on "b" instead."""
    from music_intel_mcp.store import resolve_key

    root_aliases = {"a": "b", "b": "c", "c": "a"}
    assert resolve_key("a", pool_aliases={}, root_aliases=root_aliases) == "c"


def test_load_aliases_missing_file_is_empty(tmp_path):
    from music_intel_mcp.store import load_aliases

    assert load_aliases(tmp_path / "aliases.jsonl") == {}


def test_load_aliases_reads_loser_to_winner_map(tmp_path):
    from music_intel_mcp.store import load_aliases

    path = tmp_path / "aliases.jsonl"
    _write_alias_line(path, loser="name:dup|artist", winner="spotify:dup")

    assert load_aliases(path) == {"name:dup|artist": "spotify:dup"}


def test_has_audio_analysis_true_for_aliased_loser_key(tmp_path):
    """AC5: the loser side of a recorded alias counts as analysed even though
    only the winner key has an audio_analysis sidecar on disk."""
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(track_id="spotify:dup", embedding=[1.0, 0.0], tags={})
    _write_alias_line(store.aliases_path, loser="name:dup|artist", winner="spotify:dup")

    assert store.has_audio_analysis("name:dup|artist") is True


def test_has_audio_analysis_pool_alias_resolves_across_participants(tmp_path):
    pool_root = tmp_path / "pool"
    store = UserStore(root=tmp_path / "participant", pool_root=pool_root)
    store.write_audio_analysis(track_id="spotify:dup", embedding=[1.0, 0.0], tags={})
    _write_alias_line(store.pool_aliases_path, loser="name:dup|artist", winner="spotify:dup")

    assert store.has_audio_analysis("name:dup|artist") is True


def test_has_audio_analysis_false_when_alias_winner_never_analysed(tmp_path):
    store = UserStore(root=tmp_path)
    _write_alias_line(store.aliases_path, loser="name:dup|artist", winner="spotify:never-written")

    assert store.has_audio_analysis("name:dup|artist") is False


def test_has_audio_analysis_true_for_own_file_when_alias_winner_never_analysed(tmp_path):
    """#326 (grill S2): a live record keeps its name: key and gets a pool alias
    name: -> spotify:, whose winner replay may not have captured yet. The
    loser's own file must still count, or the same track is re-captured and
    re-inferred on every play."""
    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")
    store.write_audio_analysis(track_id="name:song\x1fartist", embedding=[1.0], tags={})
    _write_alias_line(store.pool_aliases_path, loser="name:song\x1fartist", winner="spotify:S")

    assert store.has_audio_analysis("name:song\x1fartist") is True


def test_append_analysis_alias_writes_pool_line_and_is_frozen(tmp_path):
    """#326: collector aliases live with the analyses (the pool when one is
    configured), and a loser already aliased is never re-aliased."""
    from music_intel_mcp.store import load_aliases

    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")

    assert store.append_analysis_alias("name:a\x1fb", "spotify:S1", tier="t") is True
    assert store.append_analysis_alias("name:a\x1fb", "spotify:S2", tier="t") is False

    assert load_aliases(tmp_path / "pool" / "aliases.jsonl") == {"name:a\x1fb": "spotify:S1"}
    assert not (tmp_path / "participant" / "aliases.jsonl").exists()


def test_append_analysis_alias_frozen_by_root_alias(tmp_path):
    """A loser the participant root already aliases (e.g. #178 crosswalk) is
    not given a competing pool alias."""
    store = UserStore(root=tmp_path / "participant", pool_root=tmp_path / "pool")
    _write_alias_line(store.aliases_path, loser="spotify:S", winner="mbid:M")

    assert store.append_analysis_alias("spotify:S", "isrc:I", tier="t") is False
    assert not (tmp_path / "pool" / "aliases.jsonl").exists()


def test_append_analysis_alias_without_pool_writes_root(tmp_path):
    from music_intel_mcp.store import load_aliases

    store = UserStore(root=tmp_path)

    assert store.append_analysis_alias("name:a\x1fb", "spotify:S", tier="t") is True
    assert load_aliases(tmp_path / "aliases.jsonl") == {"name:a\x1fb": "spotify:S"}
