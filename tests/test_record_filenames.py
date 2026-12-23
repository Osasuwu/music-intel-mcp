"""One file per track key for analyses and fingerprints (#340).

The names used to replace every run of characters outside ``[A-Za-z0-9._-]``
with ``_``, so every ``name:`` key written fully in a non-Latin script became
``name_.json``: the second such track read as already analysed, its analysis was
never stored, and its fingerprint was the first track's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from music_intel_mcp.cli import main
from music_intel_mcp.record_filenames import migrate_record_filenames
from music_intel_mcp.store import RecordFileMismatchError, UserStore

KINO = "name:группа крови\x1fкино"
DDT = "name:что такое осень\x1fддт"
UTADA = "name:光\x1f宇多田ヒカル"

LEGACY_NAME = "name_.json"
"""What the old scheme made of each of the three keys above."""


@pytest.fixture(params=["root", "pool"])
def store(request, tmp_path) -> UserStore:
    """A store that writes to its root, and one that writes to the pool."""
    pool = tmp_path / "pool" if request.param == "pool" else None
    return UserStore(root=tmp_path / "root", pool_root=pool)


def _home(store: UserStore) -> Path:
    return store.pool_root if store.pool_root is not None else store.root


def _records(store: UserStore) -> dict[str, list[float]]:
    listed = store.list_audio_analyses() + store.list_pool_audio_analyses()
    records = {r.track_id: r.embedding for r in listed}
    assert len(records) == len(listed)  # no track listed twice
    return records


def _put(directory: Path, name: str, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _put_legacy(store: UserStore, track_id: str, *, name: str = LEGACY_NAME) -> tuple[Path, Path]:
    """One track's two files as the old code left them."""
    analysis = {"track_id": track_id, "embedding": [1.0], "tags": {}}
    fingerprint = {"track_id": track_id, "fingerprint": [1, 2], "duration_s": 9.0}
    return (
        _put(_home(store) / "audio_analysis", name, analysis),
        _put(_home(store) / "fingerprints", name, fingerprint),
    )


# --- distinct keys, distinct files ----------------------------------------- #


def test_distinct_keys_get_distinct_file_names_on_any_filesystem(tmp_path):
    """Compared case-folded, because Windows is: two Spotify ids that differ in
    case only are two tracks. Every name also fits the 255-byte limit, which a
    long title written in full would not."""
    long_title = "ж" * 300
    keys = [
        KINO,
        DDT,
        UTADA,
        "name:кино\x1fгруппа крови",
        "spotify:AbCdEfGhIj1234567890AB",
        "spotify:abcdefghij1234567890ab",
        "spotify_AbCdEfGhIj1234567890AB",
        f"name:{long_title}\x1fa",
        f"name:{long_title}\x1fb",
        f"name:{'x' * 300}\x1fa",
        f"name:{'x' * 300}\x1fb",
    ]
    store = UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")

    for path_for in (
        store.audio_analysis_path,
        store.pool_audio_analysis_path,
        store.fingerprint_path,
        store.pool_fingerprint_path,
    ):
        names = [path_for(key).name for key in keys]
        assert len({name.casefold() for name in names}) == len(keys)
        assert max(len(name.encode("utf-8")) for name in names) <= 255


def test_tracks_in_a_non_latin_script_each_keep_their_own_records(store):
    for n, key in enumerate((KINO, DDT, UTADA), start=1):
        assert not store.has_audio_analysis(key)
        store.write_audio_analysis(track_id=key, embedding=[n], tags={})
        store.write_fingerprint(track_id=key, fingerprint=[n], duration_s=1.0)

    assert _records(store) == {KINO: [1.0], DDT: [2.0], UTADA: [3.0]}
    assert [store.read_fingerprint(key) for key in (KINO, DDT, UTADA)] == [[1], [2], [3]]


# --- a file belongs to the track it names inside --------------------------- #


def test_a_file_under_the_old_name_answers_only_for_its_own_track(store):
    """Before the migration has run: the stored track keeps its record, and the
    tracks that only shared its file name are free to be analysed."""
    analysis, _ = _put_legacy(store, KINO)

    assert store.find_audio_analysis(KINO) == analysis
    assert store.read_fingerprint(KINO) == [1, 2]
    assert not store.has_audio_analysis(DDT)
    assert store.read_fingerprint(DDT) is None

    store.write_audio_analysis(track_id=DDT, embedding=[2.0], tags={})
    assert _records(store) == {KINO: [1.0], DDT: [2.0]}


def test_first_write_wins_over_a_record_under_the_old_name(store):
    analysis, fingerprint = _put_legacy(store, KINO)

    assert store.write_audio_analysis(track_id=KINO, embedding=[9.0], tags={}) == analysis
    assert store.write_fingerprint(track_id=KINO, fingerprint=[9], duration_s=1.0) == fingerprint

    assert _records(store) == {KINO: [1.0]}
    assert store.read_fingerprint(KINO) == [1, 2]


def test_a_file_that_names_another_track_is_neither_read_nor_kept_in_silence(store):
    """Only a hand-moved or damaged store gets here; the write must not be
    dropped the way a lost first-write-wins race is."""
    _put(_home(store) / "audio_analysis", store.audio_analysis_path(DDT).name, {"track_id": KINO})

    assert not store.has_audio_analysis(DDT)
    with pytest.raises(RecordFileMismatchError, match="holds another track"):
        store.write_audio_analysis(track_id=DDT, embedding=[2.0], tags={})


def test_a_record_another_process_is_still_writing_counts_as_taken(store):
    """The file is claimed first and filled after, so a second process can open
    it half-written. Its name alone says whose it is."""
    path = _home(store) / "audio_analysis" / store.audio_analysis_path(KINO).name
    path.parent.mkdir(parents=True)
    path.write_text('{"track_id": "name:', encoding="utf-8")

    assert store.has_audio_analysis(KINO)
    assert store.write_audio_analysis(track_id=KINO, embedding=[9.0], tags={}) == path


def test_a_damaged_file_under_the_old_name_answers_for_nobody(store):
    """The old name says nothing about whose file it is, so one that cannot be
    read must not make every track that shared it look analysed."""
    for directory in ("audio_analysis", "fingerprints"):
        _put(_home(store) / directory, LEGACY_NAME, {}).write_text('{"track', encoding="utf-8")

    assert not store.has_audio_analysis(KINO)
    assert store.read_fingerprint(KINO) is None


# --- migration -------------------------------------------------------------- #


def _journal_skip(store: UserStore, *track_ids: str, reason: str = "already analysed") -> None:
    store.root.mkdir(parents=True, exist_ok=True)
    with (store.root / "live_capture_journal.jsonl").open("a", encoding="utf-8") as fh:
        for track_id in track_ids:
            fh.write(json.dumps({"track_id": track_id, "outcome": "accepted", "reason": reason}))
            fh.write("\n")


def test_migration_renames_old_files_and_changes_nothing_inside(store):
    old = _put_legacy(store, KINO) + _put_legacy(store, "mbid:m-1", name="mbid_m-1.json")
    contents = sorted(p.read_bytes() for p in old)

    report = migrate_record_filenames(store)

    assert report.renamed == 4
    assert report.conflicts == []
    assert [p for p in old if p.exists()] == []
    home = _home(store)
    new = [
        home / directory / store.audio_analysis_path(key).name
        for directory in ("audio_analysis", "fingerprints")
        for key in (KINO, "mbid:m-1")
    ]
    assert sorted(p.read_bytes() for p in new) == contents
    assert store.find_audio_analysis(KINO) == new[0]
    assert store.read_fingerprint(KINO) == [1, 2]

    again = migrate_record_filenames(store)
    assert (again.renamed, again.conflicts) == (0, [])
    assert sorted(p.read_bytes() for p in new) == contents


def test_migration_covers_the_root_and_the_pool_of_one_store(tmp_path):
    root_only = UserStore(root=tmp_path / "root")
    pooled = UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")
    _put_legacy(root_only, KINO)
    _put_legacy(pooled, DDT)

    assert migrate_record_filenames(pooled).renamed == 4
    assert _records(pooled) == {KINO: [1.0], DDT: [1.0]}


def test_migration_leaves_a_file_whose_new_name_is_taken(store):
    """Only an old build writing beside a new one leaves two files for a track."""
    new_path = store.write_audio_analysis(track_id=KINO, embedding=[5.0], tags={})
    old_path, _ = _put_legacy(store, KINO)

    report = migrate_record_filenames(store)

    assert report.conflicts == [old_path]
    assert old_path.exists()
    assert json.loads(new_path.read_text(encoding="utf-8"))["embedding"] == [5.0]


def test_migration_reports_a_damaged_file_and_goes_on(store):
    """A process killed between claiming a file and filling it leaves one."""
    home = _home(store)
    damaged = _put(home / "audio_analysis", "name_a.json", {})
    damaged.write_text('{"track_id": "na', encoding="utf-8")
    _put_legacy(store, KINO)

    report = migrate_record_filenames(store)

    assert report.unreadable == [damaged]
    assert report.renamed == 2
    assert damaged.exists()


def test_migration_counts_the_captures_a_collision_skipped(store):
    """A skip counts when another track's old file had the name the check looked
    at, and the track's own analysis is missing or came later. Not counted: the
    stored track's own repeat play, a skip whose record was deleted since,
    another reason, a skip joined through an alias."""
    _put_legacy(store, KINO)
    _put_legacy(store, "mbid:m-1", name="mbid_m-1.json")
    aliased = "name:звезда по имени солнце\x1fкино"
    store.append_analysis_alias(aliased, "mbid:m-1", tier="test")
    _journal_skip(store, KINO, DDT, DDT, UTADA, "name:deleted\x1fsince", aliased)
    _journal_skip(store, UTADA, reason="rms below threshold")
    # Skipped for its own record, which was then deleted and made again.
    _journal_skip(store, "mbid:m-1")
    _journal_skip(store, "mbid:m-1", reason="analysed")

    report = migrate_record_filenames(store)
    assert (report.collision_skips, report.tracks_without_analysis) == (3, 2)

    # Analysed since, and skipped again for that: the old skips still count, the
    # new one does not.
    store.write_audio_analysis(track_id=DDT, embedding=[2.0], tags={})
    _journal_skip(store, DDT, reason="analysed")
    _journal_skip(store, DDT)
    later = migrate_record_filenames(store)
    assert (later.collision_skips, later.tracks_without_analysis) == (3, 1)


def test_migration_counts_a_skip_that_collided_on_the_alias_winner(store):
    """``has_audio_analysis`` checks the winner's file too, so the collision can
    sit there while the played key itself has a name of its own."""
    _put_legacy(store, KINO)
    store.append_analysis_alias("spotify:s-1", DDT, tier="test")
    _journal_skip(store, "spotify:s-1")

    assert migrate_record_filenames(store).collision_skips == 1


def test_cli_names_every_file_it_left_alone(tmp_path, capsys, monkeypatch):
    """One damaged file stops neither step: the bare key after it is migrated."""
    monkeypatch.delenv("MUSIC_INTEL_POOL_DIR", raising=False)
    store = UserStore(root=tmp_path)
    _put(store.audio_analysis_dir, "USRC17607839.json", {"track_id": "USRC17607839"})
    damaged = _put(store.audio_analysis_dir, "0.json", {})
    damaged.write_text("{", encoding="utf-8")
    store.write_fingerprint(track_id=KINO, fingerprint=[1], duration_s=1.0)
    _, doubled = _put_legacy(store, KINO)
    _journal_skip(store, DDT)
    with (tmp_path / "live_capture_journal.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"track_id": "na\n')

    assert main(["migrate-audio-analysis-keys", "--data-dir", str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert "migrated 1\n" in out
    assert f"not renamed: {damaged} (" in out
    assert f"not renamed: {doubled} (" in out
    assert "1 captures skipped" in out
    assert "1 journal lines could not be read" in out


def test_cli_migrates_bare_keys_and_old_names_in_one_run(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("MUSIC_INTEL_POOL_DIR", raising=False)
    store = UserStore(root=tmp_path)
    bare = "5b11f4ce-a62d-471e-81fc-a69a8278c7da"
    _put_legacy(store, bare, name=f"{bare}.json")
    _put_legacy(store, KINO)
    _journal_skip(store, DDT, UTADA, UTADA)

    assert main(["migrate-audio-analysis-keys", "--data-dir", str(tmp_path)]) == 0

    out = capsys.readouterr().out
    assert "migrated 1\n" in out
    assert "renamed 3 files\n" in out
    assert "3 captures skipped" in out
    assert "2 of their tracks still have no analysis" in out
    assert set(_records(store)) == {f"mbid:{bare}", KINO}
