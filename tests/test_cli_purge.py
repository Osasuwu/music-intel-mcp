from datetime import UTC, datetime

import pytest

from music_intel_mcp.cli import main
from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.models import GeneratedFrom, ListenEvent, RootProfile, TrackRef
from music_intel_mcp.shared_store import LocalSharedStore
from music_intel_mcp.store import UserStore


def _write_profile(store: UserStore, *, timbre_coverage: float | None = 1.0) -> None:
    """A delivered profile. #263 made purge read its timbre coverage, so the
    default is a fully covered profile; ``None`` leaves the key unmeasured."""
    coverage = {} if timbre_coverage is None else {"timbre": timbre_coverage}
    store.write_profile(
        RootProfile(
            user_id=store.root.name,
            snapshot_id=f"{store.root.name}/2026-01-01T00:00:00Z",
            generated_from=GeneratedFrom(coverage_per_category=coverage),
        )
    )


# #165 AC2: purge <root> removes the participant root entirely.
def test_purge_removes_the_data_root(tmp_path):
    root = tmp_path / "participant"
    store = UserStore(root=root)
    _write_profile(store)

    rc = main(["purge", "--data-dir", str(root)])

    assert rc == 0
    assert not root.exists()


# #165 AC2: purge refuses to run while no RootProfile has been delivered for
# this root -- deleting an in-progress root before its one deliverable exists
# would silently destroy the only output the derive step produced.
def test_purge_refuses_without_delivered_profile(tmp_path, capsys):
    root = tmp_path / "participant"
    root.mkdir(parents=True)
    (root / "history.jsonl").write_text("", encoding="utf-8")  # in-progress, no profile yet

    rc = main(["purge", "--data-dir", str(root)])

    assert rc == 2
    assert root.exists()
    assert "force" in capsys.readouterr().out.lower()


# #165 AC2: --force bypasses the no-delivered-profile refusal.
def test_purge_force_bypasses_refusal_without_profile(tmp_path):
    root = tmp_path / "participant"
    root.mkdir(parents=True)
    (root / "history.jsonl").write_text("", encoding="utf-8")  # in-progress, no profile yet

    rc = main(["purge", "--data-dir", str(root), "--force"])

    assert rc == 0
    assert not root.exists()


# #165 AC2: purge never touches the pool or SharedStore -- they are sibling
# paths to the participant root, not nested under it, so a purge scoped to
# just the participant root structurally cannot reach them.
def test_purge_leaves_pool_and_shared_store_untouched(tmp_path):
    root = tmp_path / "participant"
    pool_root = tmp_path / "pool"
    store = UserStore(root=root, pool_root=pool_root)
    _write_profile(store)
    pool_root.mkdir(parents=True)
    (pool_root / "marker.txt").write_text("pool data", encoding="utf-8")

    shared_store_path = tmp_path / "shared_cache.jsonl"
    LocalSharedStore(path=shared_store_path)
    shared_store_path.write_text('{"track_id": "keep-me"}\n', encoding="utf-8")

    rc = main(["purge", "--data-dir", str(root)])

    assert rc == 0
    assert not root.exists()
    assert (pool_root / "marker.txt").read_text(encoding="utf-8") == "pool data"
    assert shared_store_path.read_text(encoding="utf-8") == '{"track_id": "keep-me"}\n'


# --------------------------------------------------------------------------- #
# #263 -- purge and the node-level analysis pool.
# --------------------------------------------------------------------------- #


def _participant(tmp_path):
    return tmp_path / "data" / "participants" / "p1"


# AC4: the analyses a participant's capture produced live in the pool, so
# deleting the participant root leaves them for every later participant.
def test_purge_of_a_participant_root_keeps_its_pooled_analyses(tmp_path):
    root, pool = _participant(tmp_path), tmp_path / "pool"
    store = UserStore(root=root, pool_root=pool)
    store.write_audio_analysis(track_id="youtube:yt1", embedding=[1.0, 2.0], tags={})
    _write_profile(store)

    rc = main(["purge", "--data-dir", str(root), "--pool-dir", str(pool)])

    assert rc == 0
    assert not root.exists()
    assert UserStore(root=tmp_path / "elsewhere", pool_root=pool).has_audio_analysis("youtube:yt1")


# AC6: a pool inside the root would be deleted with it. No flag overrides this.
@pytest.mark.parametrize("pool_name", ["", "pool"], ids=["pool-is-root", "pool-under-root"])
def test_purge_always_refuses_when_the_pool_is_inside_the_root(tmp_path, capsys, pool_name):
    root = tmp_path / "participant"
    pool = root / pool_name if pool_name else root
    _write_profile(UserStore(root=root))

    rc = main(
        [
            "purge",
            "--data-dir",
            str(root),
            "--pool-dir",
            str(pool),
            "--force",
            "--purge-capture-data",
            "--accept-low-coverage",
        ]
    )

    assert rc == 2
    assert root.exists()
    assert "pool" in capsys.readouterr().out.lower()


_ALL_OVERRIDES = ["--force", "--purge-capture-data", "--accept-low-coverage"]


# #269 L8: "pool inside root" is decided on resolved absolute paths. One side
# relative and the other absolute names the same nesting; compared as given,
# neither path is a parent of the other and the refusal would be missed.
@pytest.mark.parametrize(
    ("data_dir", "pool_dir"),
    [("ABS/participant", "participant/pool"), ("participant", "ABS/participant/pool")],
    ids=["relative-pool-dir", "relative-data-dir"],
)
def test_purge_refuses_a_pool_inside_the_root_given_mixed_relative_paths(
    tmp_path, capsys, monkeypatch, data_dir, pool_dir
):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "participant"
    _write_profile(UserStore(root=root))
    data_dir = data_dir.replace("ABS", str(tmp_path))
    pool_dir = pool_dir.replace("ABS", str(tmp_path))

    rc = main(["purge", "--data-dir", data_dir, "--pool-dir", pool_dir, *_ALL_OVERRIDES])

    assert rc == 2
    assert root.exists()
    assert "pool" in capsys.readouterr().out.lower()


# #269 L9: purge never falls back to MUSIC_INTEL_DATA_DIR or ./data, so the
# pool-inside-root refusal has no unresolved default root to miss: without
# --data-dir the command is refused before anything is deleted.
@pytest.mark.parametrize("env_root", [None, "node/p1"], ids=["default-data", "env-data-dir"])
def test_purge_without_data_dir_deletes_nothing(tmp_path, monkeypatch, env_root):
    monkeypatch.chdir(tmp_path)
    if env_root is None:
        monkeypatch.delenv("MUSIC_INTEL_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("MUSIC_INTEL_DATA_DIR", env_root)
    root = tmp_path / (env_root or "data")
    _write_profile(UserStore(root=root))

    with pytest.raises(SystemExit) as exc:
        main(["purge", "--pool-dir", str(tmp_path / "pool"), *_ALL_OVERRIDES])

    assert exc.value.code == 2
    assert root.exists()


# AC7: the artifacts the issue names -- analyses, fingerprints, the capture
# journals and the window-probe journals. Written here as the oracle, not
# read back from the production list.
CAPTURE_ARTIFACTS = [
    "audio_analysis/youtube_yt1.json",
    "fingerprints/youtube_yt1.json",
    "live_capture_journal.jsonl",
    "replay_journal.jsonl",
    "replay_ledger.jsonl",
    "stream_decode_journal.jsonl",
    "window_probe.jsonl",
    "stream_decode_window_probe.jsonl",
    "section_probe/offline/t1.npz",  # #312: the section probe's patch store
]


def _root_with(tmp_path, artifact: str):
    root = tmp_path / "participant"
    _write_profile(UserStore(root=root))
    path = root / artifact
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("artifact", CAPTURE_ARTIFACTS)
def test_purge_refuses_a_root_holding_capture_data(tmp_path, capsys, artifact):
    root = _root_with(tmp_path, artifact)

    rc = main(["purge", "--data-dir", str(root), "--force"])  # --force does not override

    assert rc == 2
    assert (root / artifact).exists()
    assert "--purge-capture-data" in capsys.readouterr().out


def test_empty_analysis_directories_are_not_capture_data(tmp_path):
    root = tmp_path / "participant"
    _write_profile(UserStore(root=root))
    (root / "audio_analysis").mkdir()
    (root / "fingerprints").mkdir()
    (root / "section_probe").mkdir()

    rc = main(["purge", "--data-dir", str(root)])

    assert rc == 0
    assert not root.exists()


@pytest.mark.parametrize("artifact", CAPTURE_ARTIFACTS)
def test_purge_capture_data_flag_allows_it(tmp_path, artifact):
    root = _root_with(tmp_path, artifact)

    rc = main(["purge", "--data-dir", str(root), "--purge-capture-data"])

    assert rc == 0
    assert not root.exists()


# AC8: below 80 % timbre coverage of valid plays the pilot's criterion is
# unmet; an unmeasured coverage is not a pass.
@pytest.mark.parametrize("coverage", [0.79, 0.0, None], ids=["0.79", "0.0", "unmeasured"])
def test_purge_refuses_below_the_timbre_coverage_floor(tmp_path, capsys, coverage):
    root = tmp_path / "participant"
    _write_profile(UserStore(root=root), timbre_coverage=coverage)

    rc = main(["purge", "--data-dir", str(root)])

    assert rc == 2
    assert root.exists()
    assert "--accept-low-coverage" in capsys.readouterr().out


def test_accept_low_coverage_flag_allows_it(tmp_path):
    root = tmp_path / "participant"
    _write_profile(UserStore(root=root), timbre_coverage=0.1)

    rc = main(["purge", "--data-dir", str(root), "--accept-low-coverage"])

    assert rc == 0
    assert not root.exists()


def test_purge_at_exactly_the_coverage_floor_runs(tmp_path):
    root = tmp_path / "participant"
    _write_profile(UserStore(root=root), timbre_coverage=0.8)

    rc = main(["purge", "--data-dir", str(root)])

    assert rc == 0


# --------------------------------------------------------------------------- #
# #264 -- analyze writes the timbre coverage where purge reads it.
# --------------------------------------------------------------------------- #


def _pooled_participant(tmp_path, *, analysed: int, played: int):
    """A participant root with ``played`` listened tracks, the first
    ``analysed`` of them analysed into the pool at the current version."""
    root, pool = _participant(tmp_path), tmp_path / "pool"
    store = UserStore(root=root, pool_root=pool)
    store.append_events(
        [
            ListenEvent(
                track=TrackRef(spotify_id=f"t{i}", name=f"t{i}", artist="a"),
                played_at=datetime(2026, 1, 1, tzinfo=UTC),
                source="test",
            )
            for i in range(played)
        ]
    )
    for i in range(analysed):
        store.write_audio_analysis(
            track_id=f"spotify:t{i}",
            embedding=[float(i), 0.0],
            tags={},
            model_version=EMBEDDING_SPACE_VERSION,
        )
    return root, pool


# AC4 end to end: a participant whose every played track is analysed in the
# pool is purged after analyze with no override flag -- the coverage analyze
# measured is the one purge reads.
def test_purge_after_analyze_runs_when_the_pool_covers_the_history(tmp_path):
    root, pool = _pooled_participant(tmp_path, analysed=3, played=3)
    assert main(["analyze", "--data-dir", str(root), "--pool-dir", str(pool)]) == 0

    rc = main(["purge", "--data-dir", str(root), "--pool-dir", str(pool)])

    assert rc == 0
    assert not root.exists()


def test_purge_after_analyze_refuses_when_the_pool_covers_too_little(tmp_path, capsys):
    root, pool = _pooled_participant(tmp_path, analysed=2, played=3)
    assert main(["analyze", "--data-dir", str(root), "--pool-dir", str(pool)]) == 0
    assert "timbre=0.67" in capsys.readouterr().out

    rc = main(["purge", "--data-dir", str(root), "--pool-dir", str(pool)])

    assert rc == 2
    assert root.exists()
