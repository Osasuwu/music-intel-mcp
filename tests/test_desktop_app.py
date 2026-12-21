"""``music-intel-desktop`` --data-dir (#165 AC1): the tray app must open a
per-participant UserStore rooted at the flag's value instead of the
process-cwd default, so a phone-only participant's transient per-participant
root gets its own history/analyses/token/consent.
"""

from __future__ import annotations

import sys
import threading
import types
from datetime import UTC, datetime

import pytest

import music_intel_mcp.desktop_app as desktop_app
import music_intel_mcp.inference as inference
from music_intel_mcp.identity import MusicBrainzIsrcIndex
from music_intel_mcp.live_identity import (
    InMemoryAcoustIdSource,
    InMemorySpotifySearchSource,
    LiveIdentityResolver,
    SpotifyHistoryIndex,
    TitleArtistYoutubeIndex,
)
from music_intel_mcp.models import ListenEvent, TrackRef
from music_intel_mcp.store import UserStore


class _FakeIcon:
    """Stands in for ``pystray.Icon``: ``run()`` returns immediately instead
    of blocking on a real system-tray event loop."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def run(self) -> None:
        return


@pytest.fixture
def fake_tray(monkeypatch):
    """desktop_app.main() imports pystray and draws the icon with Pillow, both
    from the Windows-only `desktop` extra that CI's `dev` install leaves out.
    Installing pystray would not help on a Linux runner either: with no display
    its import raises Xlib's DisplayNameError (#229). The tests only need main()
    to reach the icon, so a fake module stands in for pystray and the icon
    image is stubbed."""
    fake_pystray = types.ModuleType("pystray")
    fake_pystray.Icon = _FakeIcon
    fake_pystray.Menu = lambda *items: items
    fake_pystray.MenuItem = lambda *args, **kwargs: (args, kwargs)
    monkeypatch.setitem(sys.modules, "pystray", fake_pystray)
    monkeypatch.setattr(desktop_app, "_build_icon_image", lambda color: None)


def test_data_dir_flag_threads_to_userstore_root(tmp_path, monkeypatch, fake_tray):
    captured: dict[str, UserStore] = {}

    def fake_run_loop(stop_event: threading.Event, status, store: UserStore) -> None:
        captured["store"] = store

    monkeypatch.setattr(desktop_app, "_run_loop", fake_run_loop)

    rc = desktop_app.main(["--data-dir", str(tmp_path)])

    assert rc == 0
    assert captured["store"].root == tmp_path


def test_no_data_dir_flag_defaults_to_resolve_data_root(monkeypatch, fake_tray):
    captured: dict[str, UserStore] = {}

    def fake_run_loop(stop_event: threading.Event, status, store: UserStore) -> None:
        captured["store"] = store

    monkeypatch.setattr(desktop_app, "_run_loop", fake_run_loop)
    monkeypatch.delenv("MUSIC_INTEL_DATA_DIR", raising=False)

    rc = desktop_app.main([])

    assert rc == 0
    assert captured["store"].root == UserStore().root


# --- #263: the desktop app resolves the analysis pool like the CLI --------- #


def test_pool_dir_flag_threads_to_userstore_pool_root(tmp_path, monkeypatch, fake_tray):
    captured: dict[str, UserStore] = {}

    def fake_run_loop(stop_event: threading.Event, status, store: UserStore) -> None:
        captured["store"] = store

    monkeypatch.setattr(desktop_app, "_run_loop", fake_run_loop)
    pool = tmp_path / "pool"

    rc = desktop_app.main(["--data-dir", str(tmp_path / "root"), "--pool-dir", str(pool)])

    assert rc == 0
    assert captured["store"].pool_root == pool


def test_participant_root_without_a_pool_is_refused(tmp_path, monkeypatch, fake_tray):
    captured: dict[str, UserStore] = {}

    def fake_run_loop(stop_event: threading.Event, status, store: UserStore) -> None:
        captured["store"] = store

    monkeypatch.setattr(desktop_app, "_run_loop", fake_run_loop)

    rc = desktop_app.main(["--data-dir", str(tmp_path / "data" / "participants" / "p1")])

    assert rc == 2
    assert captured == {}  # the collector loop never started


# --- a startup failure in the collector thread reaches the tray status ----- #


def _raise_missing_model(*_args, **_kwargs):
    raise inference.ModelFileNotFoundError("discogs-effnet model not found")


@pytest.mark.parametrize(
    ("target", "attr"),
    [
        (desktop_app, "_build_live_resolver"),
        (inference, "DiscogsEffnetOnnxModel"),
        (inference, "MtgJamendoClassifier"),
    ],
    ids=["resolver", "embedding-model", "classifier"],
)
def test_startup_failure_is_shown_in_tray_status(tmp_path, monkeypatch, target, attr):
    """Building the resolver or loading a model can fail (a missing model file
    did, for real). The collector thread must report it in the tray status, not
    die silently while the icon keeps showing."""
    monkeypatch.setattr(desktop_app, "_build_live_resolver", lambda store: object())
    monkeypatch.setattr(inference, "DiscogsEffnetOnnxModel", lambda: object())
    monkeypatch.setattr(inference, "MtgJamendoClassifier", lambda: object())
    monkeypatch.setattr(target, attr, _raise_missing_model)

    def capture_must_not_start(**_kwargs):
        raise AssertionError("capture loop started despite a failed startup")

    monkeypatch.setattr(desktop_app, "run_continuous_capture", capture_must_not_start)
    status = desktop_app._Status()

    desktop_app._run_loop(threading.Event(), status, UserStore(root=tmp_path))

    assert status.get() == "stopped: fatal error (discogs-effnet model not found)"


# --- #326: the tray reads dotenv, wires the own-history rung, names its rungs -- #


def test_main_loads_dotenv_before_opening_the_store(tmp_path, monkeypatch, fake_tray):
    """The tray never loaded the dotenv file the CLI loads, so every credential
    set there was invisible to it and only the name rung ran (#326 root cause).
    A data root set only in that file proves it is loaded before the store."""
    from dotenv import load_dotenv as real_load_dotenv

    monkeypatch.setattr(desktop_app, "load_dotenv", real_load_dotenv)
    monkeypatch.delenv("MUSIC_INTEL_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "from-dotenv"
    (tmp_path / ".env").write_text(f"MUSIC_INTEL_DATA_DIR={root.as_posix()}\n", encoding="utf-8")
    captured: dict[str, UserStore] = {}
    monkeypatch.setattr(
        desktop_app, "_run_loop", lambda stop, status, store: captured.update(store=store)
    )

    assert desktop_app.main([]) == 0
    assert captured["store"].root == root


def test_main_dotenv_never_overrides_the_host_environment(tmp_path, monkeypatch, fake_tray):
    """Host env wins over the dotenv file, as in ``cli.main``."""
    from dotenv import load_dotenv as real_load_dotenv

    monkeypatch.setattr(desktop_app, "load_dotenv", real_load_dotenv)
    monkeypatch.chdir(tmp_path)
    host_root = tmp_path / "from-host"
    monkeypatch.setenv("MUSIC_INTEL_DATA_DIR", str(host_root))
    (tmp_path / ".env").write_text(
        f"MUSIC_INTEL_DATA_DIR={(tmp_path / 'from-dotenv').as_posix()}\n", encoding="utf-8"
    )
    captured: dict[str, UserStore] = {}
    monkeypatch.setattr(
        desktop_app, "_run_loop", lambda stop, status, store: captured.update(store=store)
    )

    assert desktop_app.main([]) == 0
    assert captured["store"].root == host_root


def test_build_live_resolver_wires_the_own_history_rung(tmp_path, monkeypatch):
    for name in ("ACOUSTID_API_KEY", "SPOTIFY_CLIENT_ID", "SPOTIFY_CLIENT_SECRET"):
        monkeypatch.delenv(name, raising=False)
    store = UserStore(root=tmp_path)
    store.replace_history(
        [
            ListenEvent(
                track=TrackRef(name="Song", artist="Artist", spotify_id="S1"),
                played_at=datetime(2026, 1, 1, tzinfo=UTC),
                source="spotify_extended",
            )
        ]
    )

    resolver = desktop_app._build_live_resolver(store)

    identity = resolver.resolve(title="Song", artist="Artist", fingerprint=None, duration_s=None)
    assert (identity.level, identity.history_key) == ("history", "spotify:S1")


def test_rung_summary_names_each_rung_and_why_it_is_off(tmp_path, monkeypatch):
    # configured, but the file is not there: lookups would all miss
    monkeypatch.setenv("MUSICBRAINZ_ISRC_INDEX", str(tmp_path / "missing.tsv"))
    resolver = LiveIdentityResolver(
        history_index=SpotifyHistoryIndex.from_events([]),
        acoustid_source=InMemoryAcoustIdSource({}),
        spotify_search=InMemorySpotifySearchSource({}),
        isrc_index=MusicBrainzIsrcIndex(),
        youtube_history_index=TitleArtistYoutubeIndex({"k": "y1"}),
    )

    summary = desktop_app.rung_summary(resolver, fpcalc_on_path=False)

    assert summary == (
        "rungs on: spotify, youtube; off: history (no Spotify history), "
        "acoustid (fpcalc not on PATH), isrc→mbid (no MusicBrainz ISRC index)"
    )


def test_rung_summary_with_every_rung_available(tmp_path):
    index_file = tmp_path / "isrc_to_mbid.tsv"
    index_file.write_text("ISRC-1\tM-1\n", encoding="utf-8")
    events = [
        ListenEvent(
            track=TrackRef(name="Song", artist="Artist", spotify_id="S1"),
            played_at=datetime(2026, 1, 1, tzinfo=UTC),
            source="spotify_extended",
        )
    ]
    resolver = LiveIdentityResolver(
        history_index=SpotifyHistoryIndex.from_events(events),
        acoustid_source=InMemoryAcoustIdSource({}),
        spotify_search=InMemorySpotifySearchSource({}),
        isrc_index=MusicBrainzIsrcIndex(path=index_file),
        youtube_history_index=TitleArtistYoutubeIndex({"k": "y1"}),
    )

    summary = desktop_app.rung_summary(resolver, fpcalc_on_path=True)

    assert summary == "rungs on: history, acoustid, spotify, isrc→mbid, youtube"


def test_rung_summary_without_credentials(monkeypatch):
    monkeypatch.delenv("MUSICBRAINZ_ISRC_INDEX", raising=False)
    monkeypatch.delenv("MUSICBRAINZ_DUMP_DIR", raising=False)

    summary = desktop_app.rung_summary(LiveIdentityResolver(), fpcalc_on_path=True)

    assert summary == (
        "rungs on: none; off: history (no Spotify history), acoustid (no ACOUSTID_API_KEY), "
        "spotify (no Spotify credentials), isrc→mbid (no MusicBrainz ISRC index), "
        "youtube (no YouTube history)"
    )


def test_run_loop_shows_the_rung_summary_in_the_tray(tmp_path, monkeypatch):
    resolver = LiveIdentityResolver(acoustid_source=InMemoryAcoustIdSource({}))
    monkeypatch.setattr(desktop_app, "_build_live_resolver", lambda store: resolver)
    monkeypatch.setattr(inference, "DiscogsEffnetOnnxModel", lambda: object())
    monkeypatch.setattr(inference, "MtgJamendoClassifier", lambda: object())
    monkeypatch.setattr(desktop_app, "run_continuous_capture", lambda **_kwargs: None)
    monkeypatch.setattr(desktop_app.shutil, "which", lambda name: None)
    status = desktop_app._Status()

    desktop_app._run_loop(threading.Event(), status, UserStore(root=tmp_path))

    assert status.get_rungs() == desktop_app.rung_summary(resolver, fpcalc_on_path=False)
    assert "acoustid (fpcalc not on PATH)" in status.get_rungs()
