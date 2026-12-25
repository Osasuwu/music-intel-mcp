"""CLI ``replay-capture-spotify`` (#281): the gates that run before anything
plays. The replay loop itself is covered with fakes in
``test_replay_spotify.py``; here the HTTP side is mocked with ``respx`` and
every test ends before a capture or a model would be built."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest
import respx

from music_intel_mcp.cli import main
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_presence import running_replay_browser
from music_intel_mcp.replay_queue import write_replay_queue_file
from music_intel_mcp.store import UserStore

_BEARER = "opaque-bearer-fixture"
_REPLAY_BEARER = "replay-bearer-fixture"
_PLAY_URL = "https://api.spotify.com/v1/me/player/play"


def _write_token(
    data_dir: Path, name: str = "spotify_user_token.json", bearer: str = _BEARER
) -> None:
    (data_dir / name).write_text(
        json.dumps(
            {
                "access_token": bearer,
                "refresh_token": "refresh-fixture",
                "expires_at": time.time() + 3600,
                "token_type": "Bearer",
            }
        ),
        encoding="utf-8",
    )


def _setup(tmp_path: Path, *, scope: str | None = "replay-capture") -> None:
    if scope is not None:
        UserStore(root=tmp_path).grant_automated_playback_consent(
            grantor="owner", granted_at="2026-12-04T00:00:00+00:00", scope=scope
        )
    _write_token(tmp_path)
    write_replay_queue_file(
        tmp_path / "replay_queue.jsonl", [TrackRef(spotify_id="abc", name="S", artist="A")]
    )


def _argv(tmp_path: Path) -> list[str]:
    return [
        "replay-capture-spotify",
        "--data-dir",
        str(tmp_path),
        "--account",
        "replay-bot",
        "--device-name",
        "Web Player (Chrome)",
    ]


def test_without_replay_capture_consent_nothing_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path, scope="automated-playback")  # the other scope does not count

    with respx.mock(assert_all_called=False) as router:
        me = router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main(_argv(tmp_path))

    assert rc == 1
    assert "replay-capture" in capsys.readouterr().out
    assert not me.called
    assert not play.called


def test_an_account_mismatch_stops_before_the_first_play(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)

    with respx.mock(assert_all_called=False) as router:
        me = router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "my-daily-account"})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main(_argv(tmp_path))

    assert rc == 4
    out = capsys.readouterr().out
    assert "my-daily-account" in out and "replay-bot" in out
    assert me.called
    assert not play.called
    assert not (tmp_path / "replay_journal.jsonl").exists()


def test_an_empty_queue_file_plays_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)
    write_replay_queue_file(tmp_path / "replay_queue.jsonl", [])

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main(_argv(tmp_path))

    assert rc == 0
    assert "nothing to replay" in capsys.readouterr().out
    assert not play.called


def test_chrome_web_player_is_the_device_looked_up_when_none_is_named(
    tmp_path, monkeypatch, capsys
):
    """#325: the device name defaults from the browser exe, so the account's
    device list is searched for Chrome's web player."""
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)
    argv = ["replay-capture-spotify", "--data-dir", str(tmp_path), "--account", "replay-bot"]

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        devices = router.get("https://api.spotify.com/v1/me/player/devices").mock(
            return_value=httpx.Response(200, json={"devices": [{"id": "d1", "name": "PC"}]})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main(argv)

    assert rc == 3
    assert "device 'Web Player (Chrome)' not found" in capsys.readouterr().out
    assert devices.called
    assert not play.called


def test_a_browser_without_a_known_device_name_needs_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)
    argv = [
        "replay-capture-spotify",
        "--data-dir",
        str(tmp_path),
        "--account",
        "replay-bot",
        "--browser-exe",
        "firefox.exe",
    ]

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        devices = router.get("https://api.spotify.com/v1/me/player/devices").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        rc = main(argv)

    assert rc == 2
    assert "pass --device-name" in capsys.readouterr().out
    assert not devices.called


def _run_to_the_replay(
    tmp_path,
    monkeypatch,
    extra: list[str],
    *,
    browser: tuple[str, ...] = ("--browser-pid", "4242"),
    rc: int = 0,
) -> dict:
    """Run the command up to the replay loop with every Windows and model
    piece faked; return the keyword arguments the driver, the guards and the
    capture got."""
    import music_intel_mcp.capture as capture_mod
    import music_intel_mcp.inference as inference_mod
    import music_intel_mcp.replay_control as control_mod
    import music_intel_mcp.replay_guards as guards_mod
    import music_intel_mcp.replay_spotify as spotify_mod

    seen: dict = {}

    def driver(client, **kw):
        seen["driver"] = kw
        return object()

    def guards(store, **kw):
        seen["guards"] = kw
        return object()

    def replay(**kw):
        seen["skipped_browser"] = running_replay_browser(tmp_path)
        return []

    monkeypatch.setattr(spotify_mod, "SpotifyReplayDriver", driver)
    monkeypatch.setattr(spotify_mod, "run_spotify_replay", replay)
    monkeypatch.setattr(guards_mod, "build_replay_guards", guards)
    monkeypatch.setattr(guards_mod, "WindowsToastNotifier", lambda: None)
    monkeypatch.setattr(
        capture_mod, "WasapiProcessLoopbackCapture", lambda **kw: seen.setdefault("capture", kw)
    )
    monkeypatch.setattr(inference_mod, "DiscogsEffnetOnnxModel", lambda: None)
    monkeypatch.setattr(inference_mod, "MtgJamendoClassifier", lambda: None)
    monkeypatch.setattr(control_mod, "WindowsKeepAwake", lambda: None)
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)

    with respx.mock(assert_all_called=False) as router:
        me = router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        router.get("https://api.spotify.com/v1/me/player/devices").mock(
            return_value=httpx.Response(
                200, json={"devices": [{"id": "d1", "name": "Web Player (Chrome)"}]}
            )
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        assert main([*_argv(tmp_path), *browser, *extra]) == rc

    assert not play.called
    seen["bearer"] = me.calls.last.request.headers["Authorization"]
    return seen


@pytest.mark.parametrize(
    ("flags", "yields", "bearer"),
    [
        ([], True, "Bearer opaque-bearer-fixture"),
        (["--dedicated-account"], False, "Bearer replay-bearer-fixture"),
    ],
)
def test_only_an_account_of_its_own_replays_beside_the_listener(
    tmp_path, monkeypatch, flags, yields, bearer
):
    # #361: both logins are on disk; the flag alone picks the account and
    # whether the listener's music pauses the replay.
    _write_token(tmp_path, "spotify_replay_token.json", _REPLAY_BEARER)

    seen = _run_to_the_replay(tmp_path, monkeypatch, flags)

    assert seen["guards"]["yield_to_listening"] is yields
    assert seen["bearer"] == bearer


@pytest.mark.parametrize(
    ("flags", "stem"),
    [
        ([], "chrome"),
        (["--browser-exe", "msedge.exe"], "msedge"),
        (["--browser-app-id", "Brave.UserData.P2"], "brave"),
    ],
)
def test_the_replay_names_its_browser_to_the_collector_before_it_plays(
    tmp_path, monkeypatch, flags, stem
):
    seen = _run_to_the_replay(tmp_path, monkeypatch, flags)

    assert seen["skipped_browser"] == stem


def test_a_second_replay_over_one_data_root_is_refused(tmp_path, monkeypatch, capsys):
    import music_intel_mcp.replay_presence as presence_mod

    monkeypatch.setattr(presence_mod, "running_replay_browser", lambda root: "chrome")

    seen = _run_to_the_replay(tmp_path, monkeypatch, [], rc=3)

    assert "skipped_browser" not in seen  # it never got to the replay loop
    assert "another replay already runs" in capsys.readouterr().out


def test_an_account_of_its_own_needs_its_own_login(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)  # only the owner's login is there

    with respx.mock(assert_all_called=False) as router:
        me = router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        rc = main([*_argv(tmp_path), "--dedicated-account"])

    assert rc == 2
    assert not me.called
    assert "spotify-login --replay" in capsys.readouterr().out


def test_the_quiet_resume_flag_reaches_the_account_and_the_guards(tmp_path, monkeypatch):
    # #325: how long the account must read quiet before the replay takes it
    # back is the operator's to set, for the account poll and the SMTC yield.
    seen = _run_to_the_replay(tmp_path, monkeypatch, ["--quiet-resume", "12"])

    assert seen["driver"]["quiet_resume_s"] == 12.0
    assert seen["guards"]["quiet_resume_s"] == 12.0


def test_the_quiet_resume_wait_defaults_to_30_s(tmp_path, monkeypatch):
    seen = _run_to_the_replay(tmp_path, monkeypatch, [])

    assert seen["driver"]["quiet_resume_s"] == 30.0
    assert seen["guards"]["quiet_resume_s"] == 30.0


def _fake_launcher(monkeypatch, tmp_path, *, browser=None, error=None) -> dict:
    """Stand in for the launcher's process side; record what the CLI asked."""
    import music_intel_mcp.replay_launcher as launcher_mod

    asked: dict = {}
    exe = tmp_path / "bin" / "chrome.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")

    def ensure(**kw):
        asked.update(kw)
        asked["device"] = kw["find_device"]()
        if error is not None:
            raise error
        return browser

    monkeypatch.setattr(launcher_mod, "resolve_browser_path", lambda exe_name: exe)
    monkeypatch.setattr(launcher_mod, "ensure_replay_browser", ensure)
    asked["exe"] = exe
    return asked


def test_launch_captures_the_replay_profiles_root_and_waits_as_long_as_asked(tmp_path, monkeypatch):
    # #325: --launch hands the launcher the browser, the default replay
    # profile and --device-wait, and the capture targets the pid it returns.
    from music_intel_mcp.replay_launcher import ReplayBrowser

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    asked = _fake_launcher(
        monkeypatch, tmp_path, browser=ReplayBrowser(pid=777, device_id="d1", launched=True)
    )

    seen = _run_to_the_replay(tmp_path, monkeypatch, ["--device-wait", "45"], browser=("--launch",))

    assert seen["capture"]["target_pid"] == 777
    assert asked["exe_path"] == asked["exe"]
    assert asked["profile_dir"] == tmp_path / "local" / "music-intel" / "replay-browser" / "chrome"
    assert asked["device_wait_s"] == 45.0
    assert asked["device"] == "d1"


def test_launch_uses_the_profile_the_operator_names(tmp_path, monkeypatch):
    from music_intel_mcp.replay_launcher import ReplayBrowser

    asked = _fake_launcher(
        monkeypatch, tmp_path, browser=ReplayBrowser(pid=777, device_id="d1", launched=False)
    )

    _run_to_the_replay(
        tmp_path,
        monkeypatch,
        ["--browser-profile", str(tmp_path / "prof")],
        browser=("--launch",),
    )

    assert asked["profile_dir"] == tmp_path / "prof"


def test_launch_that_cannot_find_the_browser_plays_nothing(tmp_path, monkeypatch, capsys):
    import music_intel_mcp.replay_launcher as launcher_mod

    monkeypatch.setattr(launcher_mod, "resolve_browser_path", lambda exe_name: None)
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main([*_argv(tmp_path), "--launch"])

    assert rc == 3
    assert not play.called
    assert "--browser-path" in capsys.readouterr().out


def test_launch_whose_web_player_never_appears_plays_nothing(tmp_path, monkeypatch, capsys):
    from music_intel_mcp.replay_launcher import ReplayBrowserError

    _fake_launcher(monkeypatch, tmp_path, error=ReplayBrowserError("no web player in 45s"))
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        router.get("https://api.spotify.com/v1/me/player/devices").mock(
            return_value=httpx.Response(200, json={"devices": []})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main([*_argv(tmp_path), "--launch"])

    assert rc == 3
    assert not play.called
    assert "no web player in 45s" in capsys.readouterr().out


def test_two_web_players_of_one_name_play_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        router.get("https://api.spotify.com/v1/me/player/devices").mock(
            return_value=httpx.Response(
                200,
                json={
                    "devices": [
                        {"id": "daily", "name": "Web Player (Chrome)"},
                        {"id": "d1", "name": "Web Player (Chrome)"},
                    ]
                },
            )
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main([*_argv(tmp_path), "--browser-pid", "4242"])

    assert rc == 3
    assert not play.called
    assert "daily, d1" in capsys.readouterr().out


def test_launch_refuses_a_browser_path_other_than_the_browser_exe(tmp_path, monkeypatch, capsys):
    # #325: the profile and the device name come from --browser-exe, so an
    # msedge.exe path under the chrome.exe default would wait for nothing.
    import music_intel_mcp.replay_launcher as launcher_mod

    asked: list = []
    monkeypatch.setattr(launcher_mod, "ensure_replay_browser", lambda **kw: asked.append(kw))
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    _setup(tmp_path)

    with respx.mock(assert_all_called=False) as router:
        router.get("https://api.spotify.com/v1/me").mock(
            return_value=httpx.Response(200, json={"id": "replay-bot"})
        )
        play = router.put(_PLAY_URL).mock(return_value=httpx.Response(204))
        rc = main([*_argv(tmp_path), "--launch", "--browser-path", str(tmp_path / "msedge.exe")])

    assert rc == 2
    assert asked == []
    assert not play.called
    assert "--browser-exe chrome.exe" in capsys.readouterr().out
