"""CLI ``replay-capture-spotify`` (#281): the gates that run before anything
plays. The replay loop itself is covered with fakes in
``test_replay_spotify.py``; here the HTTP side is mocked with ``respx`` and
every test ends before a capture or a model would be built."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import respx

from music_intel_mcp.cli import main
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_queue import write_replay_queue_file
from music_intel_mcp.store import UserStore

_BEARER = "opaque-bearer-fixture"
_PLAY_URL = "https://api.spotify.com/v1/me/player/play"


def _write_token(data_dir: Path) -> None:
    (data_dir / "spotify_user_token.json").write_text(
        json.dumps(
            {
                "access_token": _BEARER,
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
