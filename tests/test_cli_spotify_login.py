"""CLI `spotify-login` entrypoint (#127 AC1/AC5) — completes the
authorization-code+PKCE grant so `SpotifyUserAuth`'s helpers (built for this
issue but previously wired to nothing outside tests) become reachable.
`_wait_for_oauth_callback` is the one piece of genuinely new logic (parse the
redirect querystring, enforce the PKCE `state` anti-CSRF check); it is tested
directly against a real loopback socket below, then the full command is
tested with it monkeypatched out.
"""

from __future__ import annotations

import json
import threading
import time
from urllib.request import urlopen

import httpx
import pytest
import respx

from music_intel_mcp import cli
from music_intel_mcp.cli import main

_ME_URL = "https://api.spotify.com/v1/me"


def test_wait_for_oauth_callback_returns_code():
    def _fire() -> None:
        time.sleep(0.2)
        urlopen("http://127.0.0.1:8765/callback?code=abc123&state=s1", timeout=5)

    threading.Thread(target=_fire, daemon=True).start()
    code = cli._wait_for_oauth_callback(port=8765, expected_state="s1", timeout=5)
    assert code == "abc123"


def test_wait_for_oauth_callback_rejects_state_mismatch():
    def _fire() -> None:
        time.sleep(0.2)
        urlopen("http://127.0.0.1:8766/callback?code=abc123&state=wrong", timeout=5)

    threading.Thread(target=_fire, daemon=True).start()
    try:
        cli._wait_for_oauth_callback(port=8766, expected_state="s1", timeout=5)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "state mismatch" in str(exc)


def test_wait_for_oauth_callback_times_out_cleanly():
    try:
        cli._wait_for_oauth_callback(port=8767, expected_state="s1", timeout=0.3)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "timed out" in str(exc)


def test_spotify_login_requires_client_id(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("SPOTIFY_CLIENT_ID", raising=False)
    rc = main(["spotify-login", "--data-dir", str(tmp_path)])
    assert rc == 2
    assert "SPOTIFY_CLIENT_ID" in capsys.readouterr().out


def test_spotify_login_completes_exchange(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    monkeypatch.setattr(cli, "_wait_for_oauth_callback", lambda **_kw: "auth-code-fixture")

    with respx.mock(assert_all_called=True) as router:
        token_route = router.post("https://accounts.spotify.com/api/token").mock(
            return_value=httpx.Response(
                200,
                json={
                    "access_token": "opaque-bearer-fixture",
                    "refresh_token": "refresh-fixture",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                },
            )
        )
        router.get(_ME_URL).mock(return_value=httpx.Response(200, json={"id": "owner"}))
        rc = main(["spotify-login", "--data-dir", str(tmp_path)])

    assert rc == 0
    assert "authorized" in capsys.readouterr().out
    assert token_route.called
    body = token_route.calls[0].request.content.decode()
    assert "code=auth-code-fixture" in body
    assert _saved(tmp_path) == {"spotify_user_token.json": "opaque-bearer-fixture"}


def _saved(root) -> dict[str, str]:
    return {p.name: json.loads(p.read_text())["access_token"] for p in root.iterdir()}


def _login(tmp_path, monkeypatch, *flags: str, me: dict[str, httpx.Response]) -> int:
    """Log in as the bearer ``new`` while ``old`` holds the other token file;
    ``me`` is Spotify's answer on ``GET /me`` per bearer."""
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")
    monkeypatch.setattr(cli, "_wait_for_oauth_callback", lambda **_kw: "auth-code-fixture")
    other = "spotify_user_token.json" if "--replay" in flags else "spotify_replay_token.json"
    token = {"refresh_token": "r", "token_type": "Bearer"}
    if "old" in me:
        (tmp_path / other).write_text(
            json.dumps({**token, "access_token": "old", "expires_at": time.time() + 3600})
        )

    with respx.mock(assert_all_called=False) as router:
        router.post("https://accounts.spotify.com/api/token").mock(
            return_value=httpx.Response(200, json={**token, "access_token": "new", "expires_in": 9})
        )
        router.get(_ME_URL).mock(
            side_effect=lambda request: me[request.headers["Authorization"].split()[1]]
        )
        return main(["spotify-login", "--data-dir", str(tmp_path), *flags])


def test_a_replay_login_leaves_the_owners_login_alone(tmp_path, monkeypatch, capsys):
    # #361: playlists stay on the owner's account.
    rc = _login(
        tmp_path,
        monkeypatch,
        "--replay",
        me={
            "old": httpx.Response(200, json={"id": "owner"}),
            "new": httpx.Response(200, json={"id": "replay-bot"}),
        },
    )

    assert rc == 0
    assert _saved(tmp_path) == {
        "spotify_user_token.json": "old",
        "spotify_replay_token.json": "new",
    }
    out = capsys.readouterr().out
    assert "--account replay-bot" in out
    assert "show_dialog=true" in out  # the page names the account it signs in


@pytest.mark.parametrize("flags", [("--replay",), ()])
def test_one_account_cannot_hold_both_logins(tmp_path, monkeypatch, capsys, flags):
    same = httpx.Response(200, json={"id": "owner"})

    rc = _login(tmp_path, monkeypatch, *flags, me={"old": same, "new": same})

    assert rc == 4
    assert list(_saved(tmp_path).values()) == ["old"]
    assert "nothing saved" in capsys.readouterr().out


@pytest.mark.parametrize(("status", "says"), [(403, "User Management"), (503, "account not read")])
def test_a_login_whose_account_spotify_does_not_name_replaces_nothing(
    tmp_path, monkeypatch, capsys, status, says
):
    # #361: the replay account's login, made without --replay, must not take
    # the place of the owner's.
    (tmp_path / "spotify_user_token.json").write_text(json.dumps({"access_token": "owners"}))

    rc = _login(tmp_path, monkeypatch, me={"new": httpx.Response(status)})

    assert rc == 4
    assert says in capsys.readouterr().out
    assert _saved(tmp_path) == {"spotify_user_token.json": "owners"}


def test_a_login_that_cannot_be_compared_with_the_other_says_so(tmp_path, monkeypatch, capsys):
    rc = _login(
        tmp_path,
        monkeypatch,
        "--replay",
        me={"old": httpx.Response(403), "new": httpx.Response(200, json={"id": "replay-bot"})},
    )

    assert rc == 0
    assert _saved(tmp_path)["spotify_replay_token.json"] == "new"
    assert "not compared with spotify_user_token.json" in capsys.readouterr().out


def test_spotify_login_surfaces_callback_error(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "client123")

    def _raise(**_kw):
        raise RuntimeError("OAuth state mismatch — possible CSRF, aborting")

    monkeypatch.setattr(cli, "_wait_for_oauth_callback", _raise)

    rc = main(["spotify-login", "--data-dir", str(tmp_path)])
    assert rc == 2
    assert "state mismatch" in capsys.readouterr().out
