"""#312 call sites: ``section-probe-offline`` must hand the real backends to
``run_offline_probe`` -- Spotify's duration asked for with the ``spotify:``
prefix ``track_duration_s`` strips, the stream decoder, the patch embedder --
and refuse a participant root before any token is read; ``section-probe-report``
must print the offline report from the root's journal."""

from __future__ import annotations

import json

import pytest

from music_intel_mcp.cli import main
from music_intel_mcp.section_probe_offline import offline_journal_path
from music_intel_mcp.store import UserStore


class _Auth:
    built = 0

    def __init__(self, client_id, token_path):
        type(self).built += 1

    def is_authorized(self):
        return True

    def access_token(self):
        return "token"


class _PlaybackClient:
    asked: list[str] = []

    def __init__(self, access_token):
        self.access_token = access_token

    def track_duration_s(self, uri):
        type(self).asked.append(uri)
        return 181.0


class _Search:
    pass


class _Decoder:
    pass


class _Embedder:
    pass


@pytest.fixture
def wired(monkeypatch):
    _Auth.built = 0
    _PlaybackClient.asked = []
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "app")
    monkeypatch.setattr("music_intel_mcp.spotify_user_auth.SpotifyUserAuth", _Auth)
    monkeypatch.setattr("music_intel_mcp.automated_playback.SpotifyPlaybackClient", _PlaybackClient)
    monkeypatch.setattr("music_intel_mcp.section_probe_offline.YtDlpYouTubeSearch", _Search)
    monkeypatch.setattr("music_intel_mcp.stream_decode.YtDlpStreamDecodeSource", _Decoder)
    monkeypatch.setattr("music_intel_mcp.inference.DiscogsEffnetOnnxModel", _Embedder)
    # CI need not have yt-dlp or ffmpeg; the preflight has its own test
    monkeypatch.setattr("music_intel_mcp.stream_decode.missing_stream_decode_tools", lambda: [])
    captured: dict = {}

    def fake_run(store, **kwargs):
        from music_intel_mcp.section_probe_offline import OfflineRunSummary

        captured["store"] = store
        captured.update(kwargs)
        captured["duration"] = kwargs["spotify_duration_s"]("4uLU6hMCjMI75M1A2tKUQC")
        return OfflineRunSummary(sampled=0, already_journaled=0, outcomes={})

    monkeypatch.setattr("music_intel_mcp.section_probe_offline.run_offline_probe", fake_run)
    return captured


def test_offline_command_wires_the_real_backends(tmp_path, wired):
    rc = main(
        [
            "section-probe-offline",
            "--data-dir",
            str(tmp_path),
            "--sample-size",
            "40",
            "--seed",
            "9",
        ]
    )

    assert rc == 0
    assert wired["store"].root == tmp_path
    assert (wired["sample_size"], wired["seed"]) == (40, 9)
    assert isinstance(wired["search"], _Search)
    assert isinstance(wired["decoder"], _Decoder)
    assert isinstance(wired["embedder"], _Embedder)
    assert _PlaybackClient.asked == ["spotify:4uLU6hMCjMI75M1A2tKUQC"]
    assert wired["duration"] == 181.0


def test_offline_command_refuses_a_participant_root_before_reading_a_token(
    tmp_path, wired, monkeypatch
):
    # with a pool configured the store opens, so only the command's own guard refuses
    monkeypatch.setenv("MUSIC_INTEL_POOL_DIR", str(tmp_path / "pool"))
    root = tmp_path / "participants" / "p1"
    root.mkdir(parents=True)

    rc = main(["section-probe-offline", "--data-dir", str(root)])

    assert rc == 2
    assert _Auth.built == 0
    assert "store" not in wired


def test_offline_command_stops_before_any_track_when_a_tool_is_missing(
    tmp_path, wired, monkeypatch, capsys
):
    monkeypatch.setattr(
        "music_intel_mcp.stream_decode.missing_stream_decode_tools", lambda: ["ffmpeg"]
    )

    rc = main(["section-probe-offline", "--data-dir", str(tmp_path)])

    assert rc == 2
    assert "section-probe-offline: missing ffmpeg -- " in capsys.readouterr().out
    assert _Auth.built == 0
    assert "store" not in wired


def test_report_command_prints_the_offline_report(tmp_path, capsys):
    journal = offline_journal_path(UserStore(root=tmp_path))
    journal.parent.mkdir(parents=True)
    lines = [
        {"track_id": "spotify:a", "outcome": "ok", "at": "t", "reason": None},
        {
            "track_id": "spotify:b",
            "outcome": "duration_rejected",
            "at": "t",
            "reason": "no result within 2.0 s of 200.0 s",
        },
    ]
    journal.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")

    rc = main(["section-probe-report", "--data-dir", str(tmp_path)])

    out = capsys.readouterr().out
    assert rc == 0
    assert "valid offline tracks: 1 -- no conclusion" in out
    assert "spotify:b -- duration_rejected -- no result within 2.0 s of 200.0 s" in out
