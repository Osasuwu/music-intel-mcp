"""HTTP-mocked half of automated playback (#128) — :class:`SpotifyPlaybackClient`
against a mocked Spotify Web API Player Playback Control surface. Pacing/
revocation/traceability logic is covered separately in
``test_automated_playback.py`` (HTTP-free); this file exercises the
network-touching play/pause/duration calls, mirroring
``test_backfill_playlist_sync.py``'s conventions.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from music_intel_mcp.automated_playback import (
    SPOTIFY_PLAYER_DEVICES_URL,
    SPOTIFY_PLAYER_PAUSE_URL,
    SPOTIFY_PLAYER_PLAY_URL,
    SPOTIFY_PLAYER_URL,
    SPOTIFY_TRACKS_URL,
    DeviceNotFoundError,
    DeviceNotResolvedError,
    PlayAttempt,
    SpotifyPlaybackClient,
    SpotifyPlayRejected,
    TrackNotInMarketError,
    attempt_play,
)
from music_intel_mcp.models import TrackRef

_BEARER = "opaque-bearer-fixture"


def _client(device_id: str | None = "dev1") -> SpotifyPlaybackClient:
    return SpotifyPlaybackClient(access_token=lambda: _BEARER, device_id=device_id)


def test_play_calls_player_play_endpoint_with_track_uri():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        route = router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(204))
        client.play("spotify:AAA")

    assert route.calls[0].request.headers["Authorization"] == f"Bearer {_BEARER}"
    body = route.calls[0].request.content.decode()
    assert '"spotify:track:AAA"' in body


def test_play_raises_on_non_spotify_prefixed_track_id():
    """#158 AC3: a bare/non-prefixed id was never resolved to a Spotify id --
    ``play`` must raise rather than silently guessing a uri."""
    client = _client()
    with pytest.raises(ValueError):
        client.play("AAA")


# --- #159 AC1: device_id is mandatory, resolved by device name ------------ #


def test_play_raises_without_resolved_device_id():
    client = _client(device_id=None)

    with pytest.raises(DeviceNotResolvedError):
        client.play("AAA")


def test_play_includes_device_id_query_param():
    client = _client(device_id="dev1")
    with respx.mock(assert_all_called=True) as router:
        route = router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(204))
        client.play("spotify:AAA")

    assert route.calls[0].request.url.params["device_id"] == "dev1"


def test_resolve_device_id_finds_device_by_name():
    client = _client(device_id=None)
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_DEVICES_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "devices": [
                        {"id": "other-device", "name": "Phone"},
                        {"id": "dev-abc", "name": "replay-browser"},
                    ]
                },
            )
        )
        device_id = client.resolve_device_id("replay-browser")

    assert device_id == "dev-abc"

    with respx.mock(assert_all_called=True) as router:
        route = router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(204))
        client.play("spotify:AAA")

    assert route.calls[0].request.url.params["device_id"] == "dev-abc"


def test_resolve_device_id_raises_when_name_not_found():
    client = _client(device_id=None)
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_DEVICES_URL).mock(
            return_value=httpx.Response(200, json={"devices": [{"id": "x", "name": "Phone"}]})
        )
        with pytest.raises(DeviceNotFoundError):
            client.resolve_device_id("replay-browser")


# --- #159 AC3: 404/403 raise a typed rejection for retry orchestration ----- #


def test_play_raises_rejected_on_404():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(404))
        with pytest.raises(SpotifyPlayRejected) as excinfo:
            client.play("spotify:AAA")

    assert excinfo.value.status_code == 404


def test_play_raises_rejected_on_403():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(403))
        with pytest.raises(SpotifyPlayRejected) as excinfo:
            client.play("spotify:AAA")

    assert excinfo.value.status_code == 403


# --- #159 AC3: attempt_play orchestrates gate + bounded retry/re-queue ----- #


def _track(spotify_id: str) -> TrackRef:
    return TrackRef(name="Song", artist="Artist", spotify_id=spotify_id)


def test_attempt_play_returns_played_on_success():
    client = _client()
    retry_counts: dict[str, int] = {}
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": False})
        )
        router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(204))

        result = attempt_play(client, _track("AAA"), retry_counts=retry_counts)

    assert result == PlayAttempt(status="played", reason=None)


def test_attempt_play_defers_and_journals_when_account_busy():
    client = _client()
    retry_counts: dict[str, int] = {}
    journaled: list[tuple[TrackRef, str]] = []
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": True})
        )
        # No play route registered -- assert_all_called=True fails the test
        # if attempt_play calls play() while the account is busy.
        track = _track("AAA")
        result = attempt_play(
            client,
            track,
            retry_counts=retry_counts,
            journal=lambda t, r: journaled.append((t, r)),
        )

    assert result == PlayAttempt(status="deferred", reason="account_busy")
    assert journaled == [(track, "account_busy")]
    assert retry_counts == {}


def test_attempt_play_requeues_on_404_and_journals_reason_with_bounded_count():
    client = _client()
    retry_counts: dict[str, int] = {}
    journaled: list[tuple[TrackRef, str]] = []
    track = _track("AAA")
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": False})
        )
        router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(404))

        result = attempt_play(
            client,
            track,
            retry_counts=retry_counts,
            journal=lambda t, r: journaled.append((t, r)),
        )

    assert result == PlayAttempt(status="requeued", reason="http_404")
    assert journaled == [(track, "http_404")]
    assert retry_counts == {"AAA": 1}


def test_attempt_play_requeues_at_exactly_max_retries_boundary():
    client = _client()
    track = _track("AAA")
    retry_counts = {"AAA": 2}
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": False})
        )
        router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(404))

        result = attempt_play(client, track, retry_counts=retry_counts, max_retries=3)

    assert result == PlayAttempt(status="requeued", reason="http_404")
    assert retry_counts == {"AAA": 3}


def test_attempt_play_abandons_track_once_max_retries_exceeded():
    client = _client()
    track = _track("AAA")
    retry_counts = {"AAA": 3}
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": False})
        )
        router.put(SPOTIFY_PLAYER_PLAY_URL).mock(return_value=httpx.Response(403))

        result = attempt_play(client, track, retry_counts=retry_counts, max_retries=3)

    assert result == PlayAttempt(status="abandoned", reason="http_403")
    assert retry_counts == {"AAA": 4}


def test_attempt_play_skips_track_with_no_spotify_id_without_crashing():
    """A saved track with no usable Spotify id (e.g. Spotify returned
    ``id: null`` for a locally-added/unavailable saved track, per
    ``fetch_saved_track_refs``) must be skipped, not crash the run -- there
    is no id to retry with, so this is never retriable."""
    client = _client()
    retry_counts: dict[str, int] = {}
    journaled: list[tuple[TrackRef, str]] = []
    track = TrackRef(name="Song", artist="Artist", spotify_id=None)
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": False})
        )
        # No play route registered -- assert_all_called=True fails the test
        # if attempt_play calls play() with no resolvable id.

        result = attempt_play(
            client,
            track,
            retry_counts=retry_counts,
            journal=lambda t, r: journaled.append((t, r)),
        )

    assert result == PlayAttempt(status="skipped", reason="missing_spotify_id")
    assert journaled == [(track, "missing_spotify_id")]
    assert retry_counts == {}


# --- #159 AC2: account-state gate ------------------------------------------ #


def test_account_is_busy_true_when_a_device_is_playing():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": True, "device": {"id": "other"}})
        )
        assert client.account_is_busy() is True


def test_account_is_busy_false_when_quiet_account():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(return_value=httpx.Response(204))
        assert client.account_is_busy() is False


def test_account_is_busy_false_when_nothing_playing():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": False})
        )
        assert client.account_is_busy() is False


def test_own_device_still_playing_is_not_busy_when_ignored():
    """#281: the replay device's own previous track (a lagging or failed
    pause) must not block the next play on that same device."""
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": True, "device": {"id": "dev1"}})
        )
        assert client.account_is_busy(ignore_device_id="dev1") is False
        assert client.account_is_busy() is True


def test_another_device_playing_is_busy_even_with_an_ignored_device():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(
            return_value=httpx.Response(200, json={"is_playing": True, "device": {"id": "other"}})
        )
        assert client.account_is_busy(ignore_device_id="dev1") is True


def test_device_id_exposes_the_resolved_device():
    assert _client("dev1").device_id == "dev1"
    assert _client(None).device_id is None


def test_pause_calls_player_pause_endpoint():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        route = router.put(SPOTIFY_PLAYER_PAUSE_URL).mock(return_value=httpx.Response(204))
        client.pause()

    assert route.calls[0].request.headers["Authorization"] == f"Bearer {_BEARER}"


def test_pause_addressed_to_a_device_names_it_in_the_request():
    """#325: on a shared account an unaddressed pause stops the user's own
    device; replay addresses its pause to the replay device."""
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        route = router.put(SPOTIFY_PLAYER_PAUSE_URL).mock(return_value=httpx.Response(204))
        client.pause(device_id="dev-web")
        client.pause()

    assert route.calls[0].request.url.params["device_id"] == "dev-web"
    assert "device_id" not in route.calls[1].request.url.params


def test_playback_state_reads_device_and_both_uris_of_a_relinked_track():
    client = _client()
    body = {
        "is_playing": True,
        "device": {"id": "dev-web"},
        "item": {"uri": "spotify:track:BBB", "linked_from": {"uri": "spotify:track:AAA"}},
    }
    with respx.mock(assert_all_called=True) as router:
        route = router.get(SPOTIFY_PLAYER_URL).mock(return_value=httpx.Response(200, json=body))
        state = client.playback_state()

    assert route.calls[0].request.url.params["market"] == "from_token"
    assert state.is_playing is True
    assert state.device_id == "dev-web"
    assert state.track_uris == frozenset({"spotify:track:AAA", "spotify:track:BBB"})


def test_playback_state_of_a_quiet_account_plays_nothing_nowhere():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_URL).mock(return_value=httpx.Response(204))
        state = client.playback_state()

    assert (state.is_playing, state.device_id, state.track_uris) == (False, None, frozenset())


@pytest.mark.parametrize(
    ("answered", "twin"),
    [("BBB", "spotify:track:BBB"), ("AAA", None)],
    ids=["relinked", "not-relinked"],
)
def test_market_twin_uri_is_the_other_track_the_market_lookup_answers(answered, twin):
    # #353: asked in the token's market, /tracks/{id} answers with the track
    # Spotify would play, which is not always the one asked for.
    client = _client()
    body = {"id": answered, "uri": f"spotify:track:{answered}"}
    with respx.mock(assert_all_called=True) as router:
        route = router.get(f"{SPOTIFY_TRACKS_URL}/AAA").mock(
            return_value=httpx.Response(200, json=body)
        )
        found = client.market_twin_uri("spotify:AAA")

    assert route.calls[0].request.url.params["market"] == "from_token"
    assert found == twin


@pytest.mark.parametrize(("reason", "missing"), [("market", True), ("product", False)])
def test_only_a_market_restriction_means_the_track_is_not_in_the_market(reason, missing):
    # Bodies as the live API answered on 2026-12-30 for tracks it plays with a
    # 403. "product" is the account's plan: skipping on it would settle the
    # whole queue once a subscription lapses.
    client = _client()
    body = {"id": "AAA", "is_playable": False, "restrictions": {"reason": reason}}
    with respx.mock(assert_all_called=True) as router:
        router.get(f"{SPOTIFY_TRACKS_URL}/AAA").mock(return_value=httpx.Response(200, json=body))
        if missing:
            with pytest.raises(TrackNotInMarketError):
                client.market_twin_uri("spotify:AAA")
        else:
            assert client.market_twin_uri("spotify:AAA") is None


def test_track_duration_s_reads_duration_ms_from_tracks_endpoint():
    client = _client()
    with respx.mock(assert_all_called=True) as router:
        router.get(f"{SPOTIFY_TRACKS_URL}/AAA").mock(
            return_value=httpx.Response(200, json={"duration_ms": 210_000})
        )
        duration = client.track_duration_s("spotify:track:AAA")

    assert duration == 210.0


def test_resolve_device_id_refuses_a_name_two_devices_share():
    # #325: a daily browser with an open.spotify.com tab registers under the
    # same name as the replay browser's web player.
    from music_intel_mcp.automated_playback import AmbiguousDeviceError

    client = _client(device_id=None)
    with respx.mock(assert_all_called=True) as router:
        router.get(SPOTIFY_PLAYER_DEVICES_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "devices": [
                        {"id": "daily", "name": "Web Player (Chrome)"},
                        {"id": "replay", "name": "Web Player (Chrome)"},
                    ]
                },
            )
        )
        with pytest.raises(AmbiguousDeviceError, match="daily, replay"):
            client.resolve_device_id("Web Player (Chrome)")

    assert client.device_id is None
