"""The friend's app without its Windows parts (#265): when it may record, what
it says, and when it stops. The base is the real one of ``_shared_base_server``
where the answer matters."""

from __future__ import annotations

import json
import threading

import httpx
import pytest
import respx

from music_intel_mcp import friend_app, friend_window
from music_intel_mcp.friend_app import FriendCollector, FriendState, forget_and_leave
from music_intel_mcp.friend_window import FIELD_LINES, consent_sections, parse_code
from music_intel_mcp.resources import SharedBaseAddress
from music_intel_mcp.shared_base import SharedBaseUnavailable, WireRecord

from ._shared_base_server import URL, capture, client

CODE = "abcdefghijklmnopqrstuvwx23"


@pytest.fixture
def state(tmp_path):
    return FriendState(tmp_path / "home")


class NoBase:
    """Any call to it is a failure of the test."""

    def __getattr__(self, name):
        raise AssertionError(f"the base was asked: {name}")


def app(state, base=None, **parts):
    return FriendCollector(
        state=state,
        base=base or NoBase(),
        playback=parts.pop("playback", None),
        prepare=parts.pop("prepare", lambda: None),
        uniform=lambda low, high: low,
        **parts,
    )


# -- consent ---------------------------------------------------------------- #


def test_nothing_can_be_recorded_without_consent(state):
    with pytest.raises(RuntimeError, match="not agreed"):
        app(state)
    state.agree(CODE)
    app(state)


def test_a_changed_text_is_asked_about_again(state, monkeypatch):
    state.agree(CODE)
    assert state.agreed
    monkeypatch.setattr(friend_app, "CONSENT_VERSION", friend_window.CONSENT_VERSION + 1)
    assert not state.agreed
    assert state.code == CODE  # the code is not asked for twice


@pytest.mark.parametrize("content", ["", "{}", "[1]", "not json"])
def test_a_damaged_consent_file_is_no_consent(state, content):
    state.agree(CODE)
    (state.home / "consent.json").write_text(content, encoding="utf-8")
    assert not state.agreed


def test_the_text_names_every_field_that_leaves_the_pc():
    assert set(FIELD_LINES) == set(WireRecord.model_fields)
    shown = " ".join(line for _, lines in consent_sections("Пётр") for line in lines)
    assert all(line in shown for line in FIELD_LINES.values())
    assert "Пётр" in shown


@pytest.mark.parametrize(
    ("text", "code"),
    [
        (CODE, CODE),
        (f"  {CODE.upper()}\n", CODE),
        (CODE[:-1], None),
        (CODE[:-1] + "1", None),  # not in the alphabet
        ("", None),
    ],
)
def test_a_code_is_recognised_as_people_paste_it(text, code):
    assert parse_code(text) == code


# -- sending ---------------------------------------------------------------- #


def test_a_captured_track_reaches_the_base_and_the_list(state, online):
    _, code = online.invite()
    state.agree(code)
    collector = app(state, client(code))
    capture(collector._store, title="Song")

    delay = collector.send_once()

    assert [row["title"] for row in online.rows()] == ["Song"]
    assert delay == 2 * 3600
    collector._set_trouble(None)
    assert collector.status() == "Слушаю Spotify. Отправлено треков: 1"
    text = friend_app.write_sent_list(collector).read_text(encoding="utf-8-sig")
    assert "Song" in text
    assert all(line in text for line in FIELD_LINES.values())


def test_a_revoked_code_ends_the_recording_too(state, online):
    friend, code = online.invite()
    state.agree(code)
    collector = app(state, client(code))
    online.call("shared_revoke", p_code=online.owner, p_contributor=friend, p_delete_rows=False)

    collector.send_once()

    assert collector.ended
    assert not collector._active()
    assert collector.status() == "Код больше не действует"


def test_an_old_app_is_told_to_stop(state, online):
    _, code = online.invite()
    state.agree(code)
    collector = app(state, client(code))
    capture(collector._store)
    online.sql("update base.settings set min_app_version = '0.1.0' returning 1")

    collector.send_once()

    assert collector.status() == "Нужна новая версия программы"
    assert not collector._active()
    assert online.rows() == []


@pytest.mark.parametrize(
    ("older", "newer"), [("0.0.9", "0.0.10"), ("0.9.9", "1.0.0"), ("0.0.1", "0.0.2")]
)
def test_versions_are_compared_as_numbers(older, newer):
    assert friend_app._version(older) < friend_app._version(newer)


def test_an_unreachable_base_changes_nothing_and_is_tried_again_soon(state):
    state.agree(CODE)
    collector = app(state, client(CODE))
    with respx.mock:
        respx.post(url__startswith=URL).mock(side_effect=httpx.ConnectError("offline"))
        assert collector.send_once() == 1800
    assert collector._active()


# -- pause ------------------------------------------------------------------ #


def test_a_pause_stops_everything_and_survives_a_restart(state):
    state.agree(CODE)
    app(state).set_paused(True)

    collector = app(state)  # as after a reboot; NoBase fails on any call
    assert collector.status() == "На паузе"
    assert not collector._active()
    collector.send_once()

    collector.set_paused(False)
    assert collector._active()


# -- leaving ---------------------------------------------------------------- #


def test_forgetting_deletes_the_rows_and_takes_the_consent_back(state, online):
    _, code = online.invite()
    state.agree(code)
    collector = app(state, client(code))
    capture(collector._store)
    collector.send_once()

    assert collector.forget() == 1

    assert online.rows() == []
    assert not state.agreed and state.code is None
    assert not collector._active()


def test_a_failed_forgetting_can_be_repeated(state):
    state.agree(CODE)
    collector = app(state, client(CODE))
    with respx.mock:
        respx.post(url__startswith=URL).respond(503)
        with pytest.raises(SharedBaseUnavailable):
            collector.forget()
    assert state.agreed and state.code == CODE


@pytest.fixture
def installed(state, monkeypatch):
    address = SharedBaseAddress(url=URL, key="publishable", owner="Пётр")
    monkeypatch.setattr(friend_app, "app_home", lambda: state.home)
    monkeypatch.setattr(friend_app, "shared_base_address", lambda: address)
    return state


def test_the_uninstaller_can_forget(installed, online):
    assert forget_and_leave() == 0  # never agreed: nothing was sent
    _, code = online.invite()
    installed.agree(code)
    online.send(code)

    assert forget_and_leave() == 0

    assert online.call("shared_hello", p_code=code)["active"] is False
    assert forget_and_leave() == 0


def test_the_uninstaller_learns_that_the_base_did_not_answer(installed):
    installed.agree(CODE)
    with respx.mock:
        respx.post(url__startswith=URL).respond(503)
        assert forget_and_leave() == 1
    assert installed.code == CODE


# -- recording loop --------------------------------------------------------- #


def test_the_model_is_waited_for_and_a_lost_track_does_not_end_the_loop(state, monkeypatch):
    monkeypatch.setattr(friend_app, "POLL_S", 0.001)
    monkeypatch.setattr(friend_app, "_AFTER_ERROR_S", 0.001)
    state.agree(CODE)
    attempts = []

    def prepare():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("offline")
        return lambda pcm, rate: None

    polled = threading.Event()

    class Playback:
        calls = 0

        def playing(self):
            self.calls += 1
            if self.calls == 1:
                raise OSError("the media session is gone")
            if self.calls == 5:
                polled.set()
            return None

    collector = app(state, prepare=prepare, playback=Playback())
    collector._uniform = lambda low, high: 0.0
    loop = threading.Thread(target=collector.run_recording)
    loop.start()
    assert polled.wait(10)
    collector.stop()
    loop.join(10)
    assert not loop.is_alive()
    assert len(attempts) == 3


def test_the_consent_file_does_not_name_the_person(state):
    state.agree(CODE)
    note = json.loads((state.home / "consent.json").read_text(encoding="utf-8"))
    assert set(note) == {"version", "at"}
