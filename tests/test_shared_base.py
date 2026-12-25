"""The client of the shared base and the owner's commands, against the real
schema behind a stand-in for Supabase's REST endpoint."""

from __future__ import annotations

import json
import re

import httpx
import numpy as np
import pytest
import respx

from music_intel_mcp import cli
from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.shared_base import (
    CODE_ALPHABET,
    CODE_LENGTH,
    CodeNotAccepted,
    SentLedger,
    SharedBaseUnavailable,
    Verdict,
    WireRecord,
    analysis_items,
    decode_embedding,
    decode_fingerprint,
    encode_embedding,
    send_pending,
    wire_record,
)
from music_intel_mcp.shared_base_owner import code_hash
from music_intel_mcp.store import CaptureWindow, UserStore

from ._shared_base_server import KEY, URL, capture, client


def items(store: UserStore):
    return analysis_items(store.audio_analysis_dir, store.fingerprints_dir, tag="root")


def send(online, code, store, *, app_version="1.0", **options):
    ledger = SentLedger(store.root / "shared_base" / "sent.jsonl")
    return send_pending(client(code), ledger, items(store), app_version=app_version, **options)


# ------------------------------------------------------------- the record -- #


def test_only_the_listed_fields_leave_the_pc(online, tmp_path):
    """The local file also knows when the track played, from which app and how
    loud. The request must not."""
    store = UserStore(root=tmp_path)
    capture(store)
    _, code = online.invite()

    send(online, code, store)

    [request] = [r for r in online.requests if r.url.path.endswith("shared_contribute")]
    body = json.loads(request.content)
    assert set(body) == {"p_code", "p_app_version", "p_records"}
    [sent] = body["p_records"]
    assert set(sent) == {
        "track_key",
        "title",
        "artist",
        "embedding",
        "fingerprint",
        "model_version",
        "capture_source",
        "window_start_s",
        "window_len_s",
        "gain_mode",
    }
    text = request.content.decode()
    for private in ("2026-12-25", "Spotify.exe", "0.123", "genre---rock"):
        assert private not in text


def test_a_record_with_a_field_nobody_agreed_to_cannot_be_built():
    fields = {name: None for name in WireRecord.model_fields}
    with pytest.raises(ValueError, match="played_at"):
        WireRecord(**fields, played_at="2026-12-25")


def test_embedding_and_fingerprint_survive_the_wire(online, tmp_path):
    store = UserStore(root=tmp_path)
    vector = np.random.default_rng(5).normal(scale=3.0, size=1280)
    capture(store, embedding=vector)
    _, code = online.invite()
    send(online, code, store)

    [row] = online.rows()
    got = decode_embedding(row["embedding"])
    cosine = got @ vector / np.linalg.norm(got) / np.linalg.norm(vector)
    assert 1 - cosine < 1e-6  # float16 costs nothing next to the distance between tracks
    assert decode_fingerprint(row["fingerprint"]) == [1, 2, 3]


@pytest.mark.parametrize(
    "vector", [np.zeros(1279), np.full(1280, np.nan), np.full(1280, 1e6)], ids=str
)
def test_an_embedding_the_base_would_refuse_is_an_error_here(vector):
    with pytest.raises(ValueError, match="embedding has"):
        encode_embedding(vector)


@pytest.mark.parametrize(
    "changes",
    [
        {"model_version": "an older space"},
        {"capture_source": None},  # before #313
        {"capture_source": "unknown", "gain_mode": None},  # a backfill that found nothing
        {"track_id": "name:\x1f"},  # a session without title and artist
        {"track_id": "name: \x1fartist"},
    ],
)
def test_a_file_the_base_has_no_use_for_is_not_sent(changes):
    payload = {
        "track_id": KEY,
        "embedding": [0.5] * 1280,
        "model_version": EMBEDDING_SPACE_VERSION,
        "capture_source": "live",
        "window_start_s": 0.0,
        "window_len_s": 120.0,
        "gain_mode": "window_rms",
    }
    assert wire_record(payload, fingerprint=None) is not None
    assert wire_record({**payload, **changes}, fingerprint=None) is None


# ------------------------------------------------------------- the outbox -- #


def test_a_track_is_sent_once_and_new_ones_later(online, tmp_path):
    store = UserStore(root=tmp_path)
    capture(store)
    _, code = online.invite()

    assert send(online, code, store).taken == 1
    assert send(online, code, store).taken == 0
    capture(store, "name:other\x1fartist", seed=1, title="Other")
    assert send(online, code, store).taken == 1

    assert sorted(row["title"] for row in online.rows()) == ["Other", "Song"]


def test_what_was_captured_offline_goes_out_later(online, tmp_path):
    store = UserStore(root=tmp_path)
    capture(store)
    _, code = online.invite()
    online.route.mock(side_effect=httpx.ConnectError(f"secret in the message: {code}"))

    with pytest.raises(SharedBaseUnavailable, match="^ConnectError$"):
        send(online, code, store)

    online.route.mock(side_effect=online.answer)
    assert send(online, code, store).taken == 1


def test_a_lost_answer_does_not_make_a_second_row(online, tmp_path):
    store = UserStore(root=tmp_path)
    capture(store)
    _, code = online.invite()

    def arrives_but_the_answer_does_not(request):
        online.answer(request)
        raise httpx.ReadTimeout("no answer")

    online.route.mock(side_effect=arrives_but_the_answer_does_not)
    with pytest.raises(SharedBaseUnavailable):
        send(online, code, store)
    online.route.mock(side_effect=online.answer)

    assert send(online, code, store).taken == 1
    assert len(online.rows()) == 1


@pytest.mark.parametrize("status", [500, 503, 540])
def test_a_server_that_is_down_or_paused_is_not_an_answer(online, tmp_path, status):
    store = UserStore(root=tmp_path)
    capture(store)
    _, code = online.invite()
    online.route.mock(return_value=httpx.Response(status, text="<html>paused</html>"))
    with pytest.raises(SharedBaseUnavailable, match=str(status)):
        send(online, code, store)
    assert not (tmp_path / "shared_base" / "sent.jsonl").exists()


def test_a_revoked_code_is_told_apart_from_a_server_error(online, tmp_path):
    store = UserStore(root=tmp_path)
    capture(store)
    friend, code = online.invite()
    online.call("shared_revoke", p_code=online.owner, p_contributor=friend, p_delete_rows=False)
    with pytest.raises(CodeNotAccepted):
        send(online, code, store)
    assert client(code).hello().active is False


def test_a_quota_stops_the_pass_and_loses_nothing(online, tmp_path):
    store = UserStore(root=tmp_path)
    for i in range(5):
        capture(store, f"name:song {i}\x1fartist", seed=i, title=f"Song {i}")
    friend, code = online.invite()
    online.sql("update base.contributors set daily_quota = 3 where id = %s returning 1", friend)

    report = send(online, code, store, batch=2)
    assert (report.taken, report.waiting) == (3, "quota")

    online.sql("update base.contributors set used_on = used_on - 1 returning 1")
    report = send(online, code, store, batch=2)
    assert (report.taken, report.waiting) == (2, None)
    assert len(online.rows()) == 5


def test_a_pass_ends_at_the_first_later(tmp_path):
    store = UserStore(root=tmp_path)
    for i in range(3):
        capture(store, f"name:song {i}\x1fartist", seed=i)

    class Full:
        calls = 0

        def contribute(self, records, *, app_version):
            self.calls += 1
            return [Verdict("later", "full")] * len(records)

    base = Full()
    report = send_pending(
        base, SentLedger(tmp_path / "sent.jsonl"), items(store), app_version="1.0", batch=1
    )
    assert (base.calls, report.taken, report.waiting) == (1, 0, "full")


def test_a_refused_record_is_offered_again_by_the_next_version_only(tmp_path):
    store = UserStore(root=tmp_path)
    capture(store)

    class Refusing:
        offered = 0

        def contribute(self, records, *, app_version):
            self.offered += len(records)
            return [Verdict("refused", "bad_value")] * len(records)

    base, ledger = Refusing(), SentLedger(tmp_path / "sent.jsonl")
    for version, offered in [("1.0", 1), ("1.0", 1), ("1.1", 2)]:
        report = send_pending(base, ledger, items(store), app_version=version)
        assert base.offered == offered
    assert report.refused == {"bad_value": 1}


def test_a_half_written_file_waits_for_the_next_pass(online, tmp_path):
    store = UserStore(root=tmp_path)
    capture(store)
    path = next(store.audio_analysis_dir.glob("*.json"))
    whole = path.read_text(encoding="utf-8")
    _, code = online.invite()

    path.write_text("", encoding="utf-8")
    assert send(online, code, store).taken == 0
    path.write_text(whole, encoding="utf-8")
    assert send(online, code, store).taken == 1


def test_records_go_out_in_an_order_that_is_not_the_files_order(online, tmp_path):
    store = UserStore(root=tmp_path)
    for i in range(4):
        capture(store, f"name:song {i}\x1fartist", seed=i, title=f"Song {i}")
    _, code = online.invite()
    send(online, code, store, shuffle=lambda pending: pending.reverse())
    assert [row["title"] for row in online.rows()] == ["Song 3", "Song 2", "Song 1", "Song 0"]


def test_a_ledger_line_cut_off_by_a_crash_is_skipped(tmp_path):
    ledger = SentLedger(tmp_path / "sent.jsonl")
    store = UserStore(root=tmp_path)
    capture(store)

    class Taking:
        def contribute(self, records, *, app_version):
            return [Verdict("taken")] * len(records)

    send_pending(Taking(), ledger, items(store), app_version="1.0")
    with ledger.path.open("a", encoding="utf-8") as fh:
        fh.write('{"item": "root/cut')
    [entry] = ledger.entries()
    assert (entry.title, entry.artist, entry.status) == ("Song", "Artist", "taken")


# ------------------------------------------------------- the owner's side -- #


@pytest.fixture
def owner(online, monkeypatch):
    monkeypatch.setenv("MUSIC_INTEL_SHARED_URL", URL)
    monkeypatch.setenv("MUSIC_INTEL_SHARED_KEY", "publishable")
    monkeypatch.setenv("MUSIC_INTEL_SHARED_CODE", online.owner)
    return online


def test_an_invitation_is_a_file_with_the_code_in_its_name(owner, tmp_path, capsys):
    installer = tmp_path / "music-intel-setup.exe"
    installer.write_bytes(b"installer")
    root = tmp_path / "root"

    argv = ["shared-invite", "--data-dir", str(root), "--name", "Аня", "--installer"]
    assert cli.main([*argv, str(installer)]) == 0

    [copy] = tmp_path.glob("music-intel-setup_*.exe")
    assert copy.read_bytes() == b"installer"
    code = copy.stem.removeprefix("music-intel-setup_")
    assert client(code).hello().active is True
    # The name stays here, the base has only a number, and the code is not kept.
    invites = (root / "shared_base" / "invites.jsonl").read_text(encoding="utf-8")
    assert json.loads(invites) == {"id": 2, "name": "Аня", "code_hash": code_hash(code)}
    assert "Аня" not in "".join(r.content.decode() for r in owner.requests)

    assert cli.main(["shared-status", "--data-dir", str(root)]) == 0
    assert "2  Аня: 0 records still linked" in capsys.readouterr().out


def test_pushing_ones_own_pool_names_the_tracks_from_history(owner, tmp_path):
    """Pool records carry no title. A replay record of a track in the history
    gets it from there; the sources not asked for stay home."""
    from datetime import UTC, datetime

    from music_intel_mcp.models import ListenEvent, TrackRef

    root, pool = tmp_path / "root", tmp_path / "pool"
    store = UserStore(root=root, pool_root=pool)
    track = TrackRef(spotify_id="4uLU6hMCjMI75M1A2tKUQC", name="Song", artist="Artist")
    store.append_events(
        [ListenEvent(track=track, played_at=datetime(2026, 1, 1, tzinfo=UTC), source="test")]
    )
    replay = CaptureWindow("replay", window_start_s=0.0, window_len_s=120.0)
    capture(store, "spotify:4uLU6hMCjMI75M1A2tKUQC", window=replay)
    capture(store, "name:live one\x1fartist", seed=1)

    argv = ["--data-dir", str(root), "--pool-dir", str(pool)]
    assert cli.main(["shared-push", *argv, "--source", "replay"]) == 0

    [row] = owner.rows()
    assert (row["track_key"], row["title"], row["artist"], row["capture_source"]) == (
        "spotify:4uLU6hMCjMI75M1A2tKUQC",
        "Song",
        "Artist",
        "replay",
    )


def test_the_local_copy_follows_the_base_deletions_included(owner, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("music_intel_mcp.shared_base_owner._PULL_PAGE", 2)
    pool = tmp_path / "pool"
    argv = ["shared-pull", "--data-dir", str(tmp_path / "root"), "--pool-dir", str(pool)]
    _, code = owner.invite()
    friend = UserStore(root=tmp_path / "friend")
    for i in range(5):
        capture(friend, f"name:song {i}\x1fartist", seed=i, title=f"Song {i}")
    send(owner, code, friend)

    assert cli.main(argv) == 0
    assert "5 new, 0 deleted, 5 in" in capsys.readouterr().out
    client(code).forget()
    assert cli.main(argv) == 0
    assert "0 new, 5 deleted, 0 in" in capsys.readouterr().out
    # Beside the pool, never in it: analyze and the replay queue read only that.
    assert [p.name for p in pool.iterdir()] == ["shared_base.sqlite"]


def test_the_copy_holds_the_vectors_as_bytes(owner, tmp_path):
    import sqlite3

    vector = np.random.default_rng(3).normal(size=1280)
    capture(UserStore(root=tmp_path / "friend"), embedding=vector)
    _, code = owner.invite()
    send(owner, code, UserStore(root=tmp_path / "friend"))
    cli.main(["shared-pull", "--data-dir", str(tmp_path / "root")])

    db = sqlite3.connect(tmp_path / "root" / "shared_base.sqlite")
    [(title, blob)] = db.execute("select title, embedding from records").fetchall()
    db.close()
    assert title == "Song"
    assert np.allclose(np.frombuffer(blob, "<f2"), vector, atol=2e-3)


SECOND_URL = "https://second.example.test"


@pytest.fixture
def lost(owner, second_base, tmp_path, monkeypatch, capsys):
    """A base with two friends and three records, its copy, and then only a
    new empty project at another address."""
    root = str(tmp_path / "root")
    codes = {}
    for name in ("stays", "left"):
        cli.main(["shared-invite", "--data-dir", root, "--name", name])
        codes[name] = capsys.readouterr().out.split()[-1]
    friend = UserStore(root=tmp_path / "friend")
    for i in range(3):
        capture(friend, f"name:song {i}\x1fartist", seed=i, title=f"Song {i}")
    send(owner, codes["stays"], friend, app_version="1.2")
    client(codes["left"]).forget()
    assert cli.main(["shared-pull", "--data-dir", root]) == 0

    monkeypatch.setenv("MUSIC_INTEL_SHARED_URL", SECOND_URL)
    monkeypatch.setenv("MUSIC_INTEL_SHARED_CODE", second_base.owner)
    second_base.codes, second_base.root = codes, root
    with respx.mock(assert_all_called=False) as router:
        router.post(url__startswith=SECOND_URL).mock(side_effect=second_base.answer)
        yield second_base


def test_a_lost_base_is_filled_again_from_the_copy(owner, lost, tmp_path, capsys):
    def content(base):
        return [{k: v for k, v in row.items() if k != "id"} for row in base.rows()]

    argv = ["--data-dir", lost.root]
    # The quota ends it halfway; the next day it goes on, not from the start.
    lost.sql("update base.contributors set daily_quota = 2 returning 1")
    assert cli.main(["shared-restore", *argv]) == 1
    assert "run again later: quota" in capsys.readouterr().out
    assert len(lost.rows()) == 2
    lost.sql("update base.contributors set used_on = used_on - 1 returning 1")
    assert cli.main(["shared-restore", *argv]) == 0

    assert content(lost) == content(owner)
    assert {row["app_version"] for row in lost.rows()} == {"1.2"}
    # The codes the friends have go on working, but not for the one who left.
    for name, active in [("stays", True), ("left", False)]:
        assert lost.call("shared_hello", p_code=lost.codes[name])["active"] is active
    assert cli.main(["shared-pull", *argv]) == 0
    assert "3 new, 0 deleted, 3 in" in capsys.readouterr().out
    assert (tmp_path / "root" / "shared_base-before-restore.sqlite").exists()


def test_a_copy_is_not_overwritten_with_another_base(lost, tmp_path, capsys):
    before = (tmp_path / "root" / "shared_base.sqlite").read_bytes()
    assert cli.main(["shared-pull", "--data-dir", lost.root]) == 2
    assert "see shared-restore" in capsys.readouterr().out
    assert (tmp_path / "root" / "shared_base.sqlite").read_bytes() == before


def test_a_living_base_is_not_restored_into_itself(owner, tmp_path, capsys):
    argv = ["--data-dir", str(tmp_path / "root")]
    assert cli.main(["shared-restore", *argv]) == 2
    assert "no copy" in capsys.readouterr().out
    cli.main(["shared-pull", *argv])
    assert cli.main(["shared-restore", *argv]) == 2
    assert "same base" in capsys.readouterr().out


def test_the_owners_code_is_made_here_and_only_its_hash_leaves(
    owner, tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("MUSIC_INTEL_SHARED_CODE")
    argv = ["--data-dir", str(tmp_path)]
    assert cli.main(["shared-owner-code", *argv]) == 0
    printed = capsys.readouterr().out
    code = (tmp_path / "shared_base" / "owner-code.txt").read_text(encoding="utf-8")
    assert re.fullmatch(f"[{CODE_ALPHABET}]{{{CODE_LENGTH}}}", code)
    assert code not in printed

    assert cli.main(["shared-status", *argv]) == 2  # the base has not heard of it
    owner.sql(printed.splitlines()[1].rstrip(";") + " returning 1")
    assert cli.main(["shared-status", *argv]) == 0
    # Asking again gives the same code, not a second one that locks him out.
    capsys.readouterr()
    cli.main(["shared-owner-code", *argv])
    assert capsys.readouterr().out == printed


def test_commands_say_what_is_not_set_up(monkeypatch, tmp_path, capsys):
    for name in ("URL", "KEY", "CODE"):
        monkeypatch.delenv(f"MUSIC_INTEL_SHARED_{name}", raising=False)
    assert cli.main(["shared-status", "--data-dir", str(tmp_path)]) == 2
    assert capsys.readouterr().out == (
        "error: shared base: not set: "
        "MUSIC_INTEL_SHARED_URL, MUSIC_INTEL_SHARED_KEY, "
        "MUSIC_INTEL_SHARED_CODE (or run shared-owner-code)\n"
    )
