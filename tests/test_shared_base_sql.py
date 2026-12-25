"""The shared base itself: ``supabase/shared_base/schema.sql`` applied to a real
Postgres and called the way the REST API calls it, as the role ``anon``."""

from __future__ import annotations

import base64
import re

import numpy as np
import pytest

from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.shared_base import (
    CODE_ALPHABET,
    CODE_LENGTH,
    encode_embedding,
    encode_fingerprint,
)
from music_intel_mcp.shared_base_owner import code_hash, new_code

psycopg = pytest.importorskip("psycopg")


@pytest.fixture
def base(shared_base):
    return shared_base


TAKEN = {"status": "taken"}


def record(name="song", seed=0, **changes):
    vector = np.random.default_rng(seed).normal(size=1280)
    return {
        "track_key": f"name:{name}\x1fartist",
        "title": name,
        "artist": "Artist",
        "embedding": encode_embedding(vector),
        "fingerprint": encode_fingerprint([1, 2, 2**32 - 1]),
        "model_version": EMBEDDING_SPACE_VERSION,
        "capture_source": "live",
        "window_start_s": 0.0,
        "window_len_s": 120.0,
        "gain_mode": "window_rms",
        **changes,
    }


def refused(reason):
    return {"status": "refused", "reason": reason}


def test_a_record_comes_back_from_the_base_as_it_was_sent(base):
    _, code = base.invite()
    sent = record(title="Песня «Ёж»", window_start_s=None)

    assert base.send(code, sent) == [TAKEN]

    [row] = base.rows()
    assert {key: row[key] for key in sent} == sent
    # And nothing beside it but the row's number and the app's version.
    assert set(row) - set(sent) == {"id", "app_version"}


def test_the_owner_code_is_random_and_only_its_hash_is_kept(base):
    assert re.fullmatch(f"[{CODE_ALPHABET}]{{{CODE_LENGTH}}}", base.owner)
    assert base.sql("select code_hash, role from base.contributors") == [
        (code_hash(base.owner), "owner")
    ]


def test_nobody_reaches_the_tables_or_the_inner_functions(base):
    tables = [t for (t,) in base.sql("select tablename from pg_tables where schemaname = 'base'")]
    assert {"records", "links", "contributors"} <= set(tables)
    for role in ("anon", "authenticated"):
        for table in tables:
            with (
                pytest.raises(psycopg.errors.InsufficientPrivilege),
                base.admin.transaction(),
            ):
                base.admin.execute(f"set local role {role}")
                base.admin.execute(f"select * from base.{table}")
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            base.admin.transaction(),
        ):
            base.admin.execute(f"set local role {role}")
            base.admin.execute("select base.delete_linked(1)")


def test_every_public_function_refuses_a_code_it_does_not_know(base):
    friend, code = base.invite()
    calls = {
        "shared_contribute": {"p_app_version": "1", "p_records": []},
        "shared_forget": {},
        "shared_invite": {"p_new_code_hash": code_hash("x")},
        "shared_revoke": {"p_contributor": friend, "p_delete_rows": True},
        "shared_pull": {"p_after": 0, "p_limit": 1},
        "shared_deletions": {"p_after": 0},
        "shared_stats": {},
    }
    public = {
        name
        for (name,) in base.sql(
            "select p.proname from pg_proc p join pg_namespace n on n.oid = p.pronamespace "
            "where n.nspname = 'public'"
        )
    }
    assert public == {*calls, "shared_hello"}
    for name, arguments in calls.items():
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not allowed"):
            base.call(name, p_code=new_code(), **arguments)
    # The owner's calls refuse a friend's good code just the same.
    for name in calls.keys() - {"shared_contribute", "shared_forget"}:
        with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not allowed"):
            base.call(name, p_code=code, **calls[name])


def test_hello_tells_a_good_code_from_a_bad_one(base):
    _, code = base.invite()
    assert base.call("shared_hello", p_code=code) == {
        "active": True,
        "min_app_version": "0.0.0",
        "model_versions": [EMBEDDING_SPACE_VERSION],
    }
    assert base.call("shared_hello", p_code=new_code())["active"] is False


def test_sending_a_record_twice_keeps_one_row_and_says_the_same(base):
    """Also with no window start: a null never equals a null in a unique key,
    which is why the row is known by its content."""
    _, code = base.invite()
    live = record(window_start_s=None)

    assert base.send(code, live) == [TAKEN]
    assert base.send(code, live) == [TAKEN]

    assert len(base.rows()) == 1


def test_three_captures_of_a_track_are_kept_and_the_sender_never_learns_of_more(base):
    codes = [base.invite()[1] for _ in range(5)]

    answers = [base.send(code, record(seed=i)) for i, code in enumerate(codes)]

    assert answers == [[TAKEN]] * 5
    assert len(base.rows()) == 3
    # Another window of the same track is another question.
    assert base.send(codes[0], record(seed=9, window_len_s=60.0)) == [TAKEN]
    assert len(base.rows()) == 4


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"played_at": "2026-12-25"}, "unknown_field"),
        ({"track_key": "spotify:4uLU6hMCjMI75M1A2tKUQC"}, "not_allowed"),
        ({"capture_source": "replay"}, "not_allowed"),
        ({"embedding": None}, "bad_embedding"),
        (
            {"embedding": base64.b64encode(b"\x00\x7c" + b"\0" * 2558).decode()},  # +inf
            "bad_embedding",
        ),
        ({"embedding": base64.b64encode(b"\0" * 2558).decode()}, "bad_value"),
        ({"embedding": "not base64!"}, "bad_value"),
        ({"fingerprint": base64.b64encode(b"\0" * 8196).decode()}, "bad_value"),
        ({"title": "x" * 301}, "bad_value"),
        ({"window_len_s": -1}, "bad_value"),
        ({"window_len_s": "long"}, "bad_value"),
        ({"gain_mode": None}, "bad_value"),
    ],
)
def test_a_bad_record_is_refused_and_the_rest_of_the_batch_is_taken(base, changes, reason):
    _, code = base.invite()

    assert base.send(code, record("a"), record("b", **changes), record("c", seed=1)) == [
        TAKEN,
        refused(reason),
        TAKEN,
    ]
    assert [row["title"] for row in base.rows()] == ["a", "c"]


def test_the_owner_may_send_ids_and_other_sources(base):
    replay = record(track_key="spotify:4uLU6hMCjMI75M1A2tKUQC", capture_source="replay")
    assert base.send(base.owner, replay) == [TAKEN]
    assert [row["track_key"] for row in base.rows()] == ["spotify:4uLU6hMCjMI75M1A2tKUQC"]


def test_a_spent_quota_means_later_and_comes_back_the_next_day(base):
    friend, code = base.invite()
    base.sql("update base.contributors set daily_quota = 2 where id = %s returning 1", friend)
    later = {"status": "later", "reason": "quota"}

    # A repeat costs as much as a new record, or the quota would tell them apart.
    assert base.send(code, record("a"), record("a"), record("b")) == [TAKEN, TAKEN, later]
    assert base.send(code, record("b")) == [later]

    base.sql("update base.contributors set used_on = used_on - 1 returning 1")
    assert base.send(code, record("b")) == [TAKEN]


def test_a_full_base_and_an_unknown_model_mean_later(base):
    _, code = base.invite()
    base.sql("update base.settings set max_records = 1 returning 1")

    assert base.send(code, record(model_version="next-model")) == [
        {"status": "later", "reason": "model_version"}
    ]
    assert base.send(code, record("a"), record("b")) == [
        TAKEN,
        {"status": "later", "reason": "full"},
    ]


def test_too_many_records_in_one_call_are_an_error(base):
    _, code = base.invite()
    assert len(base.send(code, *[record(str(i), seed=i) for i in range(50)])) == 50
    with pytest.raises(psycopg.errors.InvalidParameterValue, match="at most 50"):
        base.send(code, *[record(str(i), seed=i) for i in range(51)])


def test_the_owner_cannot_delete_his_own_records_with_a_friends_call(base):
    base.send(base.owner, record("mine"))
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="not allowed"):
        base.call("shared_forget", p_code=base.owner)
    assert len(base.rows()) == 1


def test_forget_deletes_what_this_friend_sent_and_ends_the_code(base):
    _, leaving = base.invite()
    _, staying = base.invite()
    base.send(leaving, record("mine"), record("shared", seed=1))
    base.send(staying, record("theirs", seed=2))

    assert base.call("shared_forget", p_code=leaving) == 2

    assert [row["title"] for row in base.rows()] == ["theirs"]
    assert base.call("shared_hello", p_code=leaving)["active"] is False
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        base.send(leaving, record("more"))
    deletions = base.call("shared_deletions", p_code=base.owner, p_after=0)
    assert [d["record_id"] for d in deletions] == [1, 2]


def test_after_thirty_days_nobody_can_tell_who_sent_a_row(base):
    friend, code = base.invite()
    base.send(code, record("old"))
    [(days,)] = base.sql("select expires_on - current_date from base.links")
    assert days == 30
    base.sql("update base.links set expires_on = current_date - 1 returning 1")

    # Any call that writes or copies does the forgetting; no timer is needed.
    base.send(code, record("new", seed=1))

    assert base.sql("select contributor_id, record_id from base.links") == [(friend, 2)]
    assert base.call("shared_forget", p_code=code) == 1
    assert [row["title"] for row in base.rows()] == ["old"]


def test_the_owner_can_stop_a_friend_with_or_without_their_rows(base):
    first, first_code = base.invite()
    second, second_code = base.invite()
    base.send(first_code, record("a"))
    base.send(second_code, record("b", seed=1))
    revoke = {"p_code": base.owner}

    assert base.call("shared_revoke", **revoke, p_contributor=first, p_delete_rows=False) == 0
    assert base.call("shared_revoke", **revoke, p_contributor=second, p_delete_rows=True) == 1

    assert [row["title"] for row in base.rows()] == ["a"]
    for code in (first_code, second_code):
        assert base.call("shared_hello", p_code=code)["active"] is False
    # The owner cannot lock himself out.
    [(owner_id,)] = base.sql("select id from base.contributors where role = 'owner'")
    with pytest.raises(psycopg.errors.InvalidParameterValue, match="no such friend"):
        base.call("shared_revoke", **revoke, p_contributor=owner_id, p_delete_rows=False)


def test_stats_name_nobody(base):
    friend, code = base.invite()
    base.send(code, record())
    stats = base.call("shared_stats", p_code=base.owner)
    assert (stats["records"], stats["max_records"]) == (1, 45000)
    assert stats["contributors"][1] == {
        "id": friend,
        "role": "friend",
        "revoked": False,
        "linked_records": 1,
    }


def test_a_row_is_small_enough_for_the_free_plan(base):
    """A full base must stay below the plan's 500 MB, where Supabase turns a
    project read-only; ~40 MB of that is the server's own."""
    _, code = base.invite()
    rng = np.random.default_rng(1)
    count = 500
    for start in range(0, count, 50):
        base.send(
            code,
            *[
                record(
                    f"song number {i}",
                    seed=i,
                    fingerprint=encode_fingerprint(rng.integers(0, 2**32, 950).tolist()),
                )
                for i in range(start, start + 50)
            ],
        )
    [(size,)] = base.sql(
        "select sum(pg_total_relation_size(('base.' || tablename)::regclass))::bigint "
        "from pg_tables where schemaname = 'base'"
    )
    [(limit,)] = base.sql("select max_records from base.settings")
    assert size / count * limit < 460_000_000
