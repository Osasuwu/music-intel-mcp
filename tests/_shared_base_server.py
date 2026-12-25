"""A real Postgres with the shared embedding base in it (#265).

Its wheel ends at Python 3.12, which is what CI runs. On a newer Python the tests
that need the server are skipped.
"""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pytest
import respx

from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.shared_base import HttpSharedBase
from music_intel_mcp.shared_base_owner import code_hash, new_code
from music_intel_mcp.store import CaptureWindow, UserStore

SCHEMA = Path(__file__).resolve().parents[1] / "supabase" / "shared_base" / "schema.sql"
URL = "https://project.example.test"
KEY = "name:song\x1fartist"


@pytest.fixture(scope="session")
def shared_base_pg(tmp_path_factory):
    pgserver = pytest.importorskip("pgserver")
    server = pgserver.get_server(tmp_path_factory.mktemp("pg"))
    yield server
    server.cleanup()


class SharedBaseServer:
    """One freshly applied base."""

    def __init__(self, admin, owner: str) -> None:
        self.admin = admin
        self.owner = owner
        self.requests: list[httpx.Request] = []

    def call(self, function: str, **arguments):
        """As a stranger with the publishable key: role ``anon``, one function."""
        placeholders = ", ".join(f"{name} => %({name})s" for name in arguments)
        params = {
            name: json.dumps(value) if isinstance(value, list | dict) else value
            for name, value in arguments.items()
        }
        with self.admin.transaction():
            self.admin.execute("set local role anon")
            return self.admin.execute(
                f"select public.{function}({placeholders})", params
            ).fetchone()[0]

    def answer(self, request: httpx.Request) -> httpx.Response:
        """As Supabase's REST endpoint: ``POST /rest/v1/rpc/<function>``, the
        arguments as a JSON object, a Postgres error as its SQLSTATE."""
        import psycopg

        self.requests.append(request)
        prefix = "/rest/v1/rpc/"
        assert request.method == "POST" and request.url.path.startswith(prefix)
        assert request.headers["apikey"] == "publishable"
        try:
            result = self.call(request.url.path.removeprefix(prefix), **json.loads(request.content))
        except psycopg.Error as exc:
            status = 401 if exc.sqlstate == "42501" else 400
            return httpx.Response(status, json={"code": exc.sqlstate, "message": str(exc)})
        return httpx.Response(200, json=result)

    def invite(self) -> tuple[int, str]:
        code = new_code()
        return self.call("shared_invite", p_code=self.owner, p_new_code_hash=code_hash(code)), code

    def send(self, code: str, *records, app_version="1.0"):
        return self.call(
            "shared_contribute", p_code=code, p_app_version=app_version, p_records=list(records)
        )

    def rows(self) -> list[dict]:
        return self.call("shared_pull", p_code=self.owner, p_after=0, p_limit=200)

    def sql(self, query: str, *params):
        return self.admin.execute(query, params).fetchall()


@pytest.fixture
def shared_base(shared_base_pg, request):
    with _fresh_base(shared_base_pg, request.node.name) as base:
        yield base


@pytest.fixture
def second_base(shared_base_pg, request):
    """Another project, as after the first one is lost."""
    with _fresh_base(shared_base_pg, f"second_{request.node.name}") as base:
        yield base


@contextmanager
def _fresh_base(shared_base_pg, title: str):
    import psycopg

    name = re.sub(r"\W", "_", title.lower())[:50]
    uri = shared_base_pg.get_uri()
    with psycopg.connect(uri, autocommit=True) as root:
        root.execute(f'drop database if exists "{name}"')
        root.execute(f'create database "{name}"')
        for role in ("anon", "authenticated"):
            if not root.execute("select 1 from pg_roles where rolname = %s", (role,)).fetchone():
                root.execute(f"create role {role}")
    with psycopg.connect(uri, dbname=name, autocommit=True) as admin:
        # As in a Supabase project: public roles get execute on every new function.
        admin.execute(
            "alter default privileges in schema public grant execute on functions "
            "to anon, authenticated"
        )
        admin.execute(SCHEMA.read_text(encoding="utf-8"))
        owner = new_code()
        admin.execute(
            "insert into base.contributors (code_hash, role, daily_quota) "
            "values (%s, 'owner', 20000)",
            (code_hash(owner),),
        )
        yield SharedBaseServer(admin, owner)


@pytest.fixture
def online(shared_base):
    """The base behind HTTP; ``online.route`` can be made to fail."""
    with respx.mock(assert_all_called=False) as router:
        shared_base.route = router.post(url__startswith=URL).mock(side_effect=shared_base.answer)
        yield shared_base


def client(code: str) -> HttpSharedBase:
    return HttpSharedBase(url=URL, key="publishable", code=code)


def capture(store: UserStore, key: str = KEY, *, seed: int = 0, title="Song", **changes) -> None:
    """One analysed track, as the live path leaves it on disk."""
    store.write_fingerprint(track_id=key, fingerprint=[1, 2, 3], duration_s=120.0)
    store.write_audio_analysis(
        **{
            "track_id": key,
            "embedding": np.random.default_rng(seed).normal(size=1280),
            "tags": {"genre---rock": 0.5},
            "provenance": {
                "raw_title": title,
                "raw_artist": "Artist",
                "app_id": "Spotify.exe",
                "captured_at": "2026-12-25T10:00:00+00:00",
                "chromaprint_fingerprint": "AQAA",
            },
            "model_version": EMBEDDING_SPACE_VERSION,
            "input_rms": 0.123,
            "window": CaptureWindow("live", window_start_s=0.0, window_len_s=120.0),
            **changes,
        }
    )
