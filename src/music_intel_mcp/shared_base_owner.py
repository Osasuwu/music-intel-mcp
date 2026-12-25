"""The owner's side of the shared embedding base (#265): codes for friends, his
own records going in, and a local copy of the whole base.

``music-intel shared-invite | shared-push | shared-pull | shared-revoke |
shared-status``. All of them use the owner's code from the environment
(``MUSIC_INTEL_SHARED_CODE``); there is no other key to the base's content.

The local copy is one SQLite file of its own. It is the only backup, since the
free plan has none, and it is deliberately not a pool: ``analyze`` and the
replay queue do not read it, so what friends send cannot change the owner's
results or make his replay skip a track.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import shutil
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from . import __version__
from .shared_base import (
    SHARED_CODE_ENV,
    SHARED_KEY_ENV,
    SHARED_URL_ENV,
    CodeNotAccepted,
    HttpSharedBase,
    SentLedger,
    SharedBaseUnavailable,
    analysis_items,
    send_pending,
)
from .shared_store import canonical_track_id
from .store import UserStore, open_user_store

CODE_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"
CODE_LENGTH = 26  # 130 bits
INSTALLER_STEM = "music-intel-setup"
_PULL_PAGE = 200
_OWN_SOURCES = ("live", "replay", "stream_decode")

Call = Callable[..., Any]
"""``HttpSharedBase.call``: ``call(function, **arguments)``."""


def new_code() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def code_hash(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# The local copy
# --------------------------------------------------------------------------- #

_SCHEMA = """
create table if not exists records (
    id integer primary key, track_key text not null, title text, artist text,
    embedding blob not null, fingerprint blob, model_version text not null,
    capture_source text not null, window_start_s real, window_len_s real,
    gain_mode text not null, app_version text not null
);
create index if not exists records_track_key on records (track_key);
create table if not exists cursors (name text primary key, value integer not null);
"""
_COLUMNS = (
    "id",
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
    "app_version",
)


class SharedCopy:
    """The copy as a file. A cursor per stream (rows, deletions) moves in the
    same transaction as the rows it covers, so an interrupted pull goes on
    where it stopped."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def cursor(self, name: str) -> int:
        row = self._db.execute("select value from cursors where name = ?", (name,)).fetchone()
        return row[0] if row else 0

    def _advance(self, name: str, value: int) -> None:
        self._db.execute(
            "insert into cursors values (?, ?) on conflict (name) do update set value = ?",
            (name, value, value),
        )

    def add_rows(self, rows: list[dict[str, Any]]) -> None:
        def value(row: dict[str, Any], column: str) -> Any:
            raw = row[column]
            if column in ("embedding", "fingerprint") and raw is not None:
                return base64.b64decode(raw)
            return raw

        marks = ", ".join("?" for _ in _COLUMNS)
        with self._db:
            self._db.executemany(
                f"insert or replace into records ({', '.join(_COLUMNS)}) values ({marks})",
                [tuple(value(row, column) for column in _COLUMNS) for row in rows],
            )
            self._advance("records", rows[-1]["id"])

    def apply_deletions(self, deletions: list[dict[str, Any]]) -> None:
        with self._db:
            self._db.executemany(
                "delete from records where id = ?", [(d["record_id"],) for d in deletions]
            )
            self._advance("deletions", deletions[-1]["seq"])

    def count(self) -> int:
        return self._db.execute("select count(*) from records").fetchone()[0]


def pull(call: Call, copy: SharedCopy) -> tuple[int, int]:
    """Bring the copy up to date. Rows first, deletions after them: a row
    deleted while the pull runs is then deleted here too, not left behind."""
    added = 0
    while rows := call("shared_pull", p_after=copy.cursor("records"), p_limit=_PULL_PAGE):
        copy.add_rows(rows)
        added += len(rows)
    deleted = 0
    while deletions := call("shared_deletions", p_after=copy.cursor("deletions")):
        copy.apply_deletions(deletions)
        deleted += len(deletions)
    return added, deleted


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


class _NotConfigured(RuntimeError):
    pass


def _base_from_env() -> HttpSharedBase:
    missing = [
        name for name in (SHARED_URL_ENV, SHARED_KEY_ENV, SHARED_CODE_ENV) if not os.getenv(name)
    ]
    if missing:
        raise _NotConfigured("not set: " + ", ".join(missing))
    return HttpSharedBase(
        url=os.environ[SHARED_URL_ENV],
        key=os.environ[SHARED_KEY_ENV],
        code=os.environ[SHARED_CODE_ENV],
    )


def _guarded(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    def command(args: argparse.Namespace) -> int:
        try:
            return run(args)
        except (_NotConfigured, SharedBaseUnavailable, CodeNotAccepted) as exc:
            print(f"error: shared base: {exc}")
            return 2

    return command


def _invites_path(store: UserStore) -> Path:
    return store.root / "shared_base" / "invites.jsonl"


def _cmd_invite(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    installer = Path(args.installer) if args.installer else None
    if installer is not None and not installer.is_file():
        print(f"error: no installer at {installer}")
        return 2
    code = new_code()
    contributor = _base_from_env().call("shared_invite", p_new_code_hash=code_hash(code))
    # The only place that knows which friend an id is. The code itself is not
    # kept: a lost one is replaced, not looked up.
    path = _invites_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": contributor, "name": args.name}, ensure_ascii=False) + "\n")
    if installer is None:
        print(f"{args.name} is contributor {contributor}. Code, shown once: {code}")
        return 0
    copy = installer.with_name(f"{INSTALLER_STEM}_{code}.exe")
    shutil.copyfile(installer, copy)
    print(f"{args.name} is contributor {contributor}. File to hand over: {copy}")
    return 0


def _cmd_push(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    names = {
        canonical_track_id(event.track): (event.track.name, event.track.artist)
        for event in store.load_history()
    }
    sources = frozenset(args.source)
    places = [("root", store.audio_analysis_dir, store.fingerprints_dir)]
    if store.pool_audio_analysis_dir is not None and store.pool_fingerprints_dir is not None:
        places.append(("pool", store.pool_audio_analysis_dir, store.pool_fingerprints_dir))
    items = [
        item
        for tag, analyses, fingerprints in places
        for item in analysis_items(analyses, fingerprints, tag=tag, names=names, sources=sources)
    ]
    report = send_pending(
        _base_from_env(),
        SentLedger(store.root / "shared_base" / "sent.jsonl"),
        items,
        app_version=__version__,
    )
    print(f"sent {report.taken}")
    for reason, count in sorted(report.refused.items()):
        print(f"refused {count}: {reason}")
    if report.waiting is not None:
        print(f"stopped, run again later: {report.waiting}")
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    path = (store.pool_root or store.root) / "shared_base.sqlite"
    base = _base_from_env()
    with closing(SharedCopy(path)) as copy:
        added, deleted = pull(base.call, copy)
        print(f"{added} new, {deleted} deleted, {copy.count()} in {path}")
    return 0


def _cmd_revoke(args: argparse.Namespace) -> int:
    deleted = _base_from_env().call(
        "shared_revoke", p_contributor=args.contributor, p_delete_rows=args.delete_rows
    )
    print(f"contributor {args.contributor} can no longer send; {deleted} rows deleted")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    names = {}
    if _invites_path(store).exists():
        for line in _invites_path(store).read_text(encoding="utf-8").splitlines():
            invite = json.loads(line)
            names[invite["id"]] = invite["name"]
    stats = _base_from_env().call("shared_stats")
    print(f"{stats['records']} of {stats['max_records']} records, {stats['database_mb']} MB of 500")
    for entry in stats["contributors"]:
        who = "you" if entry["role"] == "owner" else names.get(entry["id"], "unknown name")
        state = ", revoked" if entry["revoked"] else ""
        print(f"  {entry['id']}  {who}: {entry['linked_records']} records still linked{state}")
    return 0


def register(sub: Any) -> None:
    """Add the ``shared-*`` commands to the ``music-intel`` parser."""

    def command(
        name: str, run: Callable[[argparse.Namespace], int], help_text: str
    ) -> argparse.ArgumentParser:
        parser = sub.add_parser(name, help=help_text)
        parser.set_defaults(func=_guarded(run))
        return parser

    def store_options(parser: argparse.ArgumentParser) -> None:
        # ``--pool-dir`` is added to every such command by cli._add_pool_dir.
        parser.add_argument("--data-dir", default=None, help="data root")

    invite = command("shared-invite", _cmd_invite, "make a friend's code for the shared base")
    store_options(invite)
    invite.add_argument("--name", required=True, help="who it is for; stays on this PC")
    invite.add_argument(
        "--installer", default=None, help="the built installer; a copy named with the code is made"
    )

    push = command("shared-push", _cmd_push, "send your own analyses to the shared base")
    store_options(push)
    push.add_argument(
        "--source",
        action="append",
        required=True,
        choices=_OWN_SOURCES,
        help="which captures to send; repeat for several",
    )

    pull_parser = command("shared-pull", _cmd_pull, "update the local copy of the shared base")
    store_options(pull_parser)

    revoke = command("shared-revoke", _cmd_revoke, "end a friend's code")
    revoke.add_argument("contributor", type=int, help="the id shared-status shows")
    revoke.add_argument(
        "--delete-rows", action="store_true", help="also delete their rows that are still linked"
    )

    status = command("shared-status", _cmd_status, "size of the shared base and who may send")
    store_options(status)
