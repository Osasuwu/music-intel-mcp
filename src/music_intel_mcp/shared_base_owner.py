"""The owner's side of the shared embedding base (#265): codes for friends, his
own records going in, and a local copy of the whole base.

``music-intel shared-owner-code | shared-invite | shared-push | shared-pull | shared-restore |
shared-revoke | shared-status``. All of them use the owner's code, from the environment
(``MUSIC_INTEL_SHARED_CODE``) or from the file ``shared-owner-code`` left; there
is no other key to the base's content.

The local copy is one SQLite file of its own. It is the only backup, since the
free plan has none (``shared-restore`` puts it into a new project), and it is
deliberately not a pool: ``analyze`` and the
replay queue do not read it, so what friends send cannot change the owner's
results or make his replay skip a track.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import os
import secrets
import shutil
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from . import __version__
from .shared_base import (
    CODE_ALPHABET,
    CODE_LENGTH,
    SHARED_CODE_ENV,
    SHARED_KEY_ENV,
    SHARED_URL_ENV,
    CodeNotAccepted,
    HttpSharedBase,
    SentLedger,
    SharedBaseUnavailable,
    WireRecord,
    analysis_items,
    send_pending,
)
from .shared_store import canonical_track_id
from .store import UserStore, open_user_store

INSTALLER_STEM = "music-intel-setup"
_PULL_PAGE = 200
_RESTORE_BATCH = 20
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
create table if not exists origin (url text not null);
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


class OtherBase(RuntimeError):
    """The copy was made from another project. Row ids start again in a new
    one, so pulling into it would overwrite the old rows one by one."""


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

    def belongs_to(self, url: str) -> None:
        """Tie a new copy to its base, or check that this is the one."""
        origin = self.origin()
        if origin is None:
            with self._db:
                self._db.execute("insert into origin values (?)", (url,))
        elif origin != url:
            raise OtherBase(f"the copy is of {origin}, not of {url}; see shared-restore")

    def origin(self) -> str | None:
        row = self._db.execute("select url from origin").fetchone()
        return row[0] if row else None

    def wire_records(self, after: int) -> Iterator[tuple[int, str, WireRecord]]:
        """The rows past an id as they were sent: id, app version, record."""
        columns = [name for name in _COLUMNS if name not in ("id", "app_version")]
        for row_id, version, *values in self._db.execute(
            f"select id, app_version, {', '.join(columns)} from records where id > ? order by id",
            (after,),
        ):
            record = dict(zip(columns, values, strict=True))
            for name in ("embedding", "fingerprint"):
                if record[name] is not None:
                    record[name] = base64.b64encode(record[name]).decode("ascii")
            yield row_id, version, WireRecord(**record)

    def advance(self, name: str, value: int) -> None:
        with self._db:
            self._advance(name, value)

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


def _owner_code_path(store: UserStore) -> Path:
    return store.root / "shared_base" / "owner-code.txt"


def _base_from_env(store: UserStore) -> HttpSharedBase:
    code = os.getenv(SHARED_CODE_ENV)
    if not code and _owner_code_path(store).exists():
        code = _owner_code_path(store).read_text(encoding="utf-8").strip()
    missing = [name for name in (SHARED_URL_ENV, SHARED_KEY_ENV) if not os.getenv(name)]
    if not code:
        missing.append(f"{SHARED_CODE_ENV} (or run shared-owner-code)")
    if missing:
        raise _NotConfigured("not set: " + ", ".join(missing))
    return HttpSharedBase(
        url=os.environ[SHARED_URL_ENV],
        key=os.environ[SHARED_KEY_ENV],
        code=code,
    )


def _guarded(run: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    def command(args: argparse.Namespace) -> int:
        try:
            return run(args)
        except (_NotConfigured, OtherBase, SharedBaseUnavailable, CodeNotAccepted) as exc:
            print(f"error: shared base: {exc}")
            return 2

    return command


def _invites_path(store: UserStore) -> Path:
    return store.root / "shared_base" / "invites.jsonl"


def _cmd_owner_code(args: argparse.Namespace) -> int:
    """The code goes into a file and is not printed: whoever runs this may be
    an agent, whose transcript is kept. Its hash is no secret."""
    path = _owner_code_path(open_user_store(args.data_dir, args.pool_dir))
    if path.exists():
        code = path.read_text(encoding="utf-8").strip()
    else:
        code = new_code()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
    print(f"the code is in {path}; this line in the project's SQL editor lets it in:")
    print(
        "insert into base.contributors (code_hash, role, daily_quota) "
        f"values ('{code_hash(code)}', 'owner', 20000);"
    )
    return 0


def _read_invites(store: UserStore) -> list[dict[str, Any]]:
    path = _invites_path(store)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_invites(store: UserStore, invites: list[dict[str, Any]]) -> None:
    lines = [json.dumps(invite, ensure_ascii=False) + "\n" for invite in invites]
    path = _invites_path(store)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(lines), encoding="utf-8")
    tmp.replace(path)


def _note_ended_codes(store: UserStore, stats: dict[str, Any]) -> None:
    """A friend may have left on their own. A restored base must not let them in."""
    invites = _read_invites(store)
    ended = {entry["id"] for entry in stats["contributors"] if entry["revoked"]}
    news = [invite for invite in invites if invite["id"] in ended and not invite.get("revoked")]
    for invite in news:
        invite["revoked"] = True
    if news:
        _write_invites(store, invites)


def _cmd_invite(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    installer = Path(args.installer) if args.installer else None
    if installer is not None and not installer.is_file():
        print(f"error: no installer at {installer}")
        return 2
    code = new_code()
    hashed = code_hash(code)
    contributor = _base_from_env(store).call("shared_invite", p_new_code_hash=hashed)
    # The only place that knows which friend an id is. The code itself is not
    # kept: a lost one is replaced, not looked up. Its hash lets a new base
    # accept the codes the friends already have (shared-restore).
    path = _invites_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        invite = {"id": contributor, "name": args.name, "code_hash": hashed}
        fh.write(json.dumps(invite, ensure_ascii=False) + "\n")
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
        _base_from_env(store),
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


def _copy_path(store: UserStore) -> Path:
    return (store.pool_root or store.root) / "shared_base.sqlite"


def _cmd_pull(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    path = _copy_path(store)
    base = _base_from_env(store)
    with closing(SharedCopy(path)) as copy:
        copy.belongs_to(os.environ[SHARED_URL_ENV])
        added, deleted = pull(base.call, copy)
        _note_ended_codes(store, base.call("shared_stats"))
        print(f"{added} new, {deleted} deleted, {copy.count()} in {path}")
    return 0


def restore(base: HttpSharedBase, copy: SharedCopy, cursor: str) -> str | None:
    """Send the copy's rows to a new base. Returns why it stopped early, if it
    did. Goes on where it stopped: the base charges its daily quota for a
    repeated record too, so starting over would never get past the quota."""
    rows = copy.wire_records(copy.cursor(cursor))
    for version, group in itertools.groupby(rows, key=lambda row: row[1]):
        while chunk := list(itertools.islice(group, _RESTORE_BATCH)):
            verdicts = base.contribute([record for *_, record in chunk], app_version=version)
            for (row_id, *_), verdict in zip(chunk, verdicts, strict=True):
                if verdict.status == "later":
                    return verdict.reason
                if verdict.status == "refused":
                    print(f"row {row_id} refused: {verdict.reason}")
                copy.advance(cursor, row_id)
    return None


def _cmd_restore(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    path = _copy_path(store)
    if not path.exists():
        print(f"error: no copy at {path}")
        return 2
    base, url = _base_from_env(store), os.environ[SHARED_URL_ENV]
    with closing(SharedCopy(path)) as copy:
        if copy.origin() == url:
            print("error: this copy is of the same base, there is nothing to restore")
            return 2
        stopped = restore(base, copy, f"restored to {url}")
        count = copy.count()
    if stopped is not None:
        print(f"stopped, run again later: {stopped}")
        return 1
    invites = _read_invites(store)
    for invite in invites:
        if invite.get("revoked") or invite.get("base") == url:
            continue
        invite["id"] = base.call("shared_invite", p_new_code_hash=invite["code_hash"])
        invite["base"] = url
        _write_invites(store, invites)
    path.replace(path.with_name(f"{path.stem}-before-restore.sqlite"))
    print(f"{count} records are in the new base, and the friends' codes work there")
    print("next: shared-pull, then a build with the new address for the friends")
    return 0


def _cmd_revoke(args: argparse.Namespace) -> int:
    base = _base_from_env(open_user_store(args.data_dir, args.pool_dir))
    deleted = base.call(
        "shared_revoke", p_contributor=args.contributor, p_delete_rows=args.delete_rows
    )
    print(f"contributor {args.contributor} can no longer send; {deleted} rows deleted")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    store = open_user_store(args.data_dir, args.pool_dir)
    names = {invite["id"]: invite["name"] for invite in _read_invites(store)}
    stats = _base_from_env(store).call("shared_stats")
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

    owner_code = command("shared-owner-code", _cmd_owner_code, "make your own code, once")
    store_options(owner_code)

    restore = command("shared-restore", _cmd_restore, "fill a new base from the local copy")
    store_options(restore)

    revoke = command("shared-revoke", _cmd_revoke, "end a friend's code")
    store_options(revoke)
    revoke.add_argument("contributor", type=int, help="the id shared-status shows")
    revoke.add_argument(
        "--delete-rows", action="store_true", help="also delete their rows that are still linked"
    )

    status = command("shared-status", _cmd_status, "size of the shared base and who may send")
    store_options(status)
