"""Client of the shared embedding base (#265): what a record looks like on the
wire, how it is sent, and what is remembered about it.

The base is a Postgres project of its own (``supabase/shared_base/schema.sql``)
whose tables nobody can reach; every call is one of its functions and carries a
personal code. Design and reasons: ``docs/domain/shared-embedding-base.md``.

The outbox has no queue of its own. The analysis files already on disk are the
queue, and :class:`SentLedger` says which of them are done, so a crash, a
restart or two weeks offline lose nothing and nothing is sent twice.
"""

from __future__ import annotations

import base64
import json
import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .inference import EMBEDDING_SPACE_VERSION
from .store import find_record

EMBEDDING_DIMS = 1280
SHARED_URL_ENV = "MUSIC_INTEL_SHARED_URL"
SHARED_KEY_ENV = "MUSIC_INTEL_SHARED_KEY"
SHARED_CODE_ENV = "MUSIC_INTEL_SHARED_CODE"

CODE_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"
CODE_LENGTH = 26  # 130 bits

_BATCH = 20
_MAX_TEXT = 300
_MAX_FINGERPRINT_VALUES = 2048  # 8192 bytes, the base's limit; ~250 s of audio
_NAME_PREFIX = "name:"
_NAME_SEPARATOR = "\x1f"


class SharedBaseUnavailable(RuntimeError):
    """No usable answer: offline, a paused project, a server error. Nothing
    was marked as sent; the same records go out on the next pass."""


class CodeNotAccepted(RuntimeError):
    """The base does not know this code, or it was revoked. Retrying does not
    help, and a friend's app has no reason to go on capturing."""


# --------------------------------------------------------------------------- #
# The record
# --------------------------------------------------------------------------- #


class WireRecord(BaseModel):
    """Everything that leaves the PC about one track, and nothing else.

    ``extra="forbid"`` here and the field check in ``base.store_record`` are
    the two ends of one promise: no time, no user, no volume. The recording
    time and the loudness (``input_rms``, which follows a person's volume
    setting) stay in the local file. The tags stay too: they are the
    classifier's reading of this same embedding and can be computed again."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track_key: str = Field(min_length=3, max_length=700)
    title: str | None = Field(default=None, min_length=1, max_length=_MAX_TEXT)
    artist: str | None = Field(default=None, min_length=1, max_length=_MAX_TEXT)
    embedding: str  # base64 of 1280 little-endian float16
    fingerprint: str | None = None  # base64 of little-endian uint32, raw chromaprint
    model_version: str
    capture_source: Literal["live", "replay", "stream_decode"]
    window_start_s: float | None
    window_len_s: float | None
    gain_mode: Literal["window_rms"]


def encode_embedding(embedding: Sequence[float]) -> str:
    vector = np.asarray(embedding, dtype=np.float64)
    if vector.shape != (EMBEDDING_DIMS,):
        raise ValueError(f"embedding has shape {vector.shape}, expected ({EMBEDDING_DIMS},)")
    with np.errstate(over="ignore"):
        half = vector.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("embedding has values float16 cannot hold")
    return base64.b64encode(half.tobytes()).decode("ascii")


def decode_embedding(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), "<f2").astype(np.float32)


def encode_fingerprint(values: Sequence[int]) -> str:
    raw = np.asarray(values[:_MAX_FINGERPRINT_VALUES], dtype=np.int64).astype("<u4")
    return base64.b64encode(raw.tobytes()).decode("ascii")


def decode_fingerprint(text: str) -> list[int]:
    return np.frombuffer(base64.b64decode(text), "<u4").tolist()


def _text(raw: str | None) -> str | None:
    """Printable, trimmed to the base's limit, or nothing."""
    if not raw:
        return None
    clean = "".join(ch for ch in raw if ch.isprintable()).strip()[:_MAX_TEXT].strip()
    return clean or None


def wire_record(
    payload: Mapping[str, Any],
    *,
    fingerprint: Sequence[int] | None,
    title: str | None = None,
    artist: str | None = None,
) -> WireRecord | None:
    """The wire form of one analysis file, or ``None`` when that file is not
    for the base: another embedding space, or no window fields yet (written
    before #313 and not backfilled), so nobody could tell what it embeds.

    ``title``/``artist`` fill in for a file that has no provenance (pool,
    replay and stream-decode records)."""
    source = payload.get("capture_source")
    if payload.get("model_version") != EMBEDDING_SPACE_VERSION:
        return None
    if source not in ("live", "replay", "stream_decode") or not payload.get("gain_mode"):
        return None
    key = payload["track_id"]
    provenance = payload.get("provenance") or {}
    title = provenance.get("raw_title") or title
    artist = provenance.get("raw_artist") or artist
    if key.startswith(_NAME_PREFIX):
        key_title, _, key_artist = key[len(_NAME_PREFIX) :].partition(_NAME_SEPARATOR)
        if not key_title.strip() or not key_artist.strip():
            # A session with no title or artist: every such track has this key.
            return None
        title, artist = title or key_title, artist or key_artist
    return WireRecord(
        track_key=key,
        title=_text(title),
        artist=_text(artist),
        embedding=encode_embedding(payload["embedding"]),
        fingerprint=encode_fingerprint(fingerprint) if fingerprint else None,
        model_version=payload["model_version"],
        capture_source=source,
        window_start_s=payload.get("window_start_s"),
        window_len_s=payload.get("window_len_s"),
        gain_mode=payload["gain_mode"],
    )


# --------------------------------------------------------------------------- #
# The calls
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Verdict:
    """The base's answer about one record. ``later`` is a promise to ask
    again, ``refused`` is final for this app version."""

    status: Literal["taken", "later", "refused"]
    reason: str | None = None


@dataclass(frozen=True)
class Hello:
    active: bool
    min_app_version: str
    model_versions: tuple[str, ...]


class SharedBase(Protocol):
    def hello(self) -> Hello: ...

    def contribute(self, records: Sequence[WireRecord], *, app_version: str) -> list[Verdict]: ...

    def forget(self) -> int: ...


class HttpSharedBase:
    """The base over Supabase's REST endpoint. ``key`` is the project's
    publishable key: it names the project and allows nothing by itself."""

    def __init__(self, *, url: str, key: str, code: str, timeout_s: float = 60.0) -> None:
        self._rpc_url = f"{url.rstrip('/')}/rest/v1/rpc"
        self._key = key
        self._code = code
        self._timeout_s = timeout_s

    def call(self, function: str, **arguments: Any) -> Any:
        import httpx

        try:
            resp = httpx.post(
                f"{self._rpc_url}/{function}",
                json={"p_code": self._code, **arguments},
                headers={"apikey": self._key},
                timeout=self._timeout_s,
            )
        except httpx.HTTPError as exc:
            # The type only: the message can hold the request, code included.
            raise SharedBaseUnavailable(type(exc).__name__) from None
        if resp.is_success:
            try:
                return resp.json()
            except ValueError:
                raise SharedBaseUnavailable("the answer is not JSON") from None
        if _error_code(resp) == "42501":
            raise CodeNotAccepted("the shared base does not accept this code")
        raise SharedBaseUnavailable(f"HTTP {resp.status_code}")

    def hello(self) -> Hello:
        answer = self.call("shared_hello")
        return Hello(
            active=bool(answer["active"]),
            min_app_version=answer["min_app_version"],
            model_versions=tuple(answer["model_versions"]),
        )

    def contribute(self, records: Sequence[WireRecord], *, app_version: str) -> list[Verdict]:
        answer = self.call(
            "shared_contribute",
            p_app_version=app_version,
            p_records=[record.model_dump() for record in records],
        )
        verdicts = [Verdict(entry["status"], entry.get("reason")) for entry in answer]
        if len(verdicts) != len(records):
            raise SharedBaseUnavailable(f"{len(verdicts)} answers for {len(records)} records")
        return verdicts

    def forget(self) -> int:
        return int(self.call("shared_forget"))


def _error_code(resp: Any) -> str | None:
    """The SQLSTATE PostgREST puts in an error body."""
    try:
        body = resp.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


# --------------------------------------------------------------------------- #
# The outbox
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LedgerEntry:
    item: str
    status: Literal["taken", "refused"]
    app_version: str
    title: str | None
    artist: str | None
    reason: str | None = None


class SentLedger:
    """``shared_base/sent.jsonl`` in the data root: one line per finished
    record, readable by the person whose tracks they are."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        entries = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(LedgerEntry(**json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                continue  # a line cut off by a crash: its record is sent again
        return entries

    def finished(self, app_version: str) -> set[str]:
        """Taken once is taken for good. A refusal may have been this app's
        mistake, so a newer version offers the record again."""
        return {
            entry.item
            for entry in self.entries()
            if entry.status == "taken" or entry.app_version == app_version
        }

    def add(self, entries: Iterable[LedgerEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for entry in entries:
                fh.write(json.dumps(vars(entry), ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class OutboxItem:
    """One analysis file. ``load`` returns ``None`` for a file that is not
    for the base, or not ready to be read yet."""

    name: str
    load: Callable[[], WireRecord | None]


def analysis_items(
    analysis_dir: Path,
    fingerprint_dir: Path,
    *,
    tag: str,
    names: Mapping[str, tuple[str, str]] | None = None,
    sources: frozenset[str] | None = None,
) -> Iterator[OutboxItem]:
    """The analysis files of one directory. ``tag`` tells a root's file from
    the pool's file of the same track in one ledger."""

    def load(path: Path) -> WireRecord | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None  # claimed by its writer and not filled yet (store._write_record)
        if sources is not None and payload.get("capture_source") not in sources:
            return None
        key = payload["track_id"]
        sidecar = find_record(fingerprint_dir, key)
        fingerprint = None
        if sidecar is not None:
            try:
                fingerprint = json.loads(sidecar.read_text(encoding="utf-8"))["fingerprint"]
            except json.JSONDecodeError:
                return None
        title, artist = (names or {}).get(key, (None, None))
        return wire_record(payload, fingerprint=fingerprint, title=title, artist=artist)

    if analysis_dir.is_dir():
        for path in sorted(analysis_dir.glob("*.json")):
            yield OutboxItem(f"{tag}/{path.name}", lambda path=path: load(path))


@dataclass
class OutboxReport:
    taken: int = 0
    refused: dict[str, int] = field(default_factory=dict)
    waiting: str | None = None  # why the pass stopped early: the base's "later" reason


def send_pending(
    base: SharedBase,
    ledger: SentLedger,
    items: Iterable[OutboxItem],
    *,
    app_version: str,
    batch: int = _BATCH,
    should_stop: Callable[[], bool] = lambda: False,
    shuffle: Callable[[list[OutboxItem]], None] = random.shuffle,
) -> OutboxReport:
    """One pass: offer every unfinished file, in random order, so that the
    order of the rows does not repeat the order of listening. A record is
    finished only by the base's answer. The pass ends at the first ``later``:
    the reason (quota, a full base, an unknown model) holds for the rest too.
    :class:`SharedBaseUnavailable` and :class:`CodeNotAccepted` go to the
    caller; batches answered before them stay finished."""
    finished = ledger.finished(app_version)
    pending = [item for item in items if item.name not in finished]
    shuffle(pending)
    report = OutboxReport()
    chunk: list[tuple[OutboxItem, WireRecord]] = []

    def send() -> None:
        verdicts = base.contribute([record for _, record in chunk], app_version=app_version)
        done = []
        for (item, record), verdict in zip(chunk, verdicts, strict=True):
            if verdict.status == "later":
                report.waiting = report.waiting or verdict.reason
                continue
            if verdict.status == "taken":
                report.taken += 1
            else:
                reason = verdict.reason or "unknown"
                report.refused[reason] = report.refused.get(reason, 0) + 1
            done.append(
                LedgerEntry(
                    item.name,
                    verdict.status,
                    app_version,
                    record.title,
                    record.artist,
                    verdict.reason,
                )
            )
        ledger.add(done)
        chunk.clear()

    for item in pending:
        if should_stop():
            return report
        record = item.load()
        if record is None:
            continue
        chunk.append((item, record))
        if len(chunk) == batch:
            send()
            if report.waiting is not None:
                return report
    if chunk:
        send()
    return report
