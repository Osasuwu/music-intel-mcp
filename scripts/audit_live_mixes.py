"""Which stored live captures are blends of two tracks (#368)?

Before #368 the collector read a title once and then recorded 120 s of whatever
played. Two independent things show afterwards whether the track had changed:

- **the journal's clock.** After a capture the collector looks at the player
  again within 5 s and records at once if the title is a new one. So when the
  next capture followed straight on, the track was over by the end of its
  window (or in the seconds after it, a small false alarm). When the collector
  first had to wait, the track was likely still playing: a skip followed by a
  pause looks the same;
- **the fingerprint.** Where replay has analysed the same track, its
  fingerprint is known to be the track's. The seconds of the live one that
  match it are the track's, the others are not.

The last table puts the two side by side, so the second shows how often the
first is wrong. What neither shows is counted as unknown. Before #326 the
journal has no line for a capture that was skipped as already analysed, so there
a wait says nothing. Records of the repaired collector are left out: they begin
at the journal's first ``interrupted`` line.

Read-only, and prints counts only: no title, artist or id. ``--list FILE``
writes the keys to a file of yours, for the clean-up.

    python scripts/audit_live_mixes.py [--data-dir DIR] [--pool-dir DIR] [--list FILE]
"""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from music_intel_mcp.live_pipeline import ALREADY_ANALYSED, ANALYSED, live_capture_journal_path
from music_intel_mcp.replay_capture import read_journal_lines, replay_journal_path
from music_intel_mcp.store import UserStore, open_user_store

WINDOW_S = 120.0
FOLLOWED_ON_S = 20.0
"""A poll (up to 5 s) plus the next capture's own fingerprint, lookups and
analysis. The printed waits show whether they really fall into two groups."""
LONGEST_REST_S = 240.0
"""What is left of an ordinary track after its window. After a longer wait
playback had stopped, and nothing says when."""

BLOCK = 32  # raw chromaprint frames of 0.124 s, about 4 s
SAME_SOUND_BER = 0.25  # as in near_dup.py
MIN_COMPARED = 10  # blocks, about 40 s
WHOLE_TRACK = 900  # a shorter replay fingerprint ended with its track: 120 s give 948 frames
FOREIGN_BLOCKS = 2  # blocks that must differ: one can fail at a seam

_ONES = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
WAIT_EDGES = (0, 5, 10, 20, 40, 80, 160, 600)
SHORT_EDGES = (1, 30, 60, 90, 110, 118, 119)


@dataclass
class Verdicts:
    clock: str
    sound: str


def _time(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def live_records(store: UserStore, journal: list[dict]) -> dict[str, dict]:
    """Track key -> stored payload, for every record a live capture wrote."""
    keyed_live = {e["track_id"] for e in journal if e.get("reason") == ANALYSED}
    records = {}
    for directory in (store.audio_analysis_dir, store.pool_audio_analysis_dir):
        for path in sorted(directory.glob("*.json")) if directory else ():
            payload = json.loads(path.read_text(encoding="utf-8"))
            key = payload["track_id"]
            source = payload.get("capture_source")
            by_journal = key in keyed_live and source in (None, "unknown")
            if payload.get("provenance") or source == "live" or by_journal:
                records[key] = payload
    return records


def clock_verdicts(journal: list[dict], records: dict[str, dict]) -> tuple[dict[str, str], Counter]:
    """Track key -> ``mixed`` / ``likely clean`` / ``unknown``, and the spread of the
    waits the verdict rests on."""
    ends = {}  # key -> when its capture was stored
    for entry in journal:
        if entry.get("reason") == ANALYSED:
            ends[entry["track_id"]] = _time(entry["started_at"])
    timeline = [_time(e["started_at"]) for e in journal]
    for key, payload in records.items():
        captured_at = (payload.get("provenance") or {}).get("captured_at")
        if key not in ends and captured_at:
            ends[key] = _time(captured_at)
            timeline.append(ends[key])
    timeline.sort()
    complete_since = min(
        (
            _time(e["started_at"])
            for e in journal
            if e.get("reason") in (ANALYSED, ALREADY_ANALYSED)
        ),
        default=float("inf"),
    )

    verdicts, waits = {}, Counter()
    for key in records:
        verdicts[key] = "unknown"
        if key not in ends:
            waits["not in the journal"] += 1
            continue
        after = bisect_right(timeline, ends[key])
        if after == len(timeline):
            waits["last one"] += 1
            continue
        wait = timeline[after] - ends[key] - WINDOW_S
        waits[_bucket(wait, WAIT_EDGES)] += 1
        if wait <= FOLLOWED_ON_S:
            verdicts[key] = "mixed"
        elif wait <= LONGEST_REST_S and ends[key] >= complete_since:
            verdicts[key] = "likely clean"
    return verdicts, waits


def foreign_share(live: list[int], reference: list[int]) -> tuple[int, int] | None:
    """``(foreign, compared)`` blocks of ``live`` at the offset where most of it
    is the reference's sound, or ``None`` when no part of it is found there.
    What ``live`` has before the track's start is foreign, and so is what it
    has past the end of a whole track; past the end of a reference that was cut
    at 120 s it cannot be compared."""
    a, b = np.array(live, dtype=np.uint32), np.array(reference, dtype=np.uint32)
    best = None
    for offset in range(-(len(a) - BLOCK), len(b) - BLOCK + 1):
        start, end = max(0, -offset), min(len(a), len(b) - offset)
        differ = a[start:end] ^ b[start + offset : end + offset]
        wrong = _ONES[differ & 0xFFFF].astype(np.uint16) + _ONES[differ >> 16]
        blocks = len(wrong) // BLOCK
        if not blocks:
            continue
        ber = wrong[: blocks * BLOCK].reshape(blocks, BLOCK).mean(axis=1) / 32
        same = int((ber <= SAME_SOUND_BER).sum())
        if best is None or same > best[0]:
            outside = start // BLOCK
            if len(b) < WHOLE_TRACK:
                outside += (len(a) - end) // BLOCK
            best = (same, blocks + outside)
    if best is None or best[0] < 2:  # one block can match by chance
        return None
    return best[1] - best[0], best[1]


def sound_verdict(store: UserStore, key: str, replayed: set[str]) -> str:
    live = store.read_fingerprint(key)
    winner = store.resolve_track_key(key)
    if winner == key or winner not in replayed:
        return "no reference"
    reference = store.read_fingerprint(winner)
    if not live or not reference:
        return "no reference"
    found = foreign_share(live, reference)
    if found is None:
        return "not found in the reference"
    foreign, compared = found
    if foreign >= FOREIGN_BLOCKS:
        return "mixed"
    return "clean" if compared >= MIN_COMPARED else "too little to compare"


def _bucket(value: float, edges: tuple[int, ...]) -> str:
    at = bisect_right(edges, value)
    if at == 0:
        return f"under {edges[0]} s"
    return f"{edges[at - 1]}-{edges[at]} s" if at < len(edges) else f"{edges[-1]} s and more"


def audit(store: UserStore) -> tuple[dict[str, Verdicts], dict[str, Counter]]:
    journal = read_journal_lines(live_capture_journal_path(store))
    repaired_at = next(
        (i for i, e in enumerate(journal) if e["outcome"] == "interrupted"), len(journal)
    )
    repaired = {e["track_id"] for e in journal[repaired_at:] if e.get("reason") == ANALYSED}
    journal = journal[:repaired_at]
    replayed = {
        e["track_id"]
        for e in read_journal_lines(replay_journal_path(store))
        if e["outcome"] == "ok"
    }
    records = live_records(store, journal)
    records = {key: payload for key, payload in records.items() if key not in repaired}
    clock, waits = clock_verdicts(journal, records)
    verdicts = {key: Verdicts(clock[key], sound_verdict(store, key, replayed)) for key in records}
    shorts = Counter()
    for entry in journal:
        captured = re.match(r"captured ([\d.]+)s", entry.get("reason") or "")
        if entry["outcome"] == "short" and captured:
            shorts[_bucket(float(captured[1]), SHORT_EDGES)] += 1
    return verdicts, {
        "journal lines": Counter(e["outcome"] for e in journal),
        "wait before the next capture": waits,
        "sound in a capture dropped as short": shorts,
        "journal clock / fingerprint": Counter(f"{v.clock} / {v.sound}" for v in verdicts.values()),
    }


def main(argv: list[str] | None = None) -> int:
    from dotenv import find_dotenv, load_dotenv

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir")
    parser.add_argument("--pool-dir")
    parser.add_argument("--list", type=Path, help="write the verdict of every live record here")
    args = parser.parse_args(argv)
    load_dotenv(find_dotenv(usecwd=True))

    verdicts, counts = audit(open_user_store(args.data_dir, args.pool_dir))
    print(f"live records: {len(verdicts)}")
    for title, counter in counts.items():
        print(f"\n{title}")
        for name, count in sorted(counter.items(), key=lambda item: -item[1]):
            print(f"  {count:5}  {name}")
    if args.list:
        args.list.write_text(
            json.dumps({k: [v.clock, v.sound] for k, v in verdicts.items()}, ensure_ascii=False),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
