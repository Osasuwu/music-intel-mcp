"""The search for live records that hold two tracks (#368)."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta

import audit_live_mixes as audit
import pytest

from music_intel_mcp.store import UserStore

START = datetime(2026, 12, 22, tzinfo=UTC)


def _line(track_id: str, at_s: float, outcome: str = "accepted", reason: str = "analysed") -> str:
    at = (START + timedelta(seconds=at_s)).isoformat()
    return json.dumps(
        {"track_id": track_id, "outcome": outcome, "started_at": at, "ended_at": at}
        | {"reason": reason}
    )


@pytest.fixture
def store(tmp_path):
    return UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")


def _record(store: UserStore, key: str) -> None:
    store.write_audio_analysis(track_id=key, embedding=[0.0], tags={})


def test_the_journals_clock_tells_a_track_that_was_over_from_one_still_playing(store):
    lines = [
        _line("name:skipped", 0),
        _line("name:played on", 126),  # began 6 s after "skipped" was stored
        _line("name:last before a break", 126 + 160),  # the collector had waited 40 s
        _line("name:end", 9000),
        # The repaired collector: what it stored is not in question, also where
        # it replaced a blend.
        _line("name:next", 9030, "interrupted", "another track plays, 17 s of sound"),
        _line("name:replaced", 9170),
    ]
    lines.insert(0, _line("name:replaced", -900))
    store.root.mkdir(parents=True)
    (store.root / "live_capture_journal.jsonl").write_text("\n".join(lines), encoding="utf-8")
    for key in ("skipped", "played on", "last before a break", "end", "replaced"):
        _record(store, f"name:{key}")
    _record(store, "spotify:replayed")

    verdicts, _ = audit.audit(store)

    assert {key: v.clock for key, v in verdicts.items()} == {
        "name:skipped": "mixed",
        "name:played on": "likely clean",
        "name:last before a break": "unknown",
        "name:end": "unknown",
    }


def test_a_wait_proves_nothing_while_the_journal_had_no_line_for_a_skip(tmp_path):
    """Root records carry their own time; the journal then had failures only."""
    store = UserStore(root=tmp_path)
    for key, at_s in (("name:a", 0), ("name:b", 300), ("name:c", 425)):
        captured_at = (START + timedelta(seconds=at_s)).isoformat()
        store.write_audio_analysis(
            track_id=key, embedding=[0.0], tags={}, provenance={"captured_at": captured_at}
        )

    verdicts, _ = audit.audit(store)

    assert [verdicts[k].clock for k in ("name:a", "name:b", "name:c")] == [
        "unknown",
        "mixed",
        "unknown",
    ]


def _noise(seed: int, frames: int) -> list[int]:
    source = random.Random(seed)
    return [source.getrandbits(32) for _ in range(frames)]


def _reheard(fingerprint: list[int]) -> list[int]:
    """The same sound recorded again: three bits of every frame differ."""
    source = random.Random(7)
    return [f ^ sum(1 << bit for bit in source.sample(range(32), 3)) for f in fingerprint]


@pytest.mark.parametrize(
    ("live", "verdict"),
    [
        (lambda track: _reheard(track[24:]) + _noise(2, 24), "clean"),
        (lambda track: _reheard(track[24:824]) + _noise(2, 124), "mixed"),
        (lambda track: _noise(2, 100) + _reheard(track[:848]), "mixed"),
        (lambda track: _noise(3, 948), "not found in the reference"),
        (lambda track: _reheard(track[700:]) + _noise(2, 700), "too little to compare"),
    ],
    ids=["whole", "skipped after 99 s", "began in the one before", "another track", "joined late"],
)
def test_the_fingerprint_shows_which_part_of_a_record_is_its_track(store, live, verdict):
    # A replay fingerprint is the track's first 120 s, 948 frames. What a live
    # window has past that point cannot be compared.
    track = _noise(1, 948)
    store.write_fingerprint(track_id="spotify:T", fingerprint=track, duration_s=120)
    store.write_fingerprint(track_id="name:t", fingerprint=live(track), duration_s=120)
    store.append_analysis_alias("name:t", "spotify:T", tier="collector_history")

    assert audit.sound_verdict(store, "name:t", {"spotify:T"}) == verdict
    assert audit.sound_verdict(store, "name:t", set()) == "no reference"


def test_what_follows_a_track_shorter_than_the_window_is_foreign(store):
    """Replay keeps such a track whole, 80 s here; the live window ran on."""
    track = _noise(1, 646)
    store.write_fingerprint(track_id="spotify:T", fingerprint=track, duration_s=80)
    live = _reheard(track[24:]) + _noise(2, 326)
    store.write_fingerprint(track_id="name:t", fingerprint=live, duration_s=120)
    store.append_analysis_alias("name:t", "spotify:T", tier="collector_history")

    assert audit.sound_verdict(store, "name:t", {"spotify:T"}) == "mixed"
