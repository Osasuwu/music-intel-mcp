"""Window fields on audio-analysis records (#313).

A record says which part of the track it embeds, how it was gained and where
the audio came from, so records from different windows are never clustered
or compared together, and old records get the fields by a backfill.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from music_intel_mcp.capture import AudioFrame, FakeLoopbackCapture
from music_intel_mcp.cli import main
from music_intel_mcp.inference import (
    EMBEDDING_SPACE_VERSION,
    ClassifierResult,
    InMemoryClassifier,
    InMemoryEmbeddingModel,
)
from music_intel_mcp.live_identity import LiveIdentityResolver
from music_intel_mcp.live_pipeline import run_live_capture_spike
from music_intel_mcp.models import ListenEvent, TrackRef
from music_intel_mcp.near_dup import scan
from music_intel_mcp.nowplaying import InMemoryNowPlayingSource, NowPlayingInfo
from music_intel_mcp.replay_capture import (
    DEFAULT_REPLAY_WINDOW_S,
    ReplayJournalEntry,
    append_replay_journal_entry,
    replay_journal_path,
    run_replay_capture,
)
from music_intel_mcp.shared_store import canonical_track_id
from music_intel_mcp.store import AudioAnalysisRecord, CaptureWindow, UserStore, WindowGroup
from music_intel_mcp.stream_decode import (
    DecodedStream,
    run_stream_decode_capture,
    stream_decode_journal_path,
)
from music_intel_mcp.timbre import TimbreSource, select_timbre_records
from music_intel_mcp.window_fields import backfill_window_fields

WINDOW_KEYS = {"window_start_s", "window_len_s", "gain_mode", "capture_source"}


def _tone(n: int, sample_rate: int = 16000) -> AudioFrame:
    t = np.arange(n) / sample_rate
    tone = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
    return AudioFrame(samples=tone, sample_rate=sample_rate)


class _OneFrameCapture:
    def __init__(self) -> None:
        self._frames = [_tone(800)]

    def start(self) -> None:
        pass

    def read(self, duration_s: float) -> AudioFrame:
        if self._frames:
            return self._frames.pop(0)
        return AudioFrame(samples=np.zeros((0, 1), dtype=np.float32), sample_rate=16000)

    def stop(self) -> None:
        pass


class _Driver:
    def play(self, track: TrackRef) -> None:
        pass

    def pause(self) -> None:
        pass


class _ToneDecode:
    def decode(self, youtube_id: str) -> DecodedStream:
        tone = _tone(1600)
        return DecodedStream(samples=tone.samples, sample_rate=tone.sample_rate)


def _models():
    return {
        "embedding_model": InMemoryEmbeddingModel(vector=np.array([0.1], dtype=np.float32)),
        "classifier": InMemoryClassifier(result=ClassifierResult(tags={"genre---pop": 0.5})),
    }


def _stores(tmp_path) -> list[UserStore]:
    return [
        UserStore(root=tmp_path / "solo"),
        UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool"),
    ]


def _payload(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- AC1: every capture path writes the fields, root and pool -------------- #


@pytest.mark.parametrize("pooled", [False, True], ids=["root", "pool"])
def test_a_replay_record_carries_its_window_from_playback_start(tmp_path, pooled):
    store = _stores(tmp_path)[pooled]
    track = TrackRef(mbid="M-1", name="Song", artist="Artist")
    outcome = run_replay_capture(
        capture_route="per_app_output",
        track=track,
        duration_s=0.05,
        capture=_OneFrameCapture(),
        driver=_Driver(),
        store=store,
        max_window_s=0.05,
        **_models(),
    )
    payload = _payload(outcome.analysis_path)
    assert {k: payload[k] for k in WINDOW_KEYS} == {
        "window_start_s": 0.0,
        "window_len_s": 0.05,
        "gain_mode": "window_rms",
        "capture_source": "replay",
    }
    assert outcome.analysis_path.parent.parent.name == ("pool" if pooled else "solo")
    if pooled:
        assert "capture_route" not in payload  # the route stays off the pool (446d7d0a)


@pytest.mark.parametrize("pooled", [False, True], ids=["root", "pool"])
def test_a_stream_decode_record_covers_the_whole_track(tmp_path, pooled):
    store = _stores(tmp_path)[pooled]
    run_stream_decode_capture(
        track_id="youtube:abc",
        youtube_id="abc",
        source=_ToneDecode(),
        store=store,
        **_models(),
    )
    path = store.pool_audio_analysis_path("youtube:abc") or store.audio_analysis_path("youtube:abc")
    payload = _payload(path)
    assert {k: payload[k] for k in WINDOW_KEYS} == {
        "window_start_s": 0.0,
        "window_len_s": None,
        "gain_mode": "window_rms",
        "capture_source": "stream_decode",
    }


@pytest.mark.parametrize("pooled", [False, True], ids=["root", "pool"])
def test_a_live_record_has_its_length_but_no_known_start(tmp_path, pooled):
    store = _stores(tmp_path)[pooled]
    result = run_live_capture_spike(
        duration_s=0.05,
        now_playing_source=InMemoryNowPlayingSource(
            NowPlayingInfo(title="Song", artist="Artist", app_id="Spotify.exe")
        ),
        live_identity_resolver=LiveIdentityResolver(),
        capture=FakeLoopbackCapture(sample_rate=16000, channels=1),
        store=store,
        fingerprint_fn=lambda pcm, sr: ("fp", 1.0),
        raw_fingerprint_fn=lambda pcm, sr: ([1, 2, 3], 1.0),
        **_models(),
    )
    payload = _payload(result.analysis_path)
    assert {k: payload[k] for k in WINDOW_KEYS} == {
        "window_start_s": None,
        "window_len_s": 0.05,
        "gain_mode": "window_rms",
        "capture_source": "live",
    }


@pytest.mark.parametrize("pooled", [False, True], ids=["root", "pool"])
def test_both_readers_return_the_window_fields(tmp_path, pooled):
    store = _stores(tmp_path)[pooled]
    store.write_audio_analysis(
        track_id="spotify:a",
        embedding=[1.0],
        tags={},
        window=CaptureWindow("replay", window_start_s=0.0, window_len_s=120.0),
    )
    records = store.list_pool_audio_analyses() if pooled else store.list_audio_analyses()
    assert records[0].window_group == WindowGroup("replay", "window_rms", 0.0, 120.0)


def test_a_record_without_window_fields_is_in_the_unknown_group():
    record = AudioAnalysisRecord(track_id="spotify:a", embedding=[1.0], tags={})
    assert record.window_group == WindowGroup("unknown", None, None, None)
    assert record.window_group.label() == "unknown"


def test_an_unknown_capture_source_is_refused():
    with pytest.raises(ValueError, match="unknown capture source"):
        CaptureWindow("loopback", window_start_s=0.0, window_len_s=120.0)


# --- AC2: clustering and near-dup never mix windows silently --------------- #

REPLAY_120 = CaptureWindow("replay", window_start_s=0.0, window_len_s=120.0)
DECODE_FULL = CaptureWindow("stream_decode", window_start_s=0.0, window_len_s=None)


def _rec(track_id: str, window: CaptureWindow | None, embedding=(0.0, 0.0)):
    fields = window.as_fields() if window is not None else {}
    return AudioAnalysisRecord(
        track_id=track_id,
        embedding=list(embedding),
        tags={},
        model_version=EMBEDDING_SPACE_VERSION,
        **fields,
    )


def _listen(spotify_id: str) -> ListenEvent:
    return ListenEvent(
        track=TrackRef(spotify_id=spotify_id, name=spotify_id, artist="artist"),
        played_at=datetime(2026, 1, 1, tzinfo=UTC),
        source="test",
    )


def test_timbre_selection_clusters_one_window_and_counts_the_rest():
    events = [_listen(f"t{i}") for i in range(5)]
    records = [
        _rec("spotify:t0", REPLAY_120),
        _rec("spotify:t1", REPLAY_120),
        _rec("spotify:t2", REPLAY_120),
        _rec("spotify:t3", DECODE_FULL),
        _rec("spotify:t4", None),
    ]
    selection = select_timbre_records(events, TimbreSource(records=records))

    assert [r.track_id for r in selection.records] == ["spotify:t0", "spotify:t1", "spotify:t2"]
    assert selection.window_group == WindowGroup("replay", "window_rms", 0.0, 120.0)
    assert selection.other_window_groups == {
        WindowGroup("stream_decode", "window_rms", 0.0, None): 1,
        WindowGroup("unknown", None, None, None): 1,
    }
    assert selection.n_other_window == 2


def test_a_track_with_a_record_in_the_clustered_window_is_not_left_out():
    # The pool record (first) is a full decode, the root record a replay: the
    # track is still clustered, through its replay record.
    events = [_listen("t0"), _listen("t1")]
    records = [
        _rec("spotify:t0", DECODE_FULL),
        _rec("spotify:t0", REPLAY_120),
        _rec("spotify:t1", REPLAY_120),
    ]
    selection = select_timbre_records(events, TimbreSource(records=records))

    assert [r.window_group.capture_source for r in selection.records] == ["replay", "replay"]
    assert selection.other_window_groups == {}


def test_a_window_tie_is_broken_the_same_way_every_time():
    events = [_listen("t0"), _listen("t1")]
    one = [_rec("spotify:t0", REPLAY_120), _rec("spotify:t1", DECODE_FULL)]
    a = select_timbre_records(events, TimbreSource(records=one))
    b = select_timbre_records(events, TimbreSource(records=list(reversed(one))))
    assert a.window_group == b.window_group == WindowGroup("replay", "window_rms", 0.0, 120.0)


def test_near_dup_scan_never_pairs_records_from_different_windows(tmp_path):
    store = UserStore(root=tmp_path)
    for track_id, window in (
        ("spotify:a", REPLAY_120),
        ("name:a|x", DECODE_FULL),
        ("spotify:b", REPLAY_120),
        ("spotify:c", REPLAY_120),
    ):
        embedding = [1.0, 0.0] if track_id in ("spotify:a", "name:a|x") else [0.0, 1.0]
        store.write_audio_analysis(
            track_id=track_id,
            embedding=embedding,
            tags={},
            model_version=EMBEDDING_SPACE_VERSION,
            window=window,
        )

    report_path = scan(store, now=lambda: datetime(2026, 12, 15, tzinfo=UTC))
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert all("name:a|x" not in pair["keys"] for pair in report["pairs"])
    assert report["window_groups"] == [
        {
            "capture_source": "replay",
            "gain_mode": "window_rms",
            "window_start_s": 0.0,
            "window_len_s": 120.0,
            "records": 3,
        },
        {
            "capture_source": "stream_decode",
            "gain_mode": "window_rms",
            "window_start_s": 0.0,
            "window_len_s": None,
            "records": 1,
        },
    ]
    markdown = report_path.with_suffix(".md").read_text(encoding="utf-8")
    assert "compared only within their window group" in markdown
    assert "- stream_decode window_rms 0s-end: 1 records" in markdown


# --- AC3: backfill ---------------------------------------------------------- #


def _journal(path, track_id: str, outcome: str, started_at: str) -> None:
    append_replay_journal_entry(
        path,
        ReplayJournalEntry(
            track_id=track_id, outcome=outcome, started_at=started_at, ended_at=started_at
        ),
    )


def test_backfill_places_root_and_pool_records_and_marks_the_rest_unknown(tmp_path):
    root = UserStore(root=tmp_path / "root")
    pooled = UserStore(root=tmp_path / "root", pool_root=tmp_path / "pool")
    # Root: a replay record (it has a capture_route) and a record nothing places.
    root.write_audio_analysis(
        track_id="spotify:r",
        embedding=[1.0],
        tags={"t": 0.5},
        model_version=EMBEDDING_SPACE_VERSION,
        capture_route="per_app_output",
    )
    root.write_audio_analysis(
        track_id="spotify:lost", embedding=[1.0], tags={}, model_version="old-space"
    )
    # Pool: placed by the root's journals.
    for track_id in ("spotify:p_replay", "youtube:p_decode", "spotify:p_both", "spotify:p_x"):
        pooled.write_audio_analysis(
            track_id=track_id, embedding=[1.0], tags={}, model_version=EMBEDDING_SPACE_VERSION
        )
    replay = replay_journal_path(root)
    decode = stream_decode_journal_path(root)
    _journal(replay, "spotify:p_replay", "silent", "2026-12-01T00:00:00+00:00")
    _journal(replay, "spotify:p_replay", "ok", "2026-12-01T01:00:00+00:00")
    _journal(decode, "youtube:p_decode", "ok", "2026-12-02T00:00:00+00:00")
    _journal(decode, "spotify:p_both", "ok", "2026-12-03T00:00:00+00:00")
    _journal(replay, "spotify:p_both", "ok", "2026-12-04T00:00:00+00:00")  # later: lost the race
    _journal(decode, "spotify:p_x", "unavailable", "2026-12-05T00:00:00+00:00")

    report = backfill_window_fields(pooled)

    def window(path):
        payload = _payload(path)
        return tuple(payload[k] for k in ("capture_source", "window_start_s", "window_len_s"))

    replay_window = ("replay", 0.0, DEFAULT_REPLAY_WINDOW_S)
    assert window(root.audio_analysis_path("spotify:r")) == replay_window
    assert window(root.audio_analysis_path("spotify:lost")) == ("unknown", None, None)
    assert window(pooled.pool_audio_analysis_path("spotify:p_replay")) == replay_window
    assert window(pooled.pool_audio_analysis_path("youtube:p_decode")) == (
        "stream_decode",
        0.0,
        None,
    )
    assert window(pooled.pool_audio_analysis_path("spotify:p_both")) == ("stream_decode", 0.0, None)
    assert window(pooled.pool_audio_analysis_path("spotify:p_x")) == ("unknown", None, None)
    assert report.filled == {"replay": 2, "stream_decode": 2, "unknown": 2}


def test_backfill_sets_the_gain_mode_from_the_embedding_space(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(
        track_id="spotify:new", embedding=[1.0], tags={}, model_version=EMBEDDING_SPACE_VERSION
    )
    store.write_audio_analysis(
        track_id="spotify:old", embedding=[1.0], tags={}, model_version="discogs-effnet-bsdynamic-1"
    )
    backfill_window_fields(store)
    assert _payload(store.audio_analysis_path("spotify:new"))["gain_mode"] == "window_rms"
    assert _payload(store.audio_analysis_path("spotify:old"))["gain_mode"] is None


def test_backfill_keeps_every_other_key_and_a_second_run_changes_nothing(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(
        track_id="spotify:r",
        embedding=[0.25, 0.5],
        tags={"genre---pop": 0.75},
        provenance={"raw_title": "Song"},
        model_version=EMBEDDING_SPACE_VERSION,
        input_rms=0.125,
        capture_route="muted_endpoint",
    )
    path = store.audio_analysis_path("spotify:r")
    before = _payload(path)

    first = backfill_window_fields(store)
    after_first = path.read_text(encoding="utf-8")
    second = backfill_window_fields(store)

    after = _payload(path)
    assert {k: v for k, v in after.items() if k not in WINDOW_KEYS} == before
    assert path.read_text(encoding="utf-8") == after_first
    assert first.filled == {"replay": 1}
    assert second.filled == {} and second.already_set == 1
    assert list(path.parent.glob(".*.tmp")) == []


def test_backfill_leaves_a_record_written_with_window_fields_alone(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(track_id="spotify:new", embedding=[1.0], tags={}, window=DECODE_FULL)
    _journal(replay_journal_path(store), "spotify:new", "ok", "2026-12-01T00:00:00+00:00")
    report = backfill_window_fields(store)
    assert _payload(store.audio_analysis_path("spotify:new"))["capture_source"] == "stream_decode"
    assert report.already_set == 1 and report.filled == {}


def test_backfill_skips_an_unreadable_journal_line_and_counts_it(tmp_path):
    store = UserStore(root=tmp_path)
    store.write_audio_analysis(track_id="spotify:a", embedding=[1.0], tags={})
    journal = replay_journal_path(store)
    journal.write_text("not json\n", encoding="utf-8")
    _journal(journal, "spotify:a", "ok", "2026-12-01T00:00:00+00:00")
    report = backfill_window_fields(store)
    assert report.unreadable_journal_lines == 1
    assert report.filled == {"replay": 1}


def test_backfill_command_reports_what_it_filled(tmp_path, capsys):
    root = tmp_path / "root"
    store = UserStore(root=root, pool_root=tmp_path / "pool")
    store.write_audio_analysis(track_id="spotify:a", embedding=[1.0], tags={})
    _journal(replay_journal_path(store), "spotify:a", "ok", "2026-12-01T00:00:00+00:00")

    code = main(
        ["backfill-window-fields", "--data-dir", str(root), "--pool-dir", str(tmp_path / "pool")]
    )

    assert code == 0
    assert capsys.readouterr().out.splitlines() == ["filled 1", "  replay 1", "already set 0"]
    assert _payload(store.pool_audio_analysis_path("spotify:a"))["capture_source"] == "replay"


def test_canonical_ids_used_above_are_the_capture_keys():
    # Guards the test's own assumption that replay keys an mbid track as mbid:.
    assert canonical_track_id(TrackRef(mbid="M-1", name="Song", artist="Artist")) == "mbid:M-1"


def test_the_profile_says_which_window_it_clustered_and_what_it_left_out():
    from music_intel_mcp.analyzer import analyze

    events = [_listen(f"t{i}") for i in range(4)]
    records = [
        _rec("spotify:t0", REPLAY_120),
        _rec("spotify:t1", REPLAY_120),
        _rec("spotify:t2", REPLAY_120),
        _rec("spotify:t3", DECODE_FULL),
    ]
    profile = analyze(
        events,
        user_id="u",
        generated_at=datetime(2026, 12, 15, tzinfo=UTC),
        timbre_source=TimbreSource(records=records),
    )

    assert profile.generated_from.enrichment_diagnostics["timbre"]["other_window"] == 1
    entry = next(e for e in profile.quality_log if e.failed_test == "other_window")
    assert entry.category == "timbre"
    assert entry.details == {
        "clustered_window": {
            "capture_source": "replay",
            "gain_mode": "window_rms",
            "window_start_s": 0.0,
            "window_len_s": 120.0,
        },
        "left_out": [
            {
                "capture_source": "stream_decode",
                "gain_mode": "window_rms",
                "window_start_s": 0.0,
                "window_len_s": None,
                "tracks": 1,
            }
        ],
    }
