"""Section probe, offline stage (#312): sample, YouTube match, in-memory decode,
hop-64 patch embeddings in four gain modes, journal, and the offline part of
the report. Design: ``docs/domain/multi-user-pilot.md`` § *Window gate —
decided by the section probe*. No test reaches YouTube or Spotify: the search,
the decoder, the duration lookup and the embedder are fakes."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.inference import _mel_patches
from music_intel_mcp.models import ListenEvent, PlayContext, TrackRef
from music_intel_mcp.section_probe_offline import (
    LUFS_TARGET,
    SearchCandidate,
    SearchFailedError,
    YtDlpYouTubeSearch,
    embed_probe_track,
    format_offline_report,
    integrated_loudness,
    load_probe_track,
    match_candidate,
    offline_journal_path,
    offline_report,
    offline_track_path,
    read_offline_journal,
    run_offline_probe,
    sample_population,
    variant_spans,
)
from music_intel_mcp.store import UserStore
from music_intel_mcp.stream_decode import VideoUnavailableError, YtDlpStreamDecodeSource

SR = 16000


# --------------------------------------------------------------------------- #
# fakes


class MeanBandEmbedder:
    """Stands in for Discogs-EffNet: one row per patch, the patch's mean
    log-mel per band. Gain-dependent the way the real model's input is."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def embed_patches(self, patches: np.ndarray) -> np.ndarray:
        self.batches.append(patches.shape[0])
        return patches.mean(axis=1)


class FakeSearch:
    def __init__(self, results: dict[str, list[SearchCandidate]]) -> None:
        self.results = results
        self.queries: list[str] = []

    def search(self, query: str) -> list[SearchCandidate]:
        self.queries.append(query)
        return self.results.get(query, [])


class FakeDecoder:
    def __init__(self, frames: dict[str, AudioFrame], unavailable: set[str] = frozenset()):
        self.frames = frames
        self.unavailable = unavailable
        self.decoded: list[str] = []

    def decode(self, youtube_id: str) -> AudioFrame:
        self.decoded.append(youtube_id)
        if youtube_id in self.unavailable:
            raise VideoUnavailableError(f"{youtube_id}: Video unavailable")
        return self.frames[youtube_id]


def _tone(seconds: float, *, freq: float = 440.0, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _events(track: TrackRef, plays: int, *, ms_played: int = 200_000) -> list[ListenEvent]:
    base = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        ListenEvent(
            track=track,
            played_at=base + timedelta(days=i),
            source="spotify_extended",
            context=PlayContext(ms_played=ms_played),
        )
        for i in range(plays)
    ]


def _write_history(store: UserStore, events: list[ListenEvent]) -> None:
    store.root.mkdir(parents=True, exist_ok=True)
    with store.history_path.open("w", encoding="utf-8") as fh:
        for event in events:
            fh.write(event.model_dump_json() + "\n")


def _journal(store: UserStore) -> list[dict]:
    lines = offline_journal_path(store).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# --------------------------------------------------------------------------- #
# sample


def test_sample_draws_only_tracks_with_three_valid_plays():
    keep = TrackRef(spotify_id="keep", name="Keep", artist="A")
    two = TrackRef(spotify_id="two", name="Two", artist="B")
    skipped = TrackRef(spotify_id="skipped", name="Skipped", artist="C")
    events = _events(keep, 3) + _events(two, 2) + _events(skipped, 5, ms_played=5_000)

    sample = sample_population(events, sample_size=10, seed=0)

    assert [t.spotify_id for t in sample] == ["keep"]


def test_sample_is_random_reproducible_by_seed_and_capped_at_size():
    tracks = [TrackRef(spotify_id=f"t{i:03d}", name=f"T{i}", artist="A") for i in range(200)]
    events = [e for t in tracks for e in _events(t, 3)]

    first = sample_population(events, sample_size=20, seed=7)
    again = sample_population(events, sample_size=20, seed=7)
    other = sample_population(events, sample_size=20, seed=8)

    assert len(first) == 20
    assert first == again
    assert first != other
    # random, not the first 20 in key order
    assert {t.spotify_id for t in first} != {f"t{i:03d}" for i in range(20)}


# --------------------------------------------------------------------------- #
# match


SONG_A = TrackRef(spotify_id="aaa", name="Song A", artist="Band A")


def test_match_takes_first_result_within_two_seconds():
    candidates = [
        SearchCandidate("long", 260.0, "Song A", "Band A"),
        SearchCandidate("edge", 202.0, "Song A", "Band A"),
        SearchCandidate("closer", 200.5, "Song A", "Band A"),
    ]
    assert match_candidate(candidates, SONG_A, 200.0) == (candidates[1], [])


def test_match_rejects_results_outside_two_seconds_or_without_duration():
    candidates = [
        SearchCandidate("long", 202.01, "Song A", "Band A"),
        SearchCandidate("unknown", None, "Song A", "Band A"),
    ]
    assert match_candidate(candidates, SONG_A, 200.0) == (None, [])


def test_search_reads_each_result_and_reports_a_failed_one(monkeypatch):
    entries = [
        {"id": "a", "duration": 200, "title": "Old Harbour", "channel": "Bandits"},
        {"id": "b", "duration": None, "title": "New Bridge", "uploader": "Someone"},
        {"id": None},
        None,
    ]

    class DownloadError(Exception):
        pass

    class YoutubeDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, query, download):
            assert not download
            if query == "ytsearch5:broken":
                raise DownloadError("HTTP 429")
            return {"entries": entries}

    fake = types.SimpleNamespace(
        YoutubeDL=YoutubeDL, utils=types.SimpleNamespace(DownloadError=DownloadError)
    )
    monkeypatch.setitem(sys.modules, "yt_dlp", fake)

    assert YtDlpYouTubeSearch().search("bandits old harbour") == [
        SearchCandidate("a", 200.0, "Old Harbour", "Bandits"),
        SearchCandidate("b", None, "New Bridge", "Someone"),
    ]
    with pytest.raises(SearchFailedError, match="429"):
        YtDlpYouTubeSearch().search("broken")


def test_match_passes_over_another_song_of_the_same_length_for_a_later_result():
    # #371: the first result within 2 s was taken whatever its title said
    candidates = [
        SearchCandidate("other", 200.0, "Another Tune", "Band A"),
        SearchCandidate("right", 201.0, "Band A - Song A (Official Video)", "Band A"),
    ]
    assert match_candidate(candidates, SONG_A, 200.0) == (candidates[1], ["other: other title"])


# --------------------------------------------------------------------------- #
# window variants


def test_variant_spans_follow_the_domain_doc_positions():
    d = 240.0
    assert variant_spans("A30", d) == [(0.0, 30.0)]
    assert variant_spans("A120", d) == [(0.0, 120.0)]
    assert variant_spans("B30", d) == [(105.0, 135.0)]  # centred on the middle
    assert variant_spans("B60", d) == [(90.0, 150.0)]
    assert variant_spans("C3x20", d) == [(50.0, 70.0), (110.0, 130.0), (170.0, 190.0)]
    assert variant_spans("L30", d) == [(200.0, 230.0)]  # ends 10 s before the end


def test_variant_spans_clamp_to_a_short_track():
    assert variant_spans("A120", 90.0) == [(0.0, 90.0)]
    assert variant_spans("B60", 40.0) == [(0.0, 40.0)]
    assert variant_spans("L30", 30.0) == [(0.0, 20.0)]


# --------------------------------------------------------------------------- #
# loudness


def test_integrated_loudness_of_a_full_scale_sine_is_minus_three_lufs():
    # BS.1770: a 0 dBFS 997 Hz sine on one channel measures -3.01 LUFS.
    t = np.arange(10 * SR) / SR
    sine = np.sin(2 * np.pi * 997.0 * t)
    assert integrated_loudness(sine, SR) == pytest.approx(-3.01, abs=0.1)
    assert integrated_loudness(0.1 * sine, SR) == pytest.approx(-23.01, abs=0.1)


def test_integrated_loudness_gates_out_a_signal_below_minus_seventy_lufs():
    # a sine at -80 LUFS: every block falls under the absolute gate
    t = np.arange(10 * SR) / SR
    faint = 10 ** (-77.0 / 20) * np.sin(2 * np.pi * 997.0 * t)
    assert integrated_loudness(faint, SR) is None


def test_integrated_loudness_relative_gate_drops_a_quiet_stretch():
    # 10 s at -9 LUFS, then 10 s 15 dB quieter. Ungated, the mean power gives
    # about -11.9 LUFS; the -10 LU relative gate drops the quiet half, so the
    # result is the loud half's -9.
    t = np.arange(10 * SR) / SR
    sine = np.sin(2 * np.pi * 997.0 * t)
    signal = np.concatenate([0.5 * sine, 0.5 * 10 ** (-15.0 / 20) * sine])
    assert integrated_loudness(signal, SR) == pytest.approx(-9.03, abs=0.3)


# --------------------------------------------------------------------------- #
# embeddings


def test_track_rms_mode_tiling_equals_the_production_frontend():
    pcm = _tone(20.0) * np.linspace(0.2, 1.0, int(20.0 * SR), dtype=np.float32)
    emb = embed_probe_track(pcm, SR, MeanBandEmbedder())

    production, _ = _mel_patches(pcm, SR)
    # hop 64 holds the hop-128 tiling on its even rows
    np.testing.assert_allclose(
        emb.modes["track_rms"][::2], production.mean(axis=1), rtol=1e-5, atol=1e-5
    )
    # every whole 128-frame patch at a 64-frame step: the odd rows sit between
    # (and, when the leftover reaches 64 frames, one after) the production patches
    frames = (int(20.0 * 16000) // 256) + 1
    assert emb.modes["track_rms"].shape[0] == (frames - 128) // 64 + 1


def test_per_patch_mode_removes_level_differences_track_rms_keeps():
    loud = _tone(16.384, amp=0.4)
    quiet = _tone(16.384, amp=0.04)
    emb = embed_probe_track(np.concatenate([loud, quiet]), SR, MeanBandEmbedder())

    per_patch = emb.modes["per_patch"]
    track_rms = emb.modes["track_rms"]
    # patch 2 (2.048 s, clear of the zero-padded first frame) lies in the loud
    # half, patch 20 (20.48 s) in the quiet half
    assert np.abs(per_patch[2] - per_patch[20]).max() < 1e-3
    assert np.abs(track_rms[2] - track_rms[20]).max() > 0.1


def test_lufs_mode_brings_the_track_to_the_target():
    pcm = _tone(10.0, freq=997.0, amp=0.5)
    emb = embed_probe_track(pcm, SR, MeanBandEmbedder())
    gain = emb.gains["track_lufs"]
    assert integrated_loudness(pcm.astype(np.float64) * gain, SR) == pytest.approx(
        LUFS_TARGET, abs=0.05
    )


def test_window_rms_mode_normalises_each_variant_over_its_own_window():
    # quiet first 30 s, loud rest: A30's window gain must be far above the
    # track gain, and its rows must match the loud part's level, not the track's
    pcm = np.concatenate([_tone(30.0, amp=0.02), _tone(90.0, amp=0.4)])
    emb = embed_probe_track(pcm, SR, MeanBandEmbedder())

    a30 = emb.windows["A30"]
    assert a30.gain == pytest.approx(0.1 / np.sqrt(np.mean(pcm[: 30 * SR].astype(float) ** 2)))
    assert a30.gain > 5 * emb.gains["track_rms"]
    # every patch of A30 lies inside [0, 30 s)
    starts = a30.patch_index * 64 * 256 / SR
    assert starts.min() == 0.0
    assert (starts + 2.048).max() <= 30.0
    assert a30.embeddings.shape[0] == len(a30.patch_index)
    # A30 at window gain differs from the same patches at track gain
    assert np.abs(a30.embeddings - emb.modes["track_rms"][a30.patch_index]).max() > 0.1


def test_spread_variant_takes_the_union_of_its_windows():
    emb = embed_probe_track(_tone(240.0), SR, MeanBandEmbedder())
    c = emb.windows["C3x20"]
    starts = c.patch_index * 64 * 256 / SR
    for lo, hi in [(50.0, 70.0), (110.0, 130.0), (170.0, 190.0)]:
        inside = (starts >= lo) & (starts + 2.048 <= hi)
        assert inside.sum() >= 16
    assert len(np.unique(c.patch_index)) == len(c.patch_index)


# --------------------------------------------------------------------------- #
# the run


def _probe_world(tmp_path):
    store = UserStore(root=tmp_path / "owner")
    a = TrackRef(spotify_id="aaa", name="Song A", artist="Band A")
    b = TrackRef(spotify_id="bbb", name="Song B", artist="Band B")
    c = TrackRef(spotify_id="ccc", name="Song C", artist="Band C")
    d = TrackRef(name="No Id", artist="Band D")
    e = TrackRef(spotify_id="eee", name="Song E", artist="Band E")
    f = TrackRef(spotify_id="fff", name="Song F", artist="Band F")
    _write_history(store, [ev for t in (a, b, c, d, e, f) for ev in _events(t, 3)])
    durations = {"aaa": 30.0, "bbb": 200.0, "ccc": 30.0, "eee": 30.0, "fff": 30.0}
    search = FakeSearch(
        {
            "Band A Song A": [SearchCandidate("ytA", 31.5, "Song A (Audio)", "Band A")],
            "Band B Song B": [SearchCandidate("ytB1", 260.0), SearchCandidate("ytB2", 150.0)],
            "Band C Song C": [],
            "Band E Song E": [SearchCandidate("ytE", 30.0, "Song E", "Band E")],
            "Band F Song F": [SearchCandidate("ytF", 30.0, "Song F", "Band F")],
        }
    )
    decoder = FakeDecoder(
        {
            "ytA": AudioFrame(samples=_tone(30.0), sample_rate=SR),
            "ytF": AudioFrame(samples=np.zeros(30 * SR, dtype=np.float32), sample_rate=SR),
        },
        unavailable={"ytE"},
    )
    return store, search, decoder, durations


def _run(store, search, decoder, durations, **kw):
    return run_offline_probe(
        store,
        sample_size=kw.pop("sample_size", 10),
        seed=0,
        search=search,
        decoder=decoder,
        spotify_duration_s=lambda sid: durations[sid],
        embedder=MeanBandEmbedder(),
        now=lambda: datetime(2026, 12, 18, tzinfo=UTC),
        **kw,
    )


def test_run_writes_four_gain_modes_at_hop_64_in_float16_and_no_audio(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)

    _run(store, search, decoder, durations)

    track = load_probe_track(offline_track_path(store, "spotify:aaa"))
    assert set(track.modes) == {"track_rms", "track_lufs", "per_patch"}
    for rows in track.modes.values():
        assert rows.dtype == np.float16
        assert rows.shape[0] == 28  # 30 s: frames 1876 -> (1876 - 128) // 64 + 1
    assert set(track.windows) == {"A30", "A60", "A120", "B30", "B60", "C3x20", "C3x30", "L30"}
    assert all(w.embeddings.dtype == np.float16 for w in track.windows.values())
    assert track.meta["patch_hop_frames"] == 64
    assert track.meta["youtube_id"] == "ytA"
    assert track.meta["spotify_duration_s"] == 30.0
    assert track.meta["youtube_duration_s"] == 31.5
    assert track.meta["youtube_title"] == "Song A (Audio)"
    assert track.meta["youtube_channel"] == "Band A"
    # only embeddings and journals: no audio file anywhere under the root
    written = {p.suffix for p in store.root.rglob("*") if p.is_file()}
    assert written <= {".jsonl", ".npz", ".json"}
    assert not list(store.root.rglob("*.wav"))
    assert not (store.root / "audio_analysis").exists()


def test_run_journals_every_rejected_track_with_its_reason(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)

    _run(store, search, decoder, durations)

    by_track = {line["track_id"]: line for line in _journal(store)}
    assert by_track["spotify:aaa"]["outcome"] == "ok"
    assert by_track["spotify:aaa"]["youtube_title"] == "Song A (Audio)"
    assert by_track["spotify:aaa"]["youtube_channel"] == "Band A"
    assert by_track["spotify:bbb"]["outcome"] == "duration_rejected"
    assert by_track["spotify:bbb"]["candidate_durations_s"] == [260.0, 150.0]
    assert by_track["spotify:ccc"]["outcome"] == "unmatched"
    assert by_track["spotify:ccc"]["reason"] == "no_results"
    no_id = by_track["name:no id\x1fband d"]
    assert no_id["outcome"] == "unmatched"
    assert no_id["reason"] == "no_spotify_id"
    assert by_track["spotify:eee"]["outcome"] == "unavailable"
    assert by_track["spotify:eee"]["reason"] == "ytE: Video unavailable"
    assert by_track["spotify:fff"]["outcome"] == "silent"
    for line in by_track.values():
        if line["outcome"] != "ok":
            assert line["reason"]
            assert not offline_track_path(store, line["track_id"]).exists()


def test_a_track_whose_only_results_are_other_recordings_is_rejected_once(tmp_path):
    # #371: own outcome with a reason, searched but not matched, not retried
    store, search, decoder, durations = _probe_world(tmp_path)
    search.results["Band A Song A"] = [
        SearchCandidate("yt1", 30.0, "Another Tune", "Band A"),
        SearchCandidate("yt2", 30.5, "Song A (cover)", "Band A fan"),
        SearchCandidate("yt3", 90.0, "Song A", "Band A"),
    ]

    _run(store, search, decoder, durations)
    _run(store, search, decoder, durations)

    line = {x["track_id"]: x for x in _journal(store)}["spotify:aaa"]
    assert line["outcome"] == "title_rejected"
    assert line["reason"] == "yt1: other title; yt2: other version (cover)"
    assert line["candidate_durations_s"] == [30.0, 30.5, 90.0]
    assert search.queries.count("Band A Song A") == 1
    assert not {"yt1", "yt2", "yt3"} & set(decoder.decoded)
    report = offline_report(store)
    assert (report.searched, report.matched) == (5, 2)


def test_duration_lookup_failure_is_journaled_not_fatal(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    del durations["bbb"]

    _run(store, search, decoder, durations)

    by_track = {line["track_id"]: line for line in _journal(store)}
    assert by_track["spotify:bbb"]["outcome"] == "unmatched"
    assert by_track["spotify:bbb"]["reason"].startswith("duration_lookup_failed")
    assert "Band B Song B" not in search.queries


def test_rerun_resumes_the_same_sample_without_searching_again(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    _run(store, search, decoder, durations)
    first_queries = list(search.queries)

    search.queries.clear()
    _run(store, search, decoder, durations, sample_size=10)

    assert first_queries
    assert search.queries == []
    assert len(_journal(store)) == 6


def test_quiet_decode_is_silent_by_its_raw_level_before_any_gain(tmp_path):
    # raw RMS ~0.0035 is under the 0.01 gate; normalised it would be far over
    store, search, decoder, durations = _probe_world(tmp_path)
    decoder.frames["ytA"] = AudioFrame(samples=_tone(30.0, amp=0.005), sample_rate=SR)

    _run(store, search, decoder, durations)

    by_track = {line["track_id"]: line for line in _journal(store)}
    assert by_track["spotify:aaa"]["outcome"] == "silent"
    assert not offline_track_path(store, "spotify:aaa").exists()


def test_a_decode_shorter_than_its_video_is_short_and_probed_again(tmp_path):
    # ytA is a 31.5 s video: 5 s of it is a stream that stopped early
    store, search, decoder, durations = _probe_world(tmp_path)
    whole = decoder.frames["ytA"]
    decoder.frames["ytA"] = AudioFrame(samples=_tone(5.0), sample_rate=SR)
    _run(store, search, decoder, durations)

    assert read_offline_journal(store)["spotify:aaa"]["outcome"] == "short"
    assert not offline_track_path(store, "spotify:aaa").exists()
    report = offline_report(store)
    assert (report.searched, report.matched) == (5, 3)  # the video was found all the same

    search.queries.clear()
    decoder.frames["ytA"] = whole
    _run(store, search, decoder, durations)

    assert search.queries == ["Band A Song A"]
    assert read_offline_journal(store)["spotify:aaa"]["outcome"] == "ok"


def test_rerun_probes_only_the_tracks_missing_from_the_journal(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    _run(store, search, decoder, durations)
    path = offline_journal_path(store)
    kept = [line for line in _journal(store) if line["track_id"] != "spotify:bbb"]
    path.write_text("".join(json.dumps(line) + "\n" for line in kept), encoding="utf-8")

    search.queries.clear()
    _run(store, search, decoder, durations)

    assert search.queries == ["Band B Song B"]
    assert {line["track_id"] for line in _journal(store)} >= {"spotify:aaa", "spotify:bbb"}


def test_rerun_with_another_sample_size_or_seed_is_refused(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    _run(store, search, decoder, durations)

    with pytest.raises(ValueError, match="sample"):
        _run(store, search, decoder, durations, sample_size=5)
    with pytest.raises(ValueError, match="seed"):
        run_offline_probe(
            store,
            sample_size=10,
            seed=1,
            search=search,
            decoder=decoder,
            spotify_duration_s=lambda sid: durations[sid],
            embedder=MeanBandEmbedder(),
        )


class FailingSearch(FakeSearch):
    def search(self, query: str) -> list[SearchCandidate]:
        self.queries.append(query)
        raise SearchFailedError("HTTP 429")


def test_rerun_retries_tracks_whose_lookup_or_search_failed(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    failing = FailingSearch({})
    lookups = {"bbb": 0}

    def flaky_duration(sid):
        if sid == "bbb" and lookups["bbb"] == 0:
            lookups["bbb"] += 1
            raise ConnectionError("reset")
        return durations[sid]

    def run(s):
        return run_offline_probe(
            store,
            sample_size=10,
            seed=0,
            search=s,
            decoder=decoder,
            spotify_duration_s=flaky_duration,
            embedder=MeanBandEmbedder(),
        )

    run(failing)
    first = {line["track_id"]: line for line in _journal(store)}
    assert first["spotify:aaa"]["reason"].startswith("search_failed")
    assert first["spotify:bbb"]["reason"].startswith("duration_lookup_failed")

    run(search)

    report = offline_report(store)
    assert report.outcomes.get("ok") == 1
    assert "Band A Song A" in search.queries
    assert "Band B Song B" in search.queries
    # the track without a Spotify id is a final rejection, not retried
    assert all("Band D" not in q for q in search.queries)


class _ScriptedDecoder(FakeDecoder):
    """Fails one video with a given reason until ``fixed``, then decodes it."""

    def __init__(self, frames, failing: str, reason: str) -> None:
        super().__init__(frames, unavailable={"ytE"})
        self.failing, self.reason, self.fixed = failing, reason, False

    def decode(self, youtube_id: str) -> AudioFrame:
        if youtube_id == self.failing and not self.fixed:
            self.decoded.append(youtube_id)
            raise VideoUnavailableError(self.reason)
        return super().decode(youtube_id)


@pytest.mark.parametrize(
    "reason",
    [
        "ytA: ffmpeg decode failed: exit status 3436169992: Server returned 403 Forbidden",
        # the line the first full run wrote, before the reason was shortened
        "ytA: ffmpeg decode failed: Command '['ffmpeg', '-i', 'https://rr1.googlevideo.com/"
        "videoplayback?ip=1.2.3.4']' returned non-zero exit status 3436169992.",
        "ytA: ERROR: [youtube] ytA: Sign in to confirm you\u2019re not a bot.",
    ],
)
def test_rerun_retries_an_old_unavailable_line_for_a_stream_failure(tmp_path, reason):
    store, search, decoder, durations = _probe_world(tmp_path)
    scripted = _ScriptedDecoder(decoder.frames, failing="ytA", reason=reason)
    _run(store, search, scripted, durations)
    assert {e["track_id"]: e["outcome"] for e in _journal(store)}["spotify:aaa"] == "unavailable"

    search.queries.clear()
    scripted.decoded.clear()
    scripted.fixed = True
    _run(store, search, scripted, durations)

    # only the stream failure is probed again; ytE (gone) stays rejected
    assert search.queries == ["Band A Song A"]
    assert scripted.decoded == ["ytA"]
    last = read_offline_journal(store)
    assert last["spotify:aaa"]["outcome"] == "ok"
    assert last["spotify:eee"]["outcome"] == "unavailable"


def test_a_temporary_decode_failure_is_journaled_apart_and_probed_again(tmp_path, monkeypatch):
    store, search, decoder, durations = _probe_world(tmp_path)
    source = YtDlpStreamDecodeSource(sample_rate=SR)

    def _fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg", stderr=b"Server returned 403 Forbidden")

    class _YoutubeDL:
        def __init__(self, opts) -> None: ...
        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def extract_info(self, url, download=False):
            return {"url": "https://example.invalid/stream"}

    class _FirstRun(FakeDecoder):
        def decode(self, youtube_id: str) -> AudioFrame:
            return source.decode(youtube_id) if youtube_id == "ytA" else super().decode(youtube_id)

    utils = types.SimpleNamespace(DownloadError=type("DownloadError", (Exception,), {}))
    monkeypatch.setitem(
        sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_YoutubeDL, utils=utils)
    )
    monkeypatch.setattr(subprocess, "run", _fail)
    _run(store, search, _FirstRun(decoder.frames, unavailable={"ytE"}), durations)
    assert read_offline_journal(store)["spotify:aaa"]["outcome"] == "decode_failed"
    report = offline_report(store)
    assert (report.searched, report.matched) == (5, 3)  # the video was found all the same

    search.queries.clear()
    _run(store, search, decoder, durations)

    assert search.queries == ["Band A Song A"]
    assert read_offline_journal(store)["spotify:aaa"]["outcome"] == "ok"


def test_report_redacts_stream_urls_in_rejection_reasons(tmp_path):
    store = UserStore(root=tmp_path)
    path = offline_journal_path(store)
    path.parent.mkdir(parents=True)
    reason = (
        "ytA: ffmpeg decode failed: Command '['ffmpeg', '-i', "
        "'https://rr1.googlevideo.com/videoplayback?ip=1.2.3.4&sig=AB', '-']' "
        "returned non-zero exit status 1."
    )
    entry = {"track_id": "spotify:aaa", "outcome": "unavailable", "reason": reason}
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    report = offline_report(store)
    text = format_offline_report(report)

    assert report.outcomes == {"decode_failed": 1}  # an old line, read by its reason (#341)
    assert (
        "spotify:aaa -- decode_failed -- ytA: ffmpeg decode failed: Command '['ffmpeg', '-i', "
        "'<url> '-']' returned non-zero exit status 1." in text
    )
    assert "1.2.3.4" not in text


def test_a_truncated_last_journal_line_does_not_block_resume_or_report(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    _run(store, search, decoder, durations)
    path = offline_journal_path(store)
    kept = [line for line in _journal(store) if line["track_id"] != "spotify:bbb"]
    body = "".join(json.dumps(line) + "\n" for line in kept)
    path.write_text(body + '{"track_id": "spotify:bbb", "outc', encoding="utf-8")

    search.queries.clear()
    _run(store, search, decoder, durations)

    assert search.queries == ["Band B Song B"]
    assert offline_report(store).journaled == 6
    assert _journal_lines_parse_except_the_truncated_one(path) == 6


def _journal_lines_parse_except_the_truncated_one(path) -> int:
    good = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            json.loads(raw)
        except json.JSONDecodeError:
            assert raw.startswith('{"track_id": "spotify:bbb", "outc')
            continue
        good += 1
    return good


def test_a_failed_track_write_leaves_no_file_behind(tmp_path, monkeypatch):
    store, search, decoder, durations = _probe_world(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", boom)
    with pytest.raises(OSError):
        _run(store, search, decoder, durations)

    offline = offline_track_path(store, "spotify:aaa").parent
    assert not offline.exists() or not any(offline.iterdir())


def test_run_refuses_a_participant_root_and_sends_no_query(tmp_path):
    store = UserStore(root=tmp_path / "participants" / "p1")
    t = TrackRef(spotify_id="aaa", name="Song A", artist="Band A")
    _write_history(store, _events(t, 3))
    search = FakeSearch({})

    with pytest.raises(PermissionError):
        _run(store, search, FakeDecoder({}), {"aaa": 30.0})

    assert search.queries == []


def test_run_searches_only_this_roots_history(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    other = UserStore(root=tmp_path / "someone")
    _write_history(other, _events(TrackRef(spotify_id="zzz", name="Z", artist="Other"), 5))

    _run(store, search, decoder, durations)

    assert search.queries
    assert all("Other" not in q for q in search.queries)


# --------------------------------------------------------------------------- #
# report


def _journal_ok(store: UserStore, n_ok: int, n_rejected: int) -> None:
    path = offline_journal_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for i in range(n_ok):
            fh.write(json.dumps({"track_id": f"spotify:ok{i}", "outcome": "ok"}) + "\n")
        for i in range(n_rejected):
            fh.write(
                json.dumps(
                    {
                        "track_id": f"spotify:bad{i}",
                        "outcome": "duration_rejected",
                        "reason": "no result within 2.0 s",
                    }
                )
                + "\n"
            )


@pytest.mark.parametrize(
    ("valid", "label"),
    [
        (299, "no conclusion"),
        (300, "preliminary"),
        (999, "preliminary"),
        (1000, "rule applies"),
    ],
)
def test_report_labels_the_offline_sample_size(tmp_path, valid, label):
    store = UserStore(root=tmp_path)
    _journal_ok(store, valid, 0)
    assert offline_report(store).label == label


def test_report_prints_match_rate_and_every_rejected_track(tmp_path):
    store = UserStore(root=tmp_path)
    _journal_ok(store, 3, 1)
    # a track that never reached the search is rejected but not in the match rate
    with offline_journal_path(store).open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"track_id": "name:x\x1fy", "outcome": "unmatched", "reason": "no_spotify_id"}
            )
            + "\n"
        )

    report = offline_report(store)
    text = format_offline_report(report)

    assert report.valid == 3
    assert report.match_rate == pytest.approx(0.75)
    assert "no_spotify_id" in text
    assert "75.0%" in text
    assert "spotify:bad0" in text
    assert "no result within 2.0 s" in text
    assert "no conclusion" in text


def test_match_rate_counts_every_outcome_by_the_documented_definition(tmp_path):
    # searched: ok, duration_rejected, no_results, unavailable, silent (5);
    # matched: ok, unavailable, silent (3); no_spotify_id never searched
    store, search, decoder, durations = _probe_world(tmp_path)
    _run(store, search, decoder, durations)

    report = offline_report(store)

    assert (report.searched, report.matched) == (5, 3)
    assert report.match_rate == pytest.approx(0.6)


def test_match_rate_leaves_out_a_failed_duration_lookup(tmp_path):
    store, search, decoder, durations = _probe_world(tmp_path)
    del durations["bbb"]
    _run(store, search, decoder, durations)

    report = offline_report(store)

    assert (report.searched, report.matched) == (4, 3)
