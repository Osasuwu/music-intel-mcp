"""One recording per track, and only of that track (friends' collector, #265).

The player is simulated second by second: each track has its own sound level,
so a recording that took in a neighbour shows it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.inference import EMBEDDING_SPACE_VERSION
from music_intel_mcp.shared_base import analysis_items
from music_intel_mcp.store import UserStore
from music_intel_mcp.track_capture import (
    BLOCK_S,
    MAX_TRACK_S,
    WINDOW_S,
    PlayingTrack,
    SmallBatchEmbedder,
    TrackCollector,
    blocks_path,
)

KEY = "name:song\x1fartist"
RATE = 100  # samples per second: enough to tell tracks apart


def track(name: str) -> PlayingTrack:
    return PlayingTrack(title=name, artist="Artist", app_id="Spotify.exe")


class Player:
    """Plays ``timeline``: ``(track or None, seconds, level)``. Reading a
    second of sound is what moves the time on, and the title lags behind the
    sound by ``title_lag`` seconds."""

    def __init__(self, *timeline, title_lag: float = 0.0) -> None:
        self.timeline = timeline
        self.title_lag = title_lag
        self.now = 0.0
        self.open_captures = 0

    def _at(self, moment: float):
        for playing, seconds, level in self.timeline:
            if moment < seconds:
                return playing, level
            moment -= seconds
        return None, 0.0

    @property
    def over(self) -> bool:
        return self.now > sum(seconds for _, seconds, _ in self.timeline) + 5

    # Playback
    def playing(self):
        return self._at(max(0.0, self.now - self.title_lag))[0]

    def open_capture(self, _track):
        return self

    # LoopbackSource
    def start(self):
        self.open_captures += 1

    def stop(self):
        self.open_captures -= 1

    def read(self, duration_s):
        moments = self.now + np.arange(int(duration_s * RATE)) / RATE
        self.now += duration_s
        levels = [self._at(m)[1] for m in moments if self._at(m)[0] is not None]
        return AudioFrame(np.repeat(np.array(levels, dtype=np.float32)[:, None], 2, axis=1), RATE)


def embed(pcm, _rate):
    """The mean level in every dimension: the "sound" of this simulation."""
    level = float(pcm.mean())
    return np.full(1280, level), level


def fingerprint(pcm, _rate):
    return [len(pcm)], len(pcm) / RATE


@pytest.fixture
def listen(tmp_path):
    def run(player, *, active=lambda: True, **parts):
        store = UserStore(root=tmp_path)
        collector = TrackCollector(
            playback=player,
            store=store,
            embed=parts.get("embed", embed),
            fingerprint=parts.get("fingerprint", fingerprint),
            active=active,
            clock=lambda: player.now,
        )
        outcomes = []
        while not player.over:
            outcomes.append(collector.poll())
            player.now += 1.0
        assert player.open_captures == 0
        return store, [outcome for outcome in outcomes if outcome is not None]

    return run


def records(store):
    return {r.provenance["raw_title"]: r for r in store.list_audio_analyses()}


BEFORE = (track("before"), 10, 0.9)


def test_a_track_is_recorded_from_its_start_and_only_it(listen):
    player = Player(BEFORE, (track("Song"), 200, 0.2), (track("after"), 60, 0.9), title_lag=1.0)
    store, outcomes = listen(player)

    record = records(store)["Song"]
    assert np.allclose(record.embedding, 0.2, atol=0.01)
    assert (record.window_start_s, record.window_len_s, record.capture_source) == (
        0.0,
        WINDOW_S,
        "live",
    )
    assert record.model_version == EMBEDDING_SPACE_VERSION
    assert record.track_id == KEY
    assert outcomes == ["recorded", "too short"]


def test_a_skipped_track_leaves_nothing_and_the_next_one_is_itself(listen):
    """#368."""
    player = Player(BEFORE, (track("skipped"), 60, 0.9), (track("Song"), 200, 0.2))
    store, outcomes = listen(player)

    assert list(records(store)) == ["Song"]
    assert np.allclose(records(store)["Song"].embedding, 0.2, atol=0.01)
    assert outcomes == ["too short", "recorded"]


@pytest.mark.parametrize(
    "timeline",
    [
        [(track("Song"), 200, 0.2)],  # already playing when the app starts
        [BEFORE, (None, 60, 0.0), (track("Song"), 200, 0.2)],  # resumed after a pause
    ],
)
def test_a_track_whose_start_was_not_heard_is_left_alone(listen, timeline):
    store, outcomes = listen(Player(*timeline))
    assert records(store) == {}
    assert outcomes == []


def test_the_short_silence_between_tracks_is_not_a_pause(listen):
    store, _ = listen(Player(BEFORE, (None, 2, 0.0), (track("Song"), 200, 0.2)))
    assert list(records(store)) == ["Song"]


@pytest.mark.parametrize(
    ("seconds", "level", "reason"),
    [
        (WINDOW_S + 2, 0.2, "too short"),  # whole, but its last seconds are not sure
        (3, 0.2, "too short"),  # over before a second of it was sure
        (MAX_TRACK_S + 60, 0.2, "too long"),
        (200, 0.001, "too quiet"),
    ],
)
def test_what_is_not_a_whole_audible_track_is_dropped(listen, seconds, level, reason):
    store, outcomes = listen(Player(BEFORE, (track("x"), seconds, level)))
    assert records(store) == {}
    assert outcomes == [reason]


def test_a_quiet_track_is_dropped_before_the_model_sees_it(listen):
    seen = []

    def watching(pcm, rate):
        seen.append(pcm)
        return embed(pcm, rate)

    listen(Player(BEFORE, (track("x"), 200, 0.001)), embed=watching)
    assert seen == []


def test_playing_on_another_device_gives_no_sound_and_no_record(listen):
    class Remote(Player):
        def read(self, duration_s):
            self.now += duration_s
            return AudioFrame(np.zeros((0, 2), dtype=np.float32), RATE)

    store, outcomes = listen(Remote(BEFORE, (track("x"), 200, 0.2)))
    assert records(store) == {}
    assert outcomes == ["no sound"]


@pytest.mark.parametrize(("lost_at", "recorded"), [(60, []), (150, ["Song"])])
def test_lost_sound_ends_the_recording_and_is_not_spliced_over(listen, lost_at, recorded):
    """The loopback helper died, or the app moved to another device."""

    class Faulty(Player):
        def read(self, duration_s):
            frame = super().read(duration_s)
            lost = lost_at < self.now - BEFORE[1] < lost_at + 10
            return AudioFrame(frame.samples[:0], RATE) if lost else frame

    store, _ = listen(Faulty(BEFORE, (track("Song"), 400, 0.2)))
    assert list(records(store)) == recorded


def test_a_track_is_recorded_once(listen):
    player = Player(BEFORE, (track("Song"), 200, 0.2), BEFORE, (track("Song"), 200, 0.5))
    store, outcomes = listen(player)
    assert np.allclose(records(store)["Song"].embedding, 0.2, atol=0.01)
    assert outcomes == ["recorded", "too short", "already here"]


def test_a_pause_in_the_menu_stops_the_recording_at_once(listen):
    player = Player(BEFORE, (track("Song"), 400, 0.2))
    store, outcomes = listen(player, active=lambda: player.now < 200)
    assert records(store) == {}
    assert outcomes == ["paused"]


def test_every_block_of_the_track_is_kept_for_another_window(listen):
    song, seconds = track("Song"), 200
    store, _ = listen(Player(BEFORE, (song, 60, 0.2), (song, seconds - 60, 0.6)))

    with np.load(blocks_path(store, KEY)) as kept:
        levels = kept["embeddings"][:, 0]
        assert kept["block_len_s"] == BLOCK_S
    # 200 s, less the few seconds of tail, hold nine whole blocks of 20.48 s.
    assert len(levels) == int((seconds - 4) / BLOCK_S)
    assert np.allclose(levels[:2], 0.2, atol=0.01)
    assert np.allclose(levels[3:], 0.6, atol=0.01)


def test_a_silent_block_keeps_its_place(listen):
    song = track("Song")
    store, _ = listen(Player(BEFORE, (song, 130, 0.2), (song, 40, 0.0), (song, 60, 0.2)))
    with np.load(blocks_path(store, KEY)) as kept:
        silent = np.isnan(kept["embeddings"]).all(axis=1)
    assert silent.tolist() == [False] * 7 + [True] + [False] * 3


def test_a_missing_fingerprint_does_not_cost_the_record(listen):
    def broken(_pcm, _rate):
        raise RuntimeError("fpcalc exited 1")

    store, outcomes = listen(Player(BEFORE, (track("Song"), 200, 0.2)), fingerprint=broken)
    assert outcomes == ["recorded"]
    assert store.read_fingerprint(KEY) is None


def test_the_record_is_one_the_shared_base_takes(listen):
    store, _ = listen(Player(BEFORE, (track("Песня (feat. X)"), 200, 0.2)))
    [item] = analysis_items(store.audio_analysis_dir, store.fingerprints_dir, tag="root")
    wire = item.load()
    assert (wire.title, wire.artist) == ("Песня (feat. X)", "Artist")
    assert (wire.window_start_s, wire.window_len_s) == (0.0, 120.0)
    assert wire.fingerprint is not None
    # What the file knows and the wire does not: the time and the volume.
    [path] = store.audio_analysis_dir.glob("*.json")
    local = json.loads(path.read_text(encoding="utf-8"))
    assert local["provenance"]["captured_at"] and local["input_rms"]
    assert not {"captured_at", "input_rms", "provenance"} & set(wire.model_dump())


def test_small_batches_give_the_vector_of_one_batch():
    class Model:
        batches: list[int] = []

        def embed_patches(self, patches):
            self.batches.append(len(patches))
            return patches.mean(axis=2)  # per patch, as the model does

    rng = np.random.default_rng(0)
    pcm = rng.normal(scale=0.1, size=(16000 * 60, 2)).astype(np.float32)
    from music_intel_mcp.inference import _mel_patches

    embedding, input_rms = SmallBatchEmbedder(Model())(pcm, 16000)
    patches, whole_rms = _mel_patches(pcm, 16000)

    assert np.allclose(embedding, patches.mean(axis=2).mean(axis=0))
    assert input_rms == whole_rms
    assert max(Model.batches) <= 8 and sum(Model.batches) == len(patches)
