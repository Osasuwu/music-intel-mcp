"""Run control inside ``process_replay_queue`` (#279): one ``control()``
source polled in the queue and capture loops, stop rules over attempt
outcomes, exceptions as journaled outcomes, keep-awake held only while a
capture is in progress, and a journaled stop reason.

Fakes only: a scripted control source, a capture whose signal the driver
picks per track, and a keep-awake fake that records whether it is held.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from music_intel_mcp.automated_playback import TrackSkipped
from music_intel_mcp.capture import AudioFrame
from music_intel_mcp.inference import ClassifierResult, InMemoryClassifier, InMemoryEmbeddingModel
from music_intel_mcp.models import TrackRef
from music_intel_mcp.replay_capture import (
    PlayYielded,
    journal_handled_track_ids,
    process_replay_queue,
    replay_journal_path,
    replay_ledger_path,
    summarize_replay_journal,
)
from music_intel_mcp.replay_control import (
    ES_CONTINUOUS,
    ES_SYSTEM_REQUIRED,
    FAILURE_STREAK_LIMIT,
    SILENT_STREAK_LIMIT,
    RunControl,
    WindowsKeepAwake,
)
from music_intel_mcp.store import UserStore

_EMPTY = np.zeros((0, 1), dtype=np.float32)


def _tone(n: int = 800) -> np.ndarray:
    t = np.arange(n) / 16000
    return (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)


class _KeepAwake:
    def __init__(self) -> None:
        self.held = False
        self.events: list[str] = []

    def acquire(self) -> None:
        self.held = True
        self.events.append("acquire")

    def release(self) -> None:
        self.held = False
        self.events.append("release")


class _Capture:
    """Signal per track, chosen by the driver on ``play``: ``loud`` gives a
    0.05 s tone per read, ``quiet`` zeros, ``short`` one tone frame then
    nothing, ``rate`` an 8 kHz frame, ``read_error`` raises. Records whether
    keep-awake was held at every read."""

    def __init__(self, keep_awake: _KeepAwake | None = None, *, start_error: bool = False):
        self.mode = "loud"
        self.keep_awake = keep_awake
        self.held_at_read: list[bool] = []
        self.start_error = start_error
        self._short_sent = False

    def start(self) -> None:
        self._short_sent = False
        if self.start_error:
            raise OSError("loopback device gone")

    def read(self, duration_s: float) -> AudioFrame:
        if self.keep_awake is not None:
            self.held_at_read.append(self.keep_awake.held)
        if self.mode == "read_error":
            raise RuntimeError("WASAPI read failed")
        if self.mode == "rate":
            return AudioFrame(samples=_tone(400), sample_rate=8000)
        if self.mode == "quiet":
            return AudioFrame(samples=np.zeros((800, 1), dtype=np.float32), sample_rate=16000)
        if self.mode == "short":
            if self._short_sent:
                return AudioFrame(samples=_EMPTY, sample_rate=16000)
            self._short_sent = True
            return AudioFrame(samples=_tone(400), sample_rate=16000)
        return AudioFrame(samples=_tone(), sample_rate=16000)

    def stop(self) -> None: ...


class _Driver:
    """Track name prefix picks the behaviour: ``busy`` -> TrackSkipped,
    ``boom`` -> RuntimeError from play, ``yield`` -> PlayYielded on the
    track's first play and a loud capture after, otherwise sets the capture
    mode named by the prefix (``loud``/``quiet``/``short``/``rate``/
    ``read_error``)."""

    def __init__(self, capture: _Capture, *, pause_error: bool = False) -> None:
        self.capture = capture
        self.pause_error = pause_error
        self.played: list[str] = []
        self.pauses = 0

    def play(self, track: TrackRef) -> None:
        first = track.name not in self.played
        self.played.append(track.name)
        kind = track.name.split("-")[0]
        if kind == "busy":
            raise TrackSkipped("device busy")
        if kind == "boom":
            raise RuntimeError("player crashed")
        if kind == "yield":
            if first:
                raise PlayYielded("account_busy")
            kind = "loud"
        self.capture.mode = kind

    def pause(self) -> None:
        self.pauses += 1
        if self.pause_error:
            raise ConnectionError("pause call failed")


class _Source:
    """Scripted control source; ``continue`` once the script runs out. Logs
    whether keep-awake was held at every call."""

    def __init__(self, script: list[str], keep_awake: _KeepAwake | None = None) -> None:
        self.script = list(script)
        self.keep_awake = keep_awake
        self.calls: list[tuple[str, bool | None]] = []

    def __call__(self) -> str:
        value = self.script.pop(0) if self.script else "continue"
        self.calls.append((value, self.keep_awake.held if self.keep_awake else None))
        return value


def _t(name: str, i: int = 0) -> TrackRef:
    return TrackRef(mbid=f"M-{name}-{i}", name=f"{name}-{i}", artist="A")


def _run(store, queue, *, capture, driver, keep_awake=None, source=None, **kw):
    duration = kw.pop("duration", 0.05)
    return process_replay_queue(
        queue=queue,
        track_duration_s=lambda t: duration,
        capture=capture,
        driver=driver,
        store=store,
        capture_route="per_app_output",
        journal_path=replay_journal_path(store),
        embedding_model=InMemoryEmbeddingModel(vector=np.array([0.1], dtype=np.float32)),
        classifier=InMemoryClassifier(result=ClassifierResult(tags={"g": 0.9})),
        max_window_s=kw.pop("max_window_s", 0.05),
        poll_interval_s=kw.pop("poll_interval_s", 0.01),
        max_silence_wait_s=kw.pop("max_silence_wait_s", 0.02),
        keep_awake=keep_awake or _KeepAwake(),
        control_source=source,
        pause_poll_s=0.0,
        sleep=lambda s: None,
        **kw,
    )


def _journal(store: UserStore) -> list[dict]:
    path = replay_journal_path(store)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _stop_line(store: UserStore) -> dict:
    runs = [e for e in _journal(store) if e["track_id"] == "__run__"]
    assert len(runs) == 1
    assert runs[0]["outcome"] == "run_stopped"
    return runs[0]


# --- AC1: one control() source; pause handled inside it ------------------ #


def test_run_control_hides_pause_from_the_loops():
    driver = _Driver(_Capture())
    keep_awake = _KeepAwake()
    keep_awake.acquire()
    sleeps: list[float] = []
    control = RunControl(
        _Source(["pause", "pause", "continue"]),
        driver=driver,
        keep_awake=keep_awake,
        pause_poll_s=2.0,
        sleep=sleeps.append,
    )

    assert control.poll() == "continue"
    assert control.pause_epoch == 1
    assert driver.pauses == 1
    assert keep_awake.held is False
    assert sleeps == [2.0, 2.0]


def test_each_pause_keeps_the_reason_it_started_with():
    # #325: the account reads busy when the pause starts and quiet by the
    # time it ends; the attempt it interrupted must still say why.
    reason = {"now": "account_busy"}
    script = ["pause", "pause", "continue", "pause", "continue"]

    def source() -> str:
        value = script.pop(0)
        if value == "continue":
            reason["now"] = None  # the account went quiet, the pause ends
        return value

    control = RunControl(
        source,
        driver=_Driver(_Capture()),
        keep_awake=_KeepAwake(),
        pause_poll_s=0.0,
        sleep=lambda s: None,
        pause_reason=lambda: reason["now"],
    )

    assert control.poll() == "continue"
    assert control.last_pause_reason == "account_busy"
    # A later pause for no named reason (a guard) does not inherit it.
    assert control.poll() == "continue"
    assert control.last_pause_reason is None


def test_a_pause_whose_reason_cannot_be_read_still_pauses_and_names_no_stale_reason():
    driver = _Driver(_Capture())
    reasons = iter(["account_busy"])

    def pause_reason() -> str:
        return next(reasons)  # the second read raises StopIteration

    control = RunControl(
        _Source(["pause", "continue", "pause", "continue"]),
        driver=driver,
        keep_awake=_KeepAwake(),
        pause_poll_s=0.0,
        sleep=lambda s: None,
        pause_reason=pause_reason,
    )

    assert control.poll() == "continue"
    assert control.poll() == "continue"
    assert control.pause_epoch == 2
    assert driver.pauses == 2
    assert control.last_pause_reason is None


def test_a_stop_during_a_pause_comes_out_as_stop():
    control = RunControl(
        _Source(["pause", "stop"]),
        driver=_Driver(_Capture()),
        keep_awake=_KeepAwake(),
        pause_poll_s=0.0,
        sleep=lambda s: None,
    )

    assert control.poll() == "stop"


def test_a_pause_mid_capture_yields_releases_keep_awake_and_requeues(tmp_path):
    store = UserStore(root=tmp_path)
    keep_awake = _KeepAwake()
    capture = _Capture(keep_awake)
    # queue poll, silence-wait poll, then pause twice during the window fill
    source = _Source(["continue", "continue", "pause", "pause", "continue"], keep_awake)

    results = _run(
        store,
        [_t("loud")],
        capture=capture,
        driver=_Driver(capture),
        keep_awake=keep_awake,
        source=source,
        duration=0.1,
        max_window_s=0.1,
    )

    assert [r.outcome for r in results] == ["yielded", "ok"]
    # every source call made while paused (the 2nd "pause" and the
    # "continue" that ends it) saw keep-awake released
    assert [held for _, held in source.calls[3:5]] == [False, False]
    # and every capture read, before and after the pause, held it
    assert capture.held_at_read and all(capture.held_at_read)
    assert keep_awake.held is False
    assert [(e["outcome"], e["reason"]) for e in _journal(store) if e["outcome"] == "requeued"] == [
        ("requeued", "yielded")
    ]


def test_a_pause_mid_capture_journals_the_reason_it_paused_for(tmp_path):
    store = UserStore(root=tmp_path)
    source = _Source(["continue", "continue", "pause", "continue"])

    results = _run(
        store,
        [_t("loud")],
        capture=(capture := _Capture()),
        driver=_Driver(capture),
        source=source,
        duration=0.1,
        max_window_s=0.1,
        pause_reason=lambda: "account_busy",
    )

    assert [(r.outcome, r.reason) for r in results] == [("yielded", "account_busy"), ("ok", None)]
    yielded = [e for e in _journal(store) if e["outcome"] == "yielded"]
    assert [e["reason"] for e in yielded] == ["account_busy"]


def test_a_pause_with_no_named_reason_journals_the_organic_yield(tmp_path):
    store = UserStore(root=tmp_path)
    source = _Source(["continue", "continue", "pause", "continue"])

    results = _run(
        store,
        [_t("loud")],
        capture=(capture := _Capture()),
        driver=_Driver(capture),
        source=source,
        duration=0.1,
        max_window_s=0.1,
        pause_reason=lambda: None,
    )

    assert [(r.outcome, r.reason) for r in results][0] == ("yielded", "organic session playing")


def test_a_stop_from_control_mid_capture_ends_the_attempt_and_the_run(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    queue = [_t("loud", 1), _t("loud", 2)]

    results = _run(
        store,
        queue,
        capture=capture,
        driver=_Driver(capture),
        source=_Source(["continue", "stop"]),
        account="replay-acct",
        ledger_path=replay_ledger_path(store),
    )

    assert [r.outcome for r in results] == ["stopped"]
    assert store.list_audio_analyses() == []
    assert queue == [_t("loud", 2)]  # the stopped track is not requeued
    assert _stop_line(store)["reason"] == "control_stop"
    assert len(replay_ledger_path(store).read_text(encoding="utf-8").splitlines()) == 1


def test_a_stop_stays_a_stop_when_the_driver_pause_fails(tmp_path):
    """Review finding: ``driver.pause()`` raising on the stop path is logged,
    like in ``RunControl.poll()``; the attempt still ends ``stopped`` and the
    run halts, even though the source reports ``stop`` only once."""
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture, pause_error=True)
    queue = [_t("loud", 1), _t("loud", 2)]

    results = _run(
        store,
        queue,
        capture=capture,
        driver=driver,
        source=_Source(["continue", "stop"]),
        requeue_limit=1,
    )

    assert [r.outcome for r in results] == ["stopped"]
    assert driver.played == ["loud-1"]
    assert driver.pauses == 1  # attempted once on the stop path, not again in finally
    assert queue == [_t("loud", 2)]
    assert [e["outcome"] for e in _journal(store) if e["outcome"] == "error"] == []
    assert _stop_line(store)["reason"] == "control_stop"


def test_a_failing_keep_awake_release_does_not_end_the_run(tmp_path):
    store = UserStore(root=tmp_path)
    keep_awake = _KeepAwake()

    def _boom() -> None:
        raise OSError("SetThreadExecutionState failed")

    keep_awake.release = _boom  # type: ignore[method-assign]
    capture = _Capture()

    results = _run(
        store,
        [_t("loud", 1), _t("loud", 2)],
        capture=capture,
        driver=_Driver(capture),
        keep_awake=keep_awake,
    )

    assert [r.outcome for r in results] == ["ok", "ok"]
    assert _stop_line(store)["reason"] == "queue_empty"


def test_a_stop_before_a_track_plays_nothing(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture)

    results = _run(store, [_t("loud")], capture=capture, driver=driver, source=_Source(["stop"]))

    assert results == []
    assert driver.played == []
    assert _stop_line(store)["reason"] == "control_stop"


# --- #325: the playback check near the end of the window ----------------- #


class _CountingCapture(_Capture):
    """Counts reads; the first ``quiet_reads`` of them are zeros."""

    def __init__(self, *, quiet_reads: int = 0) -> None:
        super().__init__()
        self.reads = 0
        self.quiet_reads = quiet_reads

    def read(self, duration_s: float) -> AudioFrame:
        self.reads += 1
        if self.reads <= self.quiet_reads:
            return AudioFrame(samples=np.zeros((800, 1), dtype=np.float32), sample_rate=16000)
        return super().read(duration_s)


def test_a_capture_whose_playback_check_fails_is_discarded_and_yields(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture)
    answers = ["takeover"]
    checked: list[str] = []

    def confirm(track: TrackRef) -> str | None:
        checked.append(track.name)
        return answers.pop(0) if answers else None

    results = _run(store, [_t("loud")], capture=capture, driver=driver, confirm_playback=confirm)

    assert [(r.outcome, r.reason) for r in results] == [("yielded", "takeover"), ("ok", None)]
    assert checked == ["loud-0", "loud-0"]
    assert [(e["outcome"], e["reason"]) for e in _journal(store)] == [
        ("yielded", "takeover"),
        ("requeued", "yielded"),
        ("ok", None),
        ("run_stopped", "queue_empty"),
    ]
    assert driver.pauses == 2


@pytest.mark.parametrize(
    ("duration", "max_window_s", "quiet_reads", "reads_at_check"),
    [
        # Whole track (10 s, inside the 120 s window): 5 s before its end,
        # while it still plays -- at its end the player may already have
        # stopped or moved on. 0.05 s per read: 5 s in = 100 reads.
        (10.0, 120.0, 0, 100),
        # A track that exactly fills the window is still whole.
        (10.0, 10.0, 0, 100),
        # Truncated (10 s track, 2 s window): the track plays past the
        # window, so the check runs at the window's end, 40 reads in.
        (10.0, 2.0, 0, 40),
        # Cut by 1 s only: at the window's end the track is about to stop, so
        # the check still runs 5 s before the track's end.
        (10.0, 9.0, 0, 100),
        # 3 s of quiet start: the window opens on the first sound and so
        # closes after the track's end; the check stays 5 s before that end.
        (10.0, 120.0, 60, 100),
    ],
)
def test_the_playback_check_runs_at_the_windows_end_but_5_s_before_the_track_ends(
    tmp_path, duration, max_window_s, quiet_reads, reads_at_check
):
    store = UserStore(root=tmp_path)
    capture = _CountingCapture(quiet_reads=quiet_reads)
    reads_at: list[int] = []

    def confirm(track: TrackRef) -> str | None:
        reads_at.append(capture.reads)
        return None

    results = _run(
        store,
        [_t("loud")],
        capture=capture,
        driver=_Driver(capture),
        confirm_playback=confirm,
        duration=duration,
        max_window_s=max_window_s,
        poll_interval_s=0.05,  # what one read of the fake holds
        max_silence_wait_s=5.0,
    )

    assert [r.outcome for r in results] == ["ok"]
    assert reads_at == [reads_at_check]


def test_a_playback_check_that_raises_is_the_attempts_error(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()

    def confirm(track: TrackRef) -> str | None:
        raise ConnectionError("player endpoint down")

    results = _run(
        store, [_t("loud")], capture=capture, driver=_Driver(capture), confirm_playback=confirm
    )

    assert (results[0].outcome, results[0].reason) == (
        "error",
        "ConnectionError: player endpoint down",
    )


# --- AC2: five consecutive silent captures stop the run ------------------ #


def test_five_consecutive_silent_captures_stop_the_run(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    queue = [_t("quiet", i) for i in range(SILENT_STREAK_LIMIT + 1)]

    results = _run(store, queue, capture=capture, driver=_Driver(capture), requeue_limit=0)

    assert SILENT_STREAK_LIMIT == 5
    assert [r.outcome for r in results] == ["silent"] * 5
    assert len(queue) == 1
    assert _stop_line(store)["reason"] == "silent_streak"


def test_an_ok_resets_the_silent_streak(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    quiet = [_t("quiet", i) for i in range(8)]
    queue = quiet[:4] + [_t("loud")] + quiet[4:]

    results = _run(store, queue, capture=capture, driver=_Driver(capture), requeue_limit=0)

    assert [r.outcome for r in results].count("silent") == 8
    assert _stop_line(store)["reason"] == "queue_empty"


# --- AC3: three consecutive non-silent failures stop the run ------------- #


def test_three_mixed_non_silent_failures_stop_the_run(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    queue = [_t("busy"), _t("boom"), _t("rate"), _t("loud")]

    results = _run(
        store,
        queue,
        capture=capture,
        driver=_Driver(capture),
        requeue_limit=0,
        expected_sample_rate=16000,
    )

    assert FAILURE_STREAK_LIMIT == 3
    assert [r.outcome for r in results] == ["play_failed", "error", "sample_rate_mismatch"]
    assert queue == [_t("loud")]
    assert _stop_line(store)["reason"] == "failure_streak"


def test_short_captures_count_as_non_silent_failures(tmp_path):
    """Decision (Пётр, 16.11): a short capture is not a silent failure -- it
    counts toward the three-failure streak, not the five-silent one."""
    store = UserStore(root=tmp_path)
    capture = _Capture()
    queue = [_t("short", i) for i in range(4)]

    results = _run(store, queue, capture=capture, driver=_Driver(capture), requeue_limit=0)

    assert [r.outcome for r in results] == ["short"] * 3
    assert _stop_line(store)["reason"] == "failure_streak"


def test_a_play_that_yields_is_requeued_free_and_never_counts_as_a_failure(tmp_path):
    """#325: the account busy with someone else's playback is a yield, not a
    failure. More yields in a row than the failure limit leave the run going,
    each is requeued without spending the track's requeue, and nothing is
    paused for a play that never started (the pause would hit the owner)."""
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture)
    queue = [_t("yield", i) for i in range(FAILURE_STREAK_LIMIT + 1)]

    results = _run(store, queue, capture=capture, driver=driver, requeue_limit=0)

    assert [(r.outcome, r.reason) for r in results] == [("yielded", "account_busy")] * 4 + [
        ("ok", None)
    ] * 4
    assert [e["reason"] for e in _journal(store) if e["outcome"] == "requeued"] == ["yielded"] * 4
    assert driver.pauses == 4  # the four ok captures; none for the yielded plays
    assert _stop_line(store)["reason"] == "queue_empty"


def test_an_ok_resets_the_failure_streak(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    queue = [_t("busy", 1), _t("boom", 1), _t("loud"), _t("busy", 2), _t("boom", 2)]

    results = _run(store, queue, capture=capture, driver=_Driver(capture), requeue_limit=0)

    assert [r.outcome for r in results] == ["play_failed", "error", "ok", "play_failed", "error"]
    assert _stop_line(store)["reason"] == "queue_empty"


# --- AC4: exceptions become journaled outcomes; pause in finally --------- #


@pytest.mark.parametrize(
    ("name", "reason"),
    [("boom", "RuntimeError: player crashed"), ("read_error", "RuntimeError: WASAPI read failed")],
)
def test_a_driver_or_capture_exception_is_a_journaled_error_and_the_run_goes_on(
    tmp_path, name, reason
):
    store = UserStore(root=tmp_path)
    keep_awake = _KeepAwake()
    capture = _Capture(keep_awake)
    driver = _Driver(capture)

    results = _run(
        store,
        [_t(name), _t("loud")],
        capture=capture,
        driver=driver,
        keep_awake=keep_awake,
        requeue_limit=0,
    )

    assert [r.outcome for r in results] == ["error", "ok"]
    errors = [e for e in _journal(store) if e["outcome"] == "error"]
    assert [e["reason"] for e in errors] == [reason]
    assert driver.pauses >= 2  # the errored attempt's pause in finally, and the ok one
    assert keep_awake.events[:2] == ["acquire", "release"]
    assert keep_awake.held is False


@pytest.mark.parametrize("step", ["run_inference", "write_audio_analysis"])
def test_a_post_capture_exception_is_a_journaled_error_and_the_queue_moves_on(
    tmp_path, monkeypatch, step
):
    """#279 AC4 (review finding): a failure after the capture (inference,
    the analysis write) is that track's ``error``, not an escape from the run."""
    import music_intel_mcp.replay_capture as rc

    store = UserStore(root=tmp_path)
    keep_awake = _KeepAwake()
    capture = _Capture(keep_awake)
    driver = _Driver(capture)
    calls = {"n": 0}
    real_inference = rc.run_inference
    real_write = UserStore.write_audio_analysis

    def _flaky_inference(*a, **kw):
        calls["n"] += 1
        if step == "run_inference" and calls["n"] == 1:
            raise RuntimeError("inference blew up")
        return real_inference(*a, **kw)

    def _flaky_write(self, **kw):
        if step == "write_audio_analysis" and calls["n"] == 1:
            raise OSError("disk full")
        return real_write(self, **kw)

    monkeypatch.setattr(rc, "run_inference", _flaky_inference)
    monkeypatch.setattr(UserStore, "write_audio_analysis", _flaky_write)

    results = _run(
        store,
        [_t("loud", 0), _t("loud", 1)],
        capture=capture,
        driver=driver,
        keep_awake=keep_awake,
        requeue_limit=0,
    )

    assert [r.outcome for r in results] == ["error", "ok"]
    reason = "RuntimeError: inference blew up" if step == "run_inference" else "OSError: disk full"
    assert [e["reason"] for e in _journal(store) if e["outcome"] == "error"] == [reason]
    assert keep_awake.held is False


def test_a_capture_start_exception_is_a_journaled_error(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture(start_error=True)

    results = _run(store, [_t("loud")], capture=capture, driver=_Driver(capture), requeue_limit=0)

    assert [(r.outcome, r.reason) for r in results] == [("error", "OSError: loopback device gone")]


def test_pause_is_attempted_in_finally_and_its_own_failure_does_not_escape(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture, pause_error=True)

    results = _run(store, [_t("boom")], capture=capture, driver=driver, requeue_limit=0)

    assert [r.outcome for r in results] == ["error"]
    assert driver.pauses == 1


def test_an_error_spends_a_requeue(tmp_path):
    """Decision (Пётр, 16.11): ``error`` spends a requeue, like silent/short."""
    store = UserStore(root=tmp_path)
    capture = _Capture()
    queue = [_t("boom")]

    results = _run(store, queue, capture=capture, driver=_Driver(capture), requeue_limit=1)

    assert [r.outcome for r in results] == ["error", "error"]
    assert [(e["outcome"], e["reason"]) for e in _journal(store) if e["outcome"] == "requeued"] == [
        ("requeued", "error")
    ]


def test_keyboard_interrupt_still_propagates_after_cleanup(tmp_path):
    store = UserStore(root=tmp_path)
    keep_awake = _KeepAwake()
    capture = _Capture(keep_awake)

    class _Interrupting(_Driver):
        def play(self, track: TrackRef) -> None:
            super().play(track)
            raise KeyboardInterrupt

    driver = _Interrupting(capture)
    with pytest.raises(KeyboardInterrupt):
        _run(store, [_t("loud")], capture=capture, driver=driver, keep_awake=keep_awake)

    assert driver.pauses == 1
    assert keep_awake.held is False


# --- AC5: keep-awake only while a capture is in progress ----------------- #


def test_keep_awake_is_held_only_while_capturing(tmp_path):
    store = UserStore(root=tmp_path)
    keep_awake = _KeepAwake()
    capture = _Capture(keep_awake)
    source = _Source([], keep_awake)

    _run(
        store,
        [_t("loud", 1), _t("loud", 2)],
        capture=capture,
        driver=_Driver(capture),
        keep_awake=keep_awake,
        source=source,
    )

    assert capture.held_at_read and all(capture.held_at_read)
    # the queue-loop polls (before each track) run outside a capture
    queue_polls = [held for value, held in source.calls if value == "continue"]
    assert False in queue_polls
    assert keep_awake.events == ["acquire", "release", "acquire", "release", "release"]
    assert keep_awake.held is False


def test_windows_keep_awake_sets_and_clears_the_execution_state():
    calls: list[int] = []
    keep_awake = WindowsKeepAwake(set_state=calls.append)

    keep_awake.acquire()
    keep_awake.acquire()
    keep_awake.release()
    keep_awake.release()

    assert calls == [ES_CONTINUOUS | ES_SYSTEM_REQUIRED, ES_CONTINUOUS]


# --- AC6: the stop reason is journaled ----------------------------------- #


def test_a_drained_queue_journals_queue_empty_and_resume_ignores_the_line(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()

    _run(store, [_t("loud")], capture=capture, driver=_Driver(capture))

    line = _stop_line(store)
    assert line["reason"] == "queue_empty"
    assert "__run__" not in journal_handled_track_ids(replay_journal_path(store))
    assert summarize_replay_journal(replay_journal_path(store))["run_stopped"] == 1


# --- #280: run-stop notification and the guards as the control source ----- #


class _Notifier:
    def __init__(self, *, error: bool = False) -> None:
        self.shown: list[tuple[str, str]] = []
        self.error = error

    def notify(self, title: str, message: str) -> None:
        self.shown.append((title, message))
        if self.error:
            raise OSError("toast failed")


def test_a_run_stop_shows_one_notification_naming_the_reason(tmp_path):
    store = UserStore(tmp_path)
    notifier = _Notifier()
    queue = [_t("quiet", i) for i in range(SILENT_STREAK_LIMIT)]
    _run(store, queue, capture=(c := _Capture()), driver=_Driver(c), notifier=notifier)
    assert _stop_line(store)["reason"] == "silent_streak"
    assert len(notifier.shown) == 1
    assert "silent_streak" in notifier.shown[0][1]


def test_a_failing_notifier_does_not_lose_the_stop_line(tmp_path):
    store = UserStore(tmp_path)
    _run(
        store,
        [_t("loud")],
        capture=(c := _Capture()),
        driver=_Driver(c),
        notifier=(notifier := _Notifier(error=True)),
    )
    assert len(notifier.shown) == 1
    assert _stop_line(store)["reason"] == "queue_empty"


def test_a_failed_audibility_check_mid_capture_yields_and_requeues(tmp_path):
    from music_intel_mcp.replay_guards import (
        AudibilityCheck,
        AudioSessionView,
        EndpointView,
        ReplayGuards,
        replay_guard_journal_path,
    )

    store = UserStore(tmp_path)
    audible = EndpointView(muted=False, sessions=(AudioSessionView("chrome", True, False),))
    silent = EndpointView(muted=False, sessions=())
    muted = EndpointView(muted=True, sessions=())
    # start passes, first read audible; the participant then mutes the
    # endpoint (a session gone quiet alone does not clear the failure)
    views = [silent, audible] + [muted] * 200

    class _NoYield:
        def should_pause(self) -> bool:
            return False

    guards = ReplayGuards(
        AudibilityCheck(lambda: views.pop(0), browser_stem="chrome"),
        _NoYield(),
        journal_path=replay_guard_journal_path(store),
    )
    driver = _Driver(c := _Capture())
    outcomes = _run(store, [_t("loud")], capture=c, driver=driver, source=guards)
    assert [o.outcome for o in outcomes] == ["yielded", "ok"]
    assert driver.pauses >= 1


# --- #325: a repeated takeover is a play failure -------------------------- #


def _is_takeover(reason: str | None) -> bool:
    return reason is not None and reason.startswith("takeover")


def _is_repeated_takeover(reason: str | None) -> bool:
    return reason is not None and reason.startswith("takeover_repeated")


class _YieldingDriver(_Driver):
    """``play`` raises ``PlayYielded`` with the next scripted reason for the
    track's name (None: it plays loud). A script that runs out plays loud."""

    def __init__(self, capture: _Capture, scripts: dict[str, list[str | None]]) -> None:
        super().__init__(capture)
        self.scripts = {name: list(reasons) for name, reasons in scripts.items()}

    def play(self, track: TrackRef) -> None:
        self.played.append(track.name)
        script = self.scripts.get(track.name, [])
        reason = script.pop(0) if script else None
        if reason is not None:
            raise PlayYielded(reason)
        self.capture.mode = "loud"


def _takeover_run(store, queue, driver, **kw):
    return _run(
        store,
        queue,
        capture=driver.capture,
        driver=driver,
        takeover_yield=_is_takeover,
        retryable_play_failure=_is_repeated_takeover,
        **kw,
    )


def test_a_second_takeover_of_the_same_track_is_a_play_failure(tmp_path):
    store = UserStore(root=tmp_path)
    driver = _YieldingDriver(_Capture(), {"loud-0": ["takeover"] * 10})

    results = _takeover_run(store, [_t("loud")], driver)

    assert [(r.outcome, r.reason) for r in results] == [
        ("yielded", "takeover"),
        ("play_failed", "takeover_repeated: takeover"),
        ("play_failed", "takeover_repeated: takeover"),
    ]
    requeued = [e["reason"] for e in _journal(store) if e["outcome"] == "requeued"]
    assert requeued == ["yielded", "play_failed"]


def test_a_takeover_counts_per_track_and_other_tracks_play_between(tmp_path):
    store = UserStore(root=tmp_path)
    driver = _YieldingDriver(_Capture(), {"abc-0": ["takeover", "takeover"]})

    results = _takeover_run(store, [_t("abc"), _t("def")], driver)

    assert [(r.track_id, r.outcome) for r in results] == [
        ("mbid:M-abc-0", "yielded"),
        ("mbid:M-def-0", "ok"),
        ("mbid:M-abc-0", "play_failed"),
        ("mbid:M-abc-0", "ok"),
    ]


def test_a_busy_yield_between_two_takeovers_resets_the_count(tmp_path):
    store = UserStore(root=tmp_path)
    driver = _YieldingDriver(_Capture(), {"abc-0": ["takeover", "account_busy", "takeover"]})

    results = _takeover_run(store, [_t("abc")], driver)

    assert [(r.outcome, r.reason) for r in results] == [
        ("yielded", "takeover"),
        ("yielded", "account_busy"),
        ("yielded", "takeover"),
        ("ok", None),
    ]


def test_without_a_takeover_predicate_every_takeover_stays_a_yield(tmp_path):
    store = UserStore(root=tmp_path)
    driver = _YieldingDriver(_Capture(), {"abc-0": ["takeover", "takeover"]})

    results = _run(store, [_t("abc")], capture=driver.capture, driver=driver)

    assert [r.outcome for r in results] == ["yielded", "yielded", "ok"]


def test_a_second_takeover_mid_capture_is_a_play_failure(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture)
    source = _Source(["continue", "continue", "pause", "continue"] * 2)

    results = _takeover_run(
        store,
        [_t("loud")],
        driver,
        source=source,
        duration=0.1,
        max_window_s=0.1,
        pause_reason=lambda: "takeover",
    )

    assert [(r.outcome, r.reason) for r in results] == [
        ("yielded", "takeover"),
        ("play_failed", "takeover_repeated: takeover"),
        ("ok", None),
    ]


def test_a_second_failed_playback_check_is_a_play_failure(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    driver = _Driver(capture)
    answers = ["takeover: replay device paused", "takeover"]

    def confirm(track: TrackRef) -> str | None:
        return answers.pop(0) if answers else None

    results = _takeover_run(store, [_t("loud")], driver, confirm_playback=confirm)

    assert [(r.outcome, r.reason) for r in results] == [
        ("yielded", "takeover: replay device paused"),
        ("play_failed", "takeover_repeated: takeover"),
        ("ok", None),
    ]
    assert driver.pauses == 3


# --- #359: a track that only ever yields is set aside --------------------- #


def test_a_track_that_yields_five_times_in_a_row_is_set_aside_and_the_run_ends(tmp_path):
    store = UserStore(root=tmp_path)
    driver = _YieldingDriver(_Capture(), {"abc-0": ["account_busy"] * 5})
    shown: list[str] = []

    class _Notifier:
        def notify(self, title: str, message: str) -> None:
            shown.append(message)

    results = _run(
        store,
        [_t("abc"), _t("def")],
        capture=driver.capture,
        driver=driver,
        notifier=_Notifier(),
    )

    assert [(r.track_id, r.outcome) for r in results] == [
        ("mbid:M-abc-0", "yielded"),
        ("mbid:M-def-0", "ok"),
    ] + [("mbid:M-abc-0", "yielded")] * 4
    journal = _journal(store)
    assert [e["outcome"] for e in journal].count("requeued") == 4
    assert [(e["track_id"], e["reason"]) for e in journal if e["outcome"] == "set_aside"] == [
        ("mbid:M-abc-0", "yielded 5 times in a row: account_busy")
    ]
    assert _stop_line(store)["reason"] == "queue_empty"
    assert "1 track(s) set aside" in shown[0]
    # Not settled: a resumed run plays it again.
    resumed = _run(
        store,
        [_t("abc")],
        capture=driver.capture,
        driver=driver,
        resume=True,
    )
    assert [r.outcome for r in resumed] == ["ok"]


def test_an_attempt_that_does_not_yield_restarts_the_yield_count(tmp_path):
    store = UserStore(root=tmp_path)
    capture = _Capture()
    # The fifth attempt plays but comes out silent; the track then yields four
    # more times and still gets its last attempt.
    script = ["account_busy"] * 4 + [None] + ["account_busy"] * 4

    class _SilentOnFifth(_YieldingDriver):
        def play(self, track: TrackRef) -> None:
            super().play(track)
            if len(self.played) == 5:
                self.capture.mode = "quiet"

    driver = _SilentOnFifth(capture, {"abc-0": script})

    results = _run(store, [_t("abc")], capture=capture, driver=driver)

    assert [r.outcome for r in results] == ["yielded"] * 4 + ["silent"] + ["yielded"] * 4 + ["ok"]
