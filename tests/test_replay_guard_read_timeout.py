"""Bounded guard reads (#311): a Windows read that blocks must not hang a
replay run.

The live run of 2026-12-04/05 wrote nothing for 8 hours after the replay
browser froze; the inferred culprit is the SMTC read, which reaches into each
media app's process with no timeout. Fakes only: a read that blocks until the test releases it.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from music_intel_mcp.replay_guards import (
    AudibilityCheck,
    BoundedReader,
    GuardReadTimeout,
    GuardResult,
    ReplayGuards,
    SmtcYield,
    replay_guard_journal_path,
)
from music_intel_mcp.store import UserStore


class _Blocking:
    """A read that blocks until ``release`` is set (bounded, so a broken test
    cannot hang the suite)."""

    def __init__(self, value: object = "fresh") -> None:
        self.release = threading.Event()
        self.returned = threading.Event()
        self.calls = 0
        self.value = value

    def __call__(self) -> object:
        self.calls += 1
        self.release.wait(5)
        self.returned.set()
        return self.value


@pytest.fixture
def blocking():
    read = _Blocking()
    yield read
    read.release.set()


def test_a_read_that_returns_in_time_gives_its_value():
    assert BoundedReader(lambda: 42, name="SMTC", timeout_s=1.0)() == 42


def test_a_blocked_read_times_out_within_its_bound(blocking):
    reader = BoundedReader(blocking, name="SMTC", timeout_s=0.1)
    started = time.monotonic()
    with pytest.raises(GuardReadTimeout, match=r"^SMTC read did not return within 0\.1 s$"):
        reader()
    assert time.monotonic() - started < 1.0


def test_a_still_blocked_read_fails_at_once_without_calling_the_reader_again(blocking):
    reader = BoundedReader(blocking, name="SMTC", timeout_s=0.1)
    with pytest.raises(GuardReadTimeout):
        reader()
    started = time.monotonic()
    with pytest.raises(GuardReadTimeout, match="SMTC read still blocked"):
        reader()
    assert time.monotonic() - started < 0.05
    assert blocking.calls == 1


def test_reads_go_on_once_the_blocked_read_returns(blocking):
    reader = BoundedReader(blocking, name="SMTC", timeout_s=0.1)
    with pytest.raises(GuardReadTimeout):
        reader()
    blocking.release.set()
    assert blocking.returned.wait(1)
    time.sleep(0.05)  # let the worker hand its result back
    blocking.value = "next"
    assert reader() == "next"
    assert blocking.calls == 2


def test_a_read_error_reaches_the_caller():
    def rejected():
        raise OSError("[WinError -2147418110] RPC_E_CALL_REJECTED")

    with pytest.raises(OSError, match="RPC_E_CALL_REJECTED"):
        BoundedReader(rejected, name="SMTC", timeout_s=1.0)()


def test_the_read_and_its_error_stay_inside_the_worker_threads_scope():
    # COM is initialised per worker thread; the reader's objects (and the
    # frames of its error) must be gone before the scope uninitialises it.
    events: list[tuple[str, int]] = []

    @contextlib.contextmanager
    def scope():
        events.append(("enter", threading.get_ident()))
        try:
            yield
        finally:
            events.append(("exit", threading.get_ident()))

    def read():
        events.append(("read", threading.get_ident()))
        raise OSError("busy")

    with pytest.raises(OSError, match="busy") as info:
        BoundedReader(read, name="SMTC", timeout_s=1.0, thread_scope=scope)()

    assert [e for e, _ in events] == ["enter", "read", "exit"]
    threads = {t for _, t in events}
    assert len(threads) == 1
    assert threads != {threading.get_ident()}
    # The worker's frames (which hold the reader's COM objects) are not on the
    # traceback the caller gets: only this thread's frames are.
    frames = []
    tb = info.value.__traceback__
    while tb is not None:
        frames.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    assert "read" not in frames
    assert "_work" not in frames
    assert info.value.__context__ is None


def test_a_timed_out_audibility_read_fails_the_check(blocking):
    reader = BoundedReader(blocking, name="default endpoint", timeout_s=0.05)
    result = AudibilityCheck(reader, browser_stem="chrome").run()
    assert not result.passed
    assert "default endpoint read did not return within 0.05 s" in result.reason


def test_a_timed_out_smtc_read_counts_as_nobody_listening(blocking):
    reader = BoundedReader(blocking, name="SMTC", timeout_s=0.05)
    y = SmtcYield(reader, lambda: {}, browser_stem="chrome")
    assert not y.should_pause()
    assert y.read_error == "GuardReadTimeout: SMTC read did not return within 0.05 s"


def test_a_clean_smtc_read_clears_the_read_error():
    reads = [OSError("busy"), []]

    def read():
        r = reads.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    y = SmtcYield(read, lambda: {}, browser_stem="chrome")
    y.should_pause()
    assert y.read_error == "OSError: busy"
    y.should_pause()
    assert y.read_error is None


def test_failing_smtc_reads_are_journaled_first_then_every_minute_then_on_recovery(tmp_path):
    t0 = datetime(2026, 12, 5, 5, 12, tzinfo=UTC)
    clock = [t0]
    y = SimpleNamespace(
        should_pause=lambda: False,
        listening_app=None,
        read_error="GuardReadTimeout: SMTC read did not return within 2 s",
    )
    path = replay_guard_journal_path(UserStore(tmp_path))
    guards = ReplayGuards(
        SimpleNamespace(run=lambda: GuardResult(True, "muted")),
        y,
        journal_path=path,
        now=lambda: clock[0],
    )

    for seconds in (0, 30, 59, 60, 61):
        clock[0] = t0 + timedelta(seconds=seconds)
        assert guards() == "continue"
    y.read_error = None
    guards()
    guards()

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    reads = [(e["ts"], e["passed"], e["reason"]) for e in lines if e["guard"] == "smtc_read"]
    timeout = "GuardReadTimeout: SMTC read did not return within 2 s"
    assert reads == [
        (
            t0.isoformat(),
            False,
            f"{timeout}; 1 failed read(s) in a row, treated as nobody listening",
        ),
        (
            (t0 + timedelta(seconds=60)).isoformat(),
            False,
            f"{timeout}; 4 failed read(s) in a row, treated as nobody listening",
        ),
        ((t0 + timedelta(seconds=61)).isoformat(), True, "reads again after 5 failed"),
    ]
