"""The experiment harnesses' row writer (#315): each result is on disk when it is there, so a run
killed mid-way keeps the results it had."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import exp_rows
import numpy as np
import pytest


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def channels(monkeypatch, tmp_path):
    folder = tmp_path / "channels"
    folder.mkdir()
    monkeypatch.setenv("EXP_CHANNELS_DIR", str(folder))
    return folder


def test_a_row_is_on_disk_while_the_channel_is_still_open(channels, tmp_path):
    beside = tmp_path / "beside"
    with exp_rows.open_rows("rows", beside=beside) as emit:
        emit({"floor": "0ms"})
        assert _read(channels / "rows.jsonl") == [{"floor": "0ms"}]
        emit({"floor": "5000ms"})
        assert _read(channels / "rows.jsonl") == [{"floor": "0ms"}, {"floor": "5000ms"}]
    assert not beside.exists()  # under `exp run` everything goes to the run folder


def test_outside_exp_run_rows_go_beside_the_report_or_nowhere(monkeypatch, tmp_path):
    monkeypatch.delenv("EXP_CHANNELS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    with exp_rows.open_rows("rows") as emit:
        emit({"floor": "0ms"})
    assert list(tmp_path.iterdir()) == []
    with exp_rows.open_rows("rows", beside=tmp_path / "reports") as emit:
        emit({"floor": "0ms"})
    assert _read(tmp_path / "reports" / "rows.jsonl") == [{"floor": "0ms"}]


@pytest.mark.parametrize("value", ["", "missing"])
def test_an_unusable_channels_folder_stops_the_run(monkeypatch, tmp_path, value):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EXP_CHANNELS_DIR", value)
    with (
        pytest.raises(NotADirectoryError, match="EXP_CHANNELS_DIR"),
        exp_rows.open_rows("rows", beside=tmp_path),
    ):
        pass
    assert list(tmp_path.iterdir()) == []


def test_numpy_values_are_written_as_plain_json_and_an_unknown_type_raises(channels):
    with exp_rows.open_rows("rows") as emit:
        emit({"hits": np.array([1.0, 2.5]), "n": np.int64(3)})
        with pytest.raises(TypeError, match="set"):
            emit({"tracks": {1, 2}})
    assert _read(channels / "rows.jsonl") == [{"hits": [1.0, 2.5], "n": 3}]


def test_map_rows_emits_as_tasks_complete_and_yields_in_grid_order():
    second_is_out = threading.Event()
    rows = []

    def task(cell):
        if cell == "slow":
            assert second_is_out.wait(timeout=30)
        return cell.upper()

    def emit(row):
        rows.append(row)
        if row["args"] == "fast":
            second_is_out.set()

    with ThreadPoolExecutor(2) as pool:
        results = list(exp_rows.map_rows(pool, task, ["slow", "fast"], emit))

    assert rows == [
        {"index": 1, "args": "fast", "result": "FAST"},
        {"index": 0, "args": "slow", "result": "SLOW"},
    ]
    assert results == ["SLOW", "FAST"]


def test_map_rows_cancels_the_pending_tasks_when_one_fails():
    started = []

    def task(cell):
        started.append(cell)
        if cell == 0:
            raise ValueError("cell 0 failed")
        release.wait(timeout=30)

    release = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(ValueError, match="cell 0 failed"):
            list(exp_rows.map_rows(pool, task, range(10), lambda row: None))
        release.set()
    # the only worker may have taken the next task before the failure was seen, never the rest
    assert len(started) <= 2
