"""Rows of an experiment harness, on disk as each result is there (#315).

``exp run`` gives its harness a folder for channels in ``EXP_CHANNELS_DIR``. A harness that
keeps its results until the end loses all of them when the run is killed, so it writes each
one here as a JSON line, flushed at once. Stdlib only: the wrapper is not part of this repo.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

Emit = Callable[[dict[str, Any]], None]


def discard(row: dict[str, Any]) -> None:
    """The ``emit`` of a caller that keeps no rows."""


def channels_dir() -> Path | None:
    """The run's channels folder, or None outside ``exp run``. A folder that is named but
    not there raises: writing the rows elsewhere would lose them without a word."""
    value = os.environ.get("EXP_CHANNELS_DIR")
    if value is None:
        return None
    if not value or not Path(value).is_dir():
        raise NotADirectoryError(f"EXP_CHANNELS_DIR is not a folder: {value!r}")
    return Path(value)


def _plain(value: Any) -> Any:
    """numpy arrays and scalars as JSON values; anything else is a harness bug."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"no JSON form for a {type(value).__name__} in a row")


@contextmanager
def open_rows(name: str, beside: Path | None = None) -> Iterator[Emit]:
    """Yields ``emit(row)``, which appends one line to ``<name>.jsonl`` in the run's channels
    folder, else in ``beside``, else nowhere. The file starts empty."""
    folder = channels_dir()
    if folder is None:
        if beside is None:
            yield discard
            return
        beside.mkdir(parents=True, exist_ok=True)
        folder = beside
    with (folder / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as sink:

        def emit(row: dict[str, Any]) -> None:
            sink.write(json.dumps(row, default=_plain) + "\n")
            sink.flush()

        yield emit


def map_rows(
    pool: Executor, fn: Callable[[Any], Any], grid: Iterable[Any], emit: Emit
) -> Iterator[Any]:
    """``pool.map(fn, grid)`` that also emits each result as its task completes, whatever the
    order; the results still come out in grid order. When a task fails, or the caller stops
    early, the tasks not yet started are cancelled."""
    grid = list(grid)
    futures = {pool.submit(fn, args): i for i, args in enumerate(grid)}
    done: dict[int, Any] = {}
    following = 0
    try:
        for future in as_completed(futures):
            i = futures[future]
            done[i] = future.result()
            emit({"index": i, "args": grid[i], "result": done[i]})
            while following in done:
                yield done.pop(following)
                following += 1
    finally:
        for future in futures:
            future.cancel()
