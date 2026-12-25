"""Which browser a running Spotify replay plays in (#361).

Replay and the live collector run side by side on one PC and share a data
root. The replay's tab looks like listening to the collector: Chrome is on its
browser allowlist and a replayed track resolves from the listener's own
history. So the replay writes the browser it plays in to ``replay_run.json``
before it starts, and the collector skips that browser while the replay runs.

Nothing removes the file. A replay is often killed rather than ended, so the
reader decides by the process: the pid must be alive and have the recorded
start time, since Windows reuses pids. The skip covers the whole browser,
because SMTC and per-process capture both see a browser as one app.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPLAY_RUN_FILENAME = "replay_run.json"


def announce_replay(root: Path, *, browser_stem: str) -> None:
    """Record that this process replays in ``browser_stem`` over ``root``."""
    import psutil

    run = {
        "pid": os.getpid(),
        "started": psutil.Process().create_time(),
        "browser_stem": browser_stem,
    }
    (root / REPLAY_RUN_FILENAME).write_text(json.dumps(run), encoding="utf-8")


def running_replay_browser(root: Path) -> str | None:
    """The app stem of the browser a live replay over ``root`` plays in, or
    ``None`` when no replay runs."""
    import psutil

    try:
        run = json.loads((root / REPLAY_RUN_FILENAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError:
        # Read in the middle of announce_replay's write. Nothing plays before
        # that returns, and the collector asks again at its next poll.
        return None
    try:
        started = psutil.Process(run["pid"]).create_time()
    except psutil.Error:  # gone, or the pid now belongs to a process we may not read
        return None
    return run["browser_stem"] if started == run["started"] else None
