"""experiments/exp.toml keeps an experiment on personal data out of git (#315)."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_everything_an_experiment_writes_is_git_ignored():
    settings = tomllib.loads((ROOT / "experiments" / "exp.toml").read_text(encoding="utf-8"))
    index_dir = Path(settings["index_dir"])
    written = [
        Path(settings["runs_dir"]) / "run-id" / "record.json",
        index_dir / "run-id.json",
        index_dir.parent / "keys.json",  # the layer keeps its key registry beside the index
        Path(settings["limits"]["approvals_dir"]) / "approval-id.json",
    ]
    not_ignored = {}
    for path in written:
        # -v names the rule: only the committed .gitignore counts, not this machine's own excludes
        done = subprocess.run(
            ["git", "check-ignore", "-v", path.as_posix()], cwd=ROOT, capture_output=True, text=True
        )
        if done.returncode != 0 or not done.stdout.startswith(".gitignore:"):
            not_ignored[path.as_posix()] = done.stdout + done.stderr
    assert not_ignored == {}
    # with this the wrapper itself refuses a run whose folders are not ignored
    assert settings["storage"]["summary_in_git"] is False
