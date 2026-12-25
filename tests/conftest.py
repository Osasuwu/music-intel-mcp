"""Shared test fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ._shared_base_server import (  # noqa: F401 -- fixtures
    online,
    second_base,
    shared_base,
    shared_base_pg,
)

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_real_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite hermetic. ``cli.main`` loads a ``.env`` at startup; stub
    that loader to a no-op so tests control the environment purely through
    ``monkeypatch`` and never read a developer's real ``.env``. A test that
    needs to exercise the real loader re-points ``cli.load_dotenv`` itself."""
    import music_intel_mcp.cli as cli

    monkeypatch.setattr(cli, "load_dotenv", lambda *args, **kwargs: False)
    # The tray loads it too (#326).
    import music_intel_mcp.desktop_app as desktop_app

    monkeypatch.setattr(desktop_app, "load_dotenv", lambda *args, **kwargs: False)
    # A node operator's shell exports the pool (#263); a test that wants one
    # sets it itself, so a developer's real pool is never written to.
    monkeypatch.delenv("MUSIC_INTEL_POOL_DIR", raising=False)


@pytest.fixture
def history_sample_path() -> Path:
    return FIXTURES / "history_sample.jsonl"


@pytest.fixture
def canonical_profile_dict() -> dict:
    """The canonical RootProfile example, with the leading ``_comment`` key
    stripped so it validates against the (extra-forbidding) models."""
    raw = json.loads((REPO_ROOT / "schemas" / "root_profile.v0.example.json").read_text("utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}
