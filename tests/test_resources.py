"""Where the collector finds its external files, in a checkout and packaged."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from music_intel_mcp import resources

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def packaged(monkeypatch, tmp_path):
    bundle = tmp_path / "app" / "_internal"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    return bundle


def test_a_checkout_keeps_its_own_places():
    assert resources.loopback_helper_path() == (
        REPO / "native" / "wasapi_loopback_helper" / "wasapi_loopback_helper.exe"
    )
    assert resources.models_dir() == REPO / ".scratch" / "models"
    assert resources.fpcalc_command() == "fpcalc"


def test_the_packaged_app_uses_its_bundle_and_the_users_folder(packaged, tmp_path):
    assert resources.loopback_helper_path() == packaged / "bin" / "wasapi_loopback_helper.exe"
    assert resources.fpcalc_command() == str(packaged / "bin" / "fpcalc.exe")
    # Outside the bundle, which every update replaces.
    assert resources.models_dir() == tmp_path / "local" / "music-intel" / "models"


def test_the_packaged_tray_keeps_its_data_in_the_users_folder(packaged, monkeypatch, tmp_path):
    from music_intel_mcp import collector_main, desktop_app

    seen = []
    monkeypatch.setattr(desktop_app, "main", lambda argv: seen.append(argv) or 0)

    assert collector_main.main([]) == 0
    assert seen == [["--data-dir", str(tmp_path / "local" / "music-intel" / "data")]]
