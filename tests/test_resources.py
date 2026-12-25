"""Where the collector finds its external files, in a checkout and packaged."""

from __future__ import annotations

import json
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


def test_the_address_of_the_base_comes_with_the_build(packaged):
    assert resources.shared_base_address() is None  # a build made without one
    packaged.mkdir(parents=True)
    # As build.ps1 writes it: Windows PowerShell puts a mark before UTF-8 text.
    (packaged / "shared_base.json").write_text(
        json.dumps({"url": "https://base.test", "key": "publishable", "owner": "Пётр"}),
        encoding="utf-8-sig",
    )
    assert resources.shared_base_address() == resources.SharedBaseAddress(
        url="https://base.test", key="publishable", owner="Пётр"
    )


def test_a_checkout_has_no_address():
    assert resources.shared_base_address() is None


@pytest.mark.parametrize(("argv", "called"), [([], "run"), (["--forget"], "forget_and_leave")])
def test_the_exe_runs_the_friends_app(monkeypatch, argv, called):
    from music_intel_mcp import collector_main, friend_app

    for name in ("run", "forget_and_leave"):
        monkeypatch.setattr(friend_app, name, lambda name=name: name)
    assert collector_main.main(argv) == called
