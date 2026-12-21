"""The replay browser's launcher (#325): find, reuse or start the dedicated
profile, then wait for its root pid and its web player's Connect device.
No process is started and no Spotify endpoint is called: the process list,
the starter and the device lookup are fakes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from music_intel_mcp.replay_launcher import (
    ReplayBrowserError,
    ensure_replay_browser,
    find_profile_root_pid,
    resolve_browser_path,
)


def _proc(pid: int, ppid: int, cmdline: list[str], name: str = "chrome.exe") -> SimpleNamespace:
    return SimpleNamespace(info={"pid": pid, "name": name, "ppid": ppid, "cmdline": cmdline})


def _names(procs: list[SimpleNamespace]) -> dict[int, str]:
    names = {p.info["pid"]: p.info["name"] for p in procs}
    names[4] = "explorer.exe"
    return names


def test_profile_root_is_found_beside_a_daily_instance_of_the_same_browser(tmp_path):
    profile = tmp_path / "replay-browser" / "chrome"
    flag = f"--user-data-dir={profile}"
    procs = [
        _proc(10, 4, ["chrome.exe"]),  # the daily profile's root
        _proc(11, 10, ["chrome.exe", "--type=renderer"]),
        _proc(20, 4, ["chrome.exe", flag, "https://open.spotify.com"]),  # replay root
        _proc(21, 20, ["chrome.exe", "--type=renderer", flag]),
        _proc(22, 20, ["chrome.exe", "--type=utility", flag]),
    ]
    found = find_profile_root_pid(
        procs, exe_name="chrome.exe", profile_dir=profile, parent_name=_names(procs).get
    )
    assert found == 20


def test_no_profile_instance_when_only_the_daily_browser_runs(tmp_path):
    procs = [_proc(10, 4, ["chrome.exe"]), _proc(11, 10, ["chrome.exe", "--type=renderer"])]
    found = find_profile_root_pid(
        procs,
        exe_name="chrome.exe",
        profile_dir=tmp_path / "chrome",
        parent_name=_names(procs).get,
    )
    assert found is None


def test_another_user_data_dir_is_not_the_replay_profile(tmp_path):
    other = f"--user-data-dir={tmp_path / 'other'}"
    procs = [_proc(30, 4, ["chrome.exe", other])]
    found = find_profile_root_pid(
        procs,
        exe_name="chrome.exe",
        profile_dir=tmp_path / "chrome",
        parent_name=_names(procs).get,
    )
    assert found is None


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


def _sequence(*values):
    """A probe that returns ``values`` in turn, then the last one forever."""
    it = iter(values)
    last = SimpleNamespace(v=None)

    def probe():
        last.v = next(it, last.v)
        return last.v

    return probe


def test_starts_the_profile_at_the_web_player_and_waits_for_pid_and_device(tmp_path):
    clock = _Clock()
    started: list[list[str]] = []
    notices: list[str] = []
    exe = tmp_path / "chrome.exe"
    profile = tmp_path / "profile"
    browser = ensure_replay_browser(
        exe_path=exe,
        profile_dir=profile,
        find_pid=_sequence(None, None, 42),
        find_device=_sequence(None, None, "dev-web"),
        start=started.append,
        notice=notices.append,
        sleep=clock.sleep,
        clock=clock,
        poll_s=1.0,
    )
    assert (browser.pid, browser.device_id, browser.launched) == (42, "dev-web", True)
    assert len(started) == 1
    cmd = started[0]
    assert cmd[0] == str(exe)
    assert f"--user-data-dir={profile}" in cmd
    assert cmd[-1] == "https://open.spotify.com"
    assert "--autoplay-policy=no-user-gesture-required" in cmd
    assert profile.is_dir()
    assert len(notices) == 1 and "log in to Spotify" in notices[0]


def test_a_running_profile_is_reused_without_starting_another():
    started: list[list[str]] = []
    browser = ensure_replay_browser(
        exe_path=Path("chrome.exe"),
        profile_dir=Path("unused"),
        find_pid=lambda: 7,
        find_device=lambda: "dev-web",
        start=started.append,
        notice=lambda m: None,
    )
    assert (browser.pid, browser.device_id, browser.launched) == (7, "dev-web", False)
    assert started == []


def test_a_running_profile_without_its_web_player_asks_for_the_tab_and_never_restarts():
    clock = _Clock()
    started: list[list[str]] = []
    notices: list[str] = []
    browser = ensure_replay_browser(
        exe_path=Path("chrome.exe"),
        profile_dir=Path("unused"),
        find_pid=lambda: 7,
        find_device=_sequence(None, None, "dev-web"),
        start=started.append,
        notice=notices.append,
        sleep=clock.sleep,
        clock=clock,
        poll_s=1.0,
    )
    assert browser.device_id == "dev-web"
    assert started == []
    assert len(notices) == 1 and "open https://open.spotify.com in it" in notices[0]


def test_a_web_player_that_never_appears_raises_after_the_device_wait(tmp_path):
    clock = _Clock()
    with pytest.raises(ReplayBrowserError, match="web player did not appear"):
        ensure_replay_browser(
            exe_path=tmp_path / "chrome.exe",
            profile_dir=tmp_path / "profile",
            find_pid=lambda: 42,
            find_device=lambda: None,
            start=lambda cmd: None,
            notice=lambda m: None,
            device_wait_s=10.0,
            poll_s=1.0,
            sleep=clock.sleep,
            clock=clock,
        )
    assert clock.t == pytest.approx(10.0)


def test_a_browser_that_never_starts_raises_before_waiting_for_a_device(tmp_path):
    clock = _Clock()
    devices = SimpleNamespace(asked=0)

    def find_device():
        devices.asked += 1
        return "dev-web"

    with pytest.raises(ReplayBrowserError, match="did not start"):
        ensure_replay_browser(
            exe_path=tmp_path / "chrome.exe",
            profile_dir=tmp_path / "profile",
            find_pid=lambda: None,
            find_device=find_device,
            start=lambda cmd: None,
            notice=lambda m: None,
            pid_wait_s=5.0,
            poll_s=1.0,
            sleep=clock.sleep,
            clock=clock,
        )
    assert devices.asked == 0


def test_browser_path_comes_from_the_app_paths_registration_before_path(tmp_path):
    registered = tmp_path / "Google" / "chrome.exe"
    on_path = tmp_path / "bin" / "chrome.exe"
    for f in (registered, on_path):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"")
    found = resolve_browser_path(
        "chrome.exe", app_path=lambda name: str(registered), which=lambda name: str(on_path)
    )
    assert found == registered


def test_browser_path_is_none_when_nothing_registers_it(tmp_path):
    found = resolve_browser_path("chrome.exe", app_path=lambda name: None, which=lambda name: None)
    assert found is None


def test_a_registration_whose_file_is_gone_falls_through_to_path(tmp_path):
    # An uninstalled browser can leave its App Paths key behind.
    on_path = tmp_path / "bin" / "chrome.exe"
    on_path.parent.mkdir(parents=True)
    on_path.write_bytes(b"")
    found = resolve_browser_path(
        "chrome.exe",
        app_path=lambda name: str(tmp_path / "gone" / "chrome.exe"),
        which=lambda name: str(on_path),
    )
    assert found == on_path
