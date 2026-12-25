"""The installed app's first hour, on a PC with no Spotify (CI only).

Starts the exe as the installer leaves it and checks what a self-test cannot:
that the question comes up before anything else happens, and that after a yes
a finished recording goes to the base with the code from the installer's name.
The base is a small HTTP server here, at the address the build was made with.

    python packaging/first_run_check.py <the installed exe> <port> <code>
"""

from __future__ import annotations

import ctypes
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

TITLE = "Сборщик музыки"
MODEL = "discogs-effnet-bsdynamic-1+rms-norm+essentia-mel-v2"
ANSWERS = {
    "shared_hello": {"active": True, "min_app_version": "0.0.0", "model_versions": [MODEL]},
    "shared_contribute": [{"status": "taken"}],
    "shared_forget": 1,
}
calls: list[tuple[str, dict]] = []


class Base(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        function = self.path.rsplit("/", 1)[-1]
        calls.append((function, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        body = json.dumps(ANSWERS[function]).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:
        pass


def wait_for(what: str, seen: Callable[[], object], seconds: float = 90) -> None:
    deadline = time.monotonic() + seconds
    while not seen():
        if time.monotonic() > deadline:
            raise SystemExit(f"FAILED: {what}; calls so far: {[name for name, _ in calls]}")
        time.sleep(0.5)
    print(f"ok: {what}")


def window_is_open() -> bool:
    return bool(ctypes.windll.user32.FindWindowW(None, TITLE))


def leave_a_recording(home: Path) -> None:
    folder = home / "data" / MODEL / "audio_analysis"
    folder.mkdir(parents=True)
    record = {
        "track_id": "name:песня\x1fартист",
        "embedding": [random.gauss(0, 0.1) for _ in range(1280)],
        "tags": {},
        "model_version": MODEL,
        "input_rms": 0.1,
        "provenance": {"raw_title": "Песня", "raw_artist": "Артист"},
        "window_start_s": 0.0,
        "window_len_s": 120.0,
        "gain_mode": "window_rms",
        "capture_source": "live",
    }
    (folder / "one.json").write_text(json.dumps(record), encoding="utf-8")


def main() -> None:
    exe, port, code = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    home = Path(os.environ["LOCALAPPDATA"]) / "music-intel"
    server = HTTPServer(("127.0.0.1", port), Base)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    leave_a_recording(home)

    app = subprocess.Popen([exe])
    wait_for("the first start asks", window_is_open)
    time.sleep(5)
    if calls or (home / "consent.json").exists():
        raise SystemExit("FAILED: something happened before the answer")
    app.kill()
    app.wait()

    # The button writes this file; pressing it by script is not worth its flakiness.
    (home / "consent.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
    app = subprocess.Popen([exe])
    wait_for("the recording is sent", lambda: len(calls) >= 2)
    (hello, hello_body), (contribute, body) = calls[:2]
    assert (hello, contribute) == ("shared_hello", "shared_contribute")
    assert hello_body == {"p_code": code}, "not the code from the installer's name"
    assert [r["title"] for r in body["p_records"]] == ["Песня"]
    assert not window_is_open(), "asked again after a yes"
    log = home / "collector.log"
    wait_for("the log says so", lambda: "sent 1" in log.read_text(encoding="utf-8"))
    assert "Песня" not in log.read_text(encoding="utf-8")
    assert app.poll() is None, "the app has ended"
    print(log.read_text(encoding="utf-8"))
    app.kill()
    app.wait()

    assert subprocess.run([exe, "--forget"], timeout=60, check=False).returncode == 0
    assert calls[-1] == ("shared_forget", {"p_code": code})
    assert not (home / "invite-code.txt").exists()
    print("ok: forgotten")


if __name__ == "__main__":
    main()
