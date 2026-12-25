"""Entry point of the packaged collector (``music-intel-collector.exe``).

Runs the tray collector on the app's own data folder, or the self-test. The
source checkout keeps its own entry point, ``music-intel-desktop``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .resources import app_home


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="music-intel-collector")
    parser.add_argument(
        "--self-test",
        metavar="REPORT",
        type=Path,
        help="check every part of the app once, write a JSON report and exit",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="with --self-test: fetch the model files first if they are missing",
    )
    args = parser.parse_args(argv)
    if args.self_test is not None:
        from .collector_selftest import write_self_test_report

        ok = write_self_test_report(args.self_test, download_models=args.download_models)
        return 0 if ok else 1

    from .desktop_app import main as run_tray

    return run_tray(["--data-dir", str(app_home() / "data")])


if __name__ == "__main__":
    raise SystemExit(main())
