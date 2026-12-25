"""Entry point of the packaged collector (``music-intel-collector.exe``).

Runs the friend's app, or the self-test. The owner's collector is another
program, ``music-intel-desktop`` from a source checkout: it knows his history
and his keys, and it stores under his own data root.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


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
        help="with --self-test: fetch the model first if it is missing",
    )
    parser.add_argument(
        "--forget",
        action="store_true",
        help="delete what this PC sent to the shared base, end its code and exit",
    )
    args = parser.parse_args(argv)
    if args.self_test is not None:
        from .collector_selftest import write_self_test_report

        ok = write_self_test_report(args.self_test, download_models=args.download_models)
        return 0 if ok else 1

    from .friend_app import forget_and_leave, run

    return forget_and_leave() if args.forget else run()


if __name__ == "__main__":
    raise SystemExit(main())
