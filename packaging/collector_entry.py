"""PyInstaller's entry script: it runs a file, not a module, so the package's
relative imports need this one step outside it."""

import multiprocessing

from music_intel_mcp.collector_main import main

if __name__ == "__main__":
    # Without it a library that starts a worker process would start the app again.
    multiprocessing.freeze_support()
    raise SystemExit(main())
