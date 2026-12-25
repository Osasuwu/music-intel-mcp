"""Copy the licence files of every installed distribution into one folder, so
the packaged app carries the notices of what it bundles."""

from __future__ import annotations

import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

_LICENSE_NAME = re.compile(r"^(licen[sc]e|copying|notice|authors)", re.IGNORECASE)


def main(target: Path) -> int:
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    without = []
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        found = [f for f in dist.files or [] if _LICENSE_NAME.match(Path(str(f)).name)]
        for i, file in enumerate(found):
            source = Path(str(dist.locate_file(file)))
            if source.is_file():
                shutil.copyfile(source, target / f"{name}-{i}-{source.name}")
        if not found:
            without.append(f"{name}: {dist.metadata.get('License') or 'see its project page'}")
    (target / "no-licence-file.txt").write_text("\n".join(sorted(without)), encoding="utf-8")
    print(f"{len(list(target.iterdir())) - 1} licence files, {len(without)} packages without one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
