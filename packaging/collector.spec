# PyInstaller build of the collector, one folder, no console window.
# Run through packaging/build.ps1, which puts the two binaries in place first.
from pathlib import Path

ROOT = Path(SPECPATH).parent
BIN = ROOT / "build" / "bin"
ADDRESS = ROOT / "build" / "shared_base.json"  # only in a build for friends

a = Analysis(
    [str(ROOT / "packaging" / "collector_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=[
        (str(BIN / "wasapi_loopback_helper.exe"), "bin"),
        (str(BIN / "fpcalc.exe"), "bin"),
    ],
    datas=[
        (str(ROOT / "LICENSE"), "licenses"),
        (str(ROOT / "packaging" / "THIRD_PARTY.md"), "licenses"),
        (str(ROOT / "build" / "licenses"), "licenses"),
        *([(str(ADDRESS), ".")] if ADDRESS.exists() else []),
    ],
    # Imported by winsdk's compiled modules, so the analysis cannot see them.
    hiddenimports=[
        "winsdk.windows.foundation",
        "winsdk.windows.foundation.collections",
        "winsdk.windows.media",
        "winsdk.windows.media.control",
        "winsdk.windows.storage.streams",
    ],
    excludes=["IPython", "matplotlib", "pytest"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    exclude_binaries=True,
    name="music-intel-collector",
    console=False,
    upx=False,  # packed binaries trip antivirus heuristics
)
COLLECT(exe, a.binaries, a.datas, upx=False, name="music-intel-collector")
