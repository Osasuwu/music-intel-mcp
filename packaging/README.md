# Packaging the collector

`packaging/build.ps1` makes `dist\music-intel-setup.exe`: one file that installs the tray collector for the current Windows user, without administrator rights, Python, Git or a compiler.

| File | What it does |
|---|---|
| `build.ps1` | The whole build: locked dependencies, loopback helper, `fpcalc`, PyInstaller, installer |
| `requirements.in`, `requirements.lock` | The build's dependencies. The lock pins versions and hashes |
| `collector.spec`, `collector_entry.py` | PyInstaller: one folder, no console window |
| `collector.iss` | Inno Setup: installs, adds the start at login, starts the app, uninstalls |
| `collect_licenses.py`, `THIRD_PARTY.md` | Notices of the bundled parts |

**The models are not inside.** They stay the publisher's to hand out (`docs/domain/continuous-capture-desktop-app.md`). `src/music_intel_mcp/model_files.py` pins the four files by SHA-256 and downloads them from essentia.upf.edu on the machine that will use them.

**The binary is not published.** The `windows-package` workflow builds it, installs it, runs its self-test and uninstalls it, and uploads nothing. Workflow artifacts of a public repository can be downloaded by anyone with a GitHub account, so an upload step would be a publication, and that needs the owner's explicit consent (`docs/pilot-runbook.md`).

**The binary is not signed.** Windows SmartScreen warns about each new version, and Smart App Control (Windows 11), where it is on, blocks it with no way to allow one app.

## Self-test

```powershell
& "$env:LOCALAPPDATA\Programs\music-intel-collector\music-intel-collector.exe" --self-test report.json --download-models
```

The app has no console, so the result is in `report.json` and in the exit code. It checks `fpcalc`, the model files, one inference, the loopback helper, the media-session API and the tray library. It cannot check a real capture: that needs a program playing sound on a PC with an audio device.

## Updating the locked dependencies

```powershell
uv pip compile pyproject.toml packaging/requirements.in --extra live-capture --extra desktop --python-platform windows --python-version 3.12 --generate-hashes -o packaging/requirements.lock
```
