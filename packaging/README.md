# Packaging the collector

`packaging/build.ps1` makes `dist\music-intel-setup.exe`: one file that installs the friends' collector (`docs/domain/friends-collector.md`) for the current Windows user, without administrator rights, Python, Git or a compiler.

| File | What it does |
|---|---|
| `build.ps1` | The whole build: locked dependencies, loopback helper, `fpcalc`, PyInstaller, installer |
| `requirements.in`, `requirements.lock` | The build's dependencies. The lock pins versions and hashes |
| `collector.spec`, `collector_entry.py` | PyInstaller: one folder, no console window |
| `collector.iss` | Inno Setup: installs, adds the start at login, starts the app, uninstalls |
| `collect_licenses.py`, `THIRD_PARTY.md` | Notices of the bundled parts |
| `first_run_check.py` | CI: the installed app asks first, then sends a prepared record |

**The model is not inside.** It stays the publisher's to hand out (`docs/domain/continuous-capture-desktop-app.md`). `src/music_intel_mcp/model_files.py` pins the file by SHA-256 and downloads it from essentia.upf.edu on the machine that will use it.

**A build for friends** takes the address of the shared base. Without it the app says that it has nowhere to send, and ends.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1 -SharedUrl https://<project>.supabase.co -SharedKey <publishable key> -Owner <name>
```

`music-intel shared-invite --name <friend> --installer dist\music-intel-setup.exe` then makes that friend's copy, with a code in its name. An update goes out as the plain file: the installed app keeps its code.

**The binary is not published.** The `windows-package` workflow builds it, installs it, runs its self-test and uninstalls it, and uploads nothing. Workflow artifacts of a public repository can be downloaded by anyone with a GitHub account, so an upload step would be a publication, and that needs the owner's explicit consent (`docs/pilot-runbook.md`).

**The binary is not signed.** Windows SmartScreen warns about each new version, and Smart App Control (Windows 11), where it is on, blocks it with no way to allow one app.

## Self-test

```powershell
& "$env:LOCALAPPDATA\Programs\music-intel-collector\music-intel-collector.exe" --self-test report.json --download-models
```

The app has no console, so the result is in `report.json` and in the exit code. It checks `fpcalc`, the model file, one inference, the loopback helper, the media-session API, the tray library and the window library. It cannot check a real capture: that needs a program playing sound on a PC with an audio device.

## Updating the locked dependencies

```powershell
uv pip compile pyproject.toml packaging/requirements.in --extra live-capture --extra desktop --python-platform windows --python-version 3.12 --generate-hashes -o packaging/requirements.lock
```
