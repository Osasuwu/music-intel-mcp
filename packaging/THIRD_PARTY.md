# Third-party parts of the packaged collector

The licence texts of the Python packages are beside this file, one per package.

| Part | Licence | Source |
|---|---|---|
| Python | PSF-2.0 | <https://www.python.org/downloads/source/> |
| `fpcalc.exe` 1.5.1 (Chromaprint, with FFmpeg linked in) | LGPL-2.1-or-later | <https://github.com/acoustid/chromaprint/tree/v1.5.1>, build scripts <https://github.com/acoustid/chromaprint-build> |
| PyInstaller bootloader | GPL-2.0-or-later with an exception for bundled apps | <https://github.com/pyinstaller/pyinstaller> |

`fpcalc.exe` is a separate program, started by the app. It can be replaced with another build of the same version in the `bin` folder.

The models are not part of this package. The app downloads them from their publisher, Music Technology Group, Universitat Pompeu Fabra (<https://essentia.upf.edu/models.html>), under CC BY-NC-ND 4.0: non-commercial use, no redistribution of changed copies.
