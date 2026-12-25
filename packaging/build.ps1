# Builds the collector for people who do not have a checkout: one installer
# file with Python, the libraries, the loopback helper and fpcalc inside.
# The ONNX models are not inside (packaging/README.md).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1
#
# Needs Python 3.12, the VS C++ Build Tools and Inno Setup 6. Result:
# dist\music-intel-setup.exe
#
# A build for friends also takes the address of the shared base, its
# publishable key and the name its texts call the base's owner by. Without
# them the app starts, says that it has nowhere to send, and ends.
param(
    [string]$SharedUrl = "",
    [string]$SharedKey = "",
    [string]$Owner = ""
)
$ErrorActionPreference = "Stop"
if ($SharedUrl -and -not ($SharedKey -and $Owner)) { throw "-SharedUrl also needs -SharedKey and -Owner" }

$root = Split-Path -Parent $PSScriptRoot
$build = Join-Path $root "build"
$bin = Join-Path $build "bin"
$venv = Join-Path $build "venv"
$python = Join-Path $venv "Scripts\python.exe"

function Invoke-Step([string]$name, [scriptblock]$step) {
    Write-Host "== $name ==" -ForegroundColor Cyan
    $global:LASTEXITCODE = 0
    & $step
    if ($LASTEXITCODE -ne 0) { throw "$name failed with exit code $LASTEXITCODE" }
}

New-Item -ItemType Directory -Force -Path $bin | Out-Null

Invoke-Step "Python environment" {
    if (-not (Test-Path $python)) { python -m venv $venv }
}
Invoke-Step "Locked dependencies" {
    & $python -m pip install --disable-pip-version-check --quiet --require-hashes -r (Join-Path $PSScriptRoot "requirements.lock")
}
Invoke-Step "The package itself" {
    & $python -m pip install --disable-pip-version-check --quiet --no-deps $root
}

Invoke-Step "Loopback helper" {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "scripts\build_wasapi_helper.ps1")
}
Copy-Item (Join-Path $root "native\wasapi_loopback_helper\wasapi_loopback_helper.exe") $bin -Force

$fpcalc = Join-Path $bin "fpcalc.exe"
if (-not (Test-Path $fpcalc)) {
    # Release asset of acoustid/chromaprint, pinned.
    $url = "https://github.com/acoustid/chromaprint/releases/download/v1.5.1/chromaprint-fpcalc-1.5.1-windows-x86_64.zip"
    $sha = "36b478e16aa69f757f376645db0d436073a42c0097b6bb2677109e7835b59bbc"
    $zip = Join-Path $build "fpcalc.zip"
    Invoke-WebRequest -Uri $url -OutFile $zip
    $got = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
    if ($got -ne $sha) { throw "fpcalc archive has SHA-256 $got, expected $sha" }
    Expand-Archive -Path $zip -DestinationPath (Join-Path $build "fpcalc") -Force
    $exe = Get-ChildItem (Join-Path $build "fpcalc") -Filter fpcalc.exe -Recurse | Select-Object -First 1
    Copy-Item $exe.FullName $fpcalc
}

$address = Join-Path $build "shared_base.json"
if (Test-Path $address) { Remove-Item $address }
if ($SharedUrl) {
    @{ url = $SharedUrl; key = $SharedKey; owner = $Owner } | ConvertTo-Json | Set-Content -Path $address -Encoding UTF8
}

Invoke-Step "Licence texts" {
    & $python (Join-Path $PSScriptRoot "collect_licenses.py") (Join-Path $build "licenses")
}
Invoke-Step "PyInstaller" {
    & $python -m PyInstaller --noconfirm --distpath (Join-Path $root "dist") --workpath (Join-Path $build "pyinstaller") (Join-Path $PSScriptRoot "collector.spec")
}

$iscc = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $iscc) { throw "Inno Setup 6 not found (https://jrsoftware.org/isdl.php)" }
$version = & $python -c "import music_intel_mcp; print(music_intel_mcp.__version__)"
Invoke-Step "Installer" {
    & $iscc /Qp "/DAppVersion=$version" (Join-Path $PSScriptRoot "collector.iss")
}

$setup = Join-Path $root "dist\music-intel-setup.exe"
$size = [math]::Round((Get-Item $setup).Length / 1MB)
Write-Host "Built $setup, $size MB, version $version" -ForegroundColor Green
Write-Host ("SHA-256 " + (Get-FileHash -Algorithm SHA256 $setup).Hash.ToLower())
