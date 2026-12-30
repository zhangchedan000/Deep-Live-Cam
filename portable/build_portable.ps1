# Builds the Windows one-click portable package of Deep-Live-Cam.
#
# Runs on a Windows machine that has Python (same minor version as the
# package will ship) and the MSVC build tools on PATH: a GitHub Actions
# windows runner has both. Output: dist\DeepLiveCam, ready to zip.
#
#   powershell -ExecutionPolicy Bypass -File portable\build_portable.ps1

param(
    [string]$OutDir = "dist\DeepLiveCam",
    [string]$Version = "dev",
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Invoke-WebRequest is very slow with the progress bar
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Get-RuntimeId {
    # Same files, same id: see portable\runtime.txt.
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $bytes = New-Object System.Collections.Generic.List[byte]
    foreach ($f in @("requirements.txt", "requirements-cuda.txt", "portable\runtime.txt")) {
        $text = [System.IO.File]::ReadAllText((Join-Path $Root $f)) -replace "`r`n", "`n"
        $bytes.AddRange([System.Text.Encoding]::UTF8.GetBytes("$f`n$text`n"))
    }
    return (($sha.ComputeHash($bytes.ToArray()) | ForEach-Object { $_.ToString("x2") }) -join "").Substring(0, 16)
}
function Step($text) { Write-Host "`n=== $text" -ForegroundColor Cyan }
function Run {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

$PyVersion = (& python -c "import platform; print(platform.python_version())").Trim()
$PyTag = (& python -c "import sys; print(f'{sys.version_info[0]}{sys.version_info[1]}')").Trim()
Write-Host "Build Python: $PyVersion"

$Out = Join-Path $Root $OutDir
$PyDir = Join-Path $Out "python"
$Wheels = Join-Path $Root "build\wheels"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
New-Item -ItemType Directory -Force -Path $PyDir, $Wheels | Out-Null

Step "1/7 Building the wheels that PyPI has no Windows build of"
Run python @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel", "cython", "numpy")
Run python @("-m", "pip", "wheel", "insightface==0.7.3", "--no-deps", "--no-build-isolation", "-w", $Wheels)
# Same for the translator's protobuf3-to-dict (source only): the embedded
# Python cannot run a source build, so build the wheel here.
Run python @("-m", "pip", "wheel", "protobuf3-to-dict==0.1.5", "--no-deps", "-w", $Wheels)

Step "2/7 Embeddable Python $PyVersion"
$EmbedZip = Join-Path $Root "build\python-embed.zip"
Invoke-WebRequest "https://www.python.org/ftp/python/$PyVersion/python-$PyVersion-embed-amd64.zip" -OutFile $EmbedZip
Expand-Archive $EmbedZip -DestinationPath $PyDir -Force
# The ._pth file fixes sys.path for the embedded interpreter: add
# site-packages and the app folder (..), and enable "import site".
$Pth = Join-Path $PyDir "python$PyTag._pth"
@(
    "python$PyTag.zip",
    ".",
    "Lib\site-packages",
    "..",
    "import site"
) | Set-Content -Encoding ascii $Pth
New-Item -ItemType Directory -Force -Path (Join-Path $PyDir "Lib\site-packages") | Out-Null
$EmbedPy = Join-Path $PyDir "python.exe"

Step "3/7 pip for the embedded Python"
$GetPip = Join-Path $Root "build\get-pip.py"
Invoke-WebRequest "https://bootstrap.pypa.io/get-pip.py" -OutFile $GetPip
Run $EmbedPy @($GetPip, "--no-warn-script-location")

Step "4/7 Dependencies (CUDA 13.2 runtime comes with the PyTorch wheel)"
$PipArgs = @("-m", "pip", "install", "--no-cache-dir", "--no-warn-script-location", "--find-links", $Wheels)
Run $EmbedPy ($PipArgs + @("-r", "requirements.txt"))
Run $EmbedPy ($PipArgs + @("-r", "requirements-cuda.txt"))
Run $EmbedPy ($PipArgs + @("pyvirtualcam"))
Run $EmbedPy @("-m", "pip", "check")

Step "5/7 App files"
foreach ($item in @("run.py", "tkinter_fix.py", "modules", "live_translator", "locales", "assets", "LICENSE", "README.md")) {
    Copy-Item -Recurse -Force (Join-Path $Root $item) $Out
}
New-Item -ItemType Directory -Force -Path (Join-Path $Out "models") | Out-Null
Copy-Item -Force (Join-Path $Root "portable\Start.bat") $Out
# The guide has a Chinese file name: copy it by pattern so this script
# stays ASCII and works under any PowerShell code page.
Get-ChildItem (Join-Path $Root "portable") -Filter "*.txt" | Copy-Item -Destination $Out -Force
Get-ChildItem -Recurse -Directory -Filter "__pycache__" $Out | Remove-Item -Recurse -Force
# Version and runtime id, read by the in-app updater (modules/app_update.py).
$Runtime = Get-RuntimeId
"VERSION = `"$Version`"`nRUNTIME = `"$Runtime`"`n" | Set-Content -Encoding ascii (Join-Path $Out "modules\_build.py")
Write-Host "version $Version, runtime $Runtime"

Step "5b Desktop launcher (no console window)"
$Csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
Run $Csc @("/nologo", "/target:winexe", "/optimize+", "/codepage:65001",
    "/win32icon:$(Join-Path $Root 'assets\app_icon.ico')", "/reference:System.Windows.Forms.dll",
    "/out:$(Join-Path $Out 'DeepLiveCam.exe')", (Join-Path $Root "portable\launcher\DeepLiveCam.cs"))

Step "6/7 ffmpeg (only needed to process video files)"
$FfZip = Join-Path $Root "build\ffmpeg.zip"
Invoke-WebRequest "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $FfZip
$FfDir = Join-Path $Root "build\ffmpeg"
Expand-Archive $FfZip -DestinationPath $FfDir -Force
Get-ChildItem -Recurse -Path $FfDir -Include "ffmpeg.exe", "ffprobe.exe" | Copy-Item -Destination $Out -Force

if (-not $SkipModels) {
    Step "7/7 Models (bundled so the first start needs no download)"
    $Download = @"
import os, sys
sys.path.insert(0, r'$Out')
from modules import model_downloader as md
models = os.path.join(r'$Out', 'models')
for name in ('inswapper_128_fp16.onnx', 'gfpgan-1024.onnx', 'GPEN-BFR-256.onnx'):
    assert md.ensure_model(name, dest_dir=models), name
pack = os.path.join(models, 'buffalo_l')
for name in [n for n in md.MODEL_SIZES if n.startswith('buffalo_l/')]:
    assert md.ensure_model(name, quiet=True, dest_dir=pack), name
print('models ok')
"@
    $Download | Set-Content -Encoding utf8 (Join-Path $Root "build\download_models.py")
    Run $EmbedPy @((Join-Path $Root "build\download_models.py"))
} else {
    Step "7/7 Models skipped: the app downloads them on first start"
}

Step "Shorten deep paths"
# Some packages (torch) ship third-party license trees nested so deep that
# the install folder plus the path passes the Windows 260-character limit.
# Keep those licenses, zipped.
Get-ChildItem (Join-Path $PyDir "Lib\site-packages") -Directory -Filter "*.dist-info" | ForEach-Object {
    $tp = Join-Path $_.FullName "licenses\third_party"
    if (Test-Path $tp) {
        Compress-Archive -Path "$tp\*" -DestinationPath (Join-Path $_.FullName "licenses\third_party.zip") -Force
        Remove-Item -Recurse -Force $tp
    }
}
# Leave room for an install folder of up to ~80 characters.
$long = Get-ChildItem -Recurse -File $Out | Where-Object { $_.FullName.Length - $Out.Length -gt 175 }
if ($long) {
    $long | ForEach-Object { Write-Host $_.FullName.Substring($Out.Length) }
    throw "paths too long for an install folder (see above)"
}

Step "Smoke test"
Run $EmbedPy @("-c", "import cv2, insightface, onnxruntime, PySide6, pyvirtualcam, torch; print('imports ok', onnxruntime.get_available_providers())")
Run $EmbedPy @((Join-Path $Root "portable\selftest.py"), $Out)

$SizeGB = "{0:N2}" -f ((Get-ChildItem -Recurse $Out | Measure-Object Length -Sum).Sum / 1GB)
Write-Host "`nDone: $Out ($SizeGB GB)" -ForegroundColor Green
