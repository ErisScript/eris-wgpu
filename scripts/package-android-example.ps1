# package-android-example.ps1 - Package examples\android_window.ers into a
# signed Android APK (Windows host) and verify it.
#
# Uses `eris build --target android-apk` (ErisScript mobile packaging,
# ErisScript/erisscript#89). The example uses only the standard window API;
# nothing Android-specific is compiled into the app. Per-ABI native
# libraries come from native\build-android.ps1 (run automatically when
# missing): each ABI dir holds liberis_wgpu.a (the bridge, with the
# ANativeWindow surface path) and a STATIC libwgpu_native.a - static is
# required because the APK only carries lib\<abi>\liberis_app.so.
#
# Verification mirrors the ErisScript mobile lane's checks: apksigner
# verify, aapt2 badging, per-ABI ELF machine of liberis_app.so, and the
# ANativeActivity_onCreate export.
#
# Prerequisites:
#   - An `eris` with --target android-apk support (erisscript#89 or a
#     release containing it). Pass -Eris or set $env:ERIS.
#   - Android SDK (build-tools + platform) in $env:ANDROID_HOME.
#   - Android NDK r26+ ($env:ANDROID_NDK_HOME, $env:ERIS_NDK, or under SDK).
#   - A JDK on PATH or $env:JAVA_HOME (keytool / apksigner).
#   - On-device rendering is NOT verified here (no device/emulator);
#     see the PR / issue #5 for the stated verification ceiling.

param(
  [string]$Eris = "",
  [string]$Out = "",
  [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Fail($msg) { Write-Host "error: $msg"; exit 1 }
function Step($msg) { Write-Host "== $msg" }

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# --- Resolve eris -----------------------------------------------------------
if ($Eris -eq "") { $Eris = $env:ERIS }
if ([string]::IsNullOrEmpty($Eris)) {
  $cmd = Get-Command eris -ErrorAction SilentlyContinue
  if ($cmd) { $Eris = $cmd.Source }
}
if ([string]::IsNullOrEmpty($Eris) -or -not (Test-Path $Eris)) {
  Fail "eris not found. Pass -Eris <path> or set `$env:ERIS (needs --target android-apk support)."
}
Step "eris: $Eris"
& $Eris --version
if ($LASTEXITCODE -ne 0) { Fail "eris --version failed" }

if ($Out -eq "") { $Out = Join-Path $root "build\android\eris-wgpu-android-demo.apk" }

# --- Resolve Android SDK / NDK ----------------------------------------------
$sdk = $env:ANDROID_HOME
if ([string]::IsNullOrEmpty($sdk)) { $sdk = $env:ANDROID_SDK_ROOT }
if ([string]::IsNullOrEmpty($sdk)) {
  $cand = Join-Path $env:LOCALAPPDATA "Android\Sdk"
  if (Test-Path $cand) { $sdk = $cand }
}
if ([string]::IsNullOrEmpty($sdk) -or -not (Test-Path $sdk)) { Fail "Android SDK not found. Set `$env:ANDROID_HOME." }
$ndk = $env:ANDROID_NDK_HOME
if ([string]::IsNullOrEmpty($ndk)) { $ndk = $env:ERIS_NDK }
if ([string]::IsNullOrEmpty($ndk)) {
  $ndkBase = Join-Path $sdk "ndk"
  if (Test-Path $ndkBase) {
    $ndk = Get-ChildItem $ndkBase -Directory | Sort-Object Name -Descending |
      Select-Object -First 1 -ExpandProperty FullName
  }
}
if ([string]::IsNullOrEmpty($ndk) -or -not (Test-Path $ndk)) { Fail "Android NDK not found. Set `$env:ANDROID_NDK_HOME or install an ndk\ directory under the SDK." }
$ndkBin = Join-Path $ndk "toolchains\llvm\prebuilt\windows-x86_64\bin"
$readelf = Join-Path $ndkBin "llvm-readelf.exe"
Step "sdk: $sdk"
Step "ndk: $ndk"

$bt = Get-ChildItem (Join-Path $sdk "build-tools") -Directory | Sort-Object Name -Descending |
  Select-Object -First 1 -ExpandProperty FullName
if ($bt -eq $null) { Fail "no build-tools under $sdk" }
$apksigner = Join-Path $bt "apksigner.bat"
$aapt2 = Join-Path $bt "aapt2.exe"
Step "build-tools: $bt"

# --- Stage per-ABI native libraries ------------------------------------------
$armDir = Join-Path $root "prebuilt\android\arm64-v8a"
$x64Dir = Join-Path $root "prebuilt\android\x86_64"
foreach ($d in @($armDir, $x64Dir)) {
  if (-not (Test-Path (Join-Path $d "liberis_wgpu.a")) -or -not (Test-Path (Join-Path $d "libwgpu_native.a"))) {
    Step "building Android native libraries (native\build-android.ps1)"
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "native\build-android.ps1")
    if ($LASTEXITCODE -ne 0) { Fail "native\build-android.ps1 failed" }
    break
  }
}

# --- Build the APK -------------------------------------------------------------
# A single -L parent is passed and the libraries live in per-ABI subdirs
# (prebuilt\android\<abi>\lib*.a). NOTE: passing both ABI dirs as separate
# -L entries does NOT work - lld (the NDK linker) hard-errors on the
# wrong-ABI archive instead of skipping it (measured 2027-01-01:
# "liberis_wgpu.a(...) is incompatible with elf_x86_64"). The packaging
# pipeline therefore resolves a -L dir to its <abi> subdirectory when one
# exists (the same layout the pipeline already uses for its own runtime
# prebuilt, lib/android/<abi>/liberis_rt_self.a); that resolution is a
# small erisscript-side change proposed alongside this feature - see the
# PR description / erisscript#57.
$prebuiltAndroid = Join-Path $root "prebuilt\android"
New-Item -ItemType Directory -Force (Split-Path -Parent $Out) | Out-Null
Step "building APK -> $Out"
& $Eris build "examples\android_window.ers" --target android-apk --release `
  --app-id "app.eris.wgpu.demo" --app-name "eris-wgpu Demo" `
  "-I$(Join-Path $root 'native')" "-I$(Join-Path $root 'native\vendor')" `
  "-L$prebuiltAndroid" `
  --link eris_wgpu --link wgpu_native `
  -o $Out
if ($LASTEXITCODE -ne 0) { Fail "eris build --target android-apk failed" }
if (-not (Test-Path $Out)) { Fail "APK was not produced: $Out" }
$apk = Get-Item $Out
Step "APK built: $($apk.FullName) ($($apk.Length) bytes)"

if ($SkipVerify) { Step "verification skipped (-SkipVerify)"; exit 0 }

# --- Verify ---------------------------------------------------------------------
Step "apksigner verify"
& $apksigner verify --print-certs $Out
if ($LASTEXITCODE -ne 0) { Fail "apksigner verify failed" }

Step "aapt2 badging (first lines)"
& $aapt2 dump badging $Out | Select-Object -First 3

Step "APK native libraries"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($apk.FullName)
$checkDir = Join-Path $root "build\android\apkcheck"
if (Test-Path $checkDir) { Remove-Item -Recurse -Force $checkDir }
foreach ($e in $zip.Entries) {
  if ($e.FullName -like "lib/*") {
    Write-Host "  $($e.FullName) $($e.Length)"
    $dest = Join-Path $checkDir ($e.FullName -replace '/', '\')
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, $dest, $true)
  }
}
$zip.Dispose()

$expectMachine = @{ "arm64-v8a" = "AArch64"; "x86_64" = "Advanced Micro Devices X86-64" }
$foundAbis = @()
foreach ($abi in @("arm64-v8a", "x86_64")) {
  $so = Join-Path $checkDir ("lib\" + $abi + "\liberis_app.so")
  if (-not (Test-Path $so)) { continue }
  $foundAbis += $abi
  Step "readelf $abi"
  & $readelf -h $so | Select-String "Class:|Machine:" | ForEach-Object { Write-Host "  $($_.Line.Trim())" }
  $hdr = & $readelf -h $so | Out-String
  if ($hdr -notmatch [regex]::Escape($expectMachine[$abi])) {
    Fail "liberis_app.so for $abi has the wrong ELF machine (wrong-ABI archive picked?): $so"
  }
  $syms = & $readelf --dyn-syms $so | Out-String
  if ($syms -notmatch "ANativeActivity_onCreate") { Fail "ANativeActivity_onCreate not exported by $so" }
  Write-Host "  ANativeActivity_onCreate: exported"
}
if ($foundAbis.Count -eq 0) { Fail "no liberis_app.so found for any known ABI in the APK" }
Step "VERIFY OK: signature valid, present ABIs ($($foundAbis -join ', ')) verified, ANativeActivity_onCreate exported"
