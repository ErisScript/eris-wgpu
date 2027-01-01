# build-android.ps1 - Build the eris-wgpu native bridge for Android (both
# ABIs) on a Windows host and stage the pinned static wgpu-native next to
# it: prebuilt\android\arm64-v8a\{liberis_wgpu.a, libwgpu_native.a} and
# prebuilt\android\x86_64\{liberis_wgpu.a, libwgpu_native.a}.
# libwgpu_native.a is ~54 MB and intentionally NOT committed (see
# .gitignore); liberis_wgpu.a is committed like the desktop prebuilts.
# wgpu-native must be linked STATICALLY into Android apps: the APK only
# carries lib\<abi>\liberis_app.so (see scripts\package-android-example.ps1).
#
# Requires an Android NDK (r26+): $env:ANDROID_NDK_HOME, $env:ERIS_NDK, or
# an ndk\ directory under $env:ANDROID_HOME / $env:ANDROID_SDK_ROOT.

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot

function Fail($msg) { Write-Host "error: $msg"; exit 1 }

$ndk = $env:ANDROID_NDK_HOME
if ([string]::IsNullOrEmpty($ndk)) { $ndk = $env:ERIS_NDK }
if ([string]::IsNullOrEmpty($ndk)) {
    $sdk = $env:ANDROID_HOME
    if ([string]::IsNullOrEmpty($sdk)) { $sdk = $env:ANDROID_SDK_ROOT }
    if ([string]::IsNullOrEmpty($sdk)) {
        $cand = Join-Path $env:LOCALAPPDATA "Android\Sdk"
        if (Test-Path $cand) { $sdk = $cand }
    }
    if (-not [string]::IsNullOrEmpty($sdk) -and (Test-Path (Join-Path $sdk "ndk"))) {
        $ndk = Get-ChildItem (Join-Path $sdk "ndk") -Directory | Sort-Object Name -Descending |
            Select-Object -First 1 -ExpandProperty FullName
    }
}
if ([string]::IsNullOrEmpty($ndk) -or -not (Test-Path $ndk)) {
    Fail "Android NDK not found. Set `$env:ANDROID_NDK_HOME (or `$env:ERIS_NDK)."
}
$ndkBin = Join-Path $ndk "toolchains\llvm\prebuilt\windows-x86_64\bin"
$clang = Join-Path $ndkBin "clang.exe"
$llvmAr = Join-Path $ndkBin "llvm-ar.exe"
if (-not (Test-Path $clang)) { Fail "NDK clang not found: $clang" }
Write-Host "ndk: $ndk"

$wgpuTag = (Get-Content (Join-Path $Root "native\vendor\webgpu\VERSION") -Raw).Trim()
$dl = Join-Path $Root "native\build\android"
New-Item -ItemType Directory -Force $dl | Out-Null

$abis = @(
    @{ Dir = "android\arm64-v8a"; Triple = "aarch64-linux-android24"; ZipArch = "aarch64" },
    @{ Dir = "android\x86_64";    Triple = "x86_64-linux-android24";  ZipArch = "x86_64" }
)
foreach ($a in $abis) {
    $dest = Join-Path $Root ("prebuilt\" + $a.Dir)
    New-Item -ItemType Directory -Force $dest | Out-Null

    $nativeA = Join-Path $dest "libwgpu_native.a"
    if (-not (Test-Path $nativeA)) {
        $zipName = "wgpu-android-$($a.ZipArch)-release.zip"
        $zipPath = Join-Path $dl $zipName
        if (-not (Test-Path $zipPath)) {
            $url = "https://github.com/gfx-rs/wgpu-native/releases/download/$wgpuTag/$zipName"
            Write-Host "downloading $url"
            Invoke-WebRequest -Uri $url -OutFile $zipPath
        }
        $extract = Join-Path $dl $a.ZipArch
        if (Test-Path $extract) { Remove-Item -Recurse -Force $extract }
        Expand-Archive -Path $zipPath -DestinationPath $extract
        Copy-Item (Join-Path $extract "lib\libwgpu_native.a") $nativeA
    }

    $tag = $a.Dir -replace '[\\/]', '-'
    $obj = Join-Path $dl ("eris_wgpu-" + $tag + ".o")
    Write-Host "compiling eris_wgpu.c for $($a.Dir) ($($a.Triple))"
    & $clang "--target=$($a.Triple)" -O2 -fPIC -Wall -Wextra -Werror `
        "-I$(Join-Path $Root 'native')" "-I$(Join-Path $Root 'native\vendor')" `
        -c (Join-Path $Root "native\eris_wgpu.c") -o $obj
    if ($LASTEXITCODE -ne 0) { Fail "eris_wgpu.c compile failed for $($a.Dir)" }
    $bridgeA = Join-Path $dest "liberis_wgpu.a"
    if (Test-Path $bridgeA) { Remove-Item -Force $bridgeA }
    & $llvmAr rcs $bridgeA $obj
    if ($LASTEXITCODE -ne 0) { Fail "llvm-ar failed for $($a.Dir)" }
    Write-Host "built $bridgeA (+ staged libwgpu_native.a)"
}
Write-Host "Android prebuilts ready (wgpu-native $wgpuTag, static)."
