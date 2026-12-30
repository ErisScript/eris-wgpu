param(
    [string]$Tag = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Tag) {
    if ($env:ERIS_WGPU_PREBUILT_TAG) {
        $Tag = $env:ERIS_WGPU_PREBUILT_TAG
    } else {
        $toml = Get-Content (Join-Path $Root "eris.toml") -Raw
        if ($toml -match 'version\s*=\s*"([^"]+)"') {
            $Tag = "v" + $Matches[1]
        } else {
            throw "Could not determine version from eris.toml"
        }
    }
}

$Platform = "windows-x86_64"
$Archive = "eris-wgpu-prebuilt-windows-x86_64.zip"
$Dest = Join-Path $Root "prebuilt\$Platform"
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

$DllPath = Join-Path $Dest "wgpu_native.dll"
$LibPath = Join-Path $Dest "eris_wgpu.lib"
if ((Test-Path $DllPath) -and (Test-Path $LibPath)) {
    Write-Host "Prebuilt $Platform bundle already present in $Dest"
    Write-Host "Link flags: -L `"$Dest`" --link eris_wgpu --link wgpu_native"
    exit 0
}

$Url = "https://github.com/ErisScript/eris-wgpu/releases/download/$Tag/$Archive"
$TmpZip = Join-Path $env:TEMP ("eris_wgpu_prebuilt_" + [guid]::NewGuid().ToString("N") + ".zip")
try {
    Write-Host "Downloading $Url ..."
    Invoke-WebRequest -Uri $Url -OutFile $TmpZip
    Expand-Archive -Path $TmpZip -DestinationPath $Dest -Force
    Write-Host "Installed prebuilt $Platform bundle to $Dest"
    Write-Host "Link flags: -L `"$Dest`" --link eris_wgpu --link wgpu_native"
} finally {
    if (Test-Path $TmpZip) { Remove-Item -Force $TmpZip }
}
