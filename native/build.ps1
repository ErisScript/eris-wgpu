param(
    [string]$WgpuDir = $env:WGPU_NATIVE_DIR,
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if ($WgpuDir -and (Test-Path (Join-Path $WgpuDir "include\webgpu\webgpu.h"))) {
    $IncDir = Join-Path $WgpuDir "include"
} else {
    $IncDir = Join-Path $Root "native\vendor"
}
if (-not $Out) {
    $Out = Join-Path $Root "native\build\eris_wgpu.lib"
}
$OutDir = Split-Path -Parent $Out
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Obj = Join-Path $env:TEMP ("eris_wgpu_" + [guid]::NewGuid().ToString("N") + ".obj")
try {
    & cl /nologo /O2 /W4 /WX /utf-8 /I "$IncDir" /c "$Root\native\eris_wgpu.c" "/Fo$Obj"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & lib /nologo "/OUT:$Out" "$Obj"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Built $Out (headers: $IncDir)"
} finally {
    if (Test-Path $Obj) { Remove-Item -Force $Obj }
}
