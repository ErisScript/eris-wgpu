param(
    [string]$WgpuDir = $env:WGPU_NATIVE_DIR,
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
if (-not $WgpuDir) {
    throw "Set -WgpuDir or WGPU_NATIVE_DIR to your wgpu-native directory."
}
if (-not $Out) {
    $Out = Join-Path $Root "native\build\eris_wgpu.lib"
}
$OutDir = Split-Path -Parent $Out
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Obj = Join-Path $env:TEMP ("eris_wgpu_" + [guid]::NewGuid().ToString("N") + ".obj")
try {
    & cl /nologo /O2 /W4 /WX /I "$WgpuDir\include" /c "$Root\native\eris_wgpu.c" "/Fo$Obj"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & lib /nologo "/OUT:$Out" "$Obj"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Built $Out"
} finally {
    if (Test-Path $Obj) { Remove-Item -Force $Obj }
}
