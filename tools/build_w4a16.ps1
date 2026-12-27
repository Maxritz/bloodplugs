# Builds the isolated W4A16 experiment kernel kernels\w4a16.hip (Phase 1
# baseline GEMM). NOT embedded in the Blood plugin blob; the production blob
# is built only by tools/build_kernels.ps1.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_w4a16.ps1
param(
    [string]$RocmRoot = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } else { "C:\Rocm10" }),
    [string]$Arch = "gfx1031"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$clang = Join-Path $RocmRoot "lib\llvm\bin\clang.exe"
$deviceLibs = Join-Path $RocmRoot "lib\llvm\amdgcn\bitcode"
$build = Join-Path $root "build"
New-Item -ItemType Directory -Force -Path $build | Out-Null
$isaFlags = @("-mllvm", "-amdgpu-skip-cache-invalidations")

$variants = @(
    @{ Src = "kernels\w4a16.hip"; Name = "w4a16"; Extra = @() }
)

foreach ($v in $variants) {
    $srcPath = Join-Path $root $v.Src
    if (-not (Test-Path $srcPath)) { throw "missing $($v.Src)" }
    $vHs = Join-Path $build ("{0}_{1}.hsaco" -f $v.Name, $Arch)
    $vAsm = Join-Path $build ("{0}_{1}.s" -f $v.Name, $Arch)
    & $clang --offload-arch=$Arch --cuda-device-only -O3 @isaFlags @($v.Extra) --rocm-device-lib-path=$deviceLibs `
        -o $vHs -x hip $srcPath 2>&1 | Out-String | Write-Host
    if ($LASTEXITCODE -ne 0) { throw "$($v.Src) compile failed ($LASTEXITCODE)" }
    & $clang --offload-arch=$Arch --cuda-device-only -O3 @isaFlags @($v.Extra) --rocm-device-lib-path=$deviceLibs `
        -S -o $vAsm -x hip $srcPath 2>&1 | Out-String | Write-Host
    if ($LASTEXITCODE -ne 0) { throw "$($v.Src) asm emit failed ($LASTEXITCODE)" }
    Write-Host ("built experiment {0} ({1} bytes) -> {2}" -f $v.Name, (Get-Item $vHs).Length, $vHs)
}
