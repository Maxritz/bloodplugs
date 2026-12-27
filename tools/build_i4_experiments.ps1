# Builds the isolated INT4 experiment kernels (i4_variants, i4_w64, i4_v2,
# i4_v3, i4_v4, i4_v5 and the SSA-scheduled i4_v5_ssa used by the split-K
# probe). These are NOT embedded in the Blood plugin blob; the production
# blob is built only by tools/build_kernels.ps1.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_i4_experiments.ps1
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

$experiments = @(
    @{ Src = "kernels\i4_variants.hip"; Name = "i4_variants"; Extra = @() },
    @{ Src = "kernels\i4_w64.hip";      Name = "i4_w64";      Extra = @("-mwavefrontsize64") },
    @{ Src = "kernels\i4_v2.hip";       Name = "i4_v2";       Extra = @() },
    @{ Src = "kernels\i4_v3.hip";       Name = "i4_v3";       Extra = @() },
    @{ Src = "kernels\i4_v4.hip";       Name = "i4_v4";       Extra = @() },
    @{ Src = "kernels\i4_v5.hip";       Name = "i4_v5";       Extra = @() },
    # v6 cluster-order kernel uses the SSA scheduler: 148 VGPR (3 blocks/WGP) vs 163 default (2 blocks/WGP).
    @{ Src = "kernels\i4_v6.hip";       Name = "i4_v6";       Extra = @("-mllvm", "-amdgpu-use-ssa-machine-scheduler") },
    # v7 persistent Stream-K: SSA scheduler keeps VGPR within the 3-blocks/WGP budget.
    @{ Src = "kernels\i4_v7.hip";       Name = "i4_v7";       Extra = @("-mllvm", "-amdgpu-use-ssa-machine-scheduler") },
    # Split-K probe (tests/i4_v5_splitk_probe.py) loads this SSA-scheduled build:
    # 140 VGPR (same 3 blocks/WGP as frozen c8) vs 163 VGPR default (2 blocks/WGP).
    @{ Src = "kernels\i4_v5.hip";       Name = "i4_v5_ssa";   Extra = @("-mllvm", "-amdgpu-use-ssa-machine-scheduler") }
)

foreach ($v in $experiments) {
    $srcPath = Join-Path $root $v.Src
    if (-not (Test-Path $srcPath)) { continue }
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
