# Builds the isolated W4A16 M=8 K-chunked activation-staging experiment
# (kernels\w4a16_chunk.hip -> build\w4a16_chunk_gfx1031.hsaco + .s).
# NOT embedded in the plugin or in src/w4a16_blob.blood.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_w4a16_chunk.ps1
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
$src = Join-Path $root "kernels\w4a16_chunk.hip"
$hs = Join-Path $build "w4a16_chunk_$Arch.hsaco"
$asm = Join-Path $build "w4a16_chunk_$Arch.s"
$flags = @("-mllvm", "-amdgpu-skip-cache-invalidations")
& $clang --offload-arch=$Arch --cuda-device-only -O3 @flags --rocm-device-lib-path=$deviceLibs `
    -o $hs -x hip $src 2>&1 | Out-String | Write-Host
if ($LASTEXITCODE -ne 0) { throw "w4a16_chunk compile failed ($LASTEXITCODE)" }
& $clang --offload-arch=$Arch --cuda-device-only -O3 @flags --rocm-device-lib-path=$deviceLibs `
    -S -o $asm -x hip $src 2>&1 | Out-String | Write-Host
if ($LASTEXITCODE -ne 0) { throw "w4a16_chunk asm emit failed ($LASTEXITCODE)" }
Write-Host ("built experiment w4a16_chunk ({0} bytes) -> {1}" -f (Get-Item $hs).Length, $hs)
