# bloodplugs — RDNA2 (gfx1031) Software Cooperative Matrix Unit

**A Blood cdylib plugin (`bloodplugs.dll` + `bloodplugs.h`) that turns the AMD RDNA2 VALU dot-product family into a cooperative matrix engine for LLM and native engines over a plain C ABI.**

- **Target:** AMD Radeon RX 6700 XT / Navi 22 (`gfx1031`), 40 CUs = 80 SIMD32, 2424 MHz, 96 MiB Infinity Cache, 192-bit GDDR6.
- **Built with:** [Blood](https://github.com/anomalyco/blood) 0.0.25 + ROCm 10 HIP runtime (loaded dynamically at run time).
- **Modes:** FP16 (`v_dot2_f32_f16`), INT16 (`v_dot2_i32_i16`), INT8 (`v_dot4_i32_i8`), INT4 (`v_dot8_i32_i4`).
- **Correctness:** all integer modes are bit-exact INT32; FP16 is within `1.1e-6` relative error versus float32 NumPy.
- **Status:** production INT4 engine `gemm_nt_i4_c8_kernel` runs at **80.9–81.0 TOPS (81.5% of the 99.29 TOPS dot8 peak)** on 3072³/4096³.

RDNA2 has **no WMMA/MFMA matrix cores**. The matrix engine is the VOP3P dot family, issued at full VALU rate (1 instruction/clk/SIMD32, 80 SIMD32):

| Instruction | Builtin | MACs / lane / instr | Accumulator | Production kernel |
|---|---|---:|---|---|
| `v_dot2_f32_f16` | `__builtin_amdgcn_fdot2` | 2 (fp16) | f32 | `gemm_nt_f16_kernel` |
| `v_dot2_i32_i16` | `__builtin_amdgcn_sdot2` | 2 (i16) | i32, exact | `gemm_nt_i16_kernel` |
| `v_dot4_i32_i8` | `__builtin_amdgcn_sdot4` | 4 (i8) | i32, exact | `gemm_nt_i8_kernel` |
| `v_dot8_i32_i4` | `__builtin_amdgcn_sdot8` | 8 (i4) | i32, exact | `gemm_nt_i4_c8_kernel` |

("dp4a"/"dp4a/sdot4" are NVIDIA/CDNA spellings; on gfx1031 the exact names above are what the disassembly shows.)

---

## Contents

- [Performance scores](#performance-scores)
- [Architecture](#architecture)
- [API](#api)
- [Build](#build)
- [Testing](#testing)
- [Experiment history and negative results](#experiment-history-and-negative-results)
- [Limitations and ceiling analysis](#limitations-and-ceiling-analysis)
- [Repository layout](#repository-layout)

---

## Performance scores

### Test platform and peaks

| Item | Value |
|---|---|
| GPU | AMD RX 6700 XT (Navi 22, `gfx1031`), 12 GB VRAM |
| Compute | 40 CUs = 20 WGPs = 80 SIMD32 |
| Clock | 2424 MHz |
| Cache / memory | 96 MiB Infinity Cache, 192-bit GDDR6 (384 GB/s theoretical) |
| Driver / runtime | ROCm 10 `amdhip64_7.dll`, AMD clang 24.0.0git (HIP 7.18) |
| Peak dot2 (f16/i16) | **24.82 TFLOPS** |
| Peak dot4 (i8) | **49.64 TOPS** |
| Peak dot8 (i4) | **99.29 TOPS** |

Peaks use `80 SIMD32 × 32 lanes × 16 ops/instr × 2.424 GHz` (2 ops per MAC, the FLOPS convention). All percentages below use these clock-adjusted peaks.

### INT4 canonical benchmark (headline)

Measured through `bloodplugs.dll` device-resident API by `tests/i4_canonical_bench.py`:
5 repeats × 15 launches per shape, warmup before timing, **median of the 5 repeat minima** with HIP events. This is a best-case measurement, not sustained throughput; any exactness mismatch raises `AssertionError` and fails the run. Raw log: [`docs/i4-canonical-bench-output.txt`](docs/i4-canonical-bench-output.txt).

| Shape | Median min (ms) | TOPS | % of 99.29 peak | Range (ms) | Exact |
|---|---:|---:|---:|---:|---|
| 1024×1024×1024 | 0.0539 | **39.84** | 40.1% | 0.0454–0.0617 | yes |
| 2048×2048×2048 | 0.2435 | **70.56** | 71.1% | 0.2413–0.2454 | yes |
| 3072×3072×3072 | 0.7168 | **80.89** | **81.5%** | 0.7024–0.7230 | yes |
| 4096×4096×4096 | 1.6977 | **80.96** | **81.5%** | 1.6771–1.7087 | yes |
| 128×4096×4096 | 0.0859 | **50.00** | 50.4% | 0.0505–0.0982 | yes |

Session-to-session variation is 3–8% (clock/thermal drift): a previous session of the same test measured 38.09 / 74.05 / 83.40 / 80.27 / 45.74 TOPS, so 3072³ stays at 80.9–83.4 TOPS across sessions. Compare variants within one harness run.

### Multi-precision GEMM

Kernel-only HIP-event timings from the full DLL suite, [`docs/test-dll-output.txt`](docs/test-dll-output.txt). This is a separate run from the canonical INT4 table above; numbers drift with clocks/cache state between runs.

| Shape | f16 TFLOPS (% peak) | i16 TFLOPS (% peak) | i8 TOPS (% peak) | i4 TOPS (% peak, suite run) |
|---|---:|---:|---:|---:|
| 1024³ | 9.37 (37.8%) | 9.19 (37.0%) | 14.89 (30.0%) | 32.52 (32.8%) |
| 2048³ | 14.02 (56.5%) | 13.93 (56.1%) | 26.69 (53.8%) | 69.85 (70.4%) |
| 3072³ | 14.55 (58.6%) | — | 28.83 (58.1%) | 82.83 (83.4%) |
| 4096³ | 8.91 (35.9%) | 9.15 (36.9%) | 21.78 (43.9%) | 72.30 (72.8%) |
| 128×4096×4096 | 11.04 (44.5%) | 11.59 (46.7%) | 19.41 (39.1%) | 42.69 (43.0%) |

Notes:
- The i4 suite row routes through the production `gemm_nt_i4_c8_kernel`; the canonical table above is the authoritative INT4 record. `gemm_nt_i4_kernel` (control) is preserved for comparison and is still exercised by `tests/i4_experiments.py`.
- f16 4096³ has a 128 MiB working set (A 32 + B 32 + C 64 MiB), which exceeds the 96 MiB Infinity Cache and is sensitive to clocks and memory state; other f16 4096³ runs reached **14.76 TFLOPS** (59.5% of dot2 peak). On 3072³ (72 MiB) the kernel holds ~14.5–14.7 TFLOPS.
- i4 4096³ working set is 80 MiB, so it stays inside Infinity Cache; the canonical i4 result is 80.96 TOPS.

### Decode GEMV path (auto for small M)

Wave-per-row GEMV kernels (`gemv_nt_{f16,i16,i8,i4}_kernel`) with MT in {1,2,4,8} (padded M), activations staged in dynamic LDS, `uint4` weight loads (512 B per wave load), and `__shfl_xor` reduction. Auto-dispatch: f16/i16 GEMV for M ≤ 4, i8/i4 GEMV for M ≤ 8; override with `bloodplugs_set_gemv_max(0..8)`.

Burst timing (wall-clock, launch overhead amortized), N = K = 4096/5120, weights fit in the 96 MiB Infinity Cache:

| Weights | M | GEMM forced | GEMV | GEMV effective GB/s |
|---|---:|---:|---:|---:|
| f16 4096² (32 MiB) | 1 | 284.9 µs | 82.0 µs | 409 GB/s |
| f16 5120² (50 MiB) | 1 | 319.4 µs | 113.6 µs | 461 GB/s |
| i8 4096² (16 MiB) | 1 | 189.3 µs | 72.1 µs | 233 GB/s |
| i8 5120² (25 MiB) | 1 | 180.3 µs | 77.2 µs | 340 GB/s |
| i4 4096² (8 MiB) | 1 | 106.2 µs | 50.8 µs | 165 GB/s |
| i4 5120² (12 MiB) | 1 | 121.8 µs | 55.2 µs | 238 GB/s |

Calibration versus Navi-21-class anchors scaled to RX 6700 XT 384 GB/s DRAM: f16 GEMV reaches 73–76% of theoretical DRAM bandwidth (392–461 GB/s absolute; weights are cache-resident so bursts can exceed 384 GB/s), compared with rocBLAS fp16 GEMV at 443.9 GB/s (87.7% on a 512 GB/s card). **Open issue on this host:** any working set above 96 MiB collapses to ~20–25 GB/s even in PyTorch (D2D copy 19 GB/s, sum 25 GB/s, torch GEMV 128 MiB 12.7 GB/s; ours 24 GB/s), so DRAM-resident streaming could not be validated on this machine.

### Optimization history (before/after)

All improvements verified by exactness checks; see [`docs/SHERLOCK-REPORT.md`](docs/SHERLOCK-REPORT.md) for the baseline → decompose → instrument → optimize → verify evidence.

| Kernel | v1 baseline | Final | Change |
|---|---:|---:|---:|
| f16 4096³ | 11.66 TFLOPS | 14.76 TFLOPS | **+26.6%** |
| f16 2048³ | 11.05 TFLOPS | 13.75 TFLOPS | **+24.4%** |
| i8 4096³ | 23.23 TOPS | 28.72 TOPS | **+23.6%** |
| i8 2048³ | 16.39 TOPS | 25.48 TOPS | **+55.5%** |
| i8 1024³ | 8.06 TOPS | 15.93 TOPS | **+97.6%** |
| i4 4096³ | 41.40 TOPS (BK=64) | 57.95 TOPS (BK=128, old control) → **80.96 TOPS (c8)** | **+95.6%** |
| i4 2048³ | 26.41 TOPS | 48.50 TOPS (BK=128) → **70.56 TOPS (c8)** | **+167%** |

Key production steps:
1. **LDS layout and vector reads** — deep-buffered `__align__(16)` LDS with stride 68/132 dwords converts fragment reads to conflict-free `ds_read_b128` (3 per kp for 32 dots); the hot loop went from `ds_read2_b32 ×6/kp` to `ds_read_b128 ×3/kp`.
2. **Software pipeline** — 1 barrier per K stage with next-stage `global_load_dwordx4` issued before dots and staged through VGPRs into the alternate LDS buffer.
3. **i8 BK fix** — double buffering with BK=32 bytes regressed i8; raising BK to 64 bytes restored and exceeded baseline.
4. **INT4 BK=128** — 128 int4 elements = 64 packed bytes per stage, 117 VGPR, 17,408 B LDS, 7 waves/SIMD for the control kernel; 4096³ 41.40 → 57.95 TOPS.
5. **SCMU v3 fast 8-wave cluster (`c8`)** — unguarded full-tile staging loads, outer stage loop unrolled ×2, full-KP unroll 4, 16-byte vector epilogue, 141 VGPR (144 allocation, 3 blocks/WGP = 6 waves/SIMD), 33,792 B LDS, 0 spills. Exact INT4 reached 80.9–81.0 TOPS (81.5% of peak).

Round-robin comparison of the INT4 production dispatch (HIP-event medians, 9 bursts; [`docs/i4-v3-probe-output.txt`](docs/i4-v3-probe-output.txt), [`docs/i4-v3-probe2-output.txt`](docs/i4-v3-probe2-output.txt), [`docs/i4-dispatch-probe-output.txt`](docs/i4-dispatch-probe-output.txt)):

| Shape | old 8×8 base | old 8×4 | c8 (production) | Best speed-up |
|---|---:|---:|---:|---:|
| 1024³ | 33–34 TO | 38–39 TO | **45.3–45.8 TO** | 1.33× base |
| 2048³ | 55–56 TO | 52 TO | **70.2–71.7 TO** | 1.27× base |
| 3072³ | 71–73 TO | 56 TO | **80.3–82.0 TO** | 1.13× base |
| 4096³ | 64–67 TO | 55 TO | **74.1–75.8 TO** | 1.14× base |
| 128×4096×4096 | 30–31 TO | 33–37 TO | **43.2–46.4 TO** | 1.43× base |
| 512×4096×4096 | 43–46 TO | 48 TO | **62.4–68.1 TO** | 1.35× base |
| 128×4096×11008 | 54.1 TO | 49.8 TO | **58.3 TO** | 1.08× |

### Vendor baseline (torch + rocBLAS, same RX 6700 XT)

Dedicated head-to-head run with torch 2.17.0a0 + ROCm 10.4 / rocBLAS (see [`docs/SHERLOCK-REPORT.md`](docs/SHERLOCK-REPORT.md) §7):

| Shape | rocBLAS fp16 GEMM | bloodplugs f16 | Ratio (rocBLAS / bloodplugs) |
|---|---:|---:|---:|
| 1024³ | 14.38 TFLOPS | 12.63 | 1.14× |
| 2048³ | 18.38 TFLOPS | 13.75 | 1.34× |
| 3072³ | 21.11 TFLOPS | 14.67 | 1.44× |
| 4096³ | 21.30 TFLOPS | 14.76 | 1.44× |
| 128×4096×4096 | 12.30 TFLOPS | 12.14 | 1.01× |

rocBLAS reaches 85.8% of the 24.82 TFLOPS dot2 peak at 4096³ with tighter register tiling / fewer non-dot instructions. `torch._int_mm` (int8) fails on gfx1031 with `HIPBLAS_STATUS_INVALID_VALUE` from `hipblasLtMatmulAlgoGetHeuristic`, while bloodplugs provides exact int8/i16/i4 paths through the C ABI. Use rocBLAS for dense fp16 prefill, or bloodplugs for exact integer GEMM and as the matrix-unit dispatch layer.

### Measurement methodology and caveats

- **Timing:** kernel-only HIP events; device-resident API (no host/device copies in the timed loop); warmup launches before measurement.
- **Driver timing trap:** on this Windows ROCm 10 driver, a D2H `hipMemcpy` queued between `hipEventRecord(stop)` and `hipEventSynchronize` makes elapsed time negative/noisy (3 negative values in 20 samples). Public calls order launch → sync (records event elapsed) → D2H copy; re-probe: 0 negatives in 200.
- **Short kernels:** kernels under ~50 µs show event quantisation noise and are excluded from conclusions (e.g. 512³ baselines varied 7–54 TOPS).
- **No cache counters:** gfx10 rocprof exposes no cache hit/miss counters (78 counters total, zero cache counters), so Infinity Cache claims rest on throughput/bandwidth inference only.
- **Variance:** clock/thermal drift of 3–8% across sessions; compare variants within one round-robin harness.

---

## Architecture

### Data path and plugin stack

```mermaid
flowchart TB
    subgraph Caller["LLM engine / C caller"]
        E["C ABI call: gemm_* / dev_* / matrix_unit_*"]
    end
    subgraph DLL["bloodplugs.dll (Blood cdylib)"]
        ABI["src/lib.blood: validation, byte sizes, grid, swizzle, dispatch"]
        REG["src/registry.blood: static capability registry (20 kernels)"]
        SCMU["src/scmu.blood: MatrixUnit (mode, fragments, commit)"]
        BLOB["src/kernel_blob.blood: embedded gfx1031 hsaco (12 kernels)"]
        BRIDGE["src/hip_bridge.c: LoadLibrary(HIP_PATH\\bin\\amdhip64_7.dll)"]
    end
    subgraph GPU["RX 6700 XT (gfx1031)"]
        MOD["hipModuleLoadData: 12 kernels"]
        VALU["80 SIMD32 VALU: v_dot2_f32_f16 / v_dot2_i32_i16 / v_dot4_i32_i8 / v_dot8_i32_i4"]
        LDS["LDS 2 x [kp][row], stride 68/132 dwords (64 KiB/workgroup cap)"]
        IC["96 MiB Infinity Cache (group_m swizzled tile order)"]
        VRAM["VRAM: A/B/C device buffers"]
    end
    E --> ABI --> SCMU
    E -. pure metadata query .-> REG
    ABI -. capabilities .-> REG
    ABI --> BRIDGE
    SCMU --> BRIDGE
    BRIDGE --> MOD --> VALU
    VRAM -->|global_load_dwordx4 stage k+1| LDS
    LDS -->|ds_read_b128 per kp| VALU
    VALU -->|32 or 64 accumulators/lane| VRAM
    IC -. serves tiled A/B strips .- LDS
```

### Per-block software pipeline (double buffered, one barrier per K stage)

```mermaid
flowchart LR
    S0["prologue: load stage 0 -> VGPRs -> LDS buf 0; barrier"]
    L["issue global loads of stage ks+1 into VGPRs (dwordx4)"]
    D["compute stage ks: 8 or 16 kp x 32/64 dots, ds_read_b128 per kp"]
    W["write staged VGPRs -> LDS buf (ks+1)&1 (ds_write2)"]
    B["s_barrier (1 per stage)"]
    N{"ks+1 < stages?"}
    S0 --> L --> D --> W --> B --> N
    N -->|yes| L
    N -->|no| EP["epilogue: compute last stage; store outputs"]
```

### Production kernel portfolio (embedded in `bloodplugs.dll`)

The embedded blob contains 12 gfx1031 kernels generated from `kernels/gemm.hip`:

| Kernel | Role | Tile / configuration | VGPR | LDS (B) | Occupancy |
|---|---|---|---:|---:|---|
| `gemm_nt_f16_kernel` | FP16 GEMM | 64×64×64 B K-stage, 128 threads (4 waves) | 117 | 17,408 | 7 waves/SIMD |
| `gemm_nt_i16_kernel` | INT16 GEMM | 64×64×64 B K-stage, 128 threads | 117 | 17,408 | 7 waves/SIMD |
| `gemm_nt_i8_kernel` | INT8 GEMM | 64×64×64 B K-stage, 128 threads | 117 | 17,408 | 7 waves/SIMD |
| `gemm_nt_i4_kernel` | INT4 control GEMM (fallback) | 64×64, BK=128 int4 (64 B), 4×8 lane = 32 acc | 117 | 17,408 | 7 waves/SIMD |
| `gemm_nt_i4_coop1_kernel` | single-accumulator-group experiment | 64×64, BK=64 int4, 512 threads, 1×8 = 8 acc | 86 | 8,704 | 11 waves/SIMD |
| `gemv_nt_f16_kernel` | FP16 decode GEMV | wave-per-row, MT ∈ {1,2,4,8}, dynamic LDS | 54 | dynamic | — |
| `gemv_nt_i16_kernel` | INT16 decode GEMV | wave-per-row | 54 | dynamic | — |
| `gemv_nt_i8_kernel` | INT8 decode GEMV | wave-per-row | 54 | dynamic | — |
| `gemv_nt_i4_kernel` | INT4 decode GEMV | wave-per-row | 54 | dynamic | — |
| `gemm_nt_i4_8x8_kernel` | older 8×8 fallback | 64×128 tile, 8×8 lane = 64 acc, 5 waves/SIMD | 180 | 25,600 | 5 waves/SIMD |
| `gemm_nt_i4_8x4_kernel` | small-shape fallback | 8×4 lane = 32 acc | 117 | 17,408 | 7 waves/SIMD |
| **`gemm_nt_i4_c8_kernel`** | **production INT4 engine** | **128×128 8-wave cluster (2×4 waves), 256 threads, 8×8 lane = 64 acc, BK=128, strides 132/132** | **141** | **33,792** | **3 blocks/WGP = 6 waves/SIMD** |

### INT4 dispatch policy (`launch_i4`)

1. **GEMV** when `M ≤ 8` (override with `bloodplugs_set_gemv_max`).
2. **c8 (`gemm_nt_i4_c8_kernel`)** when:
   - `M ≥ 128` and `N ≥ 128`,
   - c8 block count `ceil(M/128) × ceil(N/128) ≥ 32` (conservative crossover),
   - `K ≥ 128` and `K % 128 == 0`,
   - A/B 16-byte aligned (C alignment required only when `N % 4 != 0`).
3. **Fallbacks:** old 8×8 (M, N ≥ 2048), 8×4, and the control kernel.

The 32-block gate comes from an 11-round small-shape probe ([`docs/i4-small-dispatch-probe-output.txt`](docs/i4-small-dispatch-probe-output.txt)); it is a conservative crossover, not an absolute boundary. 8×4 wins most points below 32 blocks (128³ 0.326 vs 0.295 TOPS; 384³ 6.86 vs 6.17; 128×1024² 13.34 vs 10.51; 640³ 19.90 vs 19.32), with measured exceptions at 512³ (c8 12.405 vs 8×4 11.624) and 256×1024² (c8 20.883 vs 19.645); c8 wins from ~32 blocks (768³ 29.34 vs 25.95; 1024³ 42.44 vs 38.23; 256×2048² 39.84 vs 36.56).

### SCMU: Software Cooperative Matrix Unit

`src/scmu.blood` provides a stateful matrix-unit facade that behaves like a cooperative matrix engine:

```c
typedef struct bloodplugs_MatrixUnit {
    uint32_t mode;   // 0=I4 1=I8 2=I16 3=F16
    uint32_t flags;
    uint64_t m, n, k;
    uint64_t a_ptr, b_ptr, c_ptr;   // device fragments owned by the unit
    uint64_t group_m;               // Infinity-Cache tile swizzle width
} bloodplugs_MatrixUnit;
```

- `bloodplugs_matrix_unit_init(&u, mode, m, n, k)` allocates the fragments.
- `bloodplugs_matrix_unit_load_a/b(&u, bytes, nbytes)` copies host operands to device.
- `bloodplugs_matrix_unit_multiply_accumulate(&u)` runs the cooperative dot engine over K.
- `bloodplugs_matrix_unit_commit(&u, c_bytes, nbytes)` syncs and copies the device result back.
- `bloodplugs_matrix_unit_set_swizzle(&u, group_m)` changes tile rasterisation.
- `bloodplugs_matrix_unit_destroy(&u)` releases fragments.

Fragment layout: f16/i16/i8 and the INT4 fallback use a 64×64 output tile, 4 wave32 per block, 2×2 waves of 32×32, 4 rows × 8 cols = 32 accumulators per lane, K stage 64 bytes per row, double-buffered LDS. The INT4 fast path (`gemm_nt_i4_c8_kernel`) uses the 8-wave 128×128 cluster described above. `choose_schedule(m,n,k)` in Blood hints GEMV (M ≤ 8, memory-bound) vs GEMM vs batched GEMM.

### RDNA2 unit coverage — what is actually used

| RDNA2 unit (gfx1031) | Used? | How / why not |
|---|---|---|
| 80 SIMD32 VALU (40 CU) | **Yes** | Every block runs on the same SIMD32s as pixel/vertex/compute shaders; 1 issue/clk/SIMD; no VOPD (that is RDNA3). |
| VOP3P dot family | **Yes, all four** | `v_dot2_f32_f16`, `v_dot2_i32_i16`, `v_dot4_i32_i8`, `v_dot8_i32_i4` — 2/2/4/8 MACs per lane per instruction, full rate. |
| Packed FP16 (`v_pk_fma_f16`) | No | Shares VALU with dot2 and issues slower (0.767 vs 0.860 instr/clk/SIMD); `v_dot2_f32_f16` accumulates in f32 and is the better inner loop. |
| Scalar unit | **Yes (automatic)** | Wave-uniform tile coords, loop counters and base addresses compile to `s_*`/SGPR ops running beside VALU issue. |
| LDS (128 KiB/WGP, 64 banks, 64 KiB/workgroup cap) | **Yes** | f16/i8/i16: 17,408 B (strides 68/68); INT4 fallback: 17,408 B (68/132); c8: 33,792 B (132/132). 64-bank model: `ds_read_b128`/`ds_write2_b32` conflict-free at 68/132 (mod-32 model refuted: the `pk` plane-permutation was neutral). |
| Registers / occupancy | **Used, measured** | Wave32 VGPR allocates in 16-reg granules: 117→128 (7 waves/SIMD), 179→192 (5), 141→144 (c8: 7 waves capacity → 3 blocks/WGP = 6 waves/SIMD). 168 VGPR (→176) drops the 8-wave cluster to 2 blocks = 4 waves/SIMD and measured ~8% slower. |
| Infinity Cache 96 MiB | **Yes (tile swizzle)** | `group_m=4` column-group rasterisation; f16 4096³ working set is 128 MiB (exceeds IC, measured 14.5 → 9.1 TFLOPS cliff in one run vs 3072³); i4 4096³ working set is 80 MiB (fits). Explicit DLC/SLC store hints (L2 bypass / Hit-No-Allocate) were **slower** (62.7 vs 80.3 TOPS at 3072³) and rejected. |
| L2 / DRAM | Yes | 128 B fetch granularity; rows are loaded as `dwordx4` (16 B/lane, 64–128 B per row chunk). |
| "3D units": shader cores via graphics API | Same hardware | Vulkan/D3D12 compute shaders execute on the same 80 SIMD32s; HIP builtins expose the full dot family including `fdot2`/`sdot8` that SPIR-V/HLSL do not. No extra throughput exists there. |
| TMUs (160), ROPs (64), ray accelerators (40) | **No — cannot GEMM** | Texture filtering/format conversion, fixed-function blend/export and BVH traversal are not programmable MAC arrays; using them adds issue slots and shares the same memory system. |
| Wave64 (`-mwavefrontsize64`) | No | Measured 0.77× control (41.1 vs 53.3 TOPS at 4096³): wave64 is issued as two wave32 passes on gfx10, doubling control/register footprint with no extra throughput. |
| GDS / GWS | **No** | Not allocated via HIP on this stack; see [Experiment history](#experiment-history-and-negative-results). Cross-WGP coordination stays on global-memory atomics/L2. |

---

## API

All GEMMs are **NT**: `C[m,n] = A[m,k] @ B[n,k]^T`, row-major. Outputs are 4 bytes/element (`f32` for F16, `i32` for integer modes). INT4 operands are packed signed nibbles in `[-8, 7]`, low nibble = even `k`, `k % 8 == 0` (packed bytes = `k/2`). Integer results are bit-exact INT32.

The generated header is `build/bloodplugs.h` (not committed; regenerate with `blood build ... --emit-header`).

### Lifecycle and diagnostics

```c
int32_t bloodplugs_init(void);
int32_t bloodplugs_device_count(void);
int32_t bloodplugs_sync(void);
uint64_t bloodplugs_set_swizzle(uint64_t group_m);
uint64_t bloodplugs_set_gemv_max(uint64_t v);   // 0 disables GEMV auto-dispatch
double  bloodplugs_last_kernel_ms(void);         // last kernel duration via HIP events
uint64_t bloodplugs_last_error(uint8_t *out, size_t out_len); // copies message, returns length
```

Return codes: `0` = OK; negative values are plugin errors (`-1` arguments, `-2` length, `-3` OOM, `-4` copy, `-5` load, `-6` launch, `-7` sync) or a negative bridge/HIP error code.

### Host-buffer API (copies in → launch → sync → copy out)

```c
int32_t bloodplugs_gemm_f16(const blood_f16 *a, size_t a_len, const blood_f16 *b, size_t b_len,
                            float *c, size_t c_len, uint64_t m, uint64_t n, uint64_t k);
int32_t bloodplugs_gemm_i16(const int16_t *a, size_t a_len, const int16_t *b, size_t b_len,
                            int32_t *c, size_t c_len, uint64_t m, uint64_t n, uint64_t k);
int32_t bloodplugs_gemm_i8 (const int8_t  *a, size_t a_len, const int8_t  *b, size_t b_len,
                            int32_t *c, size_t c_len, uint64_t m, uint64_t n, uint64_t k);
int32_t bloodplugs_gemm_i4 (const uint8_t *a, size_t a_len, const uint8_t *b, size_t b_len,
                            int32_t *c, size_t c_len, uint64_t m, uint64_t n, uint64_t k);
```

- `*_ex` variants take an explicit swizzle `group_m` (`0` = auto).
- `bloodplugs_gemm_i4_coop1` / `_ex` target the single-accumulator-group control kernel.

### Device-resident API (no per-call copies)

```c
uint64_t bloodplugs_dev_alloc(uint64_t bytes);
int32_t  bloodplugs_dev_free(uint64_t ptr);
int32_t  bloodplugs_dev_write(uint64_t dst, const uint8_t *src, size_t len);
int32_t  bloodplugs_dev_read(uint8_t *dst, size_t len, uint64_t src);

int32_t bloodplugs_dev_gemm_f16 (uint64_t a, uint64_t b, uint64_t c, uint64_t m, uint64_t n, uint64_t k);
int32_t bloodplugs_dev_gemm_f16_ex(uint64_t a, uint64_t b, uint64_t c, uint64_t m, uint64_t n, uint64_t k, uint64_t group_m);
// same pattern for i16, i8, i4 (and i4_coop1 / i4_coop1_ex)
```

Example (device-resident, timed kernel-only via `bloodplugs_last_kernel_ms`):

```c
#include "bloodplugs.h"

if (bloodplugs_init() != 0) return -1;
uint64_t da = bloodplugs_dev_alloc(m * (k / 2));   // packed i4 A
uint64_t db = bloodplugs_dev_alloc(n * (k / 2));   // packed i4 B
uint64_t dc = bloodplugs_dev_alloc((uint64_t)m * n * 4);
bloodplugs_dev_write(da, a_packed, m * (k / 2));
bloodplugs_dev_write(db, b_packed, n * (k / 2));

int32_t rc = bloodplugs_dev_gemm_i4(da, db, dc, m, n, k);
bloodplugs_sync();                                  // sync before reading timing/result
double ms = bloodplugs_last_kernel_ms();
bloodplugs_dev_read(c_out, (size_t)m * n * 4, dc);

bloodplugs_dev_free(da); bloodplugs_dev_free(db); bloodplugs_dev_free(dc);
```

### W4A16 API (opt-in feature flag, separate kernel module)

```c
uint64_t bloodplugs_set_w4a16_enabled(uint64_t v);   /* default 0; returns previous */

int32_t bloodplugs_gemm_w4a16(
    const blood_f16 *a, size_t a_len, const uint8_t *w, size_t w_len,
    const blood_f16 *scales, size_t scales_len,
    const blood_f16 *zeros, size_t zeros_len,
    float *c, size_t c_len, uint64_t m, uint64_t n, uint64_t k,
    uint64_t group_size, uint64_t flags);
int32_t bloodplugs_gemm_w4a16_ex(/* same + uint64_t group_m */);

int32_t bloodplugs_dev_gemm_w4a16(
    uint64_t a, uint64_t w, uint64_t scales, uint64_t zeros, uint64_t c,
    uint64_t m, uint64_t n, uint64_t k, uint64_t group_size, uint64_t flags);
int32_t bloodplugs_dev_gemm_w4a16_ex(/* same + uint64_t group_m */);
```

`flags`: bits 0–1 mode (0 unsigned, 1 symmetric z=8, 2 signed two's-complement), bit 2 metadata layout (0 transposed `[K/32,N]`, 1 row-major `[N,K/32]`). Dispatch: `M ≤ 4` + LDS fit → GEMV (both layouts); `M ≥ 5` incl. M=8 → GEMM (transposed metadata only; row-major rejected). Pure selector: `int32_t bloodplugs_w4a16_select_kernel(uint64_t m, uint64_t n, uint64_t k, uint64_t group_size, uint64_t flags)` returns `12` (GEMM), `13` (GEMV) or negative. `group_size` must be 32; `K % 32 == 0`. Full rules in [`docs/W4A16-SPEC.md`](docs/W4A16-SPEC.md) §6/§16.

### SCMU kernel capability registry (pure metadata, no GPU init)

```c
uint64_t bloodplugs_registry_count(void);                         /* 20 */
int32_t  bloodplugs_registry_get(uint64_t index, bloodplugs_KernelCapability *out);
int32_t  bloodplugs_registry_find(uint32_t kernel_id, bloodplugs_KernelCapability *out);
uint64_t bloodplugs_registry_name(uint32_t kernel_id, uint8_t *out, size_t out_len);
int32_t  bloodplugs_registry_supports(uint32_t kernel_id, uint64_t m, uint64_t n,
                                      uint64_t k, uint64_t flags); /* 1/0, -8 unknown id */
```

`bloodplugs_KernelCapability` (160 B, `@repr(C)`) declares arithmetic/execution/layouts/quant modes, min/max dimensions, `k_align`, alignment, tile geometry, workgroup/waves, VGPR, static/dynamic LDS, spills, occupancy, architecture mask and capability flags. Registry entries: 11 production kernels, 2 W4A16 opt-in kernels (ids 12–13), 1 embedded experiment (`coop1`), and 6 isolated validated experimental candidates (chunk256/512/1024/2048, small-M 16×64/32×64; not embedded). `registry_supports` checks only the kernel contract (shape bounds, K alignment, layout/quantisation, dynamic-LDS cap), never dispatch preference or the feature flag. Full field definitions, occupancy formula and table: [`docs/KERNEL-REGISTRY.md`](docs/KERNEL-REGISTRY.md).

### SCMU measured performance profiles (pure metadata, no GPU init)

```c
uint64_t bloodplugs_profile_count(void);                                  /* 489 records: 66 canonical + 423 transformer */
int32_t  bloodplugs_profile_get(uint64_t index, bloodplugs_PerformanceProfile *out); /* 0 or -1 */
uint64_t bloodplugs_profile_id(uint64_t index, uint8_t *out, size_t out_len);
uint64_t bloodplugs_profile_samples_copy(uint64_t index, double *out, size_t out_len);
```

`bloodplugs_PerformanceProfile` (152 B, `@repr(C)`) stores shape, median/variance/range, TFLOPS / packed GB/s / tokens/s, kernel id, arithmetic/execution/quant/meta-layout/flags, static+dynamic LDS/VGPR/spills/workgroup/occupancy, correctness checks, sample count, distribution and passed/deterministic flags. The embedded data is generated from [`profiles/gfx1031-w4a16.json`](profiles/gfx1031-w4a16.json) (66 synthetic-probe records from the Phase-1/Phase-3/chunk/small-M logs) plus [`profiles/gfx1031-w4a16-transformer.json`](profiles/gfx1031-w4a16-transformer.json) (423 real-model transformer measurements with raw samples) into `src/profile_store.blood` by `tools/build_profile_store.py`; capabilities stay in `src/registry.blood`. All profile queries are pure metadata (no `bloodplugs_init`). Format and C ABI details: [`docs/PERFORMANCE-PROFILE.md`](docs/PERFORMANCE-PROFILE.md) §4.

### SCMU W4A16 planner (pure metadata, no GPU init)

```c
int32_t bloodplugs_plan_w4a16(uint64_t m, uint64_t n, uint64_t k,
                              uint64_t group_size, uint64_t flags,
                              uint64_t policy, bloodplugs_W4a16Plan *out);
```

`bloodplugs_W4a16Plan` (96 B, `@repr(C)`) returns the chosen kernel id, flags, execution, quant mode, metadata layout, status, `embedded` flag, `profile_index`, `match_kind`, predicted/variance ms, candidate counts and policy. Policies: `PLAN_POLICY_EMBEDDED_ONLY=0` mirrors the current production selector and only fills predictions from exact profiles; `PLAN_POLICY_ALLOW_EXPERIMENTAL=1` ranks exact measured profiles across all W4A16 registry entries (including isolated chunk/small-M candidates, returned with `embedded=0`) and falls back to the production policy when no exact profile exists. It never extrapolates shapes, never converts metadata, and does not change production dispatch. Full rules/results/limits: [`docs/SCMU-PLANNER.md`](docs/SCMU-PLANNER.md).

### SCMU device fragments

```c
int32_t bloodplugs_matrix_unit_init(bloodplugs_MatrixUnit *u, uint32_t mode, uint64_t m, uint64_t n, uint64_t k);
int32_t bloodplugs_matrix_unit_load_a(bloodplugs_MatrixUnit *u, const uint8_t *src, size_t len);
int32_t bloodplugs_matrix_unit_load_b(bloodplugs_MatrixUnit *u, const uint8_t *src, size_t len);
int32_t bloodplugs_matrix_unit_multiply_accumulate(bloodplugs_MatrixUnit *u);
int32_t bloodplugs_matrix_unit_commit(bloodplugs_MatrixUnit *u, uint8_t *dst, size_t len);
void    bloodplugs_matrix_unit_set_swizzle(bloodplugs_MatrixUnit *u, uint64_t group_m);
int32_t bloodplugs_matrix_unit_destroy(bloodplugs_MatrixUnit *u);
```

### Embedded runtime hooks

`blood_thread_enter()`, `blood_thread_leave()`, `blood_last_trap_code()`, `blood_last_trap_msg()`, `blood_cdylib_last_trap()` are generated by the Blood runtime for foreign-thread registration and trap reporting.

HIP is loaded dynamically in this order: `BLOODPLUGS_HIP_DLL` → `%HIP_PATH%\bin\amdhip64_7.dll` → `%ROCM_PATH%\bin\amdhip64_7.dll` → `C:\Rocm10\bin\amdhip64_7.dll` → bare DLL names. This deliberately prefers the ROCm 10 runtime over the System32 copy, which reports `hipErrorNoDevice` for gfx1031 on this machine.

---

## Build

Requirements on this machine: Blood 0.0.25, ROCm 10 at `C:\Rocm10` (`HIP_PATH`/`ROCM_PATH` set), RX 6700 XT, Python 3.12 + NumPy for the harness. The build scripts are PowerShell scripts targeting Windows.

```powershell
# 1. compile kernels/gemm.hip -> build/gemm_gfx1031.hsaco (+ .s) and regenerate src/kernel_blob.blood
powershell -NoProfile -ExecutionPolicy Bypass -File tools\build_kernels.ps1

# 1b. optional: build isolated INT4 experiment kernels (NOT embedded in the production blob)
#     i4_variants, i4_w64, i4_v2, i4_v3, i4_v4, i4_v5, i4_v5_ssa, i4_v6, i4_v7
powershell -NoProfile -ExecutionPolicy Bypass -File tools\build_i4_experiments.ps1

# 2. Blood checks + native tests (15 tests, 4 run on the GPU)
blood check
blood test

# 3. build the plugin DLL + header
blood build bloodplugs --release --emit cdylib --emit-header build\bloodplugs.h -o build\bloodplugs.dll

# 4. end-to-end correctness + benchmarks through the DLL
python tests\test_dll.py
python tests\scmu_experiment.py
python tests\i4_canonical_bench.py

# 5. W4A16 C ABI + registry/profile/planner checks (metadata checks need no GPU)
python tests\test_w4a16_dll.py
python tests\test_registry_profile.py
python tests\test_planner_dll.py
python tests\test_transformer_validation.py
python tools\validate_profile.py docs\performance-profile.example.json profiles\gfx1031-w4a16.json profiles\gfx1031-w4a16-transformer.json
python tools\build_profile_store.py --check

# 6. after editing profiles\*.json: regenerate the embedded Blood store, then rebuild the DLL
python tools\build_profile_store.py profiles\gfx1031-w4a16.json profiles\gfx1031-w4a16-transformer.json -o src\profile_store.blood
blood build bloodplugs --release --emit cdylib --emit-header build\bloodplugs.h -o build\bloodplugs.dll

# 7. real-model transformer validation (GPU; checks idle first): calibrate -> validate
python tests\w4a16_transformer_bench.py --phase calibrate
python tools\validate_profile.py profiles\gfx1031-w4a16-transformer.json
python tools\build_profile_store.py --check
blood build bloodplugs --release --emit cdylib --emit-header build\bloodplugs.h -o build\bloodplugs.dll
python tests\w4a16_transformer_bench.py --phase validate --append-log
```

Kernel compile flags include:

```
C:\Rocm10\lib\llvm\bin\clang.exe --offload-arch=gfx1031 --cuda-device-only -O3 ^
  --rocm-device-lib-path=C:\Rocm10\lib\llvm\amdgcn\bitcode ^
  -mllvm -amdgpu-skip-cache-invalidations
```

`--cuda-device-only -o *.hsaco` emits a `__CLANG_OFFLOAD_BUNDLE__` wrapper; the build script extracts the ELF with `clang-offload-bundler --unbundle --type=o` for `llvm-readelf`/`llvm-objdump` resource inspection. Experiments that need the SSA machine scheduler add `-mllvm -amdgpu-use-ssa-machine-scheduler`; wave64 experiments add `-mwavefrontsize64`.

---

## Testing

| Command | What it covers |
|---|---|
| `blood test` | 15 native Blood tests (4 run on the GPU; registry/profile/planner tests are pure metadata) |
| `python tests\test_dll.py` | End-to-end validation, correctness across precisions and ragged shapes (including six plugin-level ragged INT4 cases), device API, benchmarks, swizzle sweep |
| `python tests\scmu_experiment.py` | SCMU MatrixUnit API validation + one-vs-multi accumulator-group experiment |
| `python tests\i4_canonical_bench.py` | Canonical INT4 benchmark (5×15, exactness gate raises on mismatch) |
| `python tests\i4_experiments.py` | Isolated INT4 variants (correctness, TOPS, VGPR/LDS/occupancy) |
| `python tests\i4_v2_experiments.py` | 8×8 follow-ups and swizzle sweep |
| `python tests\i4_cluster_probe.py`, `tests\i4_pk_probe.py` | Interleaved swizzle/cluster probe; kp-plane permutation probe |
| `python tests\i4_v3_probe.py`, `tests\i4_v3_probe2.py`, `tests\i4_dispatch_probe.py`, `tests\i4_small_dispatch_probe.py` | SCMU v3 fast-path, skip-cache-invalidations, swizzle and dispatch threshold probes |
| `python tests\i4_v4_probe.py` | 8×16 128-acc tile exactness + timing |
| `python tests\i4_v5_splitk_probe.py` | Split-K exactness + timing vs c8 |
| `python tests\i4_v6_supercluster_probe.py` | Supercluster cluster-geometry exactness + timing vs c8 |
| `python tests\i4_v7_streamk_probe.py` | Persistent Stream-K exactness + timing vs c8 and split-3 |
| `python tests\test_w4a16_dll.py` | W4A16 C ABI opt-in flag, validation, host/device exactness, layouts/modes, M=8 boundary |
| `python tests\test_registry_profile.py` | Kernel capability registry C ABI, resources vs asm, occupancy, capability predicates, profile schema/validator cases, 489-record embedded profile store (66 canonical + 423 transformer) vs JSON, raw-sample copy, generator `--check` |
| `python tests\test_planner_dll.py` | W4A16 planner C ABI: policies, layout/mode/shape decisions, fallback, invalid args, all 489 profiles (102 unique groups) vs planner, production selector unchanged |
| `python tests\test_transformer_validation.py` | Real-model transformer profile/report validation: provenance, 90-workload grid, 423 raw-sample candidates, error/summary recomputation, cumulative layer entries |
| `python tests\w4a16_transformer_bench.py --phase calibrate\|validate` | GPU real Llama-3.2-1B layer-0 projection benchmark; emits profile JSON/reports/log |
| `python tools\build_profile_store.py` | Validate profile JSON documents (canonical + transformer) and regenerate `src/profile_store.blood` (`--check` verifies freshness) |
| `python tools\validate_profile.py <file>` | Validate performance-profile JSON document(s) against the schema and DLL registry |

Correctness verified in [`docs/test-dll-output.txt`](docs/test-dll-output.txt): f16 max relative error ≤ 1.1e-6 vs float32 NumPy; i16/i8/i4 **bit-exact** vs int64 NumPy on all tested shapes including tails (65×33×17, 65×33×40) and ragged plugin-level cases:
- fallback path: 130×130×384, 129×257×512, 131×129×256
- c8 path: 130×2048×384, 129×2065×512, 131×2051×256

All 15 native Blood tests pass (`blood test`), and `test_dll.py` / `scmu_experiment.py` pass.

---

## Experiment history and negative results

The repository follows the measurement discipline **baseline → decompose → instrument → optimise → verify**. Every experiment is isolated in `kernels/i4_v*.hip` and built by `tools/build_i4_experiments.ps1`; production stays frozen unless a variant wins within one round-robin harness.

### SCMU first experiment: one vs multiple accumulator groups (INT4)

Same 64×64 tile, 64-byte K stage, double-buffered LDS:

| Kernel | threads | VGPR | LDS B | waves/block | waves/SIMD | acc/lane | 1024³ | 2048³ | 3072³ | 4096³ |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `gemm_nt_i4_kernel` (4 groups, BK=128) | 128 | 117 | 17,408 | 4 | 7 | 4×8 = 32 | 30.90 | 49.93 | 56.26 | 54.52 |
| `gemm_nt_i4_coop1_kernel` (1 group, BK=64) | 512 | 86 | 8,704 | 16 | 11 | 1×8 = 8 | 10.17 | 14.49 | 16.27 | 17.28 |

Higher occupancy did not help: coop1 has 4× more LDS instructions per dot (3 LDS per 8 dots vs 3 per 32) and 4× fewer independent accumulators, making it ~3.1× slower at 4096³. Log: [`docs/scmu-experiment-output.txt`](docs/scmu-experiment-output.txt).

### Isolated INT4 variants (control = shipping fallback kernel)

`tests/i4_experiments.py`, median of 7 bursts × 8 launches, exact INT32 PASS:

| Variant | VGPR | LDS B | waves/SIMD | 1024³ | 2048³ | 3072³ | 4096³ | 128×4096×4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control `gemm_nt_i4_kernel` | 117 | 17,408 | 7 | 23.75 | 47.38 | 55.20 | 53.32 | 28.93 |
| `i4v_stride64` | 117 | 16,384 | 8 | 23.58 | 45.72 | 50.32 | 48.73 | 28.06 |
| `i4v_8x4` | 117 | 17,408 | 7 | **32.39** | 53.02 | 55.72 | 53.75 | 29.76 |
| `i4v_4x1` | 125 | 21,504 | 6 | 22.71 | 39.80 | 47.16 | 46.72 | **30.66** |
| `i4v_1x4` | 131 | 21,504 | 6 | 27.16 | 39.30 | 52.98 | 48.35 | 21.95 |
| `i4v_8x8` | 179 | 25,600 | 5 | 29.33 | **53.33** | **68.53** | **60.96** | 29.11 |
| `gemm_nt_i4_w64` (wave64) | 117 | 17,408 | 7 | 24.23 | 37.80 | 40.55 | 41.14 | 27.94 |

Findings: occupancy is **not** the lever (stride64 with +14% occupancy is slower); arithmetic density/ILP is (8×8 has 64 accumulators and 0.0625 LDS instr/dot vs 0.094); 8×4 wins small shapes; 4×1 helps only M=128; wave64 loses (0.77×). Log: [`docs/i4-experiments-output.txt`](docs/i4-experiments-output.txt).

### Rejected optimisations (all measured)

| Proposal | Result | Reason |
|---|---|---|
| Wave64 (`-mwavefrontsize64`) | 0.77× control | Issued as two wave32 passes, no extra throughput |
| `i4v_stride64` (16 KiB LDS, 8 waves/SIMD) | Slower | 4-way LDS store bank conflicts |
| kp-plane permutation (`pk`) | Neutral | Confirms 64-bank model; no gain |
| DLC / SLC-DLC cache-bypass stores | Slower | e.g. 62.7 vs 80.3 TOPS at 3072³ |
| Fast 64×128 8×8 `lb5` / cluster8 unroll8 | Mixed / −8% | 168 VGPR drops to 4 waves/SIMD; loses at 2048³ and 512×4096² |
| 4×16 / 16×4 lane shapes | Slower | 53.1 / 45.1 TOPS on 3072³ vs 69.83 base |
| BK=256 | Rejected | Resource/occupancy cost |
| Unroll 1/2, 2×2 waves, split-A | Rejected | Measured slower |
| 8×16 128-acc tile (v4) | 0.73–0.94× c8 | 196–233 VGPR; dropping from 6 to 3–4 waves/SIMD outweighs operand-density gain |
| Supercluster tile-order (v6) | ≤1.01× c8, mostly 0.92–0.99× | No gain beyond existing `group_m` swizzle |
| GDS memory | Faults `rc=719`, can wedge GPU | No runtime allocation path via HIP |
| GWS barriers | Unavailable | `hipDeviceAttributeCooperativeLaunch = 0` on this stack |

### SCMU v3 issue-slot decomposition and c8

For the old 8×8 kernel, the hot aligned K-stage was **1,297 instructions per 1,024 SDOT8 (78.95% dot slots)**; the loss came from static non-dot issue slots (111-instruction staging block, 686-instruction scalar epilogue, waits, tail) — not LDS bank conflicts and not latency hiding. RDNA2 has one issue slot per SIMD32, no dual issue, and DPP is incompatible with `V_DOT8`. The c8 kernel attacked those static slots directly: unguarded full-tile staging loads, outer stage loop unrolled by 2, full-KP unroll 4, 16-byte vector epilogue.

The `c8` cluster is 8 waves (2×4), 256 threads, 8×8 lane = 64 accumulators, 128×128 tile, BK=128; **141 VGPR → 144 allocation → 3 blocks/WGP = 6 waves/SIMD**, 33,792 B LDS, 0 spills. It is the production INT4 engine.

### Split-K prototype (v5, isolated — not integrated)

`kernels/i4_v5.hip`: K-slice c8 (`blockIdx.z` split, separate K offset, full row stride) with SSA machine scheduler (140 VGPR, 33,792 B LDS, 3 blocks/WGP; splits=1 matches c8 within 2%) plus an INT4 combine kernel. Exact PASS for splits 2/3/5 including ragged `130×257×384`; host rejects `splits < 1` or `splits > K/128`. Corrected block math: `128×4096×11008` is M=128, N=4096, K=11008 → **1×32 = 32 output blocks** (86 is the K-stage count); the 86-block case is M=128, N=11008, K=4096.

| Shape | c8 blocks | frozen c8 | split-2 | split-3 | split-5 |
|---|---:|---:|---:|---:|---:|
| 128×4096×4096 | 32 | **47.1 TO** | 36.4 | 41.3 | 37.8 |
| 128×4096×11008 | 32 | 58.2 TO | 55.1 | **62.6 (+7%)** | **62.5 (+7%)** |
| 128×11008×4096 | 86 | 44.6 TO | 49.3 (+11%) | **50.2 (+13%)** | 44.2 |
| 256×4096×4096 | 64 | **49.2 TO** | 46.6 | 47.8 | 43.5 |
| 512×4096×4096 | 128 | **66.0 TO** | 56.1 | 54.4 | 43.5 |
| 256×4096×11008 | 64 | 65.6 TO | 69.0 (+5%) | **71.1 (+8%)** | 70.8 |

Combine costs 15–23 µs. Split-2 loses on several shapes but wins on wide-N/long-K; split-3 is the most consistent; split-5 is sensitive to combine overhead. The `512×4096×4096` sweep row is unstable and excluded from decisions. Logs: [`docs/i4-v5-splitk-probe-output.txt`](docs/i4-v5-splitk-probe-output.txt), [`docs/i4-v5-splitk-sweep-output.txt`](docs/i4-v5-splitk-sweep-output.txt).

### 8×16 128-acc tile (v4, isolated — rejected)

128×128 tile, 2×2 waves, 128 threads, 196–233 VGPR, 0 spills, exact PASS. Stride-128 conflict-free remap (32,768 B LDS, 4 blocks/WGP) was 0.73–0.92× c8; stride-132 standard staging (33,792 B, 3 blocks/WGP) was **0.88–0.94× c8** (best s132_u2: 2048³ 63.7 vs 70.2; 3072³ 71.1 vs 81.9; 4096³ 64.7 vs 69.5). Rejected; c8 stays frozen. Log: [`docs/i4-v4-probe-output.txt`](docs/i4-v4-probe-output.txt).

### Hierarchical supercluster scheduling (v6, isolated — rejected)

`kernels/i4_v6.hip` (`gemm_nt_i4_sc_kernel`): cluster geometry CM×CN output tiles per supercluster, members consecutive in launch order, group_m swizzle over cluster rows, 1-D grid with early-return dummy slots. SSA scheduler: 148 VGPR, 33,792 B LDS, 0 spills → 3 blocks/WGP = 6 waves/SIMD. `CM=CN=1, gm=4` reproduces frozen c8 tile order (within ±1.5%). All 16 exactness checks PASS including ragged M/N.

| Shape | frozen c8 | sc 1x1 | sc 1x2 N | sc 2x1 M | sc 2x2 | sc 2x4 | best cluster vs c8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024³ | **44.91** | 41.88 | 38.13 | 39.94 | 37.45 | 38.63 | 0.89× |
| 2048³ | 68.67 | 69.56 | 62.75 | 65.64 | 62.95 | 63.58 | 0.96× |
| 3072³ | **79.61** | 79.36 | 78.97 | 78.36 | 78.69 | 78.90 | 0.99× |
| 4096³ | **77.03** | 77.05 | 75.36 | 74.94 | 75.41 | 75.00 | 0.98× |
| 128×4096² | **39.78** | 38.26 | 37.16 | 25.76 | 32.17 | 39.52 | 0.99× |
| 256×4096² | 45.06 | 45.03 | 44.78 | 45.21 | 45.65 | 42.00 | 1.01× (noise) |
| 512×4096² | **63.65** | 62.56 | 60.22 | 62.94 | 60.25 | 60.34 | 0.99× |

No cluster mode beats frozen c8; M-clusters lose badly on M=128 shapes because `tiles_m=1` fills half the grid with dummy slots (0.65×). Rejected. Log: [`docs/i4-v6-supercluster-probe-output.txt`](docs/i4-v6-supercluster-probe-output.txt).

### Persistent Stream-K (v7, isolated — mixed result, not integrated)

`kernels/i4_v7.hip`: W = min(60, U) persistent workers (20 WGPs × 3 blocks) divide unit work space U = T·(K/128) evenly; each worker sweeps contiguous tile-stage segments, accumulates with the frozen c8 core, and writes full 128×128 INT32 partials into deterministic slots by physical tile without atomics or cross-WGP sync. `i4v7_combine_kernel` sums overlapping slots in O(slots) using first/last-worker formulas; both kernels receive `group_m` (combine inverts the swizzle to find each physical tile's scheduling index). Requires W ≤ U (host clamps; every worker owns ≥ 1 unit). Resources (SSA): streamk kernel 139 VGPR, 33,792 B LDS, 0 spills (3 blocks/WGP); combine 21 VGPR, 0 LDS. All 6 exactness checks PASS (strict, ragged `130×257×384`, small-W `128×384×640 W=7`).

| Shape | c8 blocks | frozen c8 | split-3 | v7 Stream-K | v7 vs c8 |
|---|---:|---:|---:|---:|---:|
| 128×4096×4096 | 32 | **48.30** | 44.77 | 41.35 | 0.86× |
| 128×4096×11008 | 32 | 58.84 | **63.92** | 60.61 | 1.03× |
| 128×11008×4096 | 86 | 46.33 | 52.12 | **55.05** | **1.19×** |
| 256×4096×4096 | 64 | 51.38 | 49.63 | **51.45** | 1.00× |
| 512×4096×4096 | 128 | **69.43** | 57.42 | 57.67 | 0.83× |
| 256×4096×11008 | 64 | 66.08 | **71.21** | 66.63 | 1.01× |

Breakdown on 128×4096×4096: v7 kernel 69.53 µs + combine 17.03 µs (total 103.9 µs with launch gap vs c8 88.9 µs). Stream-K removes wave quantization on 128×11008×4096 (+19%, +5.6% over split-3) and ties on two wide-K shapes, but partial-tile write + combine traffic (≈W+T partials vs T) and the second launch exceed the scheduling gain where c8 is already balanced / balanced enough. Not integrated; c8 stays frozen. Log: [`docs/i4-v7-streamk-probe-output.txt`](docs/i4-v7-streamk-probe-output.txt), analysis in [`docs/SHERLOCK-REPORT.md`](docs/SHERLOCK-REPORT.md) §8.10.

### GDS / GWS check (negative — do not run the probe)

RDNA2 ISA 2.3.2/3.7/10.5 documents 64 kB GDS accessible by all WGPs with `ds_* ... gds` and M0 = {base[15:0], size[15:0]}. It is **not usable from HIP on this stack**:

- LLVM AMDGPUUsage marks address space 2 (Region/GDS) **"not implemented for AMDHSA"**. The `"amdgpu-gds-size"` function attribute compiles but adds no GDS field to gfx1031 v6 code-object metadata.
- A `ds_write_b32 ... gds` kernel faults with `rc=719 unspecified launch failure` regardless of M0 (unset, 0x1000, 0xFFFF, 0x4000, 0x8000): M0 is only a window descriptor, and ROCm/HIP never grants a kernel a GDS allocation (no KFD GDS-allocation ioctl; `gds_segment_byte_size` metadata does not request one). Repeated faults wedged the GPU/driver until reboot.
- **GWS** is separate: LLVM compiles cooperative groups `this_grid().sync()` to `ds_gws_barrier v0 gds` and exposes `__builtin_amdgcn_ds_gws_{init,barrier,sema_p,sema_v,sema_br,sema_release_all}`, but on this Windows ROCm 10 stack `hipDeviceAttributeCooperativeLaunch = 0` and `CooperativeMultiDeviceLaunch = 0`, and Windows ROCm exposes no `AMDKFD_IOC_ALLOC_QUEUE_GWS`. No GWS queue allocation path exists; unallocated GWS instructions are unsafe.

`kernels/gds_probe.hip` and `tests/gds_probe.py` are kept only as a negative-result reproducer and **must not be run**. Cross-WGP coordination remains global-memory atomics/L2 (Stream-K v5/v7 are the safe direction).

---

## Limitations and ceiling analysis

- **Issue-slot ceiling:** with the 8×8 lane tile the inherent floor is 64 `ds_read_b128` + waits + loop + staging + barrier per 1,024 dots ≈ 1,150 instructions → ~89% static dot fraction; the realistic full-chip ceiling is ~80–85 TOPS, so 90+ TOPS is not reachable on gfx1031 (single issue slot, no DPP on `V_DOT8`, VGPR granule caps larger accumulator tiles). Current c8 achieves 80.9–81.0 TOPS (81.5% of the theoretical 99.29 TOPS peak) on 3072³/4096³.
- **No GDS/GWS** on this Windows ROCm 10 stack; cross-WGP reductions require global-memory partials + a combine kernel.
- **Split-K / Stream-K** only win on specific wave-quantized shapes and are not in the production dispatch.
- **FP16** is ~1.44× behind rocBLAS on large squares (14.76 vs 21.30 TFLOPS) due to higher non-dot issue overhead; use rocBLAS for dense fp16 prefill.
- **DRAM-resident streaming** (>96 MiB) could not be validated on this host because every working set >96 MiB collapses to ~20–25 GB/s even in PyTorch.
- **No cache hardware counters** on gfx10; Infinity-Cache claims rest on throughput inference and working-set sweeps.
- **Windows-only build scripts** target `C:\Rocm10` and Blood 0.0.25; thread/trap runtime hooks are Blood-generated.

Previous candidates for future work: W4A16 fused dequant (dot2 FP16 peak 24.8 TFLOPS, ~13–17 TFLOPS achievable), real transformer prefill/decode shapes (M=128–512, N/K 4096/5120/11008/13824/14336), decode GEMV memory-level parallelism (165–238 GB/s vs 384 GB/s DRAM), and a narrow shape-gated Stream-K dispatch (e.g. `T` just above a 60-block multiple with high K) rather than replacing c8.

**Next engine (W4A16):** [`docs/W4A16-SPEC.md`](docs/W4A16-SPEC.md) defines the weight-only INT4 × FP16 path (pair-interleaved packed layout, transposed group scales/zero points, fused in-kernel dequant via `v_and_or_b32` (LOP3) + `v_pk_add_f16` + `v_pk_mul_f16`, `v_dot2_f32_f16` accumulation, 64×64 prefill GEMM, MT GEMV, numerical tolerances, benchmark matrix and acceptance criteria).

### W4A16 baseline (Phase 1, isolated — measured)

`kernels/w4a16.hip` (`gemm_nt_w4a16_kernel`, 64×64 tile, BK=32, G=32, 128 threads, fused dequant) is built only by `tools/build_w4a16.ps1` and is **not** in the production blob. Resources: **115 VGPR, 17,408 B LDS, 0 spills, 7 waves/SIMD**. Exactness PASS for all 3 modes (unsigned, symmetric, signed two's-complement) on 21 mode/shape cases incl. ragged shapes + determinism + exact-scale checks. Measured (9-burst round-robin HIP events, mode 1 symmetric, same-run frozen f16 baseline with pre-dequantized FP16 weights; log [`docs/w4a16-probe-output.txt`](docs/w4a16-probe-output.txt)):

| Shape | W4A16 TFLOPS (% of 24.82 peak) | f16 baseline TFLOPS | W4/f16 | Weight bpw (sym, G=32) |
|---|---:|---:|---:|---:|
| 1024³ | 11.34 (45.7%) | 9.38 | **1.21×** | 4.5 vs 16 |
| 2048³ | 13.81 (55.6%) | 13.71 | 1.01× | 4.5 vs 16 |
| 3072³ | 13.77 (55.5%) | 14.04 | 0.98× | 4.5 vs 16 |
| 4096³ | 13.76 (55.5%) | 13.79 | 1.00× | 4.5 vs 16 |
| 128×4096×4096 | 11.42 (46.0%) | 9.95 | **1.15×** | 4.5 vs 16 |
| 512×4096×4096 | 13.55 (54.6%) | 13.68 | 0.99× | 4.5 vs 16 |
| 128×11008×4096 | 12.96 (52.2%) | 11.45 | **1.13×** | 4.5 vs 16 |
| 512×11008×4096 | 13.46 (54.2%) | 13.52 | 1.00× | 4.5 vs 16 |
| 128×4096×11008 | 12.42 (50.0%) | 12.87 | 0.97× | 4.5 vs 16 |
| 512×4096×11008 | 13.42 (54.1%) | 13.67 | 0.98× | 4.5 vs 16 |

Phase 1 meets its gates (≥12 TFLOPS on 4096³, ≥0.85× f16, 0 spills). The 15–16 TFLOPS stretch target needs Phase 2 schedule/tile work; integration (Phase 4) remains pending.

### W4A16 decode GEMV and batched GEMV (Phase 3, isolated — measured)

`gemv_nt_w4a16_kernel` in `kernels/w4a16.hip`: 128 threads (4 waves), one wave per output N row, MT = padded M ∈ {1,2,4,8}; each lane loads one `uint4` = 32 INT4 weights = one G=32 group, dequantises 60 instructions/group, and reuses the weight K-pairs across all MT tokens via `v_dot2_f32_f16`; activations are staged in a swizzled 1024-K block dynamic-LDS layout (no padding, MT=8/K=4096 = 64 KiB exactly). Resources: **62 VGPR, 0 spills**; dynamic LDS 8/16/32/64 KiB (K=4096, MT=1/2/4/8). Both metadata layouts are supported (flags bit 2 selects row-major `[N,K/G]`; transposed `[K/G,N]` remains GEMM's layout); GEMV uses row-major because transposed metadata gathers 32 cache lines per warp load and was 1.5–1.8× slower. Exactness: **42/42 checks PASS** (3 modes × 7 shapes × both metadata layouts, incl. ragged, MT padding and K=11008 tail swizzle, determinism). Log: [`docs/w4a16-gemv-probe-output.txt`](docs/w4a16-gemv-probe-output.txt).

Measured (9 bursts × 20 launches, HIP events, same-run production f16 baselines with pre-dequantised FP16 weights):

| Shape | W4 GEMV ms | µs/token | packed GB/s | tokens/s | f16 GEMV ms | W4/f16 | Best path |
|---|---:|---:|---:|---:|---:|---:|---|
| 1×4096×4096 | **0.0358** | 35.8 | 263.5 | 27,918 | 0.0560 | **1.56×** | GEMV |
| 1×11008×4096 | **0.0570** | 57.0 | **445.3** | 17,558 | 0.1023 | **1.80×** | GEMV |
| 1×4096×11008 | **0.0948** | 94.8 | 267.4 | 10,543 | 0.1724 | **1.82×** | GEMV |
| 2×4096×4096 | **0.0478** | 23.9 | 197.6 | 41,869 | 0.0675 | **1.41×** | GEMV |
| 4×4096×4096 | **0.1126** | 28.2 | 83.8 | 35,522 | 0.1149 | 1.02× | GEMV |
| 8×4096×4096 | 0.4488 | 56.1 | 21.0 | 17,823 | 0.3244 | 0.72× | **W4 GEMM 0.2283 ms (1.42× f16 GEMV)** |
| 16×4096×4096 | 0.2213 (GEMM) | — | — | — | 0.2445 (f16 GEMM) | 1.11× | W4 GEMM |
| 32×4096×4096 | 0.2226 (GEMM) | — | — | — | 0.2454 (f16 GEMM) | 1.10× | W4 GEMM |
| 64×4096×4096 | 0.2281 (GEMM) | — | — | — | 0.2527 (f16 GEMM) | 1.11× | W4 GEMM |

Findings: single-token decode beats f16 GEMV by **1.41–1.82×** at 3.5× fewer weight bytes (445 GB/s packed on 1×11008×4096 exceeds the 384 GB/s DRAM ceiling because weights fit Infinity Cache); M=4 is a tie; M=8 GEMV hits the 64 KiB LDS occupancy cliff and loses to the existing 64×64 W4A16 GEMM (which is 1.42× faster than f16 GEMV). Current decode crossover: **M≤4 GEMV, M≥8 GEMM**. M=16/32/64 currently use the padded 64×64 GEMM (1.10–1.11× f16); a dedicated small-M tile is the next Mode C optimization.

### M=8 K-chunked activation-staging experiment (isolated — beats GEMM)

`kernels/w4a16_chunk.hip` (built by `tools/build_w4a16_chunk.ps1`; not embedded) replaces full-K activation staging with a single-buffered K-chunk loop (KCHUNK 256/512/1024/2048 → 4/8/16/32 KiB LDS at MT=8) and RB=4 rows/wave persistent FP32 accumulators. VGPR 96–107, 0 spills; exactness **96/96 shape checks PASS** across 3 modes, both metadata layouts, ragged M/N, K tails and determinism. Measured at mode 1 (9×15 HIP events, same-run baselines, GPU idle):

| Shape | Best chunk (256) | W4 GEMM (M=8 dispatch) | f16 GEMV | f16 GEMM | Chunk256 vs W4 GEMM |
|---|---:|---:|---:|---:|---:|
| 8×4096×4096 | **0.0949 ms** | 0.2212 ms | 0.3163 ms | 0.2415 ms | **2.33×** |
| 8×11008×4096 | **0.1891 ms** | 0.7356 ms | 0.4970 ms | 1.0841 ms | **3.89×** |
| 8×4096×11008 | **0.2292 ms** | 0.5528 ms | N/A (LDS 180 KiB) | 0.5285 ms | **2.41×** |

chunk512/1024 also beat GEMM (1.9–3.4×); chunk2048 is slower (occupancy 4 waves/SIMD) but still beats GEMM. Smaller chunks win despite more barriers (chunk256: 31 barriers, 9 waves/SIMD; chunk1024: 7 barriers, 8 waves/SIMD; chunk2048: 3 barriers, 4 waves/SIMD). Production M=8 dispatch remains GEMM until integration is explicitly approved; log [`docs/w4a16-chunk-probe-output.txt`](docs/w4a16-chunk-probe-output.txt), details [`docs/W4A16-SPEC.md`](docs/W4A16-SPEC.md) §17.

### Small-M GEMM variants (16×64 / 32×64 vs 64×64 control, isolated)

`kernels/w4a16_smallm.hip` (built by `tools/build_w4a16_smallm.ps1`; not embedded) adds `gemm_nt_w4a16_16x64_kernel` (1 wave/32 threads, LDS 11,264 B, 128 VGPR, 0 spills, occ 2 waves/SIMD) and `gemm_nt_w4a16_32x64_kernel` (2 waves/64 threads, LDS 13,312 B, 117 VGPR, 0 spills, occ 4 waves/SIMD) against the 64×64 control (LDS 17,408 B, 115 VGPR, 0 spills, occ 7). Occupancy uses the waves-per-SIMD formula (`blocks × waves/block / 4` for the LDS/thread terms); the smaller blocks lower per-block LDS but carry fewer waves each. Both support 3 modes and both metadata layouts; exactness **15/15 kernel/mode/layout combos PASS** (6 shapes incl. ragged, determinism, max err 5.97e-6). Measured N=K=4096, mode 1, transposed metadata (9×15 HIP events, GPU idle):

| M | 16×64 ms | 32×64 ms | 64×64 control ms | Best vs control |
|---:|---:|---:|---:|---:|
| 8 | **0.1665** | 0.1904 | 0.2216 | 16×64 **1.33×** |
| 16 | **0.1679** | 0.1797 | 0.2205 | 16×64 **1.31×** |
| 32 | 0.2209 | **0.1869** | 0.2221 | 32×64 **1.19×** |
| 64 | 0.4051 | 0.3288 | **0.2278** | 64×64 (small tiles lose weight reuse) |

Row-major metadata is 10–35% slower than transposed for GEMM (opposite of GEMV); modes 0/1/2 are exact and within ~0–25% latency (mode 2 generally slightly slower). At M=8 the chunk256 GEMV candidate (0.0949 ms) remains 1.75× faster than the best small-M GEMM. Production dispatch unchanged; log [`docs/w4a16-smallm-probe-output.txt`](docs/w4a16-smallm-probe-output.txt), details [`docs/W4A16-SPEC.md`](docs/W4A16-SPEC.md) §18.

### Kernel capability registry and performance-profile format (roadmap task 4)

- **Registry (`src/registry.blood`):** 20 static capability records exposed through pure C ABI metadata queries (`registry_count/get/find/name/supports`); no `bloodplugs_init` or GPU work. Records: 11 production, 2 W4A16 opt-in (ids 12/13), 1 embedded experiment (`coop1`), 6 isolated experimental candidates (chunk256/512/1024/2048, small-M 16×64/32×64; not embedded). Struct is 160 B (`@repr(C)`); `registry_supports` checks shape bounds, K alignment, layout/quant modes and dynamic-LDS cap without encoding dispatch preference. All VGPR/static-LDS/spill values were checked against the compiled `.s` files. Details: [`docs/KERNEL-REGISTRY.md`](docs/KERNEL-REGISTRY.md).
- **Occupancy correction:** the small-M probe had reported 8 waves/SIMD for the 1-wave 16×64 and 2-wave 32×64 kernels using a blocks-only formula. The registry uses the SHERLOCK waves-per-SIMD formula and records **2** and **4** waves/SIMD respectively (grid-limited at 0.8–1.6 waves/SIMD at M≤16, N=4096). Measured latencies are unchanged; `tests/w4a16_smallm_probe.py`, README and `docs/W4A16-SPEC.md` §18.1 are corrected.
- **Performance-profile format (`docs/performance-profile.schema.json`, Draft 2020-12):** separate external JSON records for device/toolchain, kernel build SHA-256, shape/layout/quant mode, warm-up/timing method, median+distribution (raw samples or legacy summary-only with variance), throughput, resources, correctness and provenance. Seed example with 3 real W4A16 log measurements: [`docs/performance-profile.example.json`](docs/performance-profile.example.json). Format rules: [`docs/PERFORMANCE-PROFILE.md`](docs/PERFORMANCE-PROFILE.md).
- **Validator (`tools/validate_profile.py`):** JSON Schema + live DLL registry cross-check (kernel id/name, arithmetic/execution, layout/flags, `registry_supports`, resources/occupancy/dynamic LDS, throughput arithmetic incl. `m*1000/median` tokens/s, timing/sample consistency, kernel build hash when `build/` is present).
- **Populated W4A16 profile set + embedded store (task 5):** [`profiles/gfx1031-w4a16.json`](profiles/gfx1031-w4a16.json) holds **66 curated, unique (kernel, shape, flags) measurements**: W4A16 GEMM 20 (Phase-1 large shapes, M=8 chunk round-robin, small-M 64×64 control and modes 0/2 comparison), W4A16 GEMV 7, chunk kernels 15 (12 row-major + 3 chunk1024 transposed), and 16×64/32×64 small-M variants 24. `tools/build_profile_store.py` validates the JSON against schema+DLL and emits `src/profile_store.blood`; `src/profiles.blood` exposes `bloodplugs_profile_count/get/id/samples_copy` (152 B `@repr(C)` profile record, pure metadata, no GPU init). All fields of all 66 canonical records match the JSON in tests; the real-model validation (§ below) adds 423 raw-sample transformer records to the same store (489 total). Details: [`docs/PERFORMANCE-PROFILE.md`](docs/PERFORMANCE-PROFILE.md) §4.
- **Tests:** `tests/test_registry_profile.py` — PASS (20 registry entries, resources vs asm, 28 predicate cases, 20 profile rejection cases, raw-sample checks, 489-record embedded store vs JSON, generator `--check`); raw log [`docs/registry-profile-test-output.txt`](docs/registry-profile-test-output.txt).

### Shape/layout/mode-aware W4A16 planner (roadmap task 6)

`src/planner.blood` adds the pure metadata planner `bloodplugs_plan_w4a16`. Capability filters valid kernels; exact measured profiles rank eligible candidates by median latency; the existing production W4A16 policy is the conservative fallback when no exact profile exists; metadata is never converted or guessed. Representative decisions (mode 1; `flags=5` row-major, `flags=1` transposed; full log [`docs/planner-test-output.txt`](docs/planner-test-output.txt), rules [`docs/SCMU-PLANNER.md`](docs/SCMU-PLANNER.md)):

| Shape M×N×K | flags | Policy | Selected | embedded | Match | predicted_ms |
|---|---:|---|---|---:|---|---:|
| 1×4096×4096 | 5 | embedded-only | 13 GEMV | 1 | exact | 0.0358 |
| 8×4096×4096 | 1 | embedded-only | 12 64×64 GEMM | 1 | exact | 0.2212 |
| 8×4096×4096 | 5 | embedded-only | rejected `-1` (row-major M≥5, unchanged policy) | — | — | — |
| 8×4096×4096 | 5 | allow-experimental | **14 chunk256** | 0 | exact | **0.0949** |
| 8×4096×4096 | 1 | allow-experimental | **16 chunk1024 (transposed)** | 0 | exact | 0.1226 (only transposed chunk measured) |
| 8×11008×4096 | 5 | allow-experimental | 14 chunk256 | 0 | exact | 0.1891 |
| 8×4096×11008 | 5 | allow-experimental | 14 chunk256 | 0 | exact | 0.2292 |
| 16×4096×4096 | 1 | allow-experimental | 18 16×64 | 0 | exact | 0.1679 |
| 32×4096×4096 | 1 | allow-experimental | 19 32×64 | 0 | exact | 0.1869 |
| 64×4096×4096 | 1 | allow-experimental | 12 64×64 control | 1 | exact | 0.2278 |
| 16×4096×4096 | 2 | allow-experimental | 19 32×64 (measured mode 2) | 0 | exact | 0.1849 |
| 8×512×4096 | 1 | allow-experimental | 12 GEMM (no exact profile) | 1 | fallback | 0.0 |

- **Tests:** `tests/test_planner_dll.py` PASS (log [`docs/planner-test-output.txt`](docs/planner-test-output.txt)): 20 embedded-only selector/planner cases, 20 policy decisions, 8 invalid-input cases, all 102 unique (shape, flags) groups across 489 profiles checked for exact fastest + capability validity, production selector unchanged (M=8 transposed → 12; row-major M≥5 → -1). `blood test` is now 15/15.
- **Production unchanged:** `launch_w4a16`, `select_w4_kernel`, `src/kernel_blob.blood` and `src/w4a16_blob.blood` are untouched. Planner winners with `embedded=0` are recommendations only; promotion (embedding chunk256/small-M kernels, bridge ids, launcher update) requires separate explicit approval.

### Real-model transformer projection validation (roadmap task 7)

Formal validation phase on **real Llama-3.2-1B-Instruct layer-0 weights** (`D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, SHA-256 `432f310a…`, 1.235B params) with representative activations from actual `token_embd` rows RMSNormed by `blk.0.attn_norm`, quantised to canonical W4A16 symmetric mode 1 (G=32). Harness `tests/w4a16_transformer_bench.py` tested **5 projections (QKV N=3072/K=2048, Attention output 2048/2048, Gate 8192/2048, Up 8192/2048, Down 2048/8192) × M={1,2,4,8,128,512,2048,4096,8192} × 2 metadata layouts = 90 workloads**, sweeping every capability-valid W4A16 kernel (423 candidate measurements per phase, all exact against the FP64 FP16-dequantised reference).

- **Cold planner (66-record store):** only 1/60 valid workloads had an exact shape match (Attention output 2048³ from the old synthetic set); **59/60 valid workloads were recorded unmeasured** (predicted null) and 30 row-major M≥5 workloads rejected by the production fallback. No extrapolation.
- **Calibration emitted directly to profiles:** `--phase calibrate` wrote a schema-v1 profile document with raw samples/provenance; `tools/validate_profile.py` PASS; `tools/build_profile_store.py` merged both documents into 489 embedded profiles without manual transfer.
- **Validation pass (fresh session, 90 workloads):**

| Policy / regime | Valid | Rejected | Exact | Unmeasured | Median E_pred % | Max E_pred % | Fastest kernel | Within 1% | Max selected/fastest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| embedded_only overall | 60 | 30 | 60 | 0 | 0.93 | 37.62 | 47/60 | 47/60 | 3.715× |
| embedded_only prefill | 25 | 25 | 25 | 0 | 0.35 | 17.49 | 25/25 | 25/25 | 1.000× |
| allow_experimental overall | 90 | 0 | 90 | 0 | **0.67** | 37.62 | **86/90** | **88/90** | **1.101×** |
| allow_experimental prefill | 50 | 0 | 50 | 0 | **0.31** | 21.35 | **50/50** | **50/50** | **1.000×** |

- **Winners:** M=1 → GEMV k13 everywhere; M=2..8 decode → chunk kernels win most projections (all projections at M=8: chunk512 QKV, chunk256 attn/gate/up, chunk1024 down), beating production GEMM by up to ~2.1× in full-layer projection latency; M=128..8192 transposed → production W4 64×64 GEMM k12 wins every projection; small-M 16×64/32×64 win nothing in transposed prefill. Row-major prefill only executes small-M k19 and is 1.3–1.7× slower than transposed k12.
- **Full-layer cumulative projection latency** (5 projections, one layer, HIP events): row allow-exp 0.200/0.256/0.330/0.401 ms at M=1/2/4/8 vs trans production 0.297/0.342/0.566/0.847 ms; trans production 1.431/4.798/18.60/36.68/73.01 ms at M=128/512/2048/4096/8192. Row-major reaches M=128+ only with experimental k19: 2.09/6.96/26.03/49.74/97.02 ms.
- **Outliers (honest):** trans M=1 QKV 37.6% (0.0656 predicted vs 0.0477 ms measured, same kernel), row M=8192 Down 21.3% (27.21 vs 34.59 ms, same k19), trans M=4096 Down 17.5% (10.00 vs 12.12 ms, same k12). 4/90 selection misses, all decode, worst 1.10× slower than fastest (calibration ranking noise on close timings).
- **Verdict:** validation **succeeded** for real-model projection correctness, planner calibration/accuracy and layout/regime behavior; **production unchanged** (c8 blob, W4A16 blob, selector/launcher untouched). Chunk kernels are evidence-backed decode candidates for a separate promotion review; small-M prefill is not justified; W4A16 end-to-end model quality (PPL) and full Blood runtime remain future work. Full report: [`docs/W4A16-TRANSFORMER-VALIDATION.md`](docs/W4A16-TRANSFORMER-VALIDATION.md); raw log [`docs/w4a16-transformer-bench-output.txt`](docs/w4a16-transformer-bench-output.txt); tests [`tests/test_transformer_validation.py`](tests/test_transformer_validation.py).
- **Checks:** `tests/test_registry_profile.py` PASS (489 embedded profiles vs JSON, raw samples copy), `tests/test_planner_dll.py` PASS (102 unique profile (shape,flags) groups, all exact-fastest), `tests/test_transformer_validation.py` PASS (profile/report arithmetic, summary statistics, cumulative entries). `blood test` remains 15/15.

### W4A16 model-quality evaluation (native HIP/Blood, no torch)

After the kernel/projection validation, the next gate was model quality. `tests/w4a16_quality_native.py` + `kernels/w4a16_eval_ops.hip` implement a no-PyTorch Llama-3.2-1B-Instruct forward (projections/LM head via `bloodplugs.dll`, RMSNorm/NORM-RoPE/causal softmax/SiLU/logit stats via HIP helpers) and compare **Q8_0-dequantised reference** vs **W4A16 symmetric G=32 on all 16 layers' QKV/O/Gate/Up/Down projections**, both from the same real Q8_0 GGUF weights, on the held-out WikiText-2 test split (first 32,768 tokens = 16 × 2048 context windows, 32,752 predicted tokens, Llama-3.2 tokenizer, BOS once):

| Metric | Q8_0 reference | W4A16 G=32 | Delta |
|---|---:|---:|---:|
| Perplexity (32,752 tokens) | **12.7604** | **14.8393** | **+16.29%** |
| Mean NLL | 2.5463 | 2.6973 | +0.1509 |
| Mean KL(Q8 ‖ W4) | — | 0.13919 nats | median 0.0999, p95 0.404 |
| Top-1 agreement | — | **81.38%** | — |
| Top-5 overlap / exact set match | — | **78.70%** / 24.37% | — |

- **Layer-wise:** hidden-state residual RMS error is 11.2% at L0, drops to 5.8% at L1, then grows monotonically to 32.7% at L15; direct projection output error is largest for Attention-output (`o`, mean 10.4%) and Down (9.3%), then Up (8.9%), Gate (6.1%), QKV (3.4%).
- **Sequence-level:** greedy 4 prompts × 16 tokens — mean matching prefix 3.75/16, token agreement 23.4%, 0/4 exact; divergence after 2–7 tokens.
- **External cross-check:** reproducing llama.cpp's v1 perplexity protocol (BOS at each window start, last 1023 predictions scored) with Q8_ref gives final PPL **11.4772** vs llama.cpp native Q8_0 **11.4751** (0.018% final diff, max cumulative chunk diff 0.068%), validating the forward stack; the 12.76 vs 11.47 difference is purely the scoring protocol (ours scores all 2047 predictions per continuous window).
- **Verdict:** **quality gate NOT passed for the naive symmetric G=32 quantiser** (PPL +16.3%, early greedy divergence). Production promotion remains on hold; next: improve group-32 quantisation (MSE-optimal scales/clipping, modes 0/2, possible mixed precision for O/Down), re-run this harness, and promote kernels only after quality targets pass.
- **Checks:** `tests/test_quality_report.py` PASS (report provenance/model+corpus hashes, PPL/KL/top-k arithmetic, layer-wise and per-projection summaries, sequence arithmetic, cross-check thresholds, no-bloat/doc consistency, production `src/` isolation); `blood check` OK, `blood lint` 0 findings, `blood test` 15/15; existing registry/planner/transformer/DLL tests PASS.
- **No-bloat rule for actual use:** the eval harness's temporary FP16 dequantisation is test-only. Production DLL loading must keep quantised weights in their native format (W4A16 = packed 4.5 bpw + metadata, fused LDS dequant; Q8_0 stays Q8_0) — no full-model FP16/FP32 copies in RAM/VRAM. The DLL will grow native quantised paths, not dequantised copies.
- **Bring-up fix:** helper RoPE initially used NeoX split-half pairs; GGUF-format Llama uses `LLAMA_ROPE_TYPE_NORM` consecutive pairs. Fixed; GPU vs CPU NumPy forward parity is layer-wise cosine ≥ 0.99999 with identical top-1 IDs. Full report: [`docs/W4A16-MODEL-QUALITY.md`](docs/W4A16-MODEL-QUALITY.md); raw log [`docs/w4a16-quality-native-output.txt`](docs/w4a16-quality-native-output.txt); report [`docs/w4a16-quality-native-report.json`](docs/w4a16-quality-native-report.json).

### W4A16 Quality Optimisation v1 (calibration + format experiments; production unchanged)

Next phase after the failed naive symmetric G=32 quality gate: **quantisation representation and calibration experiments only**, with production kernel engine, production selector and both production blobs untouched; no W4A8/W4A4 work; no-bloat rule preserved. `tests/w4a16_quant.py` defines the quantisation/calibration math; `tests/w4a16_quant_opt.py` runs 14 controlled configurations on all 16 layers through the existing W4A16 device API (mode 0/1, logical G=32/64/128 via G/32 metadata replication on the unchanged G=32 kernel), calibrated only on the WikiText-2 **train** split (first 16,384 tokens, committed at `data/wikitext-2-train/calibration.llama32.tokens.json`) and evaluated only on the held-out WikiText-2 **test** split (same 32,752 predicted tokens as the model-quality report).

| Config (best per family) | bpw | wRMS % | PPL | ΔPPL % | KL | Top-1 % | Hidden L15 % | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sym-g32-absmax` (control = failed baseline) | 4.500 | 9.98 | 14.8393 | +16.29 | 0.13919 | 81.38 | 32.73 | FAIL |
| `sym-g32-actrowalpha` (best symmetric, activation-weighted per-row clipping) | 4.500 | 9.68 | 14.4418 | +13.18 | 0.11285 | 82.94 | 26.42 | FAIL |
| `asym-g32-absmax` (mode 0) | 5.000 | 8.21 | 14.1837 | +11.15 | 0.09758 | 84.08 | 26.58 | FAIL |
| `asym-g32-actgmse` (**best overall**, activation-weighted per-group MSE) | 5.000 | 8.12 | **14.0305** | **+9.95** | **0.08481** | **84.71** | **24.84** | FAIL |
| `asym-g64-actgmse` (G64, 4.5 bpw) | 4.500 | 9.19 | 14.2959 | +12.03 | 0.11353 | 83.00 | 27.68 | FAIL |
| `asym-g128-actgmse` (G128, 4.25 bpw) | 4.250 | 10.11 | 15.0633 | +18.05 | 0.14912 | 80.83 | 31.40 | FAIL |

- **Asymmetric mode 0 is the largest single gain:** at G=32 absmax, PPL +11.15% vs +16.29%, KL 0.098 vs 0.139, top-1 84.1% vs 81.4%, hidden L15 26.6% vs 32.7%; costs +0.5 bpw (5.0 bpw) and current-kernel decode metadata reads (gate M=1 GEMV 0.0909 vs 0.0640 ms, +42%; M=8 0.1819 vs 0.1495 ms, +22%; prefill unchanged within noise).
- **Calibration:** activation-weighted per-group MSE (`asym-g32-actgmse`) is best overall (+9.95% PPL, KL 0.0848, top-1 84.71%, top-5 exact 34.01%, hidden L15 24.84%, same 5.0 bpw, no extra runtime tensor) and improves all 16 held-out windows vs symmetric baseline. Symmetric per-group MSE reduced weight/output RMS yet worsened PPL (15.27, NLL worse in 12/16 windows) — weight-MSE is not a reliable quality proxy; activation-weighted calibration and tail sensitivity matter. Best symmetric is activation-weighted per-row alpha (`sym-g32-actrowalpha`, +13.18% PPL at 4.5 bpw, symmetric decode speed).
- **Group size:** G32 is required for quality in v1. Even with best calibration: G32 +9.95% (5.0 bpw) → G64 +12.03% (4.5 bpw, saves 60.8 MB metadata) → G128 +18.05% (4.25 bpw). Current kernel replicates G>32 metadata per 32 block, so logical metadata savings are not yet realized at runtime; compact G metadata/zeros would be a future kernel-format change.
- **Verdict:** **no configuration passed the quality gate; W4A16 remains not approved for production.** Best config meets lenient ΔPPL (+9.95% ≤ 10%) but fails KL 0.08481 vs ≤0.05 and top-1 84.71% vs ≥90% (strict gates further away). Remaining sensitive projections on best: O 8.00% and Down 6.96% output RMS error. Next quantisation-quality v2 (calibration-only, same W4 format first): Hessian/error-feedback weight reconstruction (GPTQ-style), activation-aware per-input-channel rescaling (AWQ-style, evaluator-only first), tail/KL-aware calibration objective, and possibly G16/outlier-channel protection (would need kernel format work); no W4A8/W4A4 started.
- **Artifacts/tests:** [`docs/W4A16-QUANT-OPT.md`](docs/W4A16-QUANT-OPT.md), [`docs/w4a16-quant-opt-v1-report.json`](docs/w4a16-quant-opt-v1-report.json), [`docs/w4a16-quant-opt-v1-output.txt`](docs/w4a16-quant-opt-v1-output.txt), `tests/test_quant_opt.py` PASS (primitives, baseline bit-exact, storage bpw, split isolation), `tests/test_quant_opt_report.py` PASS (14-config matrix, provenance/disjointness, arithmetic, layer/projection summaries, performance, gates, doc consistency). `blood check` OK, `blood lint` 0 findings, `blood test` 15/15.

### W4A16 Quality Optimisation v2 (GPTQ + AWQ + tail/KL-aware; production unchanged)

Six-config evaluator-only matrix on the same asymmetric mode-0 G=32 runtime format, calibrated only on the WikiText-2 train slice (16,384 tokens) and evaluated on the held-out test split (32,752 predicted tokens). Production kernel engine/selector/blobs unchanged; no bit-width increase (W4A16 only; no W4A8/W4A4); AWQ activation scaling uses an isolated evaluator helper kernel; runtime weights remain packed 4-bit + fp16 scales/zeros (AWQ adds only 0.52 MB fp16 per-input-channel activation scales = +0.0043 bpw; no full-precision weight copies).

| Config | GPTQ | AWQ | KL/tail | bpw | PPL | dPPL % | KL | Top-1 % | Hidden L15 % | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `v1-asym-g32-actgmse` (control) | no | no | no | 5.000 | 14.0305 | +9.95 | 0.08482 | 84.71 | 24.84 | FAIL |
| `gptq-g32` | yes | no | no | 5.000 | 14.1634 | +11.00 | 0.09467 | 84.01 | 22.87 | FAIL |
| `awq-g32` | no | yes | no | 5.004 | 13.4515 | +5.42 | 0.04636 | 88.67 | 16.52 | FAIL |
| `gptq-awq-g32` | yes | yes | no | 5.004 | 13.1839 | +3.32 | 0.03712 | 89.84 | 14.91 | FAIL |
| `gptq-kl-g32` | yes | no | yes | 5.000 | 14.2374 | +11.58 | 0.08524 | 85.08 | 22.10 | FAIL |
| `combined-kl-g32` | yes | yes | yes | 5.004 | **13.1270** | **+2.87** | **0.03420** | **90.34** | **13.89** | **PASS lenient; FAIL strict** |

- **Verdict:** `combined-kl-g32` is the first configuration to pass the **lenient** quality gate (ΔPPL +2.87% ≤10%, KL 0.03420 ≤0.05, top-1 90.34% ≥90%; Q8_ref PPL 12.7604 → 13.1270). It does **not** pass the **strict** gate: top-1 90.34% vs ≥95% (ΔPPL and KL satisfy strict thresholds). Lenient pass is not automatic production approval; production remains unchanged and promotion is blocked pending strict gate and separate review.
- **Findings:** AWQ per-input-channel rescaling is the largest v2 driver (PPL +5.42%, KL 0.04636, top-1 88.67%, hidden L15 16.52%); GPTQ alone with absmax groups does not help PPL vs v1 control (weight RMS rises due to error compensation; output errors improved on most projections), but GPTQ on AWQ-scaled weights/Hessian adds substantially (+3.32% PPL, KL 0.03712, top-1 89.84%). Tail/KL-aware token-weighted Hessian + group MSE adds consistent distribution/tail gains; `combined-kl-g32` has tail KL 0.04593, tail top-1 86.05%, hidden L15 13.89% (cosine 0.99030), output errors QKV 2.00%, O 5.87%, Gate 4.19%, Up 6.03%, Down 6.01%. AWQ calibration grid (11 alpha strengths) selected alpha 0.3/0.4 for all 80 layer/projection matrices; all calibration used train split only, test evaluated once.
- **Performance/storage:** mode-0 G=32 storage unchanged (5.000 bpw; GPTQ adds none). AWQ adds 524,288 B fp16 activation scales (+0.0043 bpw → 5.0043 bpw). W4 gate 8192×2048: decode M=1 0.0902–0.0945 ms, M=8 0.1786–0.1834 ms; prefill M=128 0.3341–0.3393 ms, M=512 1.2506–1.3010 ms. Evaluator-only AWQ scale kernel M=1 0.0080–0.0111 ms, M=8 0.0092–0.0106 ms; must be fused into adjacent production path before any promotion.
- **Artifacts/tests:** [`docs/W4A16-QUANT-OPT-V2.md`](docs/W4A16-QUANT-OPT-V2.md), [`docs/w4a16-quant-opt-v2-report.json`](docs/w4a16-quant-opt-v2-report.json), [`docs/w4a16-quant-opt-v2-output.txt`](docs/w4a16-quant-opt-v2-output.txt), `tests/test_quant_v2.py` PASS, `tests/test_quant_v2_report.py` PASS. No W4A8/W4A4 started.

### W4A16 Quality Optimisation v3 (freeze, independent validation, AWQ runtime integration)

**Frozen candidate:** `combined-kl-g32` pinned in [`docs/w4a16-v3-frozen-candidate.json`](docs/w4a16-v3-frozen-candidate.json) (16 layer artifact files, 609,320,896 B, combined digest `f9e9ae946d3001a7…`, AWQ α 0.3×51/0.4×29, calibration train slice only). The frozen artifact reproduces the v2 WikiText-2 test result exactly (PPL 13.126953, KL 0.034204, relative diff 0.0).

**Independent validation** (`docs/w4a16-v3-independent-validation-report.json`, corpora in `data/validation/`, held-out test not used for tuning):
- WikiText-2 validation (new split): Q8_ref PPL 10.6698 → W4 10.9623 (+2.74%), KL 0.03184, top-1 90.99%, top-5 set 53.03%, tail KL 0.04459, hidden L15 14.21% → **lenient PASS**, strict FAIL.
- Penn Treebank test (different domain): Q8_ref PPL 22.9713 → W4 23.7813 (+3.53%), KL 0.04901, top-1 87.96%, tail KL 0.06073, hidden L15 16.62% → **lenient FAIL** (top-1/tail KL), strict FAIL.
- Greedy sequence agreement (6 prompts × 16 tokens): mean matching prefix 7.83/16, token agreement 48.96%, 2/6 exact.
- **Independent confirmation is partial; production promotion remains blocked.**
- **AWQ evaluator fusion (stage 3):** scaling folded into fused `eval_rmsnorm_scale_kernel` (qkv), `eval_rmsnorm_dual_scale_kernel` (gate+up), `eval_store_head_scale_kernel` (o), `eval_silu_mul_scale_kernel` (down); bit-exact vs canonical (0 logit diff over 262,668,288 entries; identical 16-window WikiText-2 validation metrics), eliminates 80 separate scale kernels/forward. Full-forward evaluator timings are noisy (Python/launch-orchestration bound): M=1 61.65→61.29 ms, M=8 73.56→72.57 ms, M=128 83.59→84.53 ms, M=512 164.86→163.05 ms.
- **Experimental plugin integration (stage 4):** separate `.w4awq` v1 export/loader (`tools/w4awq_format.py`, `tools/export_w4a16_awq.py`, archive 80 tensors, 608,745,072 B, SHA-256 `b6ce8861…`), separate `kernels/w4a16_awq.hip` → `src/w4a16_awq_blob.blood` module with AWQ scaling fused in GEMM/GEMV activation staging, and opt-in C ABI (`bloodplugs_set_w4a16_awq_enabled` default 0, `bloodplugs_w4a16_awq_select_kernel` returns 14/15, host/device `gemm_w4a16_awq(_ex)`). All 80 frozen GEMM tensors + 5 layer-0 GEMV projections match unchanged W4A16-on-pre-scaled-activations with max diff 0.0. Layer-0 five-projection totals (M=1/8/128/512 ms) separate scale+old W4 0.5628/1.0411/1.5998/4.8783 vs AWQ-fused kernel 0.5452/1.0304/1.6453/5.0230 (saves at decode, ~3% slower at prefill; adjacent-op RMSNorm/SiLU fusion is the preferred production design). Production INT4 c8 blob, W4A16 blob/selector unchanged and old APIs remain fallback; experimental AWQ feature default off; no W4A8/W4A4.
- **Artifacts/tests:** [`docs/W4A16-QUANT-OPT-V3.md`](docs/W4A16-QUANT-OPT-V3.md), `docs/w4a16-v3-*.json`, `tests/test_w4awq_format.py`, `tests/test_w4a16_awq_dll.py`, `tests/test_w4a16_v3_reports.py`, `tests/w4a16_v3_freeze.py`, `tests/w4a16_v3_validate.py`, `tests/w4a16_v3_runtime_bench.py`, `tests/w4a16_v3_plugin_bench.py`.

### W4A16 Quality Optimisation v4 (domain-robust calibration + full `.w4awq` model-path validation)

**Control preserved:** frozen v3 `combined-kl-g32`; production blobs/selector unchanged; no bit-width increase (no W4A8/W4A4); gates unchanged.

**PTB diagnostic** (`tests/w4a16_v4_analysis.py`, `docs/w4a16-v4-analysis-report.json`, diagnostic only, not used for tuning): 46% of PTB test rows are rare/unseen in the 16k-token WikiText-2 calibration slice; `word_start` tokens dominate divergence (KL 0.0534, top-1 86.0%) and unseen/rare tokens have highest KL (0.0640/0.0567). Activation shift PTB/calibration is concentrated in o (p95 1.97×, max 40×, 4.8% channels >2×, cosine 0.950) and down (p95 2.01×, max 173×, 5.1% >2×, cosine 0.936), matching their larger PTB projection errors; qkv/gate/up are near 1.0.

**Domain-diverse calibration candidates** (training data only, exact v3 algorithm; `tests/w4a16_v4_calibrate.py`): `v4-div2-w2ptb` (4 WikiText-2 train + 4 PTB train windows; AWQ α 0.3×49/0.4×31) and `v4-div3-w2ptb-lit` (+ 2 Gutenberg training-book windows; α 0.3×51/0.4×29). Evaluated once on three **new untouched v4 corpora** (PTB test NOT used; `tests/w4a16_v4_evaluate.py`, `docs/w4a16-v4-candidates-report.json`):

| Candidate | WikiText-103 test ΔPPL/KL/Top1 | PTB validation ΔPPL/KL/Top1 | Gutenberg ΔPPL/KL/Top1 |
|---|---|---|---|
| control `combined-kl-g32` | +4.29% / 0.04225 / 89.28% (FAIL) | +3.77% / 0.04765 / 87.66% (FAIL) | +4.98% / 0.12845 / 81.03% (FAIL) |
| `v4-div2-w2ptb` | +5.00% / 0.04416 / 89.28% (FAIL) | **+2.22% / 0.04138** / 88.13% (FAIL top1) | +10.02% / 0.14199 / 80.44% (FAIL) |
| `v4-div3-w2ptb-lit` | +4.54% / 0.04378 / 89.24% (FAIL) | +3.01% / **0.03994** / **88.87%** (FAIL top1) | +5.24% / **0.11376** / **82.03%** (FAIL) |

- **No candidate passes lenient on any v4 corpus; lenient/strict gates fail across domains; no v4 candidate promoted; control retained; production promotion blocked.** Diverse calibration helps PTB validation (PPL/KL/tail/local top-1) and literary KL/top-1 but does not generalise to gate passage across domains; no tuning against new corpora or PTB test was performed.

**Full `.w4awq` model-path validation** (`tests/w4a16_v4_model_path.py`, `docs/w4a16-v4-model-path-report.json`): loads frozen v3 archive through the experimental loader; compares `awq_kernel` (separate AWQ module/API) vs `fused_ops` (adjacent-op AWQ fusion + existing W4A16 API). Logits bit-exact between modes (0/262,668,288 diff); quality identical on all three v4 corpora and matches control; greedy 6×16 prefix 7.83/16, agreement 48.96%, 2/6 exact. Full-forward throughput (M=1/8/128/512 tokens): `fused_ops` 60.34/77.92/86.71/164.71 ms (16.57/102.68/1476.2/3108.5 tok/s) vs `awq_kernel` 62.15/76.52/89.54/168.18 ms (16.09/104.55/1429.5/3044.3 tok/s). Memory/setup: archive load+verify 0.52 s (0.27 s nohash), convert 0.29 s, model init 16.41 s, 80-tensor upload 0.156 s; GPU used 5,497→6,101 MB (upload adds 604 MB matching quantized payload, no FP16 copy), payload peak 6,101 MB; system RSS 90→708→2,705 MB after upload, peak working set 6,925 MB.
- **Artifacts/tests:** `docs/W4A16-QUANT-OPT-V4.md`, `docs/w4a16-v4-*.json`, `data/v4-validation/`, `data/calibration/v4/`, `tests/w4a16_v4_analysis.py`, `tests/w4a16_v4_calibrate.py`, `tests/w4a16_v4_evaluate.py`, `tests/w4a16_v4_model_path.py`, `tests/test_w4a16_v4_reports.py`.

### W4A16 Quality Optimisation v5 (outlier-aware O/Down experiments)

**Control preserved:** frozen v3 `combined-kl-g32`; production blobs/selector/kernels unchanged; No W4A8/W4A4; no full-precision runtime weight copies; gates unchanged. Evaluator-only HIP helpers (`eval_gather_cols_kernel`, `eval_add_f32_kernel`) added for E4; opt-in residual path in `tests/w4a16_quality_native.py`.

**Calibration/control:** 16,384 training-only tokens = 4 WikiText-2 train + 4 PTB train windows (8×2,048), cached O/Down activations (32 fp16 tensors, 19.4 s), tail NLL weights 1,638/16,376 (threshold 7.3111, weight 3.0). Only O and Down recalibrated; QKV/Gate/Up frozen v3. Existing control reference metrics recorded (v3 WikiText-2 validation +2.74%/KL 0.03184/top-1 90.99% lenient pass; PTB test +3.53%/0.04901/87.96% lenient fail; v4 corpora all FAIL). E0 on mixed calibration: cal KL 0.03809, top-1 89.69%, O/Down output error 5.76%/3.06%, O/Down weight RMS 9.62%/10.57%, kernel M1/M128 0.2080/0.6493 ms, full decode 52.25 ms.

**Experiments (same report structure; calibration train metrics only):**

| ID | Experiment | Cal KL | Cal top-1 % | O/Down output err % | O/Down weight RMS % | Extra bytes | Kernel M1 ms | Full decode ms | Screening |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | Frozen control | 0.03809 | 89.69 | 5.76 / 3.06 | 9.62 / 10.57 | 0 | 0.2080 | 52.25 | reference |
| E1 | Robust AWQ (winsorized99) | 0.03517 | 89.46 | 5.33 / 2.94 | 9.63 / 10.62 | 0 | 0.2048 | 55.20 | reject (top-1 −0.23 pp; full latency 1.056×) |
| E2 | Adaptive clipping (channel-sensitive, grid 0.75–1.10) | 0.03380 | 90.05 | 5.32 / 2.59 | 9.55 / 10.56 | 0 | 0.2012 | 54.82 | **PASS** (avg err −11.45%, KL −0.00429, top-1 +0.37 pp) |
| E3 | Combined reconstruction (robust AWQ + adaptive clipping) | 0.03518 | 89.56 | 5.32 / 2.93 | 9.57 / 10.59 | 0 | 0.1980 | 54.95 | reject (full latency 1.052× only) |
| E4 | Outlier protection (E3 + fp16 residual top-16 channels/matrix) | 0.03455 | 89.53 | 5.47 / 2.55 | 9.54 / 10.58 | 2,099,200 | 0.3050 | 60.41 | reject (kernel 1.466×, full 1.156×) |

- E4 protects 512 outlier channels total (16/matrix × 32 O/Down matrices), 2,099,200 B metadata = 0.34% of base format (below 1% limit), strongest Down output-error reduction (−16.59%) but 3 extra launches per O/Down projection cost ~15% full decode latency. E1/E3 full-forward latency ratios (1.056/1.052) for structurally identical kernels are sequential-run noise (~5%); E1 also fails top-1 rule. E2's full-decode pass is marginal (1.0493 vs 1.05 threshold; median of nine sequential samples, dispersion not preserved) and is recorded as near-threshold/inconclusive, not a proven end-to-end performance improvement; the 11.45% average output-error figure is an equal-weight average of the two projections' relative changes, not overall model-error reduction.
- **Independent validation of selected E2** (v4 corpora held out from v5 fitting; already evaluated in v4, not globally unseen/blind for the overall programme; PTB test not used): WikiText-103 test PPL +3.44%/KL 0.04251/top-1 89.15%/tail KL 0.05340/hidden L15 15.27% → FAIL; PTB validation +4.07%/0.04316/88.35%/0.05311/14.38% → FAIL; Gutenberg Pride and Prejudice +6.07%/0.12919/81.07%/0.16581/22.80% → FAIL. Lenient and strict gates fail on all three; E2 improves WikiText-103 PPL and PTB validation KL/top-1/tail/hidden but cannot clear the cross-domain top-1 gate.
- **Decision:** retain frozen v3 `combined-kl-g32`; stop/close this optimisation cycle; no candidate promoted; production promotion blocked; No automatic production promotion. Post-run review qualifications are recorded in the report (`post_run_review`): future work requires a materially different hypothesis and a genuinely new blind evaluation corpus; do not start v6 as another AWQ-alpha/clipping/O-Down channel-selection variation. Total script wall time 844 s (14.1 min); calibration eval+benchmark ~10.4–10.6 s per experiment.
- **Artifacts/tests:** `docs/W4A16-QUANT-OPT-V5.md`, `docs/w4a16-v5-experiment-report.json`, `docs/w4a16-v5-experiment-output.txt`, `tests/w4a16_quant_v5.py`, `tests/test_w4a16_v5_report.py`.

### W4A16 post-v5 error-propagation diagnostic (Q8_0 reference vs frozen v3)

**Outcome: freeze W4A16 research (plan §14 outcome 2).** One controlled diagnostic run on a new D1 corpus (TinyStoriesV2-GPT4-valid, 8×2048 tokens, outside v1-v5 history, held out from v5 fitting, inspectable and therefore not blind confirmation) with D2 (Databricks Dolly 15k) tokenised and sealed/unevaluated. Diagnostic-only capture hook in `tests/w4a16_quality_native.py` (default `None`, no sync on normal path) captures 16 layers × 11 points: hidden input/output, attention/FFN residual before/after add and QKV/O/Gate/Up/Down outputs. Instrumented-vs-uninstrumented logits parity **bit-exact** for both Q8 and W4 (max abs diff 0.0, 64-token prefix); capture completeness 1,408/1,408 records per variant, missing=0, duplicates=0; GPU work 229.3 s / wall 249.0 s (<30 min target).

**D1 results (KL direction `KL(Q8_ref || W4A16)`):** Q8 PPL 4.8684 → W4 4.9285 (+1.23%), KL mean 0.04016/median 0.02518/p95 0.12268/max 2.6867, top-1 90.02%; all 8 windows have a first disagreement (mean matching prefix 6.625 of 2,047 rows). Hidden absolute error grows monotonically every layer 0.00327→0.09663; relative error L0 8.86% → L1 4.21% (scale effect; absolute grows) → L14 13.25% → L15 17.39% (+4.14 pp; L15 increment 30.1% of final absolute error, 69.9% accumulated before L15). Local projection mean relative RMS: **Down 20.94% > O 18.92% > Up 16.58% > Gate 11.05% > QKV 6.33%**, all substantial across layers; L15 local means lower than several earlier layers despite the hidden step. Frequency buckets (16k WikiText-2 train source): unseen 39.09% rows KL 0.0485/top-1 88.96%; rare 17.53% 0.0433/88.71%; mid 16.29% 0.0362/90.25%; common 27.10% 0.0285/92.27%.

**Decision:** D1 shows broad, early, distributed error across all layers/projections with no localized testable source and no bounded low-cost remedy; prior v4/v5 calibration/outlier/clipping avenues already failed cross-domain gates or cost runtime. **Freeze W4A16 research for this cycle; retain frozen v3 reference; D2 remains sealed; production promotion blocked; do not start v6 by default.** D1 aggregate values would meet lenient thresholds only on this simple diagnostic corpus (strict fails) and are not confirmation or promotion evidence.

- **Artifacts/tests:** `docs/W4A16-ERROR-PROPAGATION-INVESTIGATION.md`, `docs/w4a16-error-propagation-report.json`, `docs/w4a16-error-propagation-results.csv`, `docs/w4a16-error-propagation-run.log`, `docs/w4a16-error-propagation.schema.json`, `docs/w4a16-error-propagation-example-synthetic.json`, `docs/w4a16-v1-v5-evidence-matrix.md`, `docs/w4a16-hypothesis-feasibility.md`, `data/error-propagation/`, `tests/w4a16_error_capture.py`, `tests/w4a16_error_corpora.py`, `tests/w4a16_error_diagnostic.py`, `tests/w4a16_error_report.py`, `tests/test_w4a16_error_capture.py`, `tests/test_w4a16_error_report.py`.

**W4A16 research freeze:** `docs/W4A16-RESEARCH-FREEZE.md` records the explicit no-promotion decision, preserved hashes (v3 manifest/artifact, v5 E2/results, diagnostic evidence, D1 diagnostic/regression, D2 sealed), and reopen conditions; frozen baseline tag `w4a16-research-frozen-v3`. `docs/W4A16-FUTURE-QUANTISATION-RESEARCH.md` records research-only directions (orthogonal transforms, selective mixed precision, error-aware allocation) with no implementation.

### Production INT4 c8 — end-to-end validation and performance baseline (protocol v1)

`tests/int4_c8_model.py`, `tests/int4_c8_bench.py`, evaluator-only helpers `kernels/int4_eval_ops.hip`, report `docs/production-int4-c8-report.json`, doc `docs/PRODUCTION-INT4-C8-BENCHMARK.md`, log `docs/production-int4-c8-output.txt`. Unchanged production engine via `bloodplugs_dev_gemm_i4` with protocol-v1 symmetric per-output-row weight scales + dynamic per-token activation scales; all 16 layers projections and LM head; embedding lookup remains Q8-dequantised FP16; production blob/source hashes verified unchanged.

- **Correctness:** 12/12 production kernel exactness checks bit-exact (real projection shapes M=1/M=128, LM head M=1/M=8; GEMV/8x4/c8 paths); evaluator quantise/dequantise probe max abs `2.38e-7` / rel `4.03e-8`; 128-token logits bit-exact deterministic; Q8 reference PPL reproduces 12.760355 (WikiText-2 test) and 4.868444 (D1).
- **Quality (uncalibrated protocol v1 baseline, not approved):** WikiText-2 test PPL 12.7604 → **1531.8130** (+11904%), KL 4.89578, top-1 12.44%, tail KL 4.67189; D1 PPL 4.8684 → **651.0323** (+13272%), KL 5.16439, top-1 10.75%. Numerically correct but not usable LLM quality; no production promotion/quality claim.
- **Performance (full-forward evaluator median ms, Q8 → INT4):** M=1 53.03→65.66 ms (0.81×); M=8 84.16→50.13 (1.68×); M=128 100.74→58.37 (1.73×); M=512 205.97→185.85 (1.11×); M=2048 796.14→295.27 (2.70×). Kernel-only production c8 reaches 62.9/59.5/72.9/71.1/72.8/77.2 TOPS at M=2048 for qkv/o/gate/up/down/LM-head; decode M≤8 uses production GEMV; M=128 qkv/o/down use production 8x4 (below 32 c8 blocks), gate/up/LM-head c8.
- **Memory:** logical INT4 candidate weights 619,893,760 B (no FP16 weight copies; embedding lookup FP16 boundary); evaluator process GPU used 7,224.8 MB / 12,868.1 MB (Q8 reference + INT4 harness coexistence), peak working set 5,307.8 MB. Raw samples/dispersion retained in report.
- **Artifacts/tests:** `docs/production-int4-c8-report.json`, `docs/production-int4-c8-report.schema.json`, `docs/PRODUCTION-INT4-C8-BENCHMARK.md`, `docs/production-int4-c8-output.txt`, `tests/int4_c8_model.py`, `tests/int4_c8_bench.py`, `tests/test_int4_c8_model.py`, `tests/test_int4_c8_report.py`; D2 remains sealed/untouched.

### W4A16 C ABI integration (Phase 4 — opt-in, separate kernel module)

The W4A16 execution family is now callable through the plugin C ABI while the production INT4 c8 kernel and its embedded blob (`src/kernel_blob.blood`) remain unchanged:

- **Feature flag:** W4A16 is disabled by default; `bloodplugs_set_w4a16_enabled(1)` opts in and returns the previous value.
- **Separate on-demand module:** `tools/build_w4a16.ps1` emits `src/w4a16_blob.blood` (53,904 B, `gemm_nt_w4a16_kernel` + `gemv_nt_w4a16_kernel`); `hip_bridge.c` loads it on the first W4A16 call (bridge kernel ids 12/13).
- **C ABI:**
  - Host-buffer: `bloodplugs_gemm_w4a16(a, w, scales, zeros, c, m, n, k, group_size, flags)` and `_ex` (+ `group_m`).
  - Device-resident: `bloodplugs_dev_gemm_w4a16(a, w, scales, zeros, c, m, n, k, group_size, flags)` and `_ex`.
  - Flags: bits 0–1 mode (`0` unsigned, `1` symmetric z=8, `2` signed two's-complement); bit 2 metadata layout (`0` transposed `[K/32,N]`, `1` row-major `[N,K/32]`).
  - **Measured dispatch policy:** `M ≤ 4` with 64 KiB LDS fit → GEMV (both metadata layouts supported; row-major faster); `M ≥ 5` including M=8 → GEMM, requiring **transposed** metadata. Row-major metadata at `M ≥ 5` returns `ERR_ARGS` instead of silently running the ~2× slower M=8 GEMV. Pure query: `bloodplugs_w4a16_select_kernel(m,n,k,group_size,flags)` returns `12` (GEMM), `13` (GEMV) or negative.
  - `group_size` must be 32; `K % 32 == 0`, `K ≥ 32`; device pointers aligned (A/W 16 B, metadata 2 B, C 4 B).
- **Validation:** `tests/test_w4a16_dll.py` — direct kernel-selection assertions (M=1,2,4 → GEMV; M=5,8,16,64 transposed → GEMM; M=8 row-major → rejected; LDS-overflow cases), host + device exactness across modes/layouts/ragged shapes, default-off gating, error/misalignment rejection, `last_kernel_ms`; raw log [`docs/test-w4a16-dll-output.txt`](docs/test-w4a16-dll-output.txt). `blood test` is now 15/15; existing `tests/test_dll.py` and canonical INT4 benchmark remain PASS/exact.
- **Architecture review:** [`docs/SCMU-REVISED-ARCHITECTURE.md`](docs/SCMU-REVISED-ARCHITECTURE.md) records the revised four-layer SCMU architecture (numerical contract → physical layout → execution strategy → kernel selection). M=8 LDS experiments, small-M GEMM tiles, the kernel registry/performance-profile store, the shape/layout/mode-aware W4A16 planner and the real-model transformer projection validation are now implemented; next is end-to-end W4A16 quality (PPL/KL) and any separately approved promotion/integration of planner winners.

---

### Standalone RDNA2 LLM Kernel Pack (Phase 0 — ABI, build and operator path evaluation)

New standalone, engine-independent ROCm/HIP library under [`rdna2-llm-kernels/`](rdna2-llm-kernels/) with no Blood compiler/runtime dependency; BloodPlugs remains reference/regression baseline and all protected files are untouched. Phase 0 completed: source audit/reuse map (`docs/SOURCE_AUDIT_AND_REUSE_MAP.md`), protected-file hashes (`docs/PROTECTED_FILES.md`), versioned C ABI v1 (`include/rdna2_llm/*.h`, `docs/API.md`), format/numerics contracts (`docs/FORMAT_SUPPORT.md`, `docs/NUMERICS.md`), per-operator optimal RDNA2 path/extension evaluation (`docs/KERNEL_CATALOGUE.md`), Blood capability assessment (`docs/BLOOD_ASSESSMENT.md`), and task ledger (`docs/TASK_LEDGER.md`). Standalone CMake/Ninja build with ROCm clang produces `rdna2_llm_kernels.dll` (22.5 KB), C99/C++17 consumer tests and a gfx1031 vector-add smoke kernel; device query reports `AMD Radeon RX 6700 XT` `gfx1031` wavefront 32, CUs 20; C/C++ tests and standalone-dependency check PASS (`docs/PHASE0_BUILD_TEST_OUTPUT.txt`). Optional pure-Blood reference adapter (`adapters/blood_reference`, 3/3 tests pass, check/lint clean, cdylib built) demonstrates Blood feasibility for host/reference logic; device kernels remain pure HIP/ROCm (Blood 0.0.25 has no AMDGPU kernel backend). No operator kernels are implemented yet; all return `RDNA2_ERR_UNSUPPORTED` and registry records are `PLANNED`; Phase 1 matrix extraction is next per the task ledger. Plan doc: `docs/RDNA2-LLM-KERNEL-PACK-PLAN.md`.

## Repository layout

| Path | Purpose |
|---|---|
| `package.blood` | Blood package manifest (cdylib, C sources, FFI symbol prefixes) |
| `src/lib.blood` | C ABI exports, validation, byte sizes, grid/swizzle planning, host/device APIs, INT4 dispatch |
| `src/registry.blood` | Static SCMU kernel capability registry (20 entries) + pure `registry_*` C ABI metadata queries |
| `src/profiles.blood` | `PerformanceProfile` record + pure `bloodplugs_profile_*` C ABI queries (separate from capabilities) |
| `src/profile_store.blood` | Generated embedded measured-profile table (489 records: 66 canonical synthetic + 423 raw-sample real-model transformer profiles) |
| `src/planner.blood` | Pure metadata W4A16 planner `bloodplugs_plan_w4a16` (capability + profiles + production-policy fallback; no GPU init) |
| `profiles/gfx1031-w4a16.json` | Canonical synthetic-probe W4A16 profile set (schema v1, 66 records, provenance) |
| `profiles/gfx1031-w4a16-transformer.json` | Harness-emitted real Llama-3.2-1B layer-0 transformer profile document (schema v1, 423 records, raw 9-burst samples, provenance) |
| `src/scmu.blood` | `MatrixUnit` SCMU struct + `matrix_unit_*` C ABI + scheduler hint |
| `src/bridge.blood` | `extern service Bridge` declarations |
| `src/hip_bridge.c` | Runtime-loaded HIP bridge (alloc/copy/load/launch/events/errors), kernel ids 0–13 (0–11 production blob, 12–13 on-demand W4A16 module) |
| `src/kernel_blob.blood` | Generated embedded gfx1031 HSA code object (223,632 B, 12 production kernels; unchanged by W4A16) |
| `src/w4a16_blob.blood` | Generated separate W4A16 module (53,904 B, 2 kernels; loaded on demand behind the opt-in flag) |
| `kernels/gemm.hip` | Production kernels: f16/i16/i8/i4 64×64, i4 coop1, 4 decode GEMV kernels, i4 8×8/8×4 fallbacks, **production i4 c8 cluster** |
| `kernels/i4_variants.hip` | Isolated INT4 experiments: generic control, stride64, 8x4, 4x1, 1x4, 8x8 |
| `kernels/i4_w64.hip` | Isolated wave64 INT4 variant (`-mwavefrontsize64`) |
| `kernels/i4_v2.hip` | Isolated 8×8 follow-ups: stride sweeps, 2×2 waves, split-A, unroll 1/2, BK256, 4×16/16×4, cluster8, pk permutation |
| `kernels/i4_v3.hip` | Isolated SCMU v3 fast-path prototypes: fast 8×8, fast c8 variants, DLC experiments |
| `kernels/i4_v4.hip` | Isolated 8×16 128-acc prototype (rejected) |
| `kernels/i4_v5.hip` | Isolated split-K prototype: K-slice c8 + int4 combine kernel |
| `kernels/i4_v6.hip` | Isolated supercluster tile-order experiment |
| `kernels/i4_v7.hip` | Isolated persistent Stream-K prototype (mixed result, not integrated) |
| `kernels/w4a16.hip` | W4A16 Phase 1 GEMM (`gemm_nt_w4a16_kernel`) + Phase 3 decode/batched GEMV (`gemv_nt_w4a16_kernel`), embedded in the separate opt-in module `src/w4a16_blob.blood` |
| `kernels/w4a16_chunk.hip` | Isolated M=8 K-chunked activation-staging experiment (`gemv_nt_w4a16_chunk{256,512,1024,2048}_kernel`); not embedded |
| `kernels/w4a16_smallm.hip` | Isolated small-M GEMM variants (`gemm_nt_w4a16_16x64_kernel`, `gemm_nt_w4a16_32x64_kernel`); not embedded |
| `kernels/gds_probe.hip`, `tests/gds_probe.py` | GDS negative-result reproducer (**DO NOT RUN** on gfx1031: faults/hangs) |
| `tools/build_kernels.ps1` | Production kernel compile + assembly report + blob generation (no experiments) |
| `tools/build_i4_experiments.ps1` | Isolated INT4 experiment builds (not embedded) |
| `tools/build_w4a16.ps1` | W4A16 kernel build: `build/w4a16_gfx1031.hsaco` + separate `src/w4a16_blob.blood` module (production INT4 blob untouched) |
| `tools/build_w4a16_chunk.ps1` | Isolated M=8 K-chunked experiment build (`build/w4a16_chunk_gfx1031.hsaco`; not embedded) |
| `tools/build_w4a16_smallm.ps1` | Isolated small-M GEMM experiment build (`build/w4a16_smallm_gfx1031.hsaco`; not embedded) |
| `tools/validate_profile.py` | Performance-profile validator (JSON Schema + live DLL registry/resource/timing cross-check) |
| `tools/build_profile_store.py` | Validate multiple profile JSON documents and generate/verify chunked `src/profile_store.blood` (489 records) |
| `tools/bench_kernels.py` | Standalone hsaco harness used during kernel development |
| `tests/test_dll.py` | Correctness + benchmark suite through `bloodplugs.dll` |
| `tests/scmu_experiment.py` | SCMU API validation + one-vs-multi accumulator group experiment |
| `tests/i4_canonical_bench.py` | Canonical INT4 benchmark (5×15, exactness gate) |
| `tests/w4a16_ref.py`, `tests/w4a16_probe.py` | W4A16 reference packer/dequant + Phase 1 exactness/round-robin probe vs f16 |
| `tests/w4a16_gemv_probe.py` | W4A16 decode/batched GEMV exactness + experiment matrix vs f16 GEMV/GEMM |
| `tests/test_w4a16_dll.py` | Plugin-level W4A16 C ABI tests (feature flag, validation, host/device, both layouts, all modes) |
| `tests/w4a16_chunk_probe.py` | M=8 K-chunked LDS experiment: exactness, resources/occupancy, round-robin benchmark vs W4 GEMM/GEMV + f16 baselines |
| `tests/w4a16_smallm_probe.py` | 16×64 / 32×64 / 64×64 small-M GEMM exactness, resources, M sweep and mode/layout comparisons |
| `tests/w4a16_transformer_bench.py` | Real-model Llama-3.2-1B layer-0 projection validation harness (decode M=1–8, prefill 128–8192 incl. 4K/8K, both layouts, calibration/validation, raw-sample profile emission, cumulative layer timing) |
| `kernels/w4a16_eval_ops.hip`, `tests/w4a16_quality_native.py` | Native HIP/Blood (no torch) full-model Llama-3.2-1B quality evaluation: Q8_0-dequant reference vs W4A16 G=32 (WikiText-2 held-out PPL/NLL, KL, top-1/top-5, layer/projection error, greedy sequences, automatic llama.cpp Q8_0 protocol cross-check) |
| `tests/test_quality_report.py` | Pure-Python validation of the W4A16 model-quality report, corpus/model hashes, arithmetic, external llama.cpp cross-check thresholds, no-bloat rule and production isolation |
| `tests/w4a16_quant.py`, `tests/w4a16_quant_opt.py` | W4A16 Quality Optimisation v1 quantisation/calibration library (modes 0/1, logical G 32/64/128, absmax/row-alpha/group-MSE/activation-weighted rules) and 14-config held-out experiment runner |
| `tests/test_quant_opt.py`, `tests/test_quant_opt_report.py` | Pure-Python tests for quantisation primitives, baseline bit-equivalence, storage bpw/metadata math, calibration/test split isolation, and the 14-config optimisation report/doc |
| `tests/w4a16_quant_v2.py`, `tests/w4a16_quant_opt_v2.py` | W4A16 Quality Optimisation v2 algorithms (GPTQ blocked asymmetric G32, AWQ scale search, tail/KL token-weighted Hessian/group MSE) and 6-config held-out evaluator-only sweep |
| `tests/w4a16_v3_freeze.py`, `tests/w4a16_v3_validate.py`, `tests/w4a16_v3_runtime_bench.py` | v3 frozen candidate artifact/manifest generator, independent-corpus validation + greedy sequences, AWQ evaluator fusion bit-exactness/benchmark |
| `kernels/w4a16_awq.hip`, `tools/build_w4a16_awq.ps1`, `tools/w4awq_format.py`, `tools/export_w4a16_awq.py`, `tests/w4a16_v3_plugin_bench.py` | Experimental W4A16+AWQ isolated kernel module, `.w4awq` v1 format/loader/exporter, plugin host/device API validation and projection benchmark |
| `tests/test_w4awq_format.py`, `tests/test_w4a16_awq_dll.py`, `tests/test_w4a16_v3_reports.py` | Format/loader unit tests, AWQ C ABI host/device/flag/fallback tests, v3 freeze/validation/runtime/plugin report tests |
| `tests/w4a16_v4_analysis.py`, `tests/w4a16_v4_calibrate.py`, `tests/w4a16_v4_evaluate.py`, `tests/w4a16_v4_model_path.py`, `tests/test_w4a16_v4_reports.py` | v4 PTB diagnostic, training-only mixed-domain calibration candidates, untouched-corpus evaluation, full `.w4awq` model-path quality/throughput/memory validation and report tests |
| `tests/w4a16_quant_v5.py`, `tests/test_w4a16_v5_report.py` | v5 evaluator-only outlier-aware O/Down experiments E0–E4 (robust AWQ, adaptive clipping, combined reconstruction, outlier protection), cached training activations, held-out validation of the selected candidate and report/doc validation |
| `tests/w4a16_error_capture.py`, `tests/w4a16_error_corpora.py`, `tests/w4a16_error_diagnostic.py`, `tests/w4a16_error_report.py`, `tests/test_w4a16_error_capture.py`, `tests/test_w4a16_error_report.py` | Post-v5 error-propagation diagnostic: diagnostic-only forward capture/parity, D1/D2 corpus manifests (D2 sealed), schema/aggregator/CSV, synthetic fixtures and live report validation |
| `tests/int4_c8_model.py`, `tests/int4_c8_bench.py`, `tests/test_int4_c8_model.py`, `tests/test_int4_c8_report.py`, `kernels/int4_eval_ops.hip` | Production INT4 c8 end-to-end validation/performance benchmark: unchanged production engine, evaluator-only quantise/dequant helpers, correctness/determinism, PPL, prefill/decode timings, kernel TOPS, VRAM/memory and report validation |
| `tests/test_quant_v2.py`, `tests/test_quant_v2_report.py` | Pure-CPU tests for GPTQ/AWQ/tail-aware primitives and v2 report/provenance/tail-metric/gate/doc validation |
| `data/wikitext-2-train/` | WikiText-2 train split calibration slice (first 16,384 tokens, `calibration.llama32.tokens.json`) + provenance README; disjoint from held-out test split |
| `tests/test_registry_profile.py` | Registry C ABI/resources/occupancy/predicate tests + profile schema, registry cross-check, negative validator cases, embedded 489-profile store vs JSON, raw-sample copy and generator freshness |
| `tests/test_planner_dll.py` | Planner C ABI tests: embedded-only policy, experimental ranking, layout/mode/shape decisions, fallback, invalid args, all 489 profiles / 102 groups fast check, production selector unchanged |
| `tests/test_transformer_validation.py` | Pure-Python validation of transformer profile document + calibration/validation reports: provenance, workloads, raw samples, E_prediction, summaries, cumulative layer entries |
| `tests/i4_*.py` | Isolated experiment probes (variants, v2–v7, dispatch threshold, cluster, pk) |
| `docs/SHERLOCK-REPORT.md` | Full performance investigation report (baseline → changes → evidence, §1–§8.10) |
| `docs/DEBATE.md` | Two-subagent debate synthesis and adjudication |
| `docs/W4A16-SPEC.md` | W4A16 (weight-only INT4 × FP16) engineering specification and acceptance criteria |
| `docs/KERNEL-REGISTRY.md` | Capability record schema, C ABI, constants, occupancy convention, capability predicate and 20-entry registry table |
| `docs/PERFORMANCE-PROFILE.md`, `docs/performance-profile.schema.json`, `docs/performance-profile.example.json` | Measured performance-profile format v1, JSON Schema, validation/lifecycle rules, embedded store C ABI and 3-measurement seed example |
| `docs/SCMU-PLANNER.md` | W4A16 planner C ABI, policies, selection rules, measured-result table, production-unchanged status and limits |
| `docs/W4A16-TRANSFORMER-VALIDATION.md` | Formal real-model transformer projection validation report: methodology, cold/calibration, planner accuracy, winners, cumulative layer latency, verdict and promotion assessment |
| `docs/LLAMA-CPP-VRAM-BENCH.md` | Full-model llama.cpp ROCm VRAM-resident reference baseline (4K/8K prefill+decode, VRAM) — separate from Blood projection results |
| `docs/W4A16-MODEL-QUALITY.md`, `docs/w4a16-quality-native-report.json`, `docs/w4a16-quality-native-output.txt` | W4A16 model-quality evaluation: methodology, held-out PPL/KL/top-k/layer-wise/sequence results, llama.cpp Q8_0 cross-check, verdict and no-bloat production rule |
| `docs/W4A16-QUANT-OPT.md`, `docs/w4a16-quant-opt-v1-report.json`, `docs/w4a16-quant-opt-v1-output.txt` | W4A16 Quality Optimisation v1: calibration/eval split, format/storage definitions, 14-config held-out results, per-projection/layer analysis, gate verdict and v2 directions |
| `docs/W4A16-QUANT-OPT-V2.md`, `docs/w4a16-quant-opt-v2-report.json`, `docs/w4a16-quant-opt-v2-output.txt` | W4A16 Quality Optimisation v2: GPTQ/AWQ/tail-KL methods, 6-config control matrix, held-out and calibration-split quality, tail/logit metrics, performance/storage, lenient-pass/strict-fail verdict and v3 directions |
| `docs/W4A16-QUANT-OPT-V3.md`, `docs/w4a16-v3-*.json`, `data/validation/` | W4A16 v3: frozen candidate manifest, independent WikiText-2 validation + PTB test results, AWQ fusion, experimental `.w4awq` format/plugin APIs and benchmarks; partial independent confirmation, promotion blocked |
| `docs/W4A16-QUANT-OPT-V4.md`, `docs/w4a16-v4-*.json`, `data/v4-validation/`, `data/calibration/v4/` | W4A16 v4: PTB domain-shift analysis, training-only domain-diverse calibration candidates, new untouched corpora evaluation, full `.w4awq` model-path validation; no candidate passes cross-domain gate, promotion blocked |
| `docs/W4A16-QUANT-OPT-V5.md`, `docs/w4a16-v5-experiment-report.json`, `docs/w4a16-v5-experiment-output.txt` | W4A16 v5: O/Down outlier-aware experiments E0–E4 (robust AWQ, adaptive clipping, combined reconstruction, outlier protection), calibration metrics, screening and independent validation of E2; control retained, optimisation cycle stopped |
| `docs/W4A16-ERROR-PROPAGATION-INVESTIGATION.md`, `docs/w4a16-error-propagation-*.json/.csv/.log`, `docs/w4a16-error-propagation.schema.json`, `docs/w4a16-v1-v5-evidence-matrix.md`, `docs/w4a16-hypothesis-feasibility.md`, `data/error-propagation/` | Post-v5 W4A16 error-propagation diagnostic on D1 (TinyStoriesV2) with all-layer/projection/residual capture, parity, frequency analysis and sealed D2 (Dolly 15k); distributed accumulation across layers, no localized low-cost remedy, W4A16 research frozen |
| `docs/W4A16-RESEARCH-FREEZE.md`, `docs/W4A16-FUTURE-QUANTISATION-RESEARCH.md` | W4A16 research freeze/no-promotion decision with preserved hashes and reopen conditions; research-only future quantisation directions (no implementation) |
| `docs/PRODUCTION-INT4-C8-BENCHMARK.md`, `docs/production-int4-c8-report.json`, `docs/production-int4-c8-report.schema.json`, `docs/production-int4-c8-output.txt` | Production INT4 c8 end-to-end model validation/performance baseline (protocol v1): numerical correctness, PPL baseline, prefill/decode timings, kernel c8 TOPS, VRAM/memory; production unchanged, no quality promotion |
| `rdna2-llm-kernels/`, `docs/RDNA2-LLM-KERNEL-PACK-PLAN.md` | Standalone RDNA2 LLM kernel pack (Phase 0 complete): C ABI v1, capability/format registry catalogue, CMake/Ninja build without Blood, C/C++ consumers, gfx1031 device query/vector-add smoke, source audit/reuse map, optimal operator paths/extensions evaluation and task ledger; optional Blood reference adapter |
| `data/wikitext-2/` | Held-out WikiText-2 test split (`test.txt`, SHA-256 `d790b833…`) + provenance/README; tokenized cache is git-ignored and reproducible |
| `docs/i4-*.txt`, `docs/scmu-experiment-output.txt`, `docs/test-dll-output.txt` | Raw measured logs referenced above |
| `build/` | Generated DLL, header, import lib, hsaco, assembly (git-ignored; rebuilt by `tools/*.ps1`) |

### Documentation and raw logs

- [`docs/SHERLOCK-REPORT.md`](docs/SHERLOCK-REPORT.md) — full bottleneck analysis, root causes, instrumentation traps, vendor comparison, SCMU experiments (§8.1–8.10).
- [`docs/W4A16-SPEC.md`](docs/W4A16-SPEC.md) — engineering specification for the weight-only INT4 × FP16 path (data layout, kernel architecture, RDNA2 instruction mapping, numerics, benchmark shapes, acceptance criteria).
- [`docs/i4-canonical-bench-output.txt`](docs/i4-canonical-bench-output.txt) — canonical INT4 scores.
- [`docs/test-dll-output.txt`](docs/test-dll-output.txt) — full DLL correctness + multi-precision benchmark suite.
- [`docs/scmu-experiment-output.txt`](docs/scmu-experiment-output.txt) — accumulator-group experiment.
- [`docs/i4-experiments-output.txt`](docs/i4-experiments-output.txt) — isolated variant table (A/B/C/E/8×8/wave64).
- [`docs/i4-v2-experiments-output.txt`](docs/i4-v2-experiments-output.txt), [`docs/i4-cluster-probe-output.txt`](docs/i4-cluster-probe-output.txt), [`docs/i4-pk-probe-output.txt`](docs/i4-pk-probe-output.txt) — v2 follow-ups, cluster and bank-model probes.
- [`docs/i4-v3-probe-output.txt`](docs/i4-v3-probe-output.txt), [`docs/i4-v3-probe2-output.txt`](docs/i4-v3-probe2-output.txt), [`docs/i4-dispatch-probe-output.txt`](docs/i4-dispatch-probe-output.txt), [`docs/i4-small-dispatch-probe-output.txt`](docs/i4-small-dispatch-probe-output.txt) — SCMU v3, cache hints, swizzle and dispatch threshold.
- [`docs/i4-v4-probe-output.txt`](docs/i4-v4-probe-output.txt), [`docs/i4-v5-splitk-probe-output.txt`](docs/i4-v5-splitk-probe-output.txt), [`docs/i4-v5-splitk-sweep-output.txt`](docs/i4-v5-splitk-sweep-output.txt), [`docs/i4-v6-supercluster-probe-output.txt`](docs/i4-v6-supercluster-probe-output.txt), [`docs/i4-v7-streamk-probe-output.txt`](docs/i4-v7-streamk-probe-output.txt) — v4–v7 experiment logs.
- [`docs/w4a16-probe-output.txt`](docs/w4a16-probe-output.txt) — W4A16 Phase 1 exactness and benchmark log.
- [`docs/w4a16-gemv-probe-output.txt`](docs/w4a16-gemv-probe-output.txt) — W4A16 Phase 3 decode/batched GEMV exactness and benchmark log.
- [`docs/test-w4a16-dll-output.txt`](docs/test-w4a16-dll-output.txt) — W4A16 C ABI integration test log.
- [`docs/w4a16-chunk-probe-output.txt`](docs/w4a16-chunk-probe-output.txt) — M=8 K-chunked activation-staging exactness and benchmark log.
- [`docs/w4a16-smallm-probe-output.txt`](docs/w4a16-smallm-probe-output.txt) — small-M GEMM (16×64/32×64/64×64) exactness and benchmark log.
- [`docs/registry-profile-test-output.txt`](docs/registry-profile-test-output.txt) — kernel registry C ABI, resources-vs-asm, capability predicate, profile validator and embedded 66-profile store test log.
- [`profiles/gfx1031-w4a16.json`](profiles/gfx1031-w4a16.json) — canonical synthetic-probe W4A16 profile dataset (66 records; schema v1).
- [`profiles/gfx1031-w4a16-transformer.json`](profiles/gfx1031-w4a16-transformer.json) — harness-emitted real Llama-3.2-1B transformer calibration profiles (423 records; schema v1, raw samples).
- [`docs/w4a16-transformer-bench-output.txt`](docs/w4a16-transformer-bench-output.txt), [`docs/w4a16-transformer-calibration-report.json`](docs/w4a16-transformer-calibration-report.json), [`docs/w4a16-transformer-validation-report.json`](docs/w4a16-transformer-validation-report.json) — transformer validation raw log and machine-readable reports.
- [`docs/planner-test-output.txt`](docs/planner-test-output.txt) — W4A16 planner C ABI test log (policies, decisions, all 489 profiles / 102 groups, production selector unchanged).
- [`docs/registry-profile-test-output.txt`](docs/registry-profile-test-output.txt) — registry + profile-format + 489-record store test log; [`docs/transformer-validation-test-output.txt`](docs/transformer-validation-test-output.txt) — transformer report/profile arithmetic test log.
- [`docs/LLAMA-CPP-VRAM-BENCH.md`](docs/LLAMA-CPP-VRAM-BENCH.md), [`docs/llama-cpp-vram-prefill.json`](docs/llama-cpp-vram-prefill.json), [`docs/llama-cpp-vram-decode.json`](docs/llama-cpp-vram-decode.json) — full-model llama.cpp reference baseline (not Blood).
- [`docs/SCMU-REVISED-ARCHITECTURE.md`](docs/SCMU-REVISED-ARCHITECTURE.md) — revised SCMU architecture review and W4A16 roadmap (layout as a first-class planning dimension).
