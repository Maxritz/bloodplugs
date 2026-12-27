# bloodplugs — RDNA2 (gfx1031) software matrix unit, built in Blood

A **Blood** cdylib plugin (`bloodplugs.dll` + `bloodplugs.h`) that turns the AMD
RDNA2 VALU dot-product family into a matrix engine for any LLM / native engine
to call over a plain C ABI. Target: RX 6700 XT / Navi 22 (`gfx1031`, 40 CUs,
96 MiB Infinity Cache, 192-bit GDDR6).

RDNA2 has **no WMMA/MFMA matrix cores**. The matrix engine is the VOP3P dot
family, issued at full VALU rate (1 instr/clk/SIMD32, 80 SIMD32 = 2560 lanes):

| Instruction | Builtin | MACs / lane / instr | Accumulator | Kernel |
|---|---|---:|---|---|
| `v_dot2_f32_f16` | `__builtin_amdgcn_fdot2` | 2 (fp16) | f32 | `gemm_nt_f16_kernel` |
| `v_dot2_i32_i16` | `__builtin_amdgcn_sdot2` | 2 (i16) | i32, exact | `gemm_nt_i16_kernel` |
| `v_dot4_i32_i8`  | `__builtin_amdgcn_sdot4` | 4 (i8)  | i32, exact | `gemm_nt_i8_kernel` |
| `v_dot8_i32_i4`  | `__builtin_amdgcn_sdot8` | 8 (i4)  | i32, exact | `gemm_nt_i4_kernel` |

("dp4a"/"sdot4" are NVIDIA / CDNA spellings; on gfx1031 the exact names above
are what the disassembly shows. `sdot4` = signed `v_dot4_i32_i8`.)

## Layout & API

All GEMMs are **NT**: `C[m,n] = A[m,k] @ B[n,k]^T`, row-major.
Outputs are 4 bytes/element (`f32` for F16, `i32` for the integer modes).
I4 operands are packed signed nibbles in `[-8,7]`, low nibble = even k, `k % 8 == 0`.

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

`*_ex` variants take an explicit swizzle `group_m` (0 = auto). Return `0` = OK,
negative = plugin error (`-1` args, `-2` length, `-3` OOM, `-4` copy, `-5` load,
`-6` launch, `-7` sync) or a negative bridge/HIP code. `bloodplugs_last_error(out)`
copies the HIP/bridge message; `bloodplugs_last_kernel_ms()` returns the last
kernel duration measured by HIP events after a sync.

### Device-resident API (no per-call copies)

`bloodplugs_dev_alloc(bytes) -> u64`, `bloodplugs_dev_free(ptr)`,
`bloodplugs_dev_write(dst, src, len)`, `bloodplugs_dev_read(dst, len, src)`,
`bloodplugs_dev_gemm_{f16,i16,i8,i4}(a, b, c, m, n, k)` (+ `_ex` with swizzle),
`bloodplugs_sync()`, `bloodplugs_set_swizzle(group_m)`.

### SCMU: Software Cooperative Matrix Unit (`src/scmu.blood`)

A stateful matrix-unit facade that behaves like a cooperative matrix engine:

```c
typedef struct bloodplugs_MatrixUnit {
    uint32_t mode;   // 0=I4 1=I8 2=I16 3=F16
    uint32_t flags;
    uint64_t m, n, k;
    uint64_t a_ptr, b_ptr, c_ptr;   // device fragments owned by the unit
    uint64_t group_m;               // Infinity-Cache tile swizzle width
} bloodplugs_MatrixUnit;

bloodplugs_matrix_unit_init(&u, mode, m, n, k);     // allocates fragments
bloodplugs_matrix_unit_load_a(&u, a_bytes, nbytes); // host -> device A
bloodplugs_matrix_unit_load_b(&u, b_bytes, nbytes); // host -> device B
bloodplugs_matrix_unit_multiply_accumulate(&u);     // cooperative dot engine over K
bloodplugs_matrix_unit_commit(&u, c_bytes, nbytes); // sync + device -> host C
bloodplugs_matrix_unit_set_swizzle(&u, group_m);
bloodplugs_matrix_unit_destroy(&u);
```

Fragment layout: f16/i16/i8 and the INT4 fallback use a 64×64 output tile,
4 wave32 per block, 2×2 waves of 32×32, each lane 4 rows × 8 cols = 32
accumulators, K stage 64 bytes per row, double-buffered LDS. The INT4 fast
path (`gemm_nt_i4_c8_kernel`) uses an 8-wave 128×128 cluster (2×4 waves, 256
threads, 8×8 lane = 64 accumulators/lane, 33,792 B LDS, 141 VGPR → 3 blocks/WGP
= 6 waves/SIMD). `choose_schedule(m,n,k)` in Blood hints GEMV (m ≤ 8,
memory-bound) vs GEMM vs batched GEMM.

## Flowcharts

### Data path and plugin stack

```mermaid
flowchart TB
    subgraph Caller["LLM engine / C caller"]
        E["C ABI call: gemm_* / dev_* / matrix_unit_*"]
    end
    subgraph DLL["bloodplugs.dll (Blood cdylib)"]
        ABI["src/lib.blood: validation, byte sizes, grid, swizzle"]
        SCMU["src/scmu.blood: MatrixUnit (mode, fragments, commit)"]
        BLOB["src/kernel_blob.blood: embedded gfx1031 hsaco"]
        BRIDGE["src/hip_bridge.c: LoadLibrary(HIP_PATH\\bin\\amdhip64_7.dll)"]
    end
    subgraph GPU["RX 6700 XT (gfx1031)"]
        MOD["hipModuleLoadData: 12 kernels"]
        VALU["80 SIMD32 VALU: v_dot2_f32_f16 / v_dot2_i32_i16 / v_dot4_i32_i8 / v_dot8_i32_i4"]
        LDS["LDS 2 x [kp][row] stride 68 dwords (64 KiB/workgroup cap)"]
        IC["96 MiB Infinity Cache (swizzled 64x64 tile order)"]
        VRAM["VRAM: A/B/C device buffers + activity"]
    end
    E --> ABI --> SCMU
    ABI --> BRIDGE
    SCMU --> BRIDGE
    BRIDGE --> MOD --> VALU
    VRAM -->|global_load_dwordx4 stage k+1| LDS
    LDS -->|3x ds_read_b128 per kp| VALU
    VALU -->|4x8 accumulators/lane| VRAM
    IC -. serves tiled A/B strips .- LDS
```

### Per-block software pipeline (double buffered, one barrier per K stage)

```mermaid
flowchart LR
    S0["prologue: load stage 0 -> VGPRs -> LDS buf 0; barrier"]
    L["issue global loads of stage ks+1 into VGPRs (dwordx4)"]
    D["compute stage ks: 8 or 16 kp x 32 dots, 3x ds_read_b128 per kp"]
    W["write staged VGPRs -> LDS buf (ks+1)&1 (ds_write2)"]
    B["s_barrier (1 per stage)"]
    N{"ks+1 < stages?"}
    S0 --> L --> D --> W --> B --> N
    N -->|yes| L
    N -->|no| EP["epilogue: compute last stage; store 4x8 outputs"]
```

## RDNA2 unit coverage — what is actually used, and the "3D units" question

| RDNA2 unit (gfx1031) | Used? | How / why not |
|---|---|---|
| 80 SIMD32 VALU (40 CU) | **Yes** | Every block is 4 wave32 on the same SIMD32s that run pixel/vertex/compute shaders. 1 issue/clk/SIMD; no VOPD (that is RDNA3). |
| VOP3P dot family | **Yes, all four** | `v_dot2_f32_f16`, `v_dot2_i32_i16`, `v_dot4_i32_i8`, `v_dot8_i32_i4` — 2/2/4/8 MACs per lane per instruction, full-rate. |
| Packed FP16 (`v_pk_fma_f16`) | No (not needed) | Shares VALU with dot2 and issues slower (0.767 vs 0.860 instr/clk/SIMD); `v_dot2_f32_f16` accumulates in f32 and is the better inner loop. |
| Scalar unit | **Yes (automatic)** | Wave-uniform tile coords, loop counters and base addresses compile to `s_*`/SGPR ops, running beside VALU issue. |
| LDS (128 KiB/WGP, 64 banks, 64 KiB/workgroup cap) | **Yes** | f16/i8/i16: 17,408 B (strides 68/68); INT4 pair: 25,600 B (68/132) or 33,792 B (132/132, c8 cluster). 64-bank model: `ds_read_b128`/`ds_write2_b32` conflict-free at 68/132 (mod-32 model refuted: the `pk` plane-permutation was neutral). |
| Registers / occupancy | **Used, measured** | Wave32 VGPR allocates in 16-reg granules: 117→128 (7 waves/SIMD), 179→192 (5), 141/144 (c8: 7 waves capacity → 3 blocks/WGP = 6 waves/SIMD). 168 VGPR (→176) drops the 8-wave cluster to 2 blocks = 4 waves/SIMD and was measured ~8% slower. |
| Infinity Cache 96 MiB | **Yes (tile swizzle)** | `group_m=4` column-group rasterisation; f16 4096³ working set 128 MiB exceeds IC (14.5 → 9.1 TFLOPS cliff vs 3072³). i4 4096³ workspace is 80 MiB (fits). Explicit DLC/SLC store hints (L2 bypass / Hit-No-Allocate) were measured **slower** (e.g. 62.7 vs 80.3 TOPS at 3072³) and rejected. |
| L2 / DRAM | Yes | 128 B fetch granularity; rows are loaded as `dwordx4` (16 B/lane, 64–128 B per row chunk). |
| "3D units": shader cores via graphics API | Same hardware | Vulkan/D3D12 compute shaders execute on the exact same 80 SIMD32s and would at best reach `v_dot4_i32_i8` via SPIR-V integer-dot; HIP builtins expose the full dot family (including `fdot2`/`sdot8`) that SPIR-V/HLSL do not. No extra throughput exists there. |
| TMUs (160), ROPs (64), ray accelerators (40) | **No — cannot GEMM** | TMUs do texture filtering/format conversion (8-bit filter precision), ROPs do fixed-function blend/export, ray accelerators do BVH traversal. None are programmable MAC arrays; using them adds issue slots and shares the same memory system. |
| Wave64 (`-mwavefrontsize64`) | No | Measured 0.77× control (41.1 vs 53.3 TOPS at 4096³): wave64 is issued as two wave32 passes on gfx10, doubling control/register footprint with no extra throughput. |
| Split-K / stream-K | Next | For M=128–512 wide-N prefill the c8 grid has only 32–128 blocks; split-K=2..4 + combine kernel is the planned fix (workspace fits IC). |

## Measured on RX 6700 XT (gfx1031, 40 CUs, 2424 MHz)

Peaks at 2424 MHz: dot2 (f16/i16) = 24.8 TFLOPS, dot4 (i8) = 49.6 TOPS,
dot8 (i4) = 99.3 TOPS. Kernel time = HIP events (`bloodplugs_last_kernel_ms`),
min of 15 runs after warmup, device-resident API (no copies in the loop).
Full log: `docs/test-dll-output.txt`.

| Shape | f16 (dot2) | i16 (dot2) | i8 (dot4) | i4 (dot8, SCMU v3) |
|---|---:|---:|---:|---:|
| 1024³ | 9.89 TF (39.8%) | 9.11 TF (36.7%) | 15.60 TO (31.4%) | **39.84 TO (40.1%)** |
| 2048³ | 13.75 TF (55.4%) | 14.44 TF (58.2%) | 26.91 TO (54.2%) | **70.56 TO (71.1%)** |
| 3072³ | 14.46 TF (58.2%) | — | 28.90 TO (58.2%) | **80.89 TO (81.5%)** |
| 4096³ | 9.14 TF (36.8%) | 8.93 TF (36.0%) | 23.11 TO (46.6%) | **80.96 TO (81.5%)** |
| 128×4096×4096 | 11.67 TF (47.0%) | 11.29 TF (45.5%) | 19.46 TO (39.2%) | **50.00 TO (50.4%)** |

(f16/i16/i8 are from the current `docs/test-dll-output.txt` run. The i4 column
is the latest canonical record in `docs/i4-canonical-bench-output.txt`: 5
repeats × 15 launches, median of repeat minima (a best-case measurement, not
sustained throughput); within-session ranges 1024³ 34.8–47.3, 2048³ 70.0–71.3,
3072³ 80.2–82.5, 4096³ 80.4–82.0, 128×4096² 43.7–85.0 TOPS. The previous
session of the same test read 38.09 / 74.05 / 83.40 / 80.27 / 45.74 TOPS —
3–8% session variance (3072³ 80.9–83.4 across sessions). `docs/test-dll-output.txt`
is a separate suite run (i4 32.52 / 69.85 / 82.83 / 72.30 / 42.69) and the host's
clocks also drift across sustained runs (f16 4096³ read 14.76 TF in one run and
9.14 TF here). Compare variants within one harness/run; the canonical log now
raises AssertionError on any INT4 mismatch. The i4 column routes through
`gemm_nt_i4_c8_kernel`.)

Correctness: f16 max rel ≤ 1.1e-6 vs float32 numpy; i16/i8/i4 are **bit-exact**
vs int64 numpy on all tested shapes including odd/tail dimensions
(65×33×17, 65×33×40). `blood test` runs 8/8 native tests including GPU ones.

### SCMU first experiment: one vs multiple accumulator groups (INT4)

Same 64×64 tile, same 64-byte K stage, same double-buffered LDS:

| Kernel | threads | VGPR | LDS B | waves/block | occupancy waves/SIMD | accumulators/lane | 1024³ | 2048³ | 3072³ | 4096³ |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `gemm_nt_i4_kernel` (4 groups, BK=128) | 128 | 117 | 17408 | 4 | 7 (43.8%) | 4×8 = 32 | 30.90 TO | 49.93 TO | 56.26 TO | 54.52 TO |
| `gemm_nt_i4_coop1_kernel` (1 group, BK=64) | 512 | 86 | 8704 | 16 | 11 (68.8%) | 1×8 = 8 | 10.17 TO | 14.49 TO | 16.27 TO | 17.28 TO |

The single-accumulator-group variant has *higher* occupancy but is **~3.1× slower**
at 4096³: 4× more LDS instructions per dot (3 LDS instr per 8 dots vs 3 per 32)
and 4× fewer independent accumulators per lane. Multiple accumulator groups per
lane win — the baseline is already the right cooperative structure. (Control also
benefits from the larger BK=128 stage; coop1 is kept at its original 64-element stage.)
Log: `docs/scmu-experiment-output.txt`.

### Before / after (sherlock-it, verified)

| Kernel | v1 baseline (single buffer, BK=32, ds_read2) | final | change |
|---|---:|---:|---:|
| f16 4096³ | 11.66 TF | 14.76 TF | **+26.6%** |
| f16 2048³ | 11.05 TF | 13.75 TF | **+24.4%** |
| i8 4096³ | 23.23 TO | 28.72 TO | **+23.6%** |
| i8 2048³ | 16.39 TO | 25.48 TO | **+55.5%** |
| i8 1024³ | 8.06 TO | 15.93 TO | **+97.6%** |
| i4 4096³ | 41.40 TO (BK=64) | 57.95 TO (BK=128) | **+40.0%** |
| i4 2048³ | 26.41 TO (BK=64) | 48.50 TO (BK=128) | **+83.6%** |

See `docs/SHERLOCK-REPORT.md` for the full bottleneck analysis, root causes
(including a measured i8 regression from BK=32 double buffering), instrumentation
trap (HIP event elapsed goes negative when a D2H memcpy is queued between
`hipEventRecord(stop)` and `hipEventSynchronize` on this driver — fixed by
syncing before the copy), and next actions. `docs/DEBATE.md` has the two-subagent
debate synthesis.

### Decode GEMV path (auto for small M)

Added wave-per-row GEMV kernels (`gemv_nt_{f16,i16,i8,i4}_kernel`) with MT in
{1,2,4,8} (padded M), activation X staged in dynamic LDS, uint4 weight loads
(512 B per wave load), `__shfl_xor` reduction. `bloodplugs_gemm_*` /
`bloodplugs_dev_gemm_*` auto-dispatch: f16/i16 GEMV for M<=4, i8/i4 GEMV for
M<=8 (measured), override with `bloodplugs_set_gemv_max(0..8)` (0 = off).

Burst-timing (wall, launch overhead amortized), N=K=4096/5120, weights fit 96 MiB IC:

| weights | M | GEMM forced | GEMV | GEMV effective GB/s |
|---|---:|---:|---:|---:|
| f16 4096² (32 MiB) | 1 | 284.9 us | 82.0 us | 409 GB/s |
| f16 5120² (50 MiB) | 1 | 319.4 us | 113.6 us | 461 GB/s |
| i8 4096² (16 MiB) | 1 | 189.3 us | 72.1 us | 233 GB/s |
| i8 5120² (25 MiB) | 1 | 180.3 us | 77.2 us | 340 GB/s |
| i4 4096² (8 MiB) | 1 | 106.2 us | 50.8 us | 165 GB/s |
| i4 5120² (12 MiB) | 1 | 121.8 us | 55.2 us | 238 GB/s |

Calibration vs the Navi-21 anchors (scaled to RX 6700 XT 384 GB/s DRAM):
f16 GEMV 392-461 GB/s (73-76% measured; weights fit IC so bursts can exceed
384 GB/s), vs rocBLAS fp16 GEMV 443.9 GB/s (87.7% on a 512 GB/s card).
Open issue: on this host any working set > 96 MiB collapses to ~20-25 GB/s
even in torch (D2D copy 19 GB/s, sum 25 GB/s, torch GEMV 128 MiB 12.7 GB/s;
ours 24 GB/s), so DRAM-resident streaming could not be validated here.

### INT4 isolated variant experiments (control = shipping kernel)

`tests/i4_experiments.py` (median of 7 bursts x 8 launches, exact i32 PASS):

| variant | VGPR | LDS B | waves/SIMD | 1024³ | 2048³ | 3072³ | 4096³ | 128×4096×4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control `gemm_nt_i4_kernel` (4×8, 2×2, s68) | 117 | 17408 | 7 | 23.75 | 47.38 | 55.20 | 53.32 | 28.93 |
| `i4v_stride64` (A: 16 KiB LDS) | 117 | 16384 | 8 | 23.58 | 45.72 | 50.32 | 48.73 | 28.06 |
| `i4v_8x4` (B: 8×4 lane) | 117 | 17408 | 7 | **32.39** | 53.02 | 55.72 | 53.75 | 29.76 |
| `i4v_4x1` (C: tile 128×32) | 125 | 21504 | 6 | 22.71 | 39.80 | 47.16 | 46.72 | **30.66** |
| `i4v_1x4` (C: tile 32×128) | 131 | 21504 | 6 | 27.16 | 39.30 | 52.98 | 48.35 | 21.95 |
| `i4v_8x8` (64 acc, tile 64×128) | 179 | 25600 | 5 | 29.33 | **53.33** | **68.53** | **60.96** | 29.11 |
| `gemm_nt_i4_w64` (E: wave64) | 117 | 17408 | 7 | 24.23 | 37.80 | 40.55 | 41.14 | 27.94 |

(TOPS, median; `docs/i4-experiments-output.txt` has variability %. Control is
~53 TOPS median here vs 57.95 event-min in the table above - timing method
difference; compare within the harness.) Findings: occupancy is NOT the lever
(stride64 +14% occupancy is slower); arithmetic density/ILP is: 8×8 (0.0625
LDS instr/dot vs 0.094, 64 accumulators) wins large shapes (up to 68.5 TOPS =
69% of peak at 3072³); 8×4 wins small shapes (1.36x at 1024³); wave64 loses
(0.77x at 4096³); 4×1 helps only M=128 shapes.

### SCMU v3 INT4 fast 8-wave cluster kernel (landed)

Four parallel analysis agents (ISA/issue-slot, LDS-bank/routing, tile/occupancy,
alternative-paths/compiler) decomposed the 8×8 kernel from `build/*.s` and the
local RDNA2 ISA. Key finding: the hot aligned K-stage of the old 8×8 kernel is
**1,297 instructions per 1,024 SDOT8 (78.95% dot slots)**; the loss is static
non-dot issue slots (111-instruction staging load block, 686-instruction scalar
epilogue, waits, tail), not LDS bank conflicts, not latency hiding. RDNA2 has
one issue slot per SIMD32, no dual issue, DPP is incompatible with V_DOT8.

Implemented in the plugin blob (kernel id 11, `gemm_nt_i4_c8_kernel`): 8-wave
128×128 cluster (2×4 waves, 256 threads, 8×8 lane = 64 acc), unguarded full-tile
staging loads, outer stage loop unrolled by 2, full-KP unroll 4, 16-byte vector
epilogue, **141 VGPR → 144 alloc → 3 blocks/WGP = 6 waves/SIMD**, 33,792 B LDS,
0 spills. Dispatch: GEMV for M≤8; c8 when M,N≥128, **c8 block count ≥ 32**
(ceil(m/128)*ceil(n/128)), K≥128, K%128==0 and 16-byte aligned (C alignment only
when N%4==0); old 8×8/8×4/control remain fallbacks. The 32-block gate came from
the 11-round small-shape probe (`docs/i4-small-dispatch-probe-output.txt`); it is
a conservative crossover rather than an absolute boundary: 8×4 wins most points
below 32 blocks (128³ 0.326 vs 0.295 TOPS; 384³ 6.86 vs 6.17; 128×1024² 13.34
vs 10.51; 640³ 19.90 vs 19.32), with measured exceptions at 512³ (c8 12.405 vs
8×4 11.624) and 256×1024² (c8 20.883 vs 19.645); c8 wins from ~32 blocks (768³
29.34 vs 25.95; 1024³ 42.44 vs 38.23; 256×2048² 39.84 vs 36.56). `tests/test_dll.py`
now runs six ragged plugin-level cases: 130×130×384, 129×257×512, 131×129×256
(fallback) and 130×2048×384, 129×2065×512, 131×2051×256 (c8 path). Build also passes
`-mllvm -amdgpu-skip-cache-invalidations` (removes dead `buffer_gl0_inv` after
barriers; measured neutral within noise).

Round-robin HIP-event medians (9 bursts, `docs/i4-v3-probe-output.txt`,
`docs/i4-v3-probe2-output.txt`, `docs/i4-dispatch-probe-output.txt`):

| Shape | old 8×8 base | old 8×4 | c8 (fixed) | best speed-up |
|---|---:|---:|---:|---:|
| 1024³ | 33–34 TO | 38–39 TO | **45.3–45.8 TO** | 1.33× base |
| 2048³ | 55–56 TO | 52 TO | **70.2–71.7 TO** | 1.27× base |
| 3072³ | 71–73 TO | 56 TO | **80.3–82.0 TO** | 1.13× base |
| 4096³ | 64–67 TO | 55 TO | **74.1–75.8 TO** | 1.14× base |
| 128×4096×4096 | 30–31 TO | 33–37 TO | **43.2–46.4 TO** | 1.43× base |
| 512×4096×4096 | 43–46 TO | 48 TO | **62.4–68.1 TO** | 1.35× base |
| 128×4096×11008 | 54.1 TO | 49.8 TO | **58.3 TO** | 1.08× |

Canonical record (`docs/i4-canonical-bench-output.txt`, 5×15 runs, median of
repeat minima, best-case not sustained): 3072³ **80.89 TOPS (81.5% of the 99.3
TOPS peak)**, 4096³ 80.96 (81.5%), 2048³ 70.56 (71.1%), 1024³ 39.84 (40.1%),
128×4096² 50.00 (50.4%). The previous session of the same test gave 83.40 /
80.27 / 74.05 / 38.09 / 45.74 — 3–8% session variance; 3072³ stays 80.9–83.4
across sessions. `docs/test-dll-output.txt` is a separate suite run (32.52 /
69.85 / 82.83 / 72.30 / 42.69). The old control kernel is preserved and still
governs `tests/i4_experiments.py`.

Rejected after measurement: kp-plane permutation `pk` (neutral → 64-bank model
confirmed), DLC/SLC-DLC cache-bypass stores (slower), outer2 8×8 64×128 with
`launch_bounds(128,5)` (76.8 at 3072³ but loses at 2048/512×4096), cluster8
unroll8 (168 VGPR → 4 waves/SIMD, −8%), 4×16/16×4 lane shapes, BK256, wave64.

8×16 128-acc tile (v4, isolated): 128×128 tile, 2×2 waves, 128 threads,
196–233 VGPR/0 spills, exact PASS; stride-128 conflict-free remap (32,768 B LDS,
4 blocks/WGP) 0.73–0.92× c8, stride-132 standard staging (33,792 B, 3 blocks/WGP)
0.88–0.94× c8 (best s132_u2: 2048³ 63.7 vs 70.2, 3072³ 71.1 vs 81.9, 4096³
64.7 vs 69.5). The 128-acc operand-density gain (6 ds_read/128 SDOT8) does not
compensate for dropping from 6 to 3–4 waves/SIMD; rejected, c8 stays frozen.
Logs: `docs/i4-v4-probe-output.txt`, `docs/i4-small-dispatch-probe-output.txt`.

Split-K prototype (v5, isolated: `kernels/i4_v5.hip`, `tests/i4_v5_splitk_probe.py`):
K-slice c8 (`blockIdx.z` split, separate K offset, full row stride) with the SSA
machine scheduler (140 VGPR, 33,792 B LDS, 3 blocks/WGP; splits=1 matches c8
within 2%) plus an int4 combine kernel. Corrected slot math: `128×4096×11008`
is M=128, N=4096, K=11008 → **1×32 = 32 c8 output blocks** (86 is the number of
K stages, not blocks; the 86-block case is `M=128, N=11008, K=4096`). 60 resident
c8 blocks. Exact PASS for splits 2/3/5 including ragged `130×257×384`. Measured
(`docs/i4-v5-splitk-probe-output.txt`, `docs/i4-v5-splitk-sweep-output.txt`):
combine costs 15–23 µs. Split-2 loses on several shapes (`128×4096×4096` 36.4
vs 47.1; `256×4096×4096` 46.6 vs 49.2) but wins on wide-N/long-K shapes
(`128×11008×4096`: 49.3 vs 44.6 in the first probe, 46.5 vs 39.1 in the sweep;
`256×4096×11008`: 69.0 vs 65.6 and 68.9 vs 65.1). Split-3 has the most
consistent gains (+7–8% on `128×4096×11008` 62.6 vs 58.2, +7–9% on
`256×4096×11008` 71.1 vs 65.6, +13% on `128×11008×4096` 50.2 vs 44.6); split-5
is more sensitive to combine overhead and scheduling rounds. The
`512×4096×4096` sweep row is unstable (c8 36.85 TOPS vs 65.95 in the first
probe) and is not used for dispatch decisions. Host launch rejects
`splits < 1` or `splits > K/128` (unwritten partial guard). Not integrated; c8
stays frozen as the production path; next architecture project is stream-K.

Hierarchical supercluster experiment (v6, isolated: `kernels/i4_v6.hip`,
`tests/i4_v6_supercluster_probe.py`): on RDNA2 there is no cross-WGP LDS,
cluster barrier or WGP pinning, so a supercluster is a scheduling group of
consecutive c8 workgroups assigned a CM×CN block of adjacent output tiles
(sharing A or B through L1/L2/Infinity Cache). `gemm_nt_i4_sc_kernel` has the
same c8 core (148 VGPR with the SSA scheduler, 33,792 B LDS, 0 spills, 3
blocks/WGP = 6 waves/SIMD; CM=CN=1/gm=4 reproduces the frozen c8 tile order).
All 16 exactness checks PASS across cluster geometries including ragged M/N
(dummy cluster slots return early). Measured (9-burst round-robin, gm=4): **no
cluster mode beats frozen c8** — `sc 1x1` matches c8 within ±1.5% (3072³ 79.36
vs 79.61, 4096³ 77.05 vs 77.03, 512×4096² 62.56 vs 63.65), N-pair `1x2`, M-pair
`2x1`, `2x2`, `1x4`, `2x4`, `4x2` are 0.92–0.99× on squares (max 1.01× at
256×4096², within noise), and M-clusters lose on 128×4096² (0.65–0.82×) because
`tiles_m=1` fills half the grid with dummy slots. Conclusion: pairing pods via
tile-order coordination adds no measured throughput over the existing `group_m`
swizzle; c8 stays the production engine. Log:
`docs/i4-v6-supercluster-probe-output.txt`.

Persistent Stream-K experiment (v7, isolated: `kernels/i4_v7.hip`,
`tests/i4_v7_streamk_probe.py`): W = min(60, U) persistent workers (20 WGPs ×
3 blocks) divide the unit work space U = T·(K/128) evenly; each worker sweeps
contiguous tile-stage segments and writes full 128×128 INT32 partials into
deterministic slots by physical tile, with no atomics or cross-WGP sync;
`i4v7_combine_kernel` sums the overlapping slots per tile in O(slots) using
the first/last-worker formulas (`group_m` passed to both kernels; kernel
requires W ≤ U so every worker owns at least one unit). Resources with the SSA
scheduler: `i4v7_streamk_kernel` 139 VGPR, 33,792 B LDS, 0 spills (3
blocks/WGP); combine 21 VGPR, 0 LDS. All 6 exactness checks PASS (strict,
ragged `130×257×384`, small-W `128×384×640 W=7`, clamped W for U<60). Measured
(9-burst round-robin, gm=4, `docs/i4-v7-streamk-probe-output.txt`):

| Shape | c8 blocks | frozen c8 | split-3 | v7 Stream-K | v7 vs c8 |
|---|---:|---:|---:|---:|---:|
| 128×4096×4096 | 32 | **48.30** | 44.77 | 41.35 | 0.86× |
| 128×4096×11008 | 32 | 58.84 | **63.92** | 60.61 | 1.03× |
| 128×11008×4096 | 86 | 46.33 | 52.12 | **55.05** | **1.19×** |
| 256×4096×4096 | 64 | 51.38 | 49.63 | **51.45** | 1.00× |
| 512×4096×4096 | 128 | **69.43** | 57.42 | 57.67 | 0.83× |
| 256×4096×11008 | 64 | 66.08 | **71.21** | 66.63 | 1.01× |

Breakdown on 128×4096×4096: v7 kernel 69.53 µs + combine 17.03 µs (total
with launch gap 103.9 µs vs c8 88.9 µs). Conclusion: partial/mixed result —
Stream-K removes wave quantization on 128×11008×4096 (86 blocks over 20 WGPs →
+19%, beating split-3 by 5.6%) and ties on two wide-K shapes, but loses on
shapes where c8 is already well balanced because partial-tile write + combine
traffic (≈W+T partial tiles instead of T) and the second launch exceed the
scheduling gain; split-3 remains better on 128×4096×11008 and 256×4096×11008.
Not integrated; c8 stays frozen as the production path.

GDS / GWS check (negative, host-side + one faulting probe; do not run the probe):
RDNA2 ISA 2.3.2/3.7/10.5 documents 64 kB GDS accessible by all WGPs with
`ds_* ... gds` and M0 = {base[15:0], size[15:0]}. It is not usable from HIP on
this stack: LLVM AMDGPUUsage marks address space 2 (Region/GDS) as **"not
implemented for AMDHSA"**; a `ds_write_b32 ... gds` kernel faults with
`rc=719 unspecified launch failure` regardless of M0 (unset, 0x1000, 0xFFFF,
0x4000, 0x8000) because M0 is only a window descriptor — ROCm/HIP never grants
a kernel a GDS allocation (no KFD GDS-allocation ioctl; `gds_segment_byte_size`
metadata does not request one). GWS is separate: LLVM compiles cooperative
groups `this_grid().sync()` to `ds_gws_barrier v0 gds` and provides
`__builtin_amdgcn_ds_gws_*`, but on this RX 6700 XT / Windows ROCm 10 stack
`hipDeviceAttributeCooperativeLaunch = 0` and `CooperativeMultiDeviceLaunch = 0`
(and Windows ROCm exposes no `AMDKFD_IOC_ALLOC_QUEUE_GWS`), so GWS allocation
via HIP is unavailable. Cross-WGP coordination stays on global-memory
atomics/L2 (Stream-K v5 and v7 measured; both not integrated).
`kernels/gds_probe.hip` / `tests/gds_probe.py` remain as a negative-result
reproducer only — repeated GDS faults wedged the GPU until reboot.

Issue-slot ceiling: with the 8×8 lane tile the inherent floor is 64
`ds_read_b128` + waits + loop + staging + barrier per 1,024 dots ≈ 1,150 instr
→ ~89% static dot fraction; realistic full-chip ceiling is ~80–85 TOPS and
90+ TOPS is not reachable on gfx1031 (single issue slot, no DPP on V_DOT8,
VGPR granule caps larger accumulator tiles). Next candidates: 8×16 128-acc
tile (rejected in v4), W4A16 (dot2 peak 24.8 TFLOPS → ~18–20 achievable), real
transformer prefill/decode benchmarks. Logs: `docs/i4-v3-probe-output.txt`,
`docs/i4-v3-probe2-output.txt`, `docs/i4-dispatch-probe-output.txt`,
`docs/i4-v2-experiments-output.txt`, `docs/i4-cluster-probe-output.txt`.

## Build

Requirements on this machine: Blood 0.0.25, ROCm 10 at `C:\Rocm10`
(`HIP_PATH`/`ROCM_PATH` set), RX 6700 XT, Python 3.12 + numpy for the harness.

```powershell
# 1. compile kernels/gemm.hip -> build/gemm_gfx1031.hsaco (+ .s) and regenerate src/kernel_blob.blood
powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_kernels.ps1

# 1b. optional: build isolated INT4 experiment kernels (i4_variants, w64, v2, v3, v4, v5, v5_ssa, v6, v7)
#     These are NOT embedded in the production blob.
powershell -NoProfile -ExecutionPolicy Bypass -File tools/build_i4_experiments.ps1

# 2. Blood checks + native tests (8 tests, 4 run on the GPU)
blood check
blood test

# 3. build the plugin DLL + header
blood build bloodplugs --release --emit cdylib --emit-header build\bloodplugs.h -o build\bloodplugs.dll

# 4. end-to-end correctness + benchmarks through the DLL
python tests\test_dll.py
python tests\scmu_experiment.py
```

The bridge loads HIP dynamically: `BLOODPLUGS_HIP_DLL` → `%HIP_PATH%\bin\amdhip64_7.dll`
→ `%ROCM_PATH%\bin\...` → `C:\Rocm10\bin\amdhip64_7.dll` → bare DLL names.
This deliberately prefers the ROCm 10 runtime over the `System32` copy (the
latter reports `hipErrorNoDevice` for gfx1031 on this machine).

## Files

| Path | Purpose |
|---|---|
| `kernels/gemm.hip` | Main kernels: f16/i16/i8/i4 64×64×64B tiles, i4 coop1, 4 decode GEMV kernels, i4 8×8/8×4 dispatch, **i4 fast 8-wave c8 cluster (`gemm_nt_i4_c8_kernel`)** |
| `kernels/i4_variants.hip` | Isolated INT4 experiments: generic control, stride64, 8x4, 4x1, 1x4, 8x8 |
| `kernels/i4_w64.hip` | Isolated wave64 INT4 variant (`-mwavefrontsize64`) |
| `kernels/i4_v2.hip` | Isolated 8×8 follow-ups: stride sweeps, 2×2 waves, split-A, unroll 1/2, BK256, 4×16/16×4, cluster8, pk permutation |
| `kernels/i4_v3.hip` | Isolated SCMU v3 fast-path prototypes: fast 8×8 (unroll16/o2/lb5/DLC), fast c8 variants |
| `kernels/i4_v4.hip` | Isolated 8×16 128-acc prototype (stride-128 remap and stride-132 staging, unroll 1/2/4; rejected) |
| `kernels/i4_v5.hip` | Isolated split-K prototype: K-slice c8 kernel + int4 combine kernel |
| `kernels/i4_v6.hip` | Isolated supercluster tile-order experiment: `gemm_nt_i4_sc_kernel` (CM×CN adjacent-tile clusters) |
| `kernels/i4_v7.hip` | Isolated persistent Stream-K prototype: ≤60-worker K-slice kernel + deterministic-slot combine kernel (mixed result, not integrated) |
| `kernels/gds_probe.hip`, `tests/gds_probe.py` | GDS negative-result reproducer (DO NOT RUN on gfx1031: faults/hangs) |
| `src/lib.blood` | C ABI exports, validation, grid/swizzle planning, host & device APIs |
| `src/scmu.blood` | `MatrixUnit` SCMU struct + `matrix_unit_*` C ABI + scheduler hint |
| `src/bridge.blood` | `extern service Bridge` declarations |
| `src/hip_bridge.c` | Runtime-loaded HIP bridge (alloc/copy/load/launch/events/errors) |
| `src/kernel_blob.blood` | Generated embedded gfx1031 HSA code object (223,632 B, 12 kernels) |
| `tools/build_kernels.ps1` | Production kernel compile + assembly report + blob generation (no experiments) |
| `tools/build_i4_experiments.ps1` | Isolated experiment builds: i4_variants, i4_w64, i4_v2, i4_v3, i4_v4, i4_v5, i4_v5_ssa, i4_v6, i4_v7 (not embedded) |
| `tools/bench_kernels.py` | Standalone hsaco harness used during kernel development |
| `tests/test_dll.py` | Correctness + benchmark suite through `bloodplugs.dll` |
| `tests/scmu_experiment.py` | SCMU API validation + one-vs-multi accumulator group experiment |
| `tests/i4_experiments.py` | Isolated i4 variant benchmarks (correctness, TOPS median+variability, VGPR/LDS/occupancy) |
| `tests/i4_v2_experiments.py` | SCMU v2 8×8 follow-ups + swizzle sweep (HIP events, exactness, resources) |
| `tests/i4_cluster_probe.py` | Interleaved swizzle vs 8-wave cluster probe |
| `tests/i4_pk_probe.py` | kp-plane permutation probe (neutral result) |
| `tests/i4_v3_probe.py`, `tests/i4_v3_probe2.py` | SCMU v3 fast-path, skip-cache-invalidations and swizzle sweeps |
| `tests/i4_dispatch_probe.py` | c8 vs 8×4 vs base shape threshold probe |
| `tests/i4_small_dispatch_probe.py` | 11-round small-shape boundary probe (embedded kernels) |
| `tests/i4_v4_probe.py` | 8×16 vs c8 exactness + round-robin probe |
| `tests/i4_v5_splitk_probe.py` | Split-K exactness + split-3/5 probe vs c8 |
| `tests/i4_v6_supercluster_probe.py` | Supercluster cluster-geometry exactness + round-robin probe vs c8 |
| `tests/i4_v7_streamk_probe.py` | Persistent Stream-K exactness (strict/ragged/small-W) + round-robin timing vs c8 and split-3 |
| `tests/i4_canonical_bench.py` | Canonical INT4 benchmark through bloodplugs.dll (5×15, median+range) |
| `docs/SHERLOCK-REPORT.md` | Performance investigation report (baseline → changes → evidence, incl. §8 SCMU v3) |
| `docs/i4-*.txt` | Raw experiment logs (i4-experiments, i4-v2, cluster, pk, v3 probes, dispatch) |
| `docs/DEBATE.md` | Two-subagent debate synthesis and adjudication |
| `build/` | Generated DLL, header, import lib, hsaco, assembly |
