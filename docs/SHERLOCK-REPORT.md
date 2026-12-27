# Sherlock-it performance report — bloodplugs gfx1031 matrix unit

Hardware: AMD Radeon RX 6700 XT (Navi 22, `gfx1031`), 40 CUs = 80 SIMD32,
2424 MHz (hipInfo clockRate), 96 MiB Infinity Cache, 192-bit GDDR6
(384 GB/s theoretical), 12 GB VRAM, driver 32.0.21045.29003.
Toolchain: ROCm 10 `amdhip64_7.dll`, AMD clang 24.0.0git (HIP 7.18), Blood
0.0.25 cdylib, `-O3 --offload-arch=gfx1031`.

Peak arithmetic (80 SIMD32 x 32 lanes x ops/instr x 2.424 GHz):
`v_dot2_f32_f16` / `v_dot2_i32_i16` = 24.82 TFLOPS, `v_dot4_i32_i8` = 49.64 TOPS,
`v_dot8_i32_i4` = 99.29 TOPS. Percentages use these clock-adjusted peaks.

## 1. Baseline (v1)

Single-buffered 64x64 tile, 128 threads (4 wave32), lane tile 4x8 = 32
accumulators, BK=32 elements for f16 and i8, LDS `[kp][row]` (16 kp f16,
8 kp i8), scalar dword global loads, 2 barriers per K stage. Device-resident
API, kernel time via HIP events, min of 15 runs after warmup.

| Shape | f16 TFLOPS | i8 TOPS |
|---|---:|---:|
| 1024^3 | 7.50 | 8.06 |
| 2048^3 | 11.05 | 16.39 |
| 3072^3 | 11.88 | 21.20 |
| 4096^3 | 11.66 | 23.23 |
| 128x4096x4096 | 8.50 | — |

Correctness at baseline: f16 rel <= 1.1e-6 vs float32; i8 exact.

## 2. Decomposition

- Instruction trap (from `build/gemm_gfx1031.s`): v1 emitted `ds_read2_b32`
  (6 per kp = 24 per 4 kp) instead of 16-byte `ds_read_b128`, plus repeated
  address arithmetic per kp. Final hot loop is 180 instructions per 128 dots
  (128 `v_dot2c_f32_f16`, 12 `ds_read_b128`, 8 `ds_write2_b32`, 9 `s_waitcnt`,
  ~23 misc) for f16; 170 instructions per 128 dots for i8.
- Memory trap: each row chunk is 64 B (BK=32 f16) or 32 B (BK=32 i8) per stage;
  `dwordx4` loads give 64-128 B contiguous per row; 128 B fetch granularity.
- Sync trap: v1 used 2 `s_barrier` per K stage with no compute/load overlap.
- Resource trap (final metadata from `.s`):

| Kernel | threads | VGPR | LDS B | waves/block | waves/SIMD | % of 16 |
|---|---:|---:|---:|---:|---:|---:|
| gemm_nt_f16_kernel | 128 | 117 | 17408 | 4 | 7 | 43.8% |
| gemm_nt_i16_kernel | 128 | 117 | 17408 | 4 | 7 | 43.8% |
| gemm_nt_i8_kernel | 128 | 117 | 17408 | 4 | 7 | 43.8% |
| gemm_nt_i4_kernel | 128 | 134 | 8704 | 4 | 7 | 43.8% |
| gemm_nt_i4_coop1_kernel | 512 | 86 | 8704 | 16 | 11 | 68.8% |

Occupancy = min(16, floor(1024/VGPR), floor(128 KiB/LDS)*waves_per_block/4,
(2048/threads)*waves_per_block/4). f16/i8/i16 are LDS-limited (7 blocks/WGP);
i4 is VGPR-limited (134 -> floor(1024/134) = 7).

## 3. Instrumentation fixes (measurements that lie)

- HIP event timing on this driver returns **negative / noisy elapsed times**
  when a D2H `hipMemcpy` is queued between `hipEventRecord(stop)` and
  `hipEventSynchronize` (probe: 3 negative values of -0.74 ms in 20 samples).
  Fixed by ordering the public calls as launch -> sync (records event elapsed)
  -> D2H copy, and SCMU commit as sync -> read. Re-probe: 0 negatives in 200.
- Kernels under ~50 us (e.g. 512^3) still show event quantisation noise; their
  numbers are excluded from conclusions (512^3 baseline varied 7-54 TOPS).
- No cache counters exist for gfx10 (78 rocprof counters, zero cache counters),
  so Infinity-Cache claims rest on bandwidth/throughput inference only.

## 4. Findings and root causes (ranked by impact)

1. **LDS fragment reads were 2-dword, unaligned-friendly layout.** Deep-buffer
   (double) + `__align__(16)` LDS arrays + kp-major stride 68 dwords (multiple
   of 4, bank-spread across 8 lane-row chunks) let every fragment read become a
   conflict-free `ds_read_b128` (3 per kp for 32 dots). Root cause proven by
   assembly change `ds_read2_b32 x6/kp` -> `ds_read_b128 x3/kp`.
2. **No load/compute overlap (2 barriers/stage).** Software pipeline issues next
   stage `global_load_dwordx4` into VGPRs before the dots, writes alternate LDS
   buffer after dots, one `s_barrier` per stage. Global staging registers:
   f16 8+8 dwords, i8 8+8, i4 4+4. f16 4096^3: 11.66 -> 14.76 TFLOPS (+26.6%).
3. **i8 regression from double buffering with BK=32 bytes (found and fixed).**
   Intermediate v2 measured i8 2048^3 13.3-14.0 TOPS (down from 16.39 baseline)
   because a 32-byte stage gives only 256 dots per stage, so per-stage branch /
   load / barrier overhead doubles relative to dots. Raising i8 BK to 64 bytes
   (16 kp, same 64 B/row as f16) restored and exceeded baseline: 2048^3 25.48
   TOPS (+55.5% vs baseline), 4096^3 28.72 TOPS (+23.6%).
4. **Issue-mix ceiling reached for f16/i8.** f16: 128 dots of 180 instructions
   (71.1% dot fraction) x measured dot issue 0.86 instr/clk/SIMD = 61% ceiling;
   achieved 59.5%. i8: 128/170 = 75.3% x 0.86 = 64.8% ceiling; achieved 57.9%.
   Remaining gap needs fewer non-dot instructions per dot (wave64 or larger
   per-lane tile), not memory changes.
5. **i4 is VGPR/occupancy-limited (41.7% of 99.3 TOPS).** 134 VGPR -> 7 waves/
   SIMD; 32 accumulators + 8 staged dwords + address regs. Next: trim VGPR
   (smaller staging/2-wave block variants) or check `s_waitcnt` stalls.
6. **Infinity Cache swizzle is a small, consistent effect (+2-4%).**
   f16 group_m sweep (two runs): 2048^3 gm=4 13.96 vs gm=0 13.38 (+4.3%),
   gm=8 13.55; 4096^3 gm=4 14.84 vs gm=0 14.81 (tie), gm=8 14.59. Auto now
   uses group_m=4 (clamped to M tiles). 3072^3 (72 MiB working set, fits 96 MiB
   IC) and 4096^3 (128 MiB, exceeds IC) have the same ~41.4 TOPS i4 / ~14.6
   TFLOPS f16 -> these shapes are compute/issue-bound, not DRAM-bound; the IC
   is a cache, not a scratchpad, and cannot add compute.
7. **SCMU first experiment: multiple accumulator groups win.** Single-group
   kernel (1x8 = 8 acc/lane, 16 waves/block, 11 waves/SIMD occupancy) is 2.4x
   slower than the 4-group baseline (17.15 vs 40.92 TOPS at 4096^3): 4x more
   LDS instructions per dot (3 per 8 dots vs 3 per 32) and 4x less
   instruction-level parallelism. Raw: `docs/scmu-experiment-output.txt`.

## 5. Optimisation plan / next actions

| Priority | Action | Success criterion |
|---|---|---|
| 1 | Wave64 variant (`-mwavefrontsize64`): 2 waves x 64 lanes, same 64x64 tile | > 14.76 TFLOPS f16 and > 28.72 TOPS i8, same correctness |
| 2 | Reduce i4 VGPR from 134 (or test 8x4/2-group lane tile) | occupancy 8-10 waves/SIMD; > 41.4 TOPS |
| 3 | Try BK=64 bytes for f16/i16 (same as i8) | fewer barriers; measure vs 14.76 TFLOPS |
| 4 | GEMV path for m <= 8 (memory-bound, 384 GB/s) | >= 70% of DRAM bandwidth; SCMU scheduler routes to it |
| 5 | Split-K via partials + combine kernel (no global atomics) | small-M/wide-N shapes > 12 TFLOPS |
| 6 | rocprofv3 kernel trace on the 4096^3 kernel | 58% + wave occupancy and no LDS conflicts confirmed |

## 6. Results summary (all measured in `docs/test-dll-output.txt`)

| Kernel | v1 baseline | final | change |
|---|---:|---:|---:|
| f16 4096^3 | 11.66 TFLOPS | 14.76 TFLOPS | +26.6% |
| f16 2048^3 | 11.05 TFLOPS | 13.75 TFLOPS | +24.4% |
| i8 4096^3 | 23.23 TOPS | 28.72 TOPS | +23.6% |
| i8 2048^3 | 16.39 TOPS | 25.48 TOPS | +55.5% |
| i8 1024^3 | 8.06 TOPS | 15.93 TOPS | +97.6% |
| i16 4096^3 | new | 14.58 TFLOPS | new |
| i4 4096^3 | 41.40 TOPS (BK=64, 134 VGPR) | 57.95 TOPS (BK=128, 117 VGPR) | +40.0% |
| i4 2048^3 | 26.41 TOPS | 48.50 TOPS | +83.6% |
| i4 1024^3 | 25.00 TOPS | 27.11 TOPS | +8.4% |

## 6a. INT4 optimisation round (Experiment D landed) + isolated variants A/B/C/E/8x8

I4_BK 64 int4 elements = 32 packed bytes was half a 64-byte stage: half the dots
per stage (8 kp vs 16) so load/branch/barrier overhead was 2x higher, and full
unrolling gave 134 VGPR. Raising the stage to 128 int4 elements = 64 bytes
(16 kp, 512 dots/lane/stage), matching f16/i8, dropped VGPR to 117 and LDS to
17408 B (7 waves/SIMD, LDS-limited): 4096^3 41.40 -> 57.95 TOPS (+40.0%),
2048^3 26.41 -> 48.50 TOPS (+83.6%).

Isolated variants (`kernels/i4_variants.hip`, `kernels/i4_w64.hip`,
`tests/i4_experiments.py`, median of 7 bursts x 8 launches, all exact PASS):

| variant | VGPR | LDS B | waves/SIMD | 1024^3 | 2048^3 | 3072^3 | 4096^3 | 128x4096x4096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control gemm_nt_i4_kernel | 117 | 17408 | 7 | 23.75 | 47.38 | 55.20 | 53.32 | 28.93 |
| A i4v_stride64 (16 KiB LDS) | 117 | 16384 | 8 | 23.58 | 45.72 | 50.32 | 48.73 | 28.06 |
| B i4v_8x4 (8 rows x 4 cols) | 117 | 17408 | 7 | 32.39 | 53.02 | 55.72 | 53.75 | 29.76 |
| C i4v_4x1 (tile 128x32) | 125 | 21504 | 6 | 22.71 | 39.80 | 47.16 | 46.72 | 30.66 |
| C i4v_1x4 (tile 32x128) | 131 | 21504 | 6 | 27.16 | 39.30 | 52.98 | 48.35 | 21.95 |
| NEW i4v_8x8 (64 acc, tile 64x128) | 179 | 25600 | 5 | 29.33 | 53.33 | 68.53 | 60.96 | 29.11 |
| E gemm_nt_i4_w64 (wave64) | 117 | 17408 | 7 | 24.23 | 37.80 | 40.55 | 41.14 | 27.94 |

(TOPS; control ~53 median here vs 57.95 event-min in the table above - timing
method difference, compare within the harness; full variability % in
docs/i4-experiments-output.txt.)

Root causes / findings:
- Occupancy is NOT the lever: stride64 (8 waves/SIMD, +14%) is slower (48.7 vs
  53.3 TOPS at 4096^3) because stride 64 puts all kp writes on the same bank
  (4-way store conflicts). 8x8 has only 5 waves/SIMD but wins.
- Arithmetic density + ILP is the lever: 8x8 has 64 accumulators and 4 ds_read_b128
  per 64 dots (0.0625 LDS instr/dot vs 0.094) -> 68.53 TOPS at 3072^3 (69.0% of
  99.3 TOPS peak, 1.24x control) and 60.96 at 4096^3 (1.14x).
- 8x4 lane (same VGPR/LDS/occupancy as control) wins small shapes: 1024^3
  32.39 TOPS (1.36x), 2048^3 53.02 (1.12x), ties large shapes.
- 4x1 helps M=128 shape only (30.66, 1.06x); 1x4 loses at M=128 (21.95).
- Wave64 with proper lane mapping is slower (41.14 at 4096^3, 0.77x): the +36%
  guide number was loop-overhead-bound, not this dot-bound loop.
- Recommendation: add shape-aware dispatch in Blood: 8x8 for large squares
  (M,N >= 2048), 8x4 for small shapes, 4x1 for M<=128 wide-N; keep wave32.

## 6b. Decode GEMV path and anchor calibration

Added wave-per-row GEMV kernels (`gemv_nt_{f16,i16,i8,i4}_kernel`, MT padded
M in {1,2,4,8}, X in dynamic LDS, uint4 weight loads = 512 B/wave load,
__shfl_xor reduction). Auto-dispatch: f16/i16 M<=4, i8/i4 M<=8
(`bloodplugs_set_gemv_max` override). Burst-timed on RX 6700 XT (weights fit
96 MiB IC):

| shape | M | GEMM forced | GEMV | GEMV GB/s | anchor (scaled to 384 GB/s) |
|---|---:|---:|---:|---:|---|
| f16 4096^2 | 1 | 285 us | 82 us | 409 | rocBLAS GEMV 443.9 GB/s (87.7% of 506) -> ~337 |
| f16 5120^2 | 1 | 319 us | 114 us | 461 | (50 MiB fits IC; bursts can exceed 384) |
| i8 5120^2 | 1 | 180 us | 77 us | 340 | ~74-88% of DRAM |
| i4 5120^2 | 1 | 122 us | 55 us | 238 | ~62% of DRAM |
| 5120^2 | 1 | — | — | — | streaming read 506 (100%) -> 384; Exllama W4 400-423 (79-83.5%); wave-per-row W4 432 (85%); in-server 460 (91%) |
| 5120^2 int8 KV attention anchor | — | — | — | — | 85 GB/s (16.8%) stock Triton, 260-290 rewrite |

f16 GEMV at 32-50 MiB reaches 73-76% of 384 GB/s (and 392-461 GB/s absolute,
weights cache-resident) which beats torch fp16 GEMV on this host (176 GB/s at
32 MiB, 12.7 GB/s at 128 MiB). Above 96 MiB, all hosts paths collapse to
~20-25 GB/s even in torch (D2D 19 GB/s, sum 25 GB/s, torch GEMV 128 MiB
12.7 GB/s; ours 24 GB/s) -> environment measurement issue, cannot validate
DRAM-resident streaming here; DRAM anchors (384 GB/s assumed) remain unverified on this host.

Correctness: f16 max rel <= 1.1e-6; i16/i8/i4 bit-exact vs int64 numpy on
shapes including tails (65x33x17, 65x33x40); 8/8 Blood native tests pass;
test_dll.py and scmu_experiment.py both PASS.

## 7. Vendor baseline head-to-head (torch 2.17.0a0 + ROCm 10.4 / rocBLAS, same RX 6700 XT)

| shape | rocBLAS fp16 GEMM | bloodplugs f16 | ratio |
|---|---:|---:|---:|
| 1024^3 | 14.38 TFLOPS | 12.63 | 1.14x |
| 2048^3 | 18.38 TFLOPS | 13.75 | 1.34x |
| 3072^3 | 21.11 TFLOPS | 14.67 | 1.44x |
| 4096^3 | 21.30 TFLOPS | 14.76 | 1.44x |
| 128x4096x4096 | 12.30 TFLOPS | 12.14 | 1.01x |

rocBLAS reaches 85.8% of the 24.82 TFLOPS dot2 peak at 4096^3 (tighter register
tiling / lower non-dot instruction overhead than our 180-instr/128-dot loop).
`torch._int_mm` (int8) fails on gfx1031: `HIPBLAS_STATUS_INVALID_VALUE` from
hipblasLtMatmulAlgoGetHeuristic; rocBLAS/hipBLASLt printed missing
TensileLibrary/Kernels.so messages. Our plugin's exact int8 (28.72 TOPS) and
int4 (41.40 TOPS) paths work through the C ABI.

Implication: use rocBLAS for dense fp16 prefill (or close the 1.44x gap with
larger per-lane register tiles / wave64), use bloodplugs for exact int8/int4/
int16 and as the matrix-unit dispatch layer; add a GEMV path for M <= 8.


## 8. SCMU v3: issue-slot decomposition, fast 8-wave cluster, and the 99.3 TOPS ceiling

Four parallel agents analysed the frozen 8×8 kernel against the local RDNA2 ISA
(`rdna2-shader-instruction-set-architecture.txt`) and generated assembly; their
reports were consolidated, then the top proposals were compiled, exactness-tested
and benchmarked on the idle card.

### 8.1 Diagnosis (exact static census of the old 8×8 kernel, per K stage/lane)

| Section | Instructions | Notes |
|---|---:|---|
| Staging load (aligned) | 111 | 48 zero `v_mov`, 24 exec save/restore, 12 branches, 12 addr64, 6 `global_load_dwordx4` |
| Inner loop (4 kp) ×4 | 285 ×4 = 1140 | 256 `v_dot8` + 16 `ds_read_b128` + 8 `s_waitcnt` + 5 loop |
| Stage tail | 46 | 12 `ds_write2_b32`, 20 address VALU, 2 waits, barrier, `buffer_gl0_inv` |
| **Per K stage** | **1297** | **1024 dots = 78.95% of issue slots** |

Whole-block static floor 76.84% at 3072³; WGP-mode grid tail 1152/100 → 12 rounds
costs 3.9% → issue-bound prediction 73.8%; measured 71.9% was 97.5% of that
prediction. The output epilogue was 686 instructions/block (64 scalar stores, 71
64-bit address recomputations per element). RDNA2: 1 issue slot/SIMD32, no VOPD,
wave64 = 2 wave32 passes, DPP only on VOP1/VOP2 (not V_DOT8), VGPR allocation in
16-reg granules, LDS 64 banks × 1 KiB allocation blocks (WGP mode), max 64 KiB
LDS/workgroup. `-mllvm -amdgpu-skip-cache-invalidations` removes the
`buffer_gl0_inv` that follows every `s_barrier` (dead here).

### 8.2 What landed (`gemm_nt_i4_c8_kernel`, bridge id 11)

8-wave 128×128 cluster, 2×4 waves, 256 threads, 8×8 lane = 64 acc/lane, BK=128,
strides 132/132 (33,792 B LDS), unguarded full-tile staging loads, outer stage
loop unrolled by 2, full unroll 4, 16-byte vector epilogue, **141 VGPR → 144
alloc → 3 blocks/WGP = 6 waves/SIMD**, 0 spills. Dispatch gate: M,N ≥ 128,
c8 block count (ceil(m/128)*ceil(n/128)) ≥ 32, K ≥ 128, K%128 == 0, A/B 16-byte
aligned (C only when N%4==0); GEMV for M≤8; old 8×8 (M,N ≥ 2048), 8×4 and control
remain fallbacks for tails/tiny shapes. The 32-block gate was measured with the
11-round small-shape probe; it is a conservative crossover rather than an absolute
boundary: 8×4 wins most points below 32 blocks (128³ 0.326 vs 0.295 TOPS, 384³
6.86 vs 6.17, 128×1024² 13.34 vs 10.51, 640³ 19.90 vs 19.32), with measured
exceptions at 512³ (c8 12.405 vs 8×4 11.624) and 256×1024² (c8 20.883 vs 19.645);
c8 wins from ~32 blocks (768³ 29.34 vs 25.95, 1024³ 42.44 vs 38.23, 256×2048²
39.84 vs 36.56).
`tests/test_dll.py` includes the plugin-level ragged cases 130×130×384,
129×257×512, 131×129×256 (fallback) and 130×2048×384, 129×2065×512,
131×2051×256 (c8 path), all exact PASS.
Build adds `-mllvm -amdgpu-skip-cache-invalidations`.

### 8.3 Measured (round-robin HIP-event medians, 9 bursts; logs in docs/i4-v3-probe*.txt, docs/test-dll-output.txt)

| Shape | old 8×8 base | old 8×4 | c8 fast | c8 vs base |
|---|---:|---:|---:|---:|
| 1024³ | 33–34 TO | 38–39 TO | **45.3–45.8 TO** | 1.33× |
| 2048³ | 55–56 TO | 52 TO | **70.2–71.7 TO** | 1.27× |
| 3072³ | 71–73 TO | 56 TO | **80.3–82.0 TO** | 1.13× |
| 4096³ | 64–67 TO | 55 TO | **74.1–75.8 TO** | 1.14× |
| 128×4096×4096 | 30–31 TO | 33–37 TO | **43.2–46.4 TO** | 1.43× |
| 512×4096×4096 | 43–46 TO | 48 TO | **62.4–68.1 TO** | 1.35× |
| 128×4096×11008 | 54.1 TO | 49.8 TO | **58.3 TO** | 1.08× |

Canonical record (`docs/i4-canonical-bench-output.txt`, 5 repeats × 15 launches,
median of repeat minima — a best-case measurement, not sustained throughput;
within-session ranges in parentheses): i4 1024³ 39.84 (34.8–47.3), 2048³ 70.56
(70.0–71.3), 3072³ **80.89 (81.5% peak; 80.2–82.5)**, 4096³ 80.96 (81.5%;
80.4–82.0), 128×4096² 50.00 (43.7–85.0) TOPS. The previous session of the same
test read 38.09 / 74.05 / 83.40 / 80.27 / 45.74 — 3–8% session variance; 3072³
stays 80.9–83.4 across sessions. `docs/test-dll-output.txt` is a separate suite
run (i4 32.52 / 69.85 / 82.83 / 72.30 / 42.69); the difference is run-to-run
clock/thermal variance of 10–20% on this host. The canonical script now raises
AssertionError on any INT4 mismatch. All exact, all suites PASS (blood check/test
8/8, test_dll, scmu_experiment, i4_experiments).

### 8.4 Rejected with evidence

- kp-plane permutation `pk` (would fix mod-32 write conflicts): neutral/negative
  (3072³ 71.7 vs 72.9; 4096³ 67.1 vs 66.6) → mod-64 conflict-free model confirmed.
- Epilogue DLC=1 / SLC=1+DLC=1 cache bypass: consistently slower (fast 8×8
  3072³ 56.9–57.5 vs 76.4 TOPS; c8 3072³ 62.7 vs 80.3).
- Fast 64×128 8×8 with lb5: 76.8 at 3072³, loses at 2048³/512×4096²; c8 wins.
- c8 unroll8 (168 VGPR → 176 alloc → 2 blocks/WGP = 4 waves/SIMD): −8%.
- 8×8 lane-shape alternatives 4×16 (53 TOPS) / 16×4 (45 TOPS) at 3072³, BK256,
  wave64, stride64: all worse (previous sections).
- `-mllvm -amdgpu-skip-cache-invalidations`: retained (dead code removal) but
  measured neutral within noise; DPP unusable on V_DOT8; no dual-issue.

### 8.5 8×16 128-accumulator tile (rejected)

Isolated `kernels/i4_v4.hip`: 128×128 tile, 2×2 waves, 128 threads, 8×16 lane
(128 acc), BK=128, 6 ds_read_b128 per 128 SDOT8 (0.0469/dot), strict M,N,K % 128
contract. All six variants exact PASS, 196–233 VGPR, 0 spills.
- stride 128/128 with row-per-lane conflict-free staging: LDS 32,768 B →
  4 blocks/WGP → 4 waves/SIMD; measured 0.73–0.92× c8.
- stride 132/132 standard staging: LDS 33,792 B → 3 blocks/WGP → 3 waves/SIMD;
  measured 0.88–0.94× c8 (best s132_u2: 2048³ 63.7 vs 70.2, 3072³ 71.1 vs 81.9,
  4096³ 64.7 vs 69.5 TOPS).
The operand-density gain does not offset the occupancy drop from 6 waves/SIMD;
c8 remains frozen. Log: `docs/i4-v4-probe-output.txt`.

### 8.6 Ceiling and next candidates

With 64 acc/lane the inherent issue floor is 64 `ds_read_b128` + ~16 waitcnt +
loop/staging/barrier per 1,024 dots ≈ 1,150 instructions → ~89% static dot
fraction; times realistic issue efficiency and grid tails the achievable range
is **~80–85 TOPS**, not 99.3. 90+ requires fewer LDS reads per dot (8×16 =
128 acc, ~89.9% static ceiling, 4 waves/SIMD, 32 KiB LDS) or split-K/stream-K
for low-parallelism shapes (M=128–512 prefill; 32–128 c8 blocks vs 60 resident
WG slots). W4A16 is capped by the FP16 dot2 peak (24.8 TFLOPS, ~18–20
achievable); decode GEMV (165–238 GB/s vs 384 GB/s DRAM) has 1.6–2× headroom
from memory-level parallelism. Hand-asm inner loop (1 waitcnt/kp, SADDR loads)
is another +3–6% candidate.

### 8.7 Split-K prototype (v5, isolated — modest shape-specific gains, not integrated)

Corrected block math: `128×4096×11008` is M=128, N=4096, K=11008 → c8 grid
ceil(128/128) × ceil(4096/128) = **1 × 32 = 32 output blocks** (86 is the number
of K stages, not output blocks; the 86-block case is M=128, N=11008, K=4096).
With 20 WGPs × 3 c8 blocks = 60 resident blocks, ideal split improvements for a
32-block shape are: split-2 (64 blocks → 2 rounds × K/2) 1.00×, split-3 (96
blocks → 2 rounds × K/3) 1.50×, split-5 (160 blocks → 3 rounds × K/5) 1.67×.

Implemented `kernels/i4_v5.hip`: `i4v5_c8_splitk_kernel` (same c8 cluster,
`blockIdx.z` selects the K slice, separate full row stride, SSA machine
scheduler → 140 VGPR, 33,792 B LDS, 3 blocks/WGP; splits=1 matches frozen c8
within 2%) + `i4v5_combine_kernel` (int4 vector sum of partials). Exact PASS for
splits 2/3/5 on strict and ragged (`130×257×384`) shapes. Host precondition:
`1 <= splits <= K/128` is enforced by `launch_splitk` in the probe (invalid
split counts are rejected; the kernel comment documents the contract).
Reproducible build: `tools/build_i4_experiments.ps1` builds v2, v3, v4, v5,
`i4_v5_ssa`, v6 and v7 with their required flags; `tools/build_kernels.ps1` now
builds only the production kernel/blob. Measured
(`docs/i4-v5-splitk-probe-output.txt`, `docs/i4-v5-splitk-sweep-output.txt`,
9-burst round-robin totals = slice kernel + combine, gm=4, first probe):

| Shape | c8 blocks | frozen c8 | split-2 | split-3 | split-5 |
|---|---:|---:|---:|---:|---:|
| 128×4096×4096 | 32 | **47.1 TO** | 36.4 | 41.3 | 37.8 |
| 128×4096×11008 | 32 | 58.2 TO | 55.1 | **62.6 (+7%)** | **62.5 (+7%)** |
| 128×11008×4096 | 86 | 44.6 TO | 49.3 (+11%) | **50.2 (+13%)** | 44.2 |
| 256×4096×4096 | 64 | **49.2 TO** | 46.6 | 47.8 | 43.5 |
| 512×4096×4096 | 128 | **66.0 TO** | 56.1 | 54.4 | 43.5 |
| 256×4096×11008 | 64 | 65.6 TO | 69.0 (+5%) | **71.1 (+8%)** | 70.8 |

Sweep run (`...-sweep-output.txt`) reproduces the same shape pattern: split-2
46.53 vs c8 39.10 on 128×11008×4096 and 68.88 vs 65.06 on 256×4096×11008, but
the `512×4096×4096` sweep row is unstable (c8 dropped to 36.85 TOPS vs 65.95 in
the first probe, making split-2 look like a 1.46× win) and is not used for any
dispatch decision until repeated under controlled clocks/thermal conditions.
Summary: split-2 loses on several shapes, can win on wide-N/long-K shapes, and
split-3 has the most consistent gains; split-5 is more sensitive to combine
overhead and scheduling rounds. Combine alone costs 15–23 µs (e.g. 22.6 µs for
five 2 MiB partials), and block-round quantization on 60 slots keeps kernel-only
split gains at ~6–19% instead of the 1.5–1.67× ideal. Split-K is not integrated;
c8 stays frozen. Next architecture project: stream-K/persistent scheduling
(v5 remains the correctness/performance reference), then W4A16 and real
transformer prefill/decode benchmarks.

### 8.8 Hierarchical supercluster scheduling (v6, isolated — no gain over c8)

Proposal tested: organise c8 workgroups as a hierarchy (SIMD worker -> WGP pod
-> 8-worker supercluster across two WGPs / four CUs, ten superclusters on the
RX 6700 XT) and compare A (frozen c8), B (two independent pods) and C (two pods
with coordinated operand reuse / adjacent tile assignment). Hardware boundary:
RDNA2 has no cross-WGP LDS, no cluster barrier and no WGP pinning from HIP, so
a supercluster can only be a scheduling group of consecutive c8 workgroups whose
tiles are ordered to share A/B through L1/L2/Infinity Cache. No partial
reduction and no cross-WGP sync was added.

Implemented `kernels/i4_v6.hip` (`gemm_nt_i4_sc_kernel`): same c8 core, cluster
geometry (CM×CN output tiles per supercluster; members consecutive in launch
order; clusters ordered with the group_m swizzle over cluster rows; 1-D grid
with early-return dummy slots). SSA scheduler: 148 VGPR, 33,792 B LDS, 0 spills
→ 3 blocks/WGP = 6 waves/SIMD. CM=CN=1, gm=4 reproduces frozen c8 tile order
(sc 1x1 matches c8 within ±1.5%). All 16 exactness checks PASS (512³ all modes;
128×1024²; ragged 130×2065×384 and 131×2051×256 with dummy slots).

Measured (9-burst round-robin, gm=4, `docs/i4-v6-supercluster-probe-output.txt`):

| Shape | frozen c8 | sc 1x1 | sc 1x2 N | sc 2x1 M | sc 2x2 | sc 2x4 | best cluster vs c8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024³ | **44.91** | 41.88 | 38.13 | 39.94 | 37.45 | 38.63 | 0.89× |
| 2048³ | 68.67 | 69.56 | 62.75 | 65.64 | 62.95 | 63.58 | 0.96× |
| 3072³ | **79.61** | 79.36 | 78.97 | 78.36 | 78.69 | 78.90 | 0.99× |
| 4096³ | **77.03** | 77.05 | 75.36 | 74.94 | 75.41 | 75.00 | 0.98× |
| 128×4096² | **39.78** | 38.26 | 37.16 | 25.76 | 32.17 | 39.52 | 0.99× |
| 256×4096² | 45.06 | 45.03 | 44.78 | 45.21 | 45.65 | 42.00 | 1.01× (noise) |
| 512×4096² | **63.65** | 62.56 | 60.22 | 62.94 | 60.25 | 60.34 | 0.99× |

Conclusion: B vs C shows no evidence that pairing pods via coordinated adjacent
tile assignment improves throughput beyond the existing group_m swizzle; most
cluster geometries are slightly slower (0.92–0.99×), and M-clusters lose badly
on M=128 shapes because tiles_m=1 leaves dummy blocks (0.65×). c8 remains the
production engine; supercluster scheduling is rejected. No profiler counters
(LDS transactions, L2/IC hit rates) are available on this host; the static
resources and event timings above are the measured evidence.


### 8.9 Global Data Share (GDS) and GWS check — documented hardware, not allocated via HIP on this stack

RDNA2 ISA 2.3.2/3.7/10.5/12.13 documents GDS (64 kB, all WGPs, 32 banks x 512
x 4B, 128 B/cycle, 32 atomic units, `ds_* ... gds`, M0 = {base[15:0],
size[15:0]}). Host-side and one hardware probe established that it is not
usable from HIP here:

- LLVM AMDGPUUsage marks address space 2 (Region/GDS) **"not implemented for
  AMDHSA"** (HIP/ROCm's ABI). The `"amdgpu-gds-size"` function attribute
  compiles but adds no GDS field to the gfx1031 v6 code object metadata.
- On the RX 6700 XT / ROCm 10 Windows runtime a kernel executing
  `ds_write_b32 ... gds` returns `rc=719 unspecified launch failure` for M0
  unset, 0x1000, 0xFFFF, 0x4000 and 0x8000. M0 is only a window descriptor;
  ROCm/HIP does not allocate GDS to kernels (ROCm maintainers: no KFD GDS
  allocation ioctl; setting `gds_segment_byte_size` does not request one).
  Repeated faults wedged the GPU/driver until reboot; the probe
  (`kernels/gds_probe.hip`, `tests/gds_probe.py`) is a negative-result
  reproducer and must not be run.
- GWS is a separate synchronisation facility: LLVM compiles cooperative
  groups `this_grid().sync()` to `ds_gws_barrier v0 gds` and exposes
  `__builtin_amdgcn_ds_gws_{init,barrier,sema_p,sema_v,sema_br,sema_release_all}`.
  But `hipDeviceGetAttribute(hipDeviceAttributeCooperativeLaunch)` returns 0
  (and CooperativeMultiDeviceLaunch 0) on this Windows ROCm 10 stack, and
  Windows ROCm exposes no `AMDKFD_IOC_ALLOC_QUEUE_GWS`; no GWS queue
  allocation path exists, and unallocated GWS instructions are unsafe to run.

Conclusion: neither GDS storage nor GWS barriers can be allocated through HIP
on this gfx1031/Windows stack. Cross-WGP coordination remains global-memory
atomics/L2; Stream-K (v5 split prototype and v7 persistent prototype, both
measured and not integrated) is the safe direction. No production change.

### 8.10 Persistent Stream-K (v7, isolated — mixed result, not integrated)

Implemented `kernels/i4_v7.hip` with `tests/i4_v7_streamk_probe.py`:
`i4v7_streamk_kernel` launches W = min(60, U) persistent workgroups (20 WGPs ×
3 resident blocks, 256 threads) that divide the unit work space
U = T·S (T output tiles, S = K/128 stages) into contiguous ranges
[floor(U·w/W), floor(U·(w+1)/W)). Each worker sweeps its range tile by tile
using the frozen c8 8×8-lane / 128×128 core, accumulating each segment and
writing a padded 128×128 INT32 partial to
`P[(tile_id·max_slots + slot)·16384]`, where `tile_id` is the physical tile
(tm·tiles_n + tn) and `slot` is the overlapping-worker index of the tile's
*scheduling* range. `i4v7_combine_kernel` sums the overlapping slots into C.
No atomics, no lookback, no cross-WGP sync; partial ordering is deterministic.
`group_m` is passed to both kernels and the combine inverts the group_m
swizzle to find each physical tile's scheduling index. Precondition (host
clamped): W ≤ U so every worker owns at least one unit and each tile's
overlapping workers are a contiguous interval; slot range is then computed in
O(1) by `first_w = floor(((t0+1)·W − 1)/U)`, `last_w = floor((t1·W − 1)/U)`.

Resources (experiment build, SSA scheduler): `i4v7_streamk_kernel` 139 VGPR,
33,792 B LDS, 0 spills → 3 blocks/WGP = 6 waves/SIMD; `i4v7_combine_kernel`
21 VGPR, 0 LDS, 0 spills. Exactness PASS on all 6 probe cases: 128×128×640
(W=5), 128×256×1280 (W=20), 256×384×1024 (W=48, multi-tile both dims +
swizzle), 130×257×384 (ragged, W=18), 512×256×1536 (W=60), 128×384×640
(W=7). The first probe exposed a swizzle mismatch (slot/combine indexed by
physical tile id while unit ranges are assigned by scheduling index) and an
O(W) 64-bit-division loop per output element in the combine; both were fixed
above before the final measurements.

Measured (9-burst round-robin HIP events, gm=4, `docs/i4-v7-streamk-probe-output.txt`):

| Shape | c8 blocks | frozen c8 | split-3 | v7 Stream-K | v7 vs c8 |
|---|---:|---:|---:|---:|---:|
| 128×4096×4096 | 32 | **48.30** | 44.77 | 41.35 | 0.86× |
| 128×4096×11008 | 32 | 58.84 | **63.92** | 60.61 | 1.03× |
| 128×11008×4096 | 86 | 46.33 | 52.12 | **55.05** | **1.19×** |
| 256×4096×4096 | 64 | 51.38 | 49.63 | **51.45** | 1.00× |
| 512×4096×4096 | 128 | **69.43** | 57.42 | 57.67 | 0.83× |
| 256×4096×11008 | 64 | 66.08 | **71.21** | 66.63 | 1.01× |

(TOPS; ranges in probe output: e.g. 128×11008×4096 v7 var 6.0%, c8 var 7.8%.)

Breakdown on 128×4096×4096: v7 kernel only 69.53 µs, combine only 17.03 µs,
two-launch total 103.9 µs vs c8 88.9 µs. On 512×4096×4096 the extra partial
traffic (≈W+T−1 segment partials written and read vs T direct tiles, ≈23 MiB
extra round trip at 64 KiB per partial) plus combine accounts for the +51 µs
over c8, outweighing the small wave-quantization gain (7 vs 6.4 blocks/WGP).

Conclusion: Stream-K's benefit is exactly the wave-quantization relief it
predicts — on 128×11008×4096 (86 tiles over 20 WGPs, max 5 blocks/WGP vs
balanced 4.3 blocks/WGP) it is +19% over c8 and +5.6% over split-3. It ties
c8 on 128×4096×11008 and 256×4096×4096/11008 and loses where c8 is already
balanced (0.83–0.86×); split-3 remains the best isolated option on two
wide-K shapes. Since gains are shape-specific and require a second kernel +
partial buffer, v7 is not integrated; c8 stays frozen as the production INT4
engine. The safe next step, if pursued, is a narrow shape-gated dispatch
(e.g. `T` just above a 60-block multiple and high K) rather than replacing
c8.
