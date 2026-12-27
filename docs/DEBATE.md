# Two-subagent debate: how to do GEMM on RDNA2 gfx1031

Question put to two independent subagents (both read the
[rdna2-v620-architecture-guide](https://github.com/leapdragon/rdna2-v620-architecture-guide)
and `PROFILE-NAVI21.md`): *"gfx1031 (RX 6700 XT, 40 CUs, 96 MiB Infinity Cache)
has no matrix cores. How do I build a parallel matrix multiplication — can I use
dp4a/sdot and other unused units?"*

## Side A — "the dot-product family IS the software matrix unit"

- Scale first: 40 CUs = 80 SIMD32 @ 2.58 GHz = 206.4 G instr/s. Theoretical peaks:
  `v_fma_f32` 13.2 TFLOPS, `v_dot2_f32_f16` 26.4 TFLOPS, `v_dot4_i32_i8` 52.8 TOPS,
  `v_dot8_i32_i4` 105.7 TOPS. Scaling the guide's measured issue rates (0.86 /
  0.73 / 0.76 instr/clk/SIMD) gives realistic ceilings ≈ 22.7 TFLOPS fp16,
  ≈ 38 TOPS int8, ≈ 80 TOPS int4; target ~17–19 TFLOPS fp16, ~28–32 TOPS int8.
- Concrete microkernel: wave32, wave tile 32×32, lane grid 8(M)×4(N), each lane
  4×8 = 32 f32 accumulators; LDS fragments k-pair-major, padded stride 68 / XOR
  swizzled; per k-pair 3 `ds_read_b128` + 32 `v_dot2_f32_f16`; BK=64 bytes/row;
  64×64 CTA (4 waves, 128 threads); double buffered < 64 KiB; software pipeline
  global→VGPR→LDS; ~75–90 VGPRs; try wave64 (+36% measured on ALU-bound loop).
- Same skeleton for int8 (`sdot4`, exact i32) and int4 (`sdot8`, 16 ops/instr),
  scaling in the epilogue; no bf16/fp8; `v_pk_fma_f16` shares VALU (only epilogue).
- Exploitable "other units": packed dot width (2/4/8 MACs per instruction at full
  issue rate), the scalar unit (wave-uniform address math), LDS operand reuse,
  VALU↔VMEM overlap. No matrix cores, no VOPD dual issue (RDNA3), no TMU MAC
  path, no native bf16/fp8.

## Side B — "architecture skeptic / systems realist"

- "The frame is wrong": there is no dormant matrix engine and nothing co-issues
  with VALU to multiply. `dp4a` is NVIDIA PTX; AMD's VOP3P dots are ordinary
  VALU instructions that pack K within a lane (2/4/8 MACs); 1 instr/clk/SIMD32.
- No spare units: scalar = address/control (can feed SGPR operands), TMUs (160) =
  filtering, ROPs (64) = blending/export, ray accelerators (40) = BVH traversal;
  none is a programmable MAC array. Infinity Cache is memory-side only. Wave64 is
  two wave32 halves — the +36% was loop-overhead, not 2× peak. DPP/shuffles/LDS
  move operands, add no multipliers.
- Bottlenecks: 64 KiB LDS/workgroup cap; no async global→LDS copy so
  load→VGPR→`ds_write`→barrier costs registers/issue; 128 B coalescing; register
  blocking costs occupancy; fdot2 is only ~73–84% of issue because of LDS-read
  instruction overhead; `ds_read_b32` should be `ds_read_b128`.
- Numerics: fdot2 rounds inputs to fp16 (overflow > 65504), no native bf16 dot;
  sdot4 exact i32 (safe K < ~131k worst case); sdot8 needs int4 *activations*
  (usually unacceptable for weight-only — dequant int4→fp16 instead).
- Expect 35–55% of peak (9–14.5 TFLOPS) for a strong fp16 GEMM, 25–40% for a
  first custom kernel; M=1..16 memory-bound (384 GB/s DRAM, ridge ≈ 69 FLOP/B).
- Recommendation: rocBLAS/TunableOp for dense prefill, custom HIP for skinny /
  fused-quant; Triton `tl.dot` prototype (`num_stages=1`, M≥16); gfx1031 usually
  borrows gfx1030 binaries via `HSA_OVERRIDE_GFX_VERSION=10.3.0`.
- Suspect in Side A: "second engine", "dp4a", "int4 = 8× fp32 without int4
  activations", "wave64 = +36% on GEMM", "IC bandwidth = GEMM speed", gfx1030
  numbers quoted as gfx1031 facts.

## Adjudication against measurements on the RX 6700 XT (gfx1031)

| Claim | Verdict | Evidence (this repo) |
|---|---|---|
| No dormant matrix engine; dots are the engine | **Side B right** | 5 kernels; all arithmetic is `v_dot*`; no other unit used for MACs |
| Dot family full-rate and worth using | **Both right** | f16 14.76 TF = 59.5% of 24.8 TF peak; i8 28.72 TO = 57.9% of 49.6 TO; i4 41.40 TO = 41.7% of 99.3 TO |
| 4×8 register tile, padded LDS stride, double buffering | **Side A right** | `docs/SHERLOCK-REPORT.md`: 180-instr hot loop per 128 dots, 3× `ds_read_b128`/kp, 7 waves/SIMD |
| fdot2 only ~73–84% of issue due to LDS reads | **Right, and the real ceiling** | 128 dots / 180 instr = 71% dot fraction; ×0.86 dot issue = ~61% ceiling → 59.5% achieved f16; i8 57.9% vs ~65% |
| 17–19 TFLOPS fp16 realistic | **Too optimistic for this structure** | Needs fewer non-dot instructions (wave64, bigger lane tile) — next experiment |
| Expected 35–55% peak for strong fp16 GEMM | **Slightly pessimistic** | 59.5% achieved at 4096³; 55.4% at 2048³ |
| "Int4 = 8× fp32" without int4 activations | **Caveat valid** | sdot8 kernel is exact and fast (41.4 TO) but requires int4 on both sides; for weight-only W4 dequant→fp16 or W4A8 sdot4 is the practical path |
| Infinity Cache "leverage": 96 MiB L3, no scratchpad | **Side B right in mechanism** | swizzle group_m=4 gives 13.96 / 14.84 TF vs 13.38 / 14.81 unszwizzled (≈ +2–4%, within noise direction); 3072³ (72 MiB, fits IC) and 4096³ (128 MiB, exceeds) both ~41 TO i4 / ~14.6 TF f16 → compute/issue-bound, not DRAM-bound |
| 3D units (TMUs/ROPs/ray accel) as extra engines | **Side B right** | fixed-function; cannot MAC. The "3D" shader cores are the same 80 SIMD32 VALU already saturated by HIP compute kernels; Vulkan/D3D12 compute reaches the same units with *less* dot access (no fdot2/sdot8 intrinsics) |
| Cooperative "one accumulator group" is better | **Refuted by experiment** | 1-group/lane @ 16 waves/block (11 waves/SIMD occupancy) = 17.15 TO vs 4-group/lane @ 4 waves (7 waves/SIMD) = 40.92 TO at 4096³ — 2.4× slower due to 4× LDS instr/dot and 4× less ILP |
| A real limit: 64 KiB LDS/workgroup, no async copy | **Right** | used 17,408 B (2×[kp][row]) and 8,704 B; double-buffer via VGPR staging |

**Bottom line:** Side B is right that there is no hidden matrix unit and no
"3D" shortcut — but Side A's constructive design (cooperative lane tiles around
the VOP3P dot family, fed from conflict-free double-buffered LDS) is what
delivers the numbers: ~60% of the dot-instruction peak for fp16/i8, 42% for
int4, with a measured 2.4× advantage for multiple accumulator groups per lane
over a single accumulated group with more waves.
