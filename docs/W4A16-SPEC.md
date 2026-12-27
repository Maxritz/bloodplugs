# W4A16 Engineering Specification — Weight-only INT4 × FP16 Cooperative Matrix Path

**Status:** Phase 0 packer, Phase 1 baseline GEMM, Phase 3 decode/batched GEMV and Phase 4 C ABI integration with layout-aware dispatch implemented and measured (see §13–§15); small-M tile, kernel registry/performance-profile store, shape/layout-aware planner (§20) and real-model transformer projection validation (§21) complete; Phase 2 large-GEMM tuning and end-to-end W4A16 quality (PPL/KL) pending; production dispatch unchanged pending promotion approval
**Target:** AMD RX 6700 XT / Navi 22 (`gfx1031`), 80 SIMD32 @ 2424 MHz, 96 MiB Infinity Cache, 384 GB/s theoretical DRAM
**Host stack:** Blood 0.0.25 cdylib, ROCm 10 `amdhip64_7.dll`, Windows
**Related:** [`README.md`](../README.md), [`SHERLOCK-REPORT.md`](SHERLOCK-REPORT.md), `kernels/gemm.hip`

---

## 1. Purpose and scope

Add a **weight-only INT4, FP16-activation** mixed-precision matrix path:

- **GEMM (prefill, M ≥ 64):** `C[M,N] = A_fp16[M,K] @ dequant(W_int4[N,K])^T`
- **GEMV / multi-token decode (small M):** the same operation with M ∈ {1, 2, 4, 8, 16, 32}, where weights are streamed from HBM/Infinity Cache and reused across tokens.

The INT4 `v_dot8_i32_i4` path is untouched: W4A16 is a separate FP16-accumulator engine built on `v_dot2_f32_f16`. The weight bytes are 0.5 B/weight (plus group metadata) instead of 2 B/weight for FP16, so the practical value is **4× smaller weight storage / traffic** and a realistic path for weight-only quantized LLMs, not beating the 99.3 TOPS INT4 peak.

**In scope (v1):**

- Signed and unsigned 4-bit weights, per-group scales and integer zero points (group size 32/64/128 along K).
- Fused unpack + dequantisation **inside the kernel** (never materialise the whole FP16 weight tensor).
- Fused FP16 activation load, `v_dot2_f32_f16` accumulation in FP32, FP32 output.
- Dedicated prefill GEMM kernel and decode/multi-token GEMV kernel.
- Exactness harness, round-robin benchmark, transformer-shaped benchmark suite, dispatch gate.

**Out of scope (v1, reserved for later):**

- Weight-only **per-channel** scales (group size K); only per-group is needed first.
- FP8/INT8 activations (W4A8) or INT4 activations (W4A4) — separate paths, separate format flag.
- Fused bias / activation / SiLU (kept as a follow-up once the base kernel passes).
- Fused attention kernel; transformer benchmarks call the existing attention path for now.
- GDS/GWS coordination (unavailable on this Windows ROCm stack — see README).
- Unpacking weights to FP16 in global memory before GEMM.

**Success definition:** a repeatable, exactness-gated W4A16 GEMM and decode path that reduces weight traffic ~4× relative to FP16 GEMM, reaches the acceptance targets in §9 on transformer shapes, and does not disturb the frozen `gemm_nt_i4_c8_kernel` production path.

---

## 2. Data format specification

### 2.1 Notation

- `M` output rows (tokens), `N` output columns, `K` reduction dimension.
- `G` quantisation group size along K; `G ∈ {32, 64, 128}`; fast path requires `K % 32 == 0` and `K % G == 0` (so `N_groups = K / G`).
- `u[n,k] ∈ [0,15]` unsigned 4-bit code stored in packed weight storage.

### 2.2 Supported quantisation modes

All modes are unified at the kernel by treating every nibble as an **offset-binary unsigned code** and using a per-group integer zero point `z ∈ [0,15]`:

```
w_f16[n,k] = rn_f16( s[n, k/G] * (u_ob[n,k] - z[n, k/G]) )
```

where `rn_f16` is round-to-nearest-even to IEEE binary16, `s` is a finite FP16 scale, and `u - z` is an exact integer in [-15, 15] (exactly representable in FP16).

| Mode flag | Caller weight interpretation | Conversion in kernel | Zero-point mapping |
|---|---|---|---|
| `BP_W4_UNSIGNED` | unsigned nibble `u ∈ [0,15]` | none | `z = zero[n,g]` |
| `BP_W4_SYMMETRIC` | offset-binary nibble with fixed zero point 8 (or signed `q = u - 8`) | none | `z = 8` (stored zero ignored / optional) |
| `BP_W4_SIGNED_TC` | two's-complement signed nibble `q ∈ [-8,7]` | XOR packed dword with `0x88888888` → `u_ob = q + 8` | `z = zero_signed[n,g] + 8` (symmetric signed uses `z = 8`) |

The host packer may instead pre-convert signed two's-complement nibbles to offset-binary once at load time; both are numerically identical. The kernel flag chooses whether the per-dword XOR is required.

**Precision of scales and zeros:**
- `s`: IEEE FP16 (canonical). `s > 0` finite; zero scale is allowed and yields zero weights.
- `z`: integer-valued in `[0,15]`, stored per group as FP16 in the canonical layout (simpler) or as `uint8`/`uint4` in an optimized packed metadata layout (optional later). The kernel always uses the exact integer value.
- No FP32 scales in v1 (a future `BP_W4_SCALE_F32` flag can be added; it would need a different dequant instruction sequence).

### 2.3 Canonical packed weight layout (`BP_W4_PAIR_INTERLEAVED`)

The kernel unpack instruction sequence (`LOP3` + `v_pk_add_f16` + `v_pk_mul_f16`) extracts adjacent K-pairs with one op per pair. To make that possible without extra shuffles, **the packed weight layout is pair-interleaved at 8-K granularity**, not natural nibble order.

For each row `n`, the packed row has `K/2` bytes (`KB = K/2`, 16-byte aligned when `K % 32 == 0`). Each 32-bit dword holds 8 consecutive K elements `k0..k7` in this nibble order (low-to-high bit positions 0, 4, 8, 12, 16, 20, 24, 28):

```
bits  0.. 3 = u[k0]     bits 16..19 = u[k1]
bits  4.. 7 = u[k2]     bits 20..23 = u[k3]
bits  8..11 = u[k4]     bits 24..27 = u[k5]
bits 12..15 = u[k6]     bits 28..31 = u[k7]
```

Equivalently, the dword bytes are:

```
byte0 = u[k0] | (u[k2] << 4)
byte1 = u[k4] | (u[k6] << 4)
byte2 = u[k1] | (u[k3] << 4)
byte3 = u[k5] | (u[k7] << 4)
```

Why: for pair `p ∈ {0,1,2,3}`, after shifting the dword right by `4p`, mask `0x000F000F` selects `(u[k_{2p}], u[k_{2p+1}])` into the low/high 16-bit halves; OR-ing `0x64006400` builds the two FP16 values `1024 + u` in one `v_lop3_b32`. The result is a packed FP16 K-pair ready for `v_pk_add_f16`, `v_pk_mul_f16`, and `v_dot2_f32_f16` in the correct K order.

A natural-order row-major packer (low nibble = even k) is **not** directly kernel-compatible; the loader/packer must emit this layout once when weights are loaded. The transform is a fixed byte/nibble permutation within each 8-K block and costs negligible time vs inference; the reference packer and unpacker live in `tests/w4a16_ref.py`.

### 2.4 Activation and output layouts

| Tensor | Layout | Alignment | Notes |
|---|---|---|---|
| `A` (activations) | row-major `[M, K]`, FP16 | 16-byte aligned rows, `K % 32 == 0` | Same as existing f16 GEMM A |
| `W` packed | row-major `[N, K/2]` bytes, pair-interleaved | 16-byte aligned rows | 0.5 B/weight |
| `scales` | **two supported layouts** (same byte length `N*K/G*2`): transposed `[K/G, N]` (`scales[g*N+n]`, default; coalesced 64-row tile loads for GEMM); row-major `[N, K/G]` with flags bit 2 `BP_W4_META_ROW=4` (`scales[n*G+g]`, coalesced 32-group loads for GEMV) | 2-byte aligned | GEMM uses transposed; GEMV measured 1.5–1.8× faster with row-major metadata (transposed gathers 32 cache lines per warp load). Host packer can emit either/both; both layouts are validated by exactness tests. |
| `zeros` | same layout as `scales` | 2-byte aligned | omitted/ignored for `BP_W4_SYMMETRIC` (z fixed 8); for `BP_W4_SIGNED_TC` holds offset-binary `z_ob` |
| `C` | row-major `[M, N]` FP32 (v1) | 4-byte aligned | FP16 output via a later flag; not v1 |

### 2.5 Weight storage overhead

| Group size G | Weights only | + FP16 scale (symmetric) | + FP16 scale & zero (asymmetric) | + scale & uint8 zero |
|---|---:|---:|---:|---:|
| 32 | 4.00 bpw | 4.50 bpw | 5.00 bpw | 4.75 bpw |
| 64 | 4.00 bpw | 4.25 bpw | 4.50 bpw | 4.375 bpw |
| 128 | 4.00 bpw | 4.125 bpw | 4.25 bpw | 4.1875 bpw |

Reference: full FP16 weights are 16 bpw. Even G=32 asymmetric is 5.0 bpw, a **3.2×** weight-size reduction vs FP16. Default recommendation: **G=32** matches `BK=32` (one group per K stage per N row, no cross-stage scale logic); G=64/128 reduce metadata traffic for large-M GEMM where accuracy allows.

### 2.6 Kernel-friendly scale staging

For the GEMM kernel (`BK = 32`, `G = 32`):

- One N row's 32 weights in a K stage belong to exactly one group.
- Each N-row group has one FP16 scale and one reference offset `-(1024 + z)` FP16, both splatted to the high and low halves for packed ops.
- Scales/zeros are staged in a tiny double-buffered LDS region (`sS[2][64]`, `sO[2][64]`, 256 B/stage) next to `sA`/`sB`, or loaded into per-thread VGPRs before the stage loop. For G=64/128 a stage spans 2/4 K stages; the group parameters are reloaded only on group boundaries (loop logic must keep the same group across stages).
- The transposed `[K/G, N]` metadata layout makes the 64-row tile/group access contiguous (128 B per array per tile) and avoids fetching a full cache line per row from a row-major `[N, K/G]` layout. The Phase 1 baseline reads the scale/offset directly from global (transposed) during the stage loader; LDS staging remains an option if profiling shows latency.
- Recommended: start with G=32 direct mapping, then add G=64/128 as a compile-time/runtime switch only if benchmarked beneficial.

---

## 3. Numerics and correctness requirements

### 3.1 Reference semantics

For validation, define two references:

1. **Dequantised-FP16 reference (kernel-exactness reference):**
   ```
   W16[n,k] = rn_f16( s[n,k/G] * (u_ob[n,k] - z[n,k/G]) )
   R16 = float64(A_fp16) @ float64(W16)^T
   ```
   The kernel must reproduce `R16` within FP32 accumulation order tolerance.
2. **FP32-dequant reference (end-to-end accuracy):**
   ```
   W32[n,k] = float32(s) * float32(u_ob - z)      // no intermediate FP16 weight rounding
   R32 = float64(A_fp16) @ float64(W32)^T
   ```
   Used to quantify W4A16 accuracy vs unquantised dequant math.

### 3.2 Accumulation and rounding

- Dot product: `v_dot2_f32_f16` — each instruction computes `a0*w0 + a1*w1 + acc` in FP32 (`D.f32 = S0.f16[0]*S1.f16[0] + S0.f16[1]*S1.f16[1] + S2.f32`), accumulating across all K-pairs in FP32.
- Dequantisation is **fused into the B staging path**:
  1. Extract `1024 + u` as FP16 (exact) and subtract `1024 + z` with `v_pk_add_f16` → exact integer `(u - z)` in FP16 (exact in [-15,15]).
  2. Multiply by scale with `v_pk_mul_f16` → `rn_f16(s * (u - z))`.
- FP16 dequantisation (not FP32) is the canonical semantics for v1 because it maps directly to packed FP16 ops and matches typical weight-only inference kernels. The alternative `v_pk_fma_f16` bias formulation (`(1024+u)*s - (1024+z)*s`) is **rejected for the primary path** because FP16 cancellation of the 1024·s term causes ~1e-2 relative weight errors for small weights; only the subtract-then-multiply sequence is canonical.
- Accumulation order differs from NumPy/FP64 order; accept only within the tolerances below. No deterministic guarantee across different tile configurations; repeated runs with the same config must be **bitwise deterministic** (no atomics, fixed grid/swizzle).

### 3.3 Required accuracy tests and tolerances

Test distributions: random normal activations (`std=1`), weights generated from N(0,1), quantised with realistic scales (group max / 7, clipped to FP16 normal range), plus edge cases (all zeros, alternating ±max, scale powers of two, zero point 0 and 15, K tails). `K` up to 16384, `M,N` ragged (e.g. 65×33×512, 130×257×1024).

For every element `(i,j)`:

| Check | Requirement |
|---|---|
| Kernel vs FP64 `R16` | `|C - R16| <= max(atol, 5e-5 * max_abs_R16)` where `atol = 1e-5 * (1 + max_abs_R16)`; plus RMS relative error ≤ `2e-4` |
| Kernel vs FP64 `R32` | RMS relative error ≤ `1e-3`; cosine similarity ≥ `0.9999`; no element with `|C - R32| > 5e-3 * max_abs_R32` unless near-zero cancellation (report max/RMS separately) |
| Exactness spot checks | When `s` is a power of two and `u-z` integers, `W16` is exact; kernel vs `R16` passes the tight bound |
| Determinism | Two consecutive runs on the same shape/config produce bit-identical `C` (memcmp) |
| Special values | Finite inputs ⇒ finite outputs; zero scale ⇒ zero contribution; no NaN/Inf in test ranges; document overflow behavior (IEEE FP32 accumulation) |
| Ragged shapes | M and N not multiples of tile size, K multiples of 32; bounds-safe (no OOB reads/writes, no NaN from uninitialised lanes) |
| Alignment/validation | Unsupported `K % 32 != 0`, `K % G != 0`, null pointers, wrong lengths, misaligned A/W rows return a negative error (see §7) |

FP16 denormal/FTZ behaviour must be measured and documented; tests use normal-range scales/weights. If a future variant dequantises in FP32 or uses FP32 scales, it must be a new format flag with its own reference; it may not silently change `rn_f16` semantics.

### 3.4 Error classification / failure handling

- Host validation (arg sizes, alignment, group size, flags) returns `-1`/`-2` (see existing error codes); no kernel launch.
- Kernel must never read outside `A`, `W`, `scales`, `zeros`, or write outside `C` (ragged bounds checked exactly like production f16 kernel).
- All kernels are pure global-memory reads/writes; **no GDS/GWS**, no cross-workgroup synchronisation, no atomics in v1.

---

## 4. RDNA2 instruction mapping

### 4.1 Arithmetic ceiling

RDNA2 has one issue slot per SIMD32, no dual issue, no VOPD (RDNA3 only); DPP is not available on VOP3P dot instructions. FP16 dot2 peak:

```
80 SIMD32 × 32 lanes × 2 MACs/lane × 2 ops/MAC × 2.424 GHz = 24.82 TFLOPS
```

W4A16 cannot exceed the dot2 peak regardless of how cheap the weight fetch becomes. A realistic target is **55–70% of peak** on prefill after dequantisation/issue-slot overhead (13.6–17.4 TFLOPS); the existing f16 GEMM reaches ~14.5–14.7 TFLOPS (59%) with 180 instructions per 128 dots.

### 4.2 Dequantisation micro-sequence (per packed dword, 8 weights/lane)

Input: `x` = one packed pair-interleaved dword (optional `x ^= 0x88888888` for `BP_W4_SIGNED_TC`), group scale `s` and offset `off = -(1024 + z)` splatted into both FP16 halves (or packed via `v_perm_b32` / loaded duplicated).

| Step | Instruction | Count per dword | Result |
|---|---|---:|---|
| 0 | `v_xor_b32 x, x, 0x88888888` (signed TC only) | 0 or 1 | offset-binary nibbles |
| 1 | shifts `t_p = x >> (4p)`, p=1..3 (`v_lshrrev_b32`) | 3 | align pairs p=1..3; p=0 uses `x` |
| 2 | `v_lop3_b32 t_p, 0x000F000F, 0x64006400` for p=0..3 | 4 | packed `(fp16(1024+u_even), fp16(1024+u_odd))` |
| 3 | `v_pk_add_f16 t_p, off` for p=0..3 | 4 | exact packed FP16 `(u_even - z, u_odd - z)` |
| 4 | `v_pk_mul_f16 t_p, scale_splat` for p=0..3 | 4 | dequantised packed FP16 K-pair |

Total: **15 VALU instructions per 8 weights/lane** (16 with signed-TC XOR). One wave instruction processes 32 lanes × 2 FP16 values; 256 weights per 15 wave instructions (0.0586 instructions/weight at wave level; 1.9 instructions/weight/lane).

Instruction alternatives considered/rejected:
- `v_cvt_f16_i16` per element: 1 weight per lane-instruction for conversion plus extract/shift, ~2–3× more instructions than the packed sequence.
- `v_pk_fma_f16` on `(1024+u)` directly with `bias = -z*s`: cancellation loses precision in FP16 (see §3.2).
- `v_dot2` on raw int4/packed nibbles: no such RDNA2 instruction; only `v_dot8_i32_i4` exists for INT4×INT4 integer math.

### 4.3 Prefill GEMM kernel mapping (baseline: `gemm_nt_w4a16_kernel`)

Start from the production f16 kernel geometry so correctness and resource behavior are inherited:

| Parameter | Value | Rationale |
|---|---|---|
| Output tile | 64 × 64, 128 threads = 4 waves | Same as `gemm_nt_f16_kernel`; lane tile 4 rows × 8 cols = 32 FP32 accumulators; waves 2×2 of 32×32 |
| K stage (BK) | 32 elements = 16 k-pairs (`kp`) | Matches existing `F16_KP=16`; one group at G=32 |
| A stage | FP16 `[64, 32]` = 4,096 B | `global_load_dwordx4` (2 per thread per stage, 8 dwords/thread) |
| B stage (packed) | INT4 `[64, 16 B]` = 1,024 B | 8 B/thread (`uint2`, 2 dwords = 16 weights) loaded by all 128 threads |
| B stage (dequantised) | FP16 `[64, 32]` in LDS = 4,096 B | 16 weights/thread expanded to 8 packed FP16 dwords |
| Metadata | scales+offsets per row/group: 64 × 2 FP16 × 2 buffers ≈ 512 B | LDS staged or register-preloaded |
| LDS layout | `sA[2][16][68]`, `sB[2][16][68]` dwords (stride 68) + metadata | 17,408 B + ≤512 B = ~17,920 B → 7 blocks/WGP = 7 waves/SIMD |
| Pipeline | Prologue load/dequant stage 0 → barrier; loop: issue A load + B packed load for stage ks+1, compute stage ks (`16 kp × 32 fdot2` per lane), dequant B(ks+1) into VGPRs, store LDS alternate, 1 barrier; epilogue compute last stage | Same 1-barrier double-buffer as f16; global B load overlaps compute |
| VGPR target | ≤ 128 (hard stop > 144) | Preserve 7 waves/SIMD; f16 baseline is 117 VGPR; B dequant adds ~4–8 staging regs |
| LDS banks | Stride 68/68; verify no staging store conflicts in `build/*.s` | Proven for f16; must re-verify dequant store pattern (B writes 16 dwords/row across kp, same pattern as f16) |
| Epilogue | Vectorised FP32 stores (`float4` where N and alignment allow), guarded for ragged M/N | Reuse c8's 16-byte vector epilogue pattern |

**Thread work balance per K stage (per thread):**

- A load: 8 dwords (2 `uint4`) = 32 B; no conversion.
- B load: 2 packed dwords (8 B) from one N row (16 weights = half of a G=32 group); load row scale + offset (2 shared per row, L1/IC cached or LDS-staged).
- Dequant: 2 dwords × 15–16 instr = 30–32 VALU instructions; write 8 packed FP16 dwords to `sB[kp][row]`.
- Compute: 16 kp × (1 `uint4` A read + 2 `uint4` B reads + 32 `v_dot2_f32_f16`) = 512 dot instructions per wave per stage; 4 waves = 2,048 dot issue slots per block-stage.
- Dequant issue slots across 4 waves: ~4 × 32 = 128 → **≈6.25%** of dot issue slots at G=32; plus ~32 LDS store slots and ~10 global load slots, ~10–15 wait/loop/barrier slots.
- Expected steady-state loss vs f16: ~7–10% issue slots; initial target is ≥ 85% of frozen f16 GEMM throughput on the same shape, with a stretch goal of closing the gap through scheduling and c8-style epilogue/unroll improvements.

**Predicted resource/performance envelope (baseline 64×64):**

| Quantity | Estimate / requirement |
|---|---|
| VGPR | 121–133 target (hard cap 144; if >144 occupancy drops from 7 to 6 waves/SIMD) |
| LDS | ~17,920 B (7 blocks/WGP) |
| Static dequant overhead | ~6–10% of issue slots |
| Prefill target | ≥ 12.0 TFLOPS on 4096³ (48% of dot2 peak) initial; stretch 15–16 TFLOPS with c8-style scheduling |
| Comparison gate | ≥ 0.85× frozen `gemm_nt_f16_kernel` on identical shapes (same run) with weight traffic 3.2–4× lower |

### 4.4 Decode / multi-token GEMV kernel mapping (`gemv_nt_w4a16_kernel`)

For M ∈ {1,2,4,8,16,32}, do not use the 64×64 GEMM tile (it reads 64× more weights than needed and wastes rows). Use a wave-per-row GEMV family derived from the existing `gemv_nt_{f16,i8,i4}_kernel`:

- **One wave (32 lanes) owns one or more N rows**; each lane loads 16 B = 32 INT4 weights = one G=32 group (`uint4`; 512 B per wave load = 1,024 weights across the wave). Per lane: 4 packed dwords → 4 × 15–16 = 60–64 dequant instructions; produces 16 packed FP16 K-pair dwords (32 weights).
- **Activations:** X for MT tokens staged in dynamic LDS (MT × K chunk FP16), or kept in registers; each lane reads its K-pair of X for all MT tokens.
- **Dot products:** for each token t in 0..MT-1, 16 `v_dot2_f32_f16` per lane over the 32 weights (or 32 MACs × MT tokens = 16·MT dot instructions per lane vs 60–64 dequant instructions). Accumulate FP32 per token per row; reduce across the 32 lanes with `__shfl_xor` (5 steps) or LDS/DPP-free shuffle; write MT outputs per row.
- **MT batching:** `MT ∈ {1,2,4,8,16,32}` as a template/runtime switch. Weights are fetched and dequantised once per MT tokens; dot work scales with MT while dequant and weight traffic stay constant. At MT=1 the kernel is memory/dequant-issue bound; at MT=8/16 dot instructions begin to dominate. Choose the GEMV→GEMM crossover empirically (expected M=16–32).
- **Memory-level parallelism:** multiple independent row chunks per wave/loop unrolled prefetch (2–4 uint4 in flight), N-row traversal contiguous for Infinity Cache/DRAM coalescing, weights streamed once per call; avoid occupancy loss (existing GEMV uses ~54 VGPR).
- **K tails:** fast path requires `K % 32 == 0`; scalar/guarded tail for final partial 32-element chunk (mask A/B elements beyond K) may be added after the aligned path passes; v1 host rejects `K % 32 != 0` (documented error).
- **Output:** FP32 `[M,N]` row-major. For MT=1, measured metric is packed-weight effective bandwidth `bytes_weight_packed / time` and equivalent FP16 GB/s; for MT>1 also report tokens/s and useful TFLOPS.

**Expected bottleneck analysis (M=1, N=K=5120, 12.5 MiB packed + 0.39 MiB metadata @ G=32 symmetric):**

- Weight bytes: ~12.9 MiB. At 384 GB/s → ~35 µs floor; at current i4 GEMV level (238 GB/s packed) → ~57 µs.
- Total VALU instructions per wave-row: for 5120 K, 160 groups × (64 dequant + 16 dot) = 12,800 instructions per row? (Per lane instruction counts above are wave instructions; total wave work is 160 loads of 32 weights → 160 × (64 dequant + 16·MT dot)). At MT=1, dequant:dot = 4:1; at MT=8, 1:2. This is why multi-token matters.
- Initial target: **M=1 5120² ≤ 70 µs** (≥ 190 GB/s packed weight bandwidth; ≥ 4.5× lower time than a 50 MiB FP16 GEMV at 461 GB/s is not required; compare against same-run f16 GEMV and i4 GEMV); stretch ≤ 45 µs (≥ 290 GB/s packed). Multi-token targets: see §9.

### 4.5 Occupancy and compile flags

- Compile with the production flag set: `--offload-arch=gfx1031 --cuda-device-only -O3 -mllvm -amdgpu-skip-cache-invalidations`; use the SSA machine scheduler (`-mllvm -amdgpu-use-ssa-machine-scheduler`) for experiments that exceed VGPR budget, as with v5–v7.
- Inspect `build/*.s` before GPU runs: record VGPR (16-reg granule allocation), LDS, spills, static dot/dequant instruction counts, LDS bank conflict pattern; reject any variant with spills or >144 VGPR without a measured occupancy win.
- Keep W4A16 kernels in a separate file `kernels/w4a16.hip` and a separate isolated build target `tools/build_w4a16.ps1`; do not embed into `src/kernel_blob.blood` until acceptance gates in §9 pass.

---

## 5. Kernel architecture and pipeline

### 5.1 GEMM pipeline (prefill, 64×64 tile)

```mermaid
flowchart LR
    P["prologue: load A0 fp16 -> VGPRs; load W0 packed -> dequant -> sB buf0; stage scales; barrier"]
    L["issue A(ks+1) global_load_dwordx4 + W(ks+1) packed uint2 loads"]
    C["compute stage ks: 16 kp x (A b128 + 2x B b128 + 32 v_dot2_f32_f16)"]
    D["dequant W(ks+1): LOP3 -> pk_add -> pk_mul -> packed FP16 K-pairs"]
    S["store sA/sB alternate buffer + metadata; s_barrier"]
    N{"ks+1 < K/32?"}
    E["epilogue: compute last stage; vectorised FP32 stores with M/N guards"]
    P --> L --> C --> D --> S --> N
    N -->|yes| L
    N -->|no| E
```

Key properties:
- **Double-buffered LDS** (`sA[2]`, `sB[2]`), one `s_barrier` per K stage; global load of stage ks+1 overlaps compute of stage ks; dequant of W(ks+1) happens after the dot loop in VGPRs before the LDS store.
- **Swizzle:** reuse existing `group_m` tile rasterisation (`group_m=4` default, clamped to M tiles) for Infinity Cache locality; W4A16 weight working set is 4× smaller than FP16, so Infinity Cache hits improve further.
- **Ragged handling:** exact production bounds guards in loads (clamp row to M-1/N-1 and zero-fill OOB lanes as the f16 kernel does) and guarded epilogue; no dummy reads that could fault.
- **Host grid:** `grid.x = ceil(N/64)`, `grid.y = ceil(M/64)` (same as f16); swizzle computed in kernel from `group_m`.
- **Vector output:** FP32 epilogue can store 4 floats (`float4`) when `N % 4 == 0` and aligned, else scalar guards; mirrors c8 epilogue.

### 5.2 GEMV / multi-token pipeline

```mermaid
flowchart LR
    X["stage X activations for MT tokens into dynamic LDS (K chunk)"]
    WL["each lane loads 16B packed W = 32 int4 weights (uint4)"]
    DQ["dequant 4 dwords: 4x15-16 instr -> 16 packed FP16 K-pairs"]
    DOT["for t in 0..MT-1: 16x v_dot2_f32_f16(acc_t, X_t_pair, W_pair)"]
    RED["shuffle reduction across 32 lanes; store MT FP32 outputs"]
    X --> WL --> DQ --> DOT --> RED
```

- Grid: `grid.x = ceil(N / rows_per_wave_group)` (one wave per N row or per few rows; rows_per_wave chosen by template to balance wave count vs reduction), `blockDim.x = 128` or 256 (4–8 waves) depending on occupancy; x dimension for M tokens is handled inside the kernel per `MT` (not via grid.y) so weights are reused across tokens.
- Pipeline: prefetch next weight `uint4` into registers while dequantising/computing current; X loads via LDS broadcast; reduction via `__shfl_xor` with minimal sync.
- For MT=16/32, evaluate whether a small-tile W4A16 GEMM (e.g. M=32 padded) is faster than GEMV; dispatch threshold is measured, not assumed.

### 5.3 Proposed source and test layout

| File | Purpose |
|---|---|
| `kernels/w4a16.hip` | `gemm_nt_w4a16_kernel` (64×64 baseline, template/flag variants), `gemv_nt_w4a16_kernel` (MT templates), isolated from production blob |
| `tools/build_w4a16.ps1` | Compile `kernels/w4a16.hip` → `build/w4a16_gfx1031.hsaco` + `.s`, resource report (VGPR/LDS/spills/static instruction stats) |
| `tests/w4a16_ref.py` | Reference packer (natural/signed → canonical pair-interleaved), dequant reference (FP16 and FP32), FP64 matmul reference, error tolerances |
| `tests/w4a16_probe.py` | Exactness + round-robin benchmark: GEMM prefill shapes, ragged cases, determinism, error checks; stores raw output in `docs/w4a16-probe-output.txt` |
| `tests/w4a16_gemv_probe.py` | GEMV/multi-token exactness + MT sweep M=1..32; effective packed GB/s and tokens/s; `docs/w4a16-gemv-probe-output.txt` |
| `tests/w4a16_transformer_bench.py` | Layer-level shapes: QKV/O/gate/up/down projections at decode/prefill M; end-to-end tokens/s; `docs/w4a16-transformer-bench-output.txt` |
| `src/lib.blood` (+ `src/hip_bridge.c`) | Later integration only: C ABI entries, dispatch gating, kernel IDs; not touched until gates pass |

---

## 6. Proposed C ABI (integration phase, after kernel gates pass)

Implemented as a separate, opt-in C ABI (Phase 4). The existing FP16/INT8/INT16/INT4 exports and the production `src/kernel_blob.blood` module are unchanged; W4A16 lives in its own on-demand module `src/w4a16_blob.blood` and is disabled until `bloodplugs_set_w4a16_enabled(1)` is called.

```c
/* Flags (bits 0-1 = mode, bit 2 = metadata layout; values 0..7 only) */
#define BP_W4_UNSIGNED   0u   /* u in [0,15], w = s*(u - z) */
#define BP_W4_SYMMETRIC  1u   /* fixed z = 8 (zeros ignored, must still be supplied) */
#define BP_W4_SIGNED_TC  2u   /* signed two's-complement nibbles q in [-8,7] */
#define BP_W4_META_ROW   4u   /* scales/zeros row-major [N,K/32] -> GEMV path;
                                 default transposed [K/32,N] -> GEMM path */

uint64_t bloodplugs_set_w4a16_enabled(uint64_t v);   /* default 0; returns old value */

/* Host-buffer API: copies in -> launch -> sync -> copy out */
int32_t bloodplugs_gemm_w4a16(
    const blood_f16 *a, size_t a_len,              /* [M,K] fp16 */
    const uint8_t   *w, size_t w_len,              /* [N,K/2] canonical pair-interleaved */
    const blood_f16 *scales, size_t scales_len,    /* metadata in the layout selected by flags bit 2 */
    const blood_f16 *zeros, size_t zeros_len,      /* same layout/length as scales (required) */
    float *c, size_t c_len,                        /* [M,N] fp32 */
    uint64_t m, uint64_t n, uint64_t k,
    uint64_t group_size, uint64_t flags);

int32_t bloodplugs_gemm_w4a16_ex(/* same + uint64_t group_m */);

/* Device-resident API */
int32_t bloodplugs_dev_gemm_w4a16(
    uint64_t a, uint64_t w, uint64_t scales, uint64_t zeros, uint64_t c,
    uint64_t m, uint64_t n, uint64_t k, uint64_t group_size, uint64_t flags);
int32_t bloodplugs_dev_gemm_w4a16_ex(/* same + uint64_t group_m */);
```

Validation and dispatch as implemented:
- Feature flag: all W4A16 entry points return `ERR_ARGS (-1)` until `bloodplugs_set_w4a16_enabled(1)`; disabled by default.
- `flags` in 0..7, mode `(flags & 3) != 3`; `group_size == 32` (only G=32 kernels exist); `k >= 32` and `k % 32 == 0`.
- Lengths: `a_len = m*k` f16 elements, `w_len = n*(k/2)` bytes, `scales_len = zeros_len = n*(k/32)` f16 elements, `c_len = m*n` f32 elements (`ERR_LENGTH -2` otherwise).
- Device pointers: non-null; `A`, `W` 16-byte aligned; `scales`/`zeros` 2-byte aligned; `C` 4-byte aligned.
- **Measured deterministic dispatch** (identical in launch path and `bloodplugs_w4a16_select_kernel`):
  - `M <= 4` and `gemv_mt(M) * ceil((K/2)/512)*512 * 4 <= 65536` → **GEMV path** (`gemv_nt_w4a16_kernel`). GEMV supports both metadata layouts (row-major is faster; transposed is still far faster than GEMM for M≤4).
  - Otherwise (`M >= 5`, including the measured M=8 boundary, or GEMV LDS overflow) → **GEMM path** (`gemm_nt_w4a16_kernel`, 64×64 tile, ragged M/N, requires **transposed** metadata).
  - Row-major metadata (`flags bit 2`) with `M >= 5` (or when GEMV LDS overflows) returns `ERR_ARGS (-1)`: the GEMM candidate needs transposed metadata and conversion/preparation is an explicit model-loading step. It is not silently routed to the ~2× slower M=8 GEMV path.
  - `bloodplugs_w4a16_select_kernel(m, n, k, group_size, flags) -> i32` exposes the pure planner decision: `12` = GEMM, `13` = GEMV (same values as bridge kernel ids), negative = error.
- Host API always requires non-null `zeros` of full length even for symmetric mode (contents ignored); this avoids nullable-slice FFI traps.
- `bloodplugs_matrix_unit_*` W4A16 modes are not yet added; existing modes unchanged.

---

## 7. Benchmark shapes and harness

### 7.1 Mandatory benchmark shape matrix

All timings use HIP events, device-resident buffers, warmup + 5 repeats × 15 launches, median of repeat minima **and** report full range/variance; exactness gate runs before timing and fails the script on mismatch. Comparable to `tests/i4_canonical_bench.py`. Also report a **sustained** throughput run (long loop, e.g. 200 ms continuous, mean over repeated windows) separately from best-case minima.

**A. Square/rectangular GEMM prefill (W4A16 GEMM kernel):**

| Shape | Purpose |
|---|---|
| 1024³, 2048³, 3072³, 4096³ | Direct comparison with f16 and c8 tables |
| 128×4096×4096 | Small-M prefill |
| 512×4096×4096 | Medium prefill |
| 2048×4096×4096 | Large prefill |
| 128×11008×4096 | LLM up/gate projection for M=128 |
| 512×11008×4096 | LLM up/gate projection for M=512 |
| 2048×11008×4096 | LLM up/gate projection for M=2048 |
| 128×4096×11008 | LLM down projection |
| 512×4096×11008 | LLM down projection |
| 2048×4096×11008 | LLM down projection |

**B. Multi-token decode (W4A16 GEMV vs GEMM crossover):**

N,K ∈ {(4096,4096), (11008,4096), (4096,11008), (5120,5120)}; M ∈ {1, 2, 4, 8, 16, 32}.

**C. Transformer layer benchmark (Phase 5, using W4A16 for weights):**

| Layer / test | Shape (per token batch) | Measures |
|---|---|---|
| QKV projection | M × (3·H) × H, e.g. H=4096 → N=12288, K=4096 | Prefill/decode GEMM/GEMV |
| Output projection | M × H × H (4096×4096) | GEMM/GEMV |
| Gate/up projection | 2 × (M × 11008 × 4096) | Large MLP GEMM + weight bandwidth |
| Down projection | M × 4096 × 11008 | Large K GEMM |
| Single-token decode | M=1 | tokens/s, weight GB/s |
| Multi-token decode | M=2,4,8,16,32 | tokens/s, weight reuse |
| Prefill | M=128, 512, 2048 | TFLOPS, prefill tokens/s |
| Attention (reference path) | standard causal attention | layer latency accounting only |
| Full layer | QKV + attention + O + MLP + norms/SiLU | end-to-end layer latency, kernel launch overhead, achieved memory bandwidth |

Report: kernel time (HIP events), wall time per call, tokens/s, prepacked weight GB/s, TFLOPS, launch count/overhead, and exactness status. Use realistic weight distributions: per-group quantisation of finite N(0,1)/uniform weights with group max scaling, plus real checkpoint tensors when available (dequantised reference; no model download required for the synthetic layer benchmark).

### 7.2 Reference baselines to measure in the same run

1. `gemm_nt_f16_kernel` with pre-dequantised FP16 weights (same A/C, 4× weight bytes) — direct throughput and traffic baseline.
2. Existing `gemv_nt_f16_kernel` and `gemv_nt_i4_kernel` for decode.
3. `torch`/rocBLAS fp16 GEMM where available (same machine, note session variance).
4. Optional host-side dequant + f16 GEMM total time (two kernels + intermediate FP16 buffer) to quantify the value of fused dequantisation.

---

## 8. Implementation phases

### Phase 0 — Format, packer, references (no GPU kernels)

- Implement `tests/w4a16_ref.py`: canonical pair-interleaved pack/unpack, all three modes, G=32/64/128, FP16 and FP32 dequant references, FP64 matmul, tolerance checks, synthetic quantised weight generator.
- Add unit tests for packer roundtrip (`pack(unpack(x)) == x`), nibble-order tests with hand-computed vectors, edge zero points 0/8/15, signed TC boundary values -8/-1/0/7.
- Gate: packer/reference tests pass on CPU.

### Phase 1 — Baseline W4A16 GEMM kernel

- `kernels/w4a16.hip`: 64×64, BK=32, 4 waves, double-buffered LDS stride 68, G=32 unsigned + symmetric; later G=64/128 and signed TC flag.
- `tools/build_w4a16.ps1` with resource/instruction census.
- Exactness on all shapes incl. ragged; VGPR ≤144, 0 spills, LDS ~17,920 B, occupancy 7 waves/SIMD.
- Gate: all correctness tests pass; benchmark baseline measured; target ≥12.0 TFLOPS on 4096³ and ≥0.85× f16 on same shapes; if below, analyze static issue mix and archive result before iterating.

### Phase 2 — Instruction schedule and tile optimization (only after Phase 1 gate)

- Measure issue-slot breakdown of the W4A16 hot loop from `build/*.s` (dot vs dequant vs LDS vs waits vs loop/barrier); optimize in this order:
  1. Hoist scale/offset splats, masks and constants into SGPR/registers; remove redundant shifts/loads.
  2. c8-style staging improvements: unguarded full-tile A loads, outer stage unroll ×2, full-KP unroll 4, vector epilogue; verify VGPR/occupancy.
  3. Optional 128×64 or 8×8-lane variants (64 accumulators) only if VGPR ≤ budget and measured win across 1024³–4096³ and transformer shapes; otherwise reject like v4.
- Gate: repeatable ≥3% improvement over Phase 1 with exactness unchanged; target 15–16 TFLOPS stretch on large prefill; never regress f16/c8 production paths.

### Phase 3 — Decode / multi-token GEMV

- `gemv_nt_w4a16_kernel` with MT templates 1,2,4,8,16,32; prefetch/MLP tuning; shuffle reduction; guarded tails; measure packed GB/s and tokens/s vs f16 GEMV and i4 GEMV.
- Determine GEMV↔GEMM crossover M from measurements.
- Gate: M=1 correctness + bandwidth target (initial ≥190 GB/s packed, stretch ≥290 GB/s); MT speedup scales with weights reuse; exactness all MT.

### Phase 4 — Integration and adaptive dispatch

- Add C ABI functions from §6, kernel IDs in `hip_bridge.c`, validation and dispatch in `lib.blood`; extend `bloodplugs_MatrixUnit` modes.
- Shape-aware dispatch: GEMV (M ≤ threshold), W4A16 GEMM (larger M); f16 fallback for unsupported format/alignment; keep c8 INT4 path independent.
- Add plugin-level tests in `tests/test_dll.py` or `tests/test_w4a16_dll.py`; rebuild blob only after all gates; keep experiment kernels out of production until then.

### Phase 5 — Transformer layer benchmarks and fusion

- Add `tests/w4a16_transformer_bench.py` with layer shapes, realistic quantised weights, decode/prefill tables, tokens/s; optionally fused bias/SiLU and attention integration after base matmul is stable.
- Gate: end-to-end layer benchmark shows expected weight bandwidth reduction and tokens/s improvement; document all results in `docs/w4a16-transformer-bench-output.txt` and README.

---

## 9. Acceptance criteria

### 9.1 Hard gates (all must pass before integration)

1. **Correctness:** every §3.3 test passes on first run for all supported modes/G and ragged shapes; `blood` native tests and existing DLL tests still pass (no regression in f16/i16/i8/i4).
2. **Determinism:** repeated runs bit-identical; no atomics/GDS/GWS; no spills; kernel memory access bounds-safe.
3. **Resource discipline:** W4A16 GEMM VGPR ≤144, 0 spills, LDS ≤ 18,432 B (7 waves/SIMD target), combine/fused path launch count 1 per GEMM (decode: 1 per GEMV call).
4. **Benchmark exactness gate:** W4A16 benchmark scripts raise on mismatch and run before timing; documented raw logs and ranges.
5. **No production disturbance:** `gemm_nt_i4_c8_kernel` blob/resource/benchmark unchanged; W4A16 isolated until Phase 4.

### 9.2 Performance targets (initial / stretch)

| Path | Shape(s) | Initial target | Stretch target | Comparator |
|---|---|---|---|---|
| W4A16 GEMM | 4096³ (prefill) | ≥ 12.0 TFLOPS (48% dot2 peak) | ≥ 15.0 TFLOPS (60%) | ≥ 0.85× frozen f16 kernel same run |
| W4A16 GEMM | 2048³ / 3072³ | ≥ 11.5 TFLOPS | ≥ 15.0 TFLOPS | same |
| W4A16 GEMM | 128/512/2048 × 11008 × 4096 | ≥ 0.85× f16 same shape | ≥ 0.95× f16 | weight traffic ~3.2–4× lower |
| W4A16 GEMV | M=1, N=K=5120 | ≤ 70 µs (≥ 190 GB/s packed) | ≤ 45 µs (≥ 290 GB/s packed) | vs f16 GEMV 113.6 µs / i4 GEMV 55.2 µs same run |
| W4A16 GEMV | M=1, N=K=4096 | ≤ 65 µs | ≤ 40 µs | same |
| W4A16 multi-token | M=2,4,8,16,32 | monotonic tokens/s gain; M=8 ≤ 0.6× M=1 time per token | GEMM crossover at measured M | vs f16 GEMV/GEMM and i4 GEMV |
| Layer benchmark | QKV/O/gate/up/down | report all; layer total no worse than f16-equivalent prefill + expected decode gain | tokens/s improvement on decode ≥ 2× vs f16 weights at same memory ceiling | same-run baselines |

Weights-traffic metric for GEMM: report both weight bytes (packed + metadata) and achieved weight bandwidth; for decode report packed weight GB/s (including metadata) and equivalent FP16 GB/s.

### 9.3 Reporting requirements

- Every benchmark run writes raw output to `docs/w4a16-*.txt` with: git commit, date, clocks/variance where available, shape list, median + range, exactness PASS/FAIL, and same-run baseline columns.
- Follow repository measurement discipline: baseline → decompose → instrument → optimise → verify; archive negative results; do not claim a gain without measurement evidence; do not compare across harnesses/runs without noting variance.

---

## 10. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Dequant instructions consume issue slots, eroding f16 throughput | W4A16 slower than f16 at M=64 tile | 6–10% static budget measured; increase M tile/accumulators only if VGPR/occupancy permits; test larger M tile variants; document actual ratio vs f16 |
| FP16 dequant rounding vs FP32 dequant accuracy | Model quality / tolerance failures | Define rn_f16 semantics; test against FP64 W16 and W32 tolerances; validate on realistic activation/weight distributions; if tolerance fails, investigate FP32 scale/offset variant before changing format |
| Pair-interleaved layout unfamiliar to engines | Integration friction | Provide reference packer + explicit byte-level layout spec + roundtrip tests; conversion once at weight load; keep logical dot product unchanged |
| G=32 metadata overhead (5.0 bpw asymmetric) | Reduces memory advantage from 4× to 3.2× | Support G=64/128 after G=32 passes; measure accuracy/latency trade-off; optional uint8 zero |
| Small-M/GEMM threshold and occupancy | Wasted rows or low wave occupancy | Dedicated MT GEMV; measured crossover; fallback to f16 GEMM if needed |
| Windows ROCm timing variance | False wins | Round-robin same-run baselines, median + range, sustained run separate from best-case minima |
| Host >96 MiB memory collapse (documented) | Cannot measure DRAM-resident decode >96 MiB | Use cache-resident shapes (≤96 MiB) for decode bandwidth validation; note limitation; scale to >96 MiB only as documented limitation |
| Scope creep into W4A8/W4A4/attention fusion | Delays core path | Keep W4A16 phases gated; new precision = new spec/format flag; do not modify c8 production path |

---

## 11. Open questions to resolve during Phase 0/1

1. Scale/zero memory layout: canonical row-major `[N, K/G]` vs tile-blocked metadata for coalesced staging; benchmark both in Phase 1.
2. Whether G=64/128 can share the same 64×64 kernel via a compile-time template or needs runtime group tracking; decide after G=32 baseline.
3. Exactness of `v_dot2_f32_f16` accumulation vs FP64 reference (product exactness, denormal/FTZ behavior) on this driver — measure with power-of-two tests.
4. Best dequant instruction sequence on this LLVM/clang build: verify `v_lop3_b32`, `v_pk_add_f16`, `v_pk_mul_f16` scheduling and VGPR pressure in `build/w4a16_gfx1031.s`; fall back to `v_xor_b32`/shifts split if LLVM fails to fuse LOP3.
5. Multi-token GEMV vs small-tile GEMM crossover; whether MT=16/32 should use a padded tiny GEMM instead of GEMV.
6. Whether optional FP16 output and fused bias/SiLU belong in Phase 5 or a separate format/API revision.

---

## 12. References

- Production INT4 engine and resource data: [`README.md`](../README.md), `kernels/gemm.hip`, `docs/i4-canonical-bench-output.txt`.
- Sherlock-it investigation: [`docs/SHERLOCK-REPORT.md`](SHERLOCK-REPORT.md) (§1–§8.10), including fp16 dot2 baseline, GEMV anchors, and issue-slot analysis.
- RDNA2 ISA reference (local): `C:\Users\rr\Desktop\rdna2-shader-instruction-set-architecture.txt` — VOP3P `V_DOT2_F32_F16` / `V_PK_FMA_F16` / `V_PK_ADD_F16` / `V_PK_MUL_F16`, `V_LOP3_B32`, `V_LSHREV_B32`.
- Related measurement logs: `docs/test-dll-output.txt`, `docs/i4-canonical-bench-output.txt`, `docs/i4-v5-splitk-probe-output.txt`, `docs/i4-v7-streamk-probe-output.txt`.
- External context: leapdragon/vllm-rdna2-recipe (`PROFILE-NAVI21.md`), rdna2-v620-architecture-guide, weight-only quantisation (GPTQ/AWQ) format conventions.

---

## 13. Phase 0 and Phase 1 implementation record (baseline)

Implemented in this repository:

- `tests/w4a16_ref.py` — canonical pair-interleaved pack/unpack, transposed metadata helper, FP16-dequant and FP32-dequant references, mode definitions and self-tests (`python tests/w4a16_ref.py` prints `w4a16_ref self-test: OK`).
- `kernels/w4a16.hip` — `gemm_nt_w4a16_kernel` baseline: 64×64 tile, 128 threads (4 waves), BK=32, G=32, double-buffered LDS stride 68 (17,408 B), 1 barrier/stage, fused dequant in the B staging registers with 3 modes (unsigned / symmetric / signed-TC XOR), guarded ragged M/N loads/stores, no atomics/GDS/GWS. Isolated from the production blob.
- `tools/build_w4a16.ps1` — compiles the isolated kernel to `build/w4a16_gfx1031.hsaco` + `.s` (not embedded).
- `tests/w4a16_probe.py` — exactness first (3 modes × 7 shapes incl. ragged 65×33×32, 130×257×96, 33×65×32; determinism; power-of-two exact-scale checks), then 9-burst round-robin HIP-event benchmark against frozen `gemm_nt_f16_kernel` with pre-dequantised FP16 weights in the same run. Log: `docs/w4a16-probe-output.txt`.

**Resources (from `build/w4a16_gfx1031.s`, 3 mode bodies):** 115 VGPR, 17,408 B LDS, 0 spills. VGPR allocation 115→128 (8 waves/SIMD VGPR capacity), LDS-limited to 7 blocks/WGP = 7 waves/SIMD — no occupancy loss vs the f16 kernel (117 VGPR). Per packed dword (8 weights/lane) the dequant expansion is 3 shifts (`v_lshrrev_b32`), 4 fused LOP3 (`v_and_or_b32`, LLVM lowers `(t & mask) | 0x64006400`), 4 `v_pk_add_f16` and 4 `v_pk_mul_f16` = 15 instructions (16 with signed-TC XOR). Static asm totals across the 3 mode bodies (prologue + loop call sites; these are static loop-body counts, not dynamic per-stage counts): 54 `v_and_or_b32`, 48 `v_pk_add_f16`, 48 `v_pk_mul_f16`, 42 `v_lshrrev_b32`, 768 `v_dot2c_f32_f16`.

**Exactness:** all 23 checks PASS (21 mode/shape combos + 2 exact-scale checks); max error vs FP64 reference of the FP16-dequant weights is ≤ 1.4e-5 on shapes up to 256×384×512, RMS relative error ≤ 3e-7, determinism bit-identical. Exact-scale tests (scale 0.5, integer weights) max error ≤ 3.5e-6 for ref max ~48–55 (pure FP32 accumulation-order difference). Signed-TC mode passes through the XOR + offset-binary zero-point path.

**Baseline performance (9 bursts, kernel-only HIP events, mode 1 symmetric, same-run f16 baseline with pre-dequantised weights):**

| Shape | W4A16 ms | W4A16 TFLOPS (% of 24.82) | var % | f16 baseline ms | f16 TFLOPS | W4/f16 |
|---|---:|---:|---:|---:|---:|---:|
| 1024³ | 0.1894 | 11.34 (45.7%) | 8.1 | 0.2289 | 9.38 | **1.21×** |
| 2048³ | 1.2441 | 13.81 (55.6%) | 4.5 | 1.2532 | 13.71 | 1.01× |
| 3072³ | 4.2122 | 13.77 (55.5%) | 4.5 | 4.1303 | 14.04 | 0.98× |
| 4096³ | 9.9851 | 13.76 (55.5%) | 5.2 | 9.9691 | 13.79 | 1.00× |
| 128×4096×4096 | 0.3761 | 11.42 (46.0%) | 4.2 | 0.4315 | 9.95 | **1.15×** |
| 512×4096×4096 | 1.2683 | 13.55 (54.6%) | 3.7 | 1.2555 | 13.68 | 0.99× |
| 128×11008×4096 | 0.8906 | 12.96 (52.2%) | 4.8 | 1.0077 | 11.45 | **1.13×** |
| 512×11008×4096 | 3.4308 | 13.46 (54.2%) | 7.3 | 3.4142 | 13.52 | 1.00× |
| 128×4096×11008 | 0.9293 | 12.42 (50.0%) | 3.7 | 0.8972 | 12.87 | 0.97× |
| 512×4096×11008 | 3.4409 | 13.42 (54.1%) | 5.4 | 3.3771 | 13.67 | 0.98× |

**Conclusion vs gates:** Phase 1 correctness gates PASS; resource gates PASS (≤128 VGPR target, 7 waves/SIMD, 0 spills); initial performance target ≥12.0 TFLOPS on 4096³ PASS (13.76 TFLOPS, 55.5% of dot2 peak); same-run ≥0.85× f16 gate PASS (0.97–1.21×). W4A16 matches the frozen f16 GEMM while cutting weight bytes from 16 bpw to 4.5 bpw symmetric (G=32), and is faster on small-M shapes where weight traffic matters (1.13–1.21×). The 15–16 TFLOPS stretch target was not reached by the baseline and needs Phase 2 schedule work (it is currently bounded by the same f16 issue-mix ceiling; dequant did not measurably erode throughput — 115 VGPR vs 117 and smaller B staged loads offset the dequant instructions). Remaining: Phase 2 schedule/tile tuning, Phase 4 integration, Phase 5 transformer benchmarks. Phase 3 GEMV is recorded in §14.

---

## 14. Phase 3 implementation record: W4A16-GEMV and batched decode

Implemented in `kernels/w4a16.hip` (`gemv_nt_w4a16_kernel`), tested by `tests/w4a16_gemv_probe.py` ([`docs/w4a16-gemv-probe-output.txt`](w4a16-gemv-probe-output.txt)). Isolated from the production blob; the INT4 c8 engine is untouched.

### 14.1 Kernel architecture

- **Geometry:** 128 threads = 4 waves; one wave (32 lanes) owns one output N row and grid-strides over rows (`grid.x = min(ceil(N/4), 256)`, matching production f16 GEMV). MT template = padded M in {1,2,4,8} selected by M at entry; one weight fetch and one dequantisation is reused across all MT activation rows.
- **Weight loading:** each lane loads `uint4` = 16 packed bytes = 32 INT4 weights = exactly one G=32 group (`c = 32t + lane`, K elements `32c..32c+31`), coalesced 512 B per wave. The canonical pair-interleaved dword layout is unchanged.
- **Dequant:** same exact sequence as GEMM - 15 instructions per dword (3 `v_lshrrev_b32`, 4 fused LOP3 `v_and_or_b32`, 4 `v_pk_add_f16` with off = -(1024+z), 4 `v_pk_mul_f16` with scale; 16 with signed-TC XOR) = 60 instructions per 32-weight group/lane. Scale is loaded once per group; no intermediate FP16 weight matrix.
- **Activation staging:** X (FP16) is staged in dynamic LDS as half2 dwords in a **swizzled 1024-K-element block layout** (512 dwords/block): original dword `j` -> block `j>>9`, lane `(j&511)>>4`, quad `(j&15)>>2`, sub `j&3` -> offset `blk*512 + q*128 + lane*4 + sub`. Each lane's four `ds_read_b128` reads at `blk*512 + q*128 + lane*4` are contiguous across lanes (same 512 B/instruction pattern as production GEMV, no padding). Tail K blocks (e.g. K=11008: 344 groups = 10 full 32-lane blocks + 24 lanes) keep the padded block layout; lanes with `c >= K/32` skip loads and contribute 0 to the shuffle reduction.
- **Metadata:** both layouts supported. Default transposed `[K/32, N]`; flags bit 2 (`4`) selects row-major `[N, K/32]`. GEMV uses row-major: a warp's 32 lane chunks are consecutive groups of the same row, so `scales[row*nchunks + c]` is one coalesced 64 B load, whereas transposed metadata issues 32 cache-line gathers per warp load. GEMM keeps transposed metadata for coalesced 64-row tile loads.
- **Resources:** 62 VGPR (alloc 64), 0 spills, static LDS 0 (dynamic LDS = `MT * ceil((K/2)/512) * 512 * 4` bytes: K=4096 -> 8/16/32/64 KiB for MT=1/2/4/8; K=11008 MT=1 -> 22.0 KiB). M=8 at 64 KiB hits the LDS occupancy cliff (same as f16 GEMV at M=8).
- **Exactness:** 42/42 checks PASS (3 modes x 7 shapes x both metadata layouts; shapes include 1x64x32, 1x130x96, 2x65x64, 4x33x128, 8x128x256, 5x65x96 (MT=8 row padding), 1x8x11008 (tail swizzle)); max error <= 1.1e-5, RMS relative <= 5e-7, bit-identical determinism on repeat.

### 14.2 Measured results

`tests/w4a16_gemv_probe.py`: GPU clock warm-up (500 x 1024^3 GEMM), exactness gate, 9 bursts x 20 launches HIP events, kernel-only, mode 1 symmetric. All rows same run; f16 baselines are production `gemv_nt_f16_kernel` / `gemm_nt_f16_kernel` with pre-dequantised FP16 weights. Raw log: `docs/w4a16-gemv-probe-output.txt`.

**Decode / small M (ms, median; var% = (max-min)/median):**

| Shape | W4 GEMV trans ms | W4 GEMV row ms (var%) | us/token | packed GB/s | tok/s | W4 GEMM ms | f16 GEMV ms (var%) | f16 GB/s | W4R / f16GEMV | best / f16GEMV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1x4096x4096 | 0.0652 | **0.0358** (18.1) | 35.8 | 263.5 | 27,918 | 0.2199 | 0.0560 (30.3) | 599.6 | **1.56x** | 1.56x (gemv) |
| 1x11008x4096 | 0.1552 | **0.0570** (25.7) | 57.0 | 445.3 | 17,558 | 0.7148 | 0.1023 (19.9) | 881.4 | **1.80x** | 1.80x (gemv) |
| 1x4096x11008 | 0.1627 | **0.0948** (5.9) | 94.8 | 267.4 | 10,543 | 0.5410 | 0.1724 (4.7) | 523.1 | **1.82x** | 1.82x (gemv) |
| 2x4096x4096 | 0.0698 | **0.0478** (18.6) | 23.9 | 197.6 | 41,869 | 0.2210 | 0.0675 (19.1) | 497.0 | **1.41x** | 1.41x (gemv) |
| 4x4096x4096 | 0.1194 | **0.1126** (4.3) | 28.2 | 83.8 | 35,522 | 0.2205 | 0.1149 (10.1) | 291.9 | **1.02x** | 1.02x (gemv) |
| 8x4096x4096 | 0.4568 | 0.4488 (31.3) | 56.1 | 21.0 | 17,823 | **0.2283** | 0.3244 (12.1) | 103.4 | 0.72x | **1.42x (gemm)** |

**Prefill / large M (W4A16 GEMM vs f16 GEMM):**

| Shape | W4 GEMM ms | TFLOPS | var% | f16 GEMM ms | TFLOPS | var% | W4/f16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16x4096x4096 | 0.2213 | 2.43 | 2.8 | 0.2445 | 2.20 | 3.7 | 1.11x |
| 32x4096x4096 | 0.2226 | 4.82 | 6.1 | 0.2454 | 4.38 | 16.2 | 1.10x |
| 64x4096x4096 | 0.2281 | 9.41 | 2.0 | 0.2527 | 8.50 | 3.6 | 1.11x |

### 14.3 Findings and decisions

- **GEMV row-major metadata is required for decode:** transposed metadata is 1.5-1.8x slower on M=1 shapes (e.g. 1x4096x4096 65.2 -> 35.8 us, 1x11008x4096 155.2 -> 57.0 us) because each warp scale load gathers 32 cache lines instead of one coalesced 64 B region. Both layouts remain supported; GEMM keeps transposed `[K/G,N]`, GEMV uses row-major `[N,K/G]` via flags bit 2.
- **Single-token decode beats f16 GEMV by 1.4-1.8x across M=1/2** at 3.5x fewer weight bytes: 1x4096x4096 35.8 vs 56.0 us (263.5 GB/s packed), 1x11008x4096 57.0 vs 102.3 us (445.3 GB/s packed, above the 384 GB/s DRAM ceiling because weights fit Infinity Cache), 1x4096x11008 94.8 vs 172.4 us (267.4 GB/s).
- **Batched GEMV M=4 ties f16 GEMV (1.02x); M=8 loses to GEMM:** at 64 KiB dynamic LDS the MT=8 GEMV drops occupancy and runs at 0.4488 ms, while the existing 64x64 W4A16 GEMM runs at 0.2283 ms (1.42x faster than f16 GEMV, 2.0x faster than W4 GEMV). The decode crossover is therefore M<=4 GEMV, M>=8 GEMM in the current implementation; a smaller-LDS/chunked-K GEMV or dedicated small-M tile (Mode C) is the next optimization if M=8 decode needs to improve further.
- **M=16/32/64 are padded by the 64x64 GEMM** (only 1.11x over f16 GEMM; 2.43-9.41 TFLOPS); a dedicated small-M tile (e.g. 16x64/32x64) is still needed for Mode C.
- **No production changes:** c8 INT4 and all existing production dispatch are unchanged; W4A16 remains isolated behind `tools/build_w4a16.ps1` until integration Phase 4.

---

## 15. Phase 4 implementation record: C ABI integration and layout-aware dispatch

Implemented after the revised architecture review ([`SCMU-REVISED-ARCHITECTURE.md`](SCMU-REVISED-ARCHITECTURE.md)):

- **Separate on-demand module:** `tools/build_w4a16.ps1` now also emits `src/w4a16_blob.blood` (`HSACO_W4A16_GFX1031`, 53,904 B, kernels `gemm_nt_w4a16_kernel` and `gemv_nt_w4a16_kernel`). The production `src/kernel_blob.blood` (12 kernels incl. c8) is byte-for-byte untouched.
- **Bridge:** `src/hip_bridge.c` gains `bp_bridge_load_w4a16` (loads the second module on demand and resolves the two kernels), kernel ids 12/13 in `bp_bridge_launch`, and a default-off `bp_bridge_set/get_w4a16_enabled` feature flag. `src/bridge.blood` declares the new bridge functions.
- **Blood C ABI (`src/lib.blood`):** exports `bloodplugs_set_w4a16_enabled`, host-buffer `bloodplugs_gemm_w4a16[_ex]`, device-resident `bloodplugs_dev_gemm_w4a16[_ex]`; validation, alignment checks, host allocations/copies, layout-aware dispatch, and `last_kernel_ms` support through the existing event timing. Added native Blood test `w4a16 validation checks layout, group size and lengths` (including a GPU 1x1x32 GEMV check) — `blood test` now 9/9 PASS.
- **Plugin-level tests:** `tests/test_w4a16_dll.py` ([`docs/test-w4a16-dll-output.txt`](test-w4a16-dll-output.txt)) verifies disabled-by-default gating, invalid group/k/flags/GEMV-M rejection, host + device exactness on 7 host cases (modes 0/1/2, row-major GEMV M=1/2/4/8 with ragged N, transposed GEMM M=16/33 with ragged M/N and `group_m=2`) and device misalignment rejection. All PASS.
- **Regression checks:** `blood check` ok, `blood test` 9/9, `tests/test_dll.py` PASS (all existing correctness cases incl. six ragged INT4 cases), `tests/i4_canonical_bench.py` exact on all shapes (43.47 / 71.52 / 83.96 / 84.18 / 41.18 TOPS on 1024³–128×4096² in the verification run). The production blob and c8 kernel were not modified.

**Dispatch decision (corrected in §16):** `M <= 4` with LDS fit selects GEMV (both metadata layouts supported; row-major is faster); `M >= 5` selects the 64×64 GEMM and requires transposed metadata. Row-major metadata at `M >= 5` is rejected rather than running the slower GEMV. Callers retain/choose the physical layout explicitly at weight-preparation time per the revised architecture; no per-invocation metadata transposition occurs.

---

## 16. Dispatch boundary correction (M=8) and kernel-selection regression test

The Phase 4 initial policy routed row-major metadata to GEMV for `1 <= M <= 8`, relying on the 64 KiB LDS fit check as the only gate. The measured M=8 data (docs/w4a16-gemv-probe-output.txt) contradicts that: W4A16 GEMV 0.4488 ms vs 64×64 W4A16 GEMM 0.2283 ms at 8x4096x4096 (**GEMM 1.97× faster**). LDS fit proves only that GEMV can execute, not that it is the fastest candidate.

Corrected policy (`select_w4_kernel` in `src/lib.blood`):
- `M <= 4` and GEMV LDS `<= 65536` bytes -> GEMV (both metadata layouts; row-major preferred, transposed also supported and still faster than GEMM).
- `M >= 5` (including M=8) or GEMV LDS overflow -> GEMM, which requires transposed metadata.
- Row-major metadata with `M >= 5` (or LDS overflow) -> `ERR_ARGS`; no silent fallback to GEMV and no per-call metadata transposition.
- Both the launch path and the new pure query export `bloodplugs_w4a16_select_kernel` call the same selector.

Regression tests added (`tests/test_w4a16_dll.py`, log `docs/test-w4a16-dll-output.txt`; native Blood test updated):
- Direct kernel-selection assertions via `bloodplugs_w4a16_select_kernel`: M=1,2,4 (both layouts) -> 13 (GEMV); M=5,8,16,64 transposed -> 12 (GEMM); M=8 row-major -> -1; M=4,K=11008 row-major -> -1 (GEMV LDS 90,112 B > 64 KiB, row-major cannot GEMM), same shape transposed -> 12 (GEMM); M=1,K=11008 row-major -> 13 (GEMV).
- Host and device APIs: M=8 row-major rejected (`ERR_ARGS`), M=8 transposed GEMM exact (max_err 5.7e-7 host, 1.3e-6 device), M=4 transposed GEMV exact; all previous mode/layout/ragged cases pass.
- `blood check` ok, `blood test` 9/9 PASS, plugin tests PASS; existing production APIs untouched.

This closes the M=8 boundary correction; next in the revised sequence are M=8 K-chunked LDS experiments, 16×64/32×64 small-M GEMM variants, the capability registry and measured planner, then transformer projection validation.

---

## 17. M=8 K-chunked activation-staging experiment (isolated — beats GEMM)

Implemented `kernels/w4a16_chunk.hip` (built by `tools/build_w4a16_chunk.ps1` -> `build/w4a16_chunk_gfx1031.hsaco`, NOT embedded in the plugin blob; existing GEMV/GEMM kernels and production M=8 dispatch unchanged). Tested by `tests/w4a16_chunk_probe.py`; raw log `docs/w4a16-chunk-probe-output.txt` (two runs; second rerun after confirming GPU idle).

### 17.1 Design

- Fixed **MT=8** tokens per block (padded rows >= M zero) and **RB=4 rows per wave** so each 4-wave block covers 16 output rows (`grid.x = ceil(N/16)`). Persistent `acc[4][8]` FP32 accumulators stay in registers across K chunks.
- **Single-buffered K-chunk loop:** stage one `KCHUNK` activation slice for all 8 tokens into dynamic LDS -> `__syncthreads()` -> process the packed weight groups of that slice into accumulators -> `__syncthreads()` before reusing LDS (2×chunks−1 barriers). KCHUNK 256/512/1024/2048 -> dynamic LDS 4/8/16/32 KiB (the existing full-K GEMV uses 64 KiB at K=4096).
- **Activation swizzle per chunk:** `D = KCHUNK/2` half2 dwords, `S = D/32` dwords per lane; source dword j -> `lane = j/S`, `q = (j%S)>>2`, `sub = j&3` -> `dest = m*D + q*128 + lane*4 + sub`. Each lane's activation quad is a conflict-free `ds_read_b128` at `q*128 + lane*4`.
- **Weight lane mapping:** S bytes per lane = S/4 packed dwords = S/4 activation quads. For KCHUNK >= 1024 (S >= 16) each lane owns `GP=S/16` contiguous G=32 groups (uint4 per group, 4 dwords = 4 quads); KCHUNK=512 uses uint2 (2 lanes/group); KCHUNK=256 uses uint32 (4 lanes/group). Dequant is the identical `v_and_or_b32` + `v_pk_add_f16` + `v_pk_mul_f16` sequence; all 3 modes and both metadata layouts (flags bit 2) are supported. Tail chunks guard per group (`g < K/32`) and stage only valid dwords; ragged M/N handled.

### 17.2 Resources and exactness

| Kernel | VGPR | Dynamic LDS @MT=8 | Spills | Occupancy (waves/SIMD) | Barriers @K=4096 |
|---|---:|---:|---:|---:|---:|
| `gemv_nt_w4a16_chunk256_kernel` | 107 | 4 KiB | 0 | 9 | 31 |
| `gemv_nt_w4a16_chunk512_kernel` | 96 | 8 KiB | 0 | 10 | 15 |
| `gemv_nt_w4a16_chunk1024_kernel` | 98 | 16 KiB | 0 | 8 | 7 |
| `gemv_nt_w4a16_chunk2048_kernel` | 99 | 32 KiB | 0 | 4 | 3 |

Exactness: **24/24 kernel/mode/layout combinations PASS** (96 shape checks: 4 chunks × 3 modes × 2 metadata layouts × 4 shapes `8×65×96`, `5×33×512`, `8×64×1024`, `8×17×11008`) including M padding, ragged N, K tails at 96/512/1024/11008, bit-identical determinism; worst max error 1.77e-5 vs FP64 FP16-dequant reference.

### 17.3 Measured performance (mode 1 symmetric, 9 bursts × 15 launches, same-run baselines, GPU idle before rerun)

| Shape | Candidate | ms | var % | packed GB/s | TFLOPS | vs W4 GEMM | vs f16 GEMV | vs f16 GEMM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8×4096×4096 | W4 GEMM (current M=8 prod) | 0.2212 | 4.6 | 42.7 | 1.21 | 1.00 | 1.43 | 1.09 |
| | W4 GEMV full-K row | 0.4437 | 29.4 | 21.3 | 0.60 | 0.50 | 0.71 | 0.54 |
| | f16 GEMV | 0.3163 | 7.0 | 106.1 | 0.85 | 0.70 | 1.00 | 0.76 |
| | f16 GEMM | 0.2415 | 10.4 | 138.9 | 1.11 | 0.92 | 1.31 | 1.00 |
| | **chunk256** | **0.0949** | 17.9 | 99.4 | 2.83 | **2.33×** | **3.33×** | **2.55×** |
| | chunk512 | 0.1106 | 4.8 | 85.3 | 2.43 | 2.00× | 2.86× | 2.18× |
| | chunk1024 | 0.1075 | 11.7 | 87.8 | 2.50 | 2.06× | 2.94× | 2.25× |
| | chunk2048 | 0.1662 | 9.6 | 56.8 | 1.61 | 1.33× | 1.90× | 1.45× |
| | chunk1024 transposed meta | 0.1226 | 13.2 | 77.0 | 2.19 | 1.80× | 2.58× | 1.97× |
| 8×11008×4096 | W4 GEMM | 0.7356 | 8.0 | 34.5 | 0.98 | 1.00 | 0.68 | 1.47 |
| | f16 GEMV | 0.4970 | 2.2 | 181.4 | 1.45 | 1.48 | 1.00 | 2.18 |
| | **chunk256** | **0.1891** | 12.2 | 134.1 | 3.81 | **3.89×** | **2.63×** | **5.73×** |
| | chunk512 | 0.2171 | 6.7 | 116.8 | 3.32 | 3.39× | 2.29× | 4.99× |
| | chunk1024 | 0.2424 | 6.7 | 104.6 | 2.98 | 3.03× | 2.05× | 4.47× |
| | chunk2048 | 0.3700 | 4.4 | 68.5 | 1.95 | 1.99× | 1.34× | 2.93× |
| 8×4096×11008 | W4 GEMM | 0.5528 | 1.3 | 45.9 | 1.30 | 1.00 | N/A* | 0.96 |
| | f16 GEMM | 0.5285 | 0.8 | 170.6 | 1.37 | 1.05 | N/A* | 1.00 |
| | **chunk256** | **0.2292** | 10.4 | 110.7 | 3.15 | **2.41×** | N/A* | **2.31×** |
| | chunk512 | 0.2957 | 1.8 | 85.8 | 2.44 | 1.87× | N/A* | 1.79× |
| | chunk1024 | 0.2712 | 2.5 | 93.5 | 2.66 | 2.04× | N/A* | 1.95× |
| | chunk2048 | 0.4960 | 0.9 | 51.1 | 1.45 | 1.11× | N/A* | 1.07× |

*Existing full-K GEMV cannot run 8×4096×11008: its activation LDS would be 180,224 B > 64 KiB (the chunked kernel uses 4–32 KiB independent of K).

### 17.4 Findings and disposition

- **K-chunked staging beats the current M=8 W4A16 GEMM on every measured shape.** Best chunk256: 0.0949 vs 0.2212 ms (2.33×) at 8×4096×4096, 0.1891 vs 0.7356 ms (3.89×) at 8×11008×4096, 0.2292 vs 0.5528 ms (2.41×) at 8×4096×11008. It also beats same-run f16 GEMV by 2.6–3.3× and f16 GEMM by 2.3–5.7×.
- **Smaller chunks win despite more barriers:** chunk256 has 31 barriers and 4 KiB LDS (occupancy 9 waves/SIMD) vs chunk1024's 7 barriers/16 KiB (8 waves/SIMD) vs chunk2048's 3 barriers/32 KiB (4 waves/SIMD). Synchronisation cost is outweighed by occupancy and reduced staging footprint; double-buffering was not needed for this win.
- **Metadata layout still matters:** chunk1024 row-major 0.1075 ms vs transposed 0.1226 ms (1.14×) on 4096²; both are valid and beat GEMM.
- **Ragged/padding/tail correctness preserved** across all modes and layouts; no spills.
- **Production unchanged as instructed:** the chunked kernels remain an isolated experiment (`kernels/w4a16_chunk.hip`, `tools/build_w4a16_chunk.ps1`, `tests/w4a16_chunk_probe.py`); the production M=8 dispatch still selects the 64×64 GEMM. Next candidate step is integrating the measured chunk256 GEMV (or confirming with a dedicated regression/benchmark) and then the 16×64/32×64 small-M GEMM experiments.

---

## 18. Small-M GEMM variants (16×64 / 32×64 vs 64×64 control, isolated)

Implemented `kernels/w4a16_smallm.hip` (built by `tools/build_w4a16_smallm.ps1` -> `build/w4a16_smallm_gfx1031.hsaco`, NOT embedded; production M=8 dispatch unchanged). Tested by `tests/w4a16_smallm_probe.py`; log `docs/w4a16-smallm-probe-output.txt` (GPU idle confirmed before run).

### 18.1 Designs and resources

| Kernel | Tile / waves | Lane tile | Block | sA stride / LDS | sB LDS | Total LDS | VGPR | Spills | Occ waves/SIMD | Grid waves at 4096² M=8 |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `gemm_nt_w4a16_16x64_kernel` | 16×64, 1 wave (32 thr) | 4×8 = 32 acc (`lane_m=lane>>3`, `lane_n=lane&7`) | 32 | 20 → 2,560 B | 8,704 B | 11,264 B | 128 | 0 | 2 | 64 (0.8/SIMD) |
| `gemm_nt_w4a16_32x64_kernel` | 32×64, 2 waves (64 thr), 1×2 waves of 32×32 | 4×8 = 32 acc | 64 | 36 → 4,608 B | 8,704 B | 13,312 B | 117 | 0 | 4 | 128 (1.6/SIMD) |
| `gemm_nt_w4a16_kernel` (control) | 64×64, 4 waves (128 thr) | 4×8 = 32 acc | 128 | 68 → 8,704 B | 8,704 B | 17,408 B | 115 | 0 | 7 | 256 (3.2/SIMD) |

- 32×64: one thread stages one full N row (64 rows / 64 threads, 16 B packed = one G=32 group, 4 dequant dwords); same double-buffered load→compute→store pipeline, one barrier/stage.
- 16×64: one thread stages two N rows (64/32, 2×uint4 packed); 16×64 output fits one wave via 4×8-lane mapping (4 lane_m × 4 rows = 16; 8 lane_n × 8 cols = 64), keeping the exact 32-accumulator compute kernel/LDS pattern.
- Both support all 3 quantisation modes and both metadata layouts (flags bit 2); control 64×64 supports transposed metadata only (as before). Occupancy corrected to the SHERLOCK waves-per-SIMD formula `min(16, floor(1024/VGPR), floor(128 KiB/LDS) × waves_per_block / 4, floor(2048/threads) × waves_per_block / 4)`: 16×64 = 2 waves/SIMD (11 blocks/WGP × 1 wave / 4 SIMDs), 32×64 = 4 (9 × 2 / 4), 64×64 = 7 (7 × 4 / 4). The earlier probe report counted blocks alone and overstated the 1-wave/2-wave kernels as 8; lower LDS per block does not raise waves/SIMD when blocks carry fewer waves. At N=4096, M≤16 the small-M grids have fewer total waves (grid-limited 0.8–1.6/SIMD vs 3.2/SIMD), which affects latency hiding.

### 18.2 Exactness

**15/15 kernel/mode/layout combinations PASS** = 6 shapes (`8×65×96`, `5×33×512`, `17×65×128`, `31×129×256`, `64×64×32`, `33×130×96`) across modes 0/1/2, transposed + row-major for 16×64/32×64 and transposed for 64×64 control, plus bit-identical determinism; worst max error 5.97e-6 vs FP64 FP16-dequant reference.

### 18.3 Measured performance (N=K=4096, 9 bursts × 15 launches, mode 1 symmetric unless noted)

**M sweep (mode 1; transposed = canonical GEMM layout; row = row-major metadata):**

| M | 16×64 trans ms (var%) | 16×64 row ms | 32×64 trans ms (var%) | 32×64 row ms | 64×64 trans ms (var%) | Best vs 64×64 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | **0.1665** (17.8) | 0.1946 | 0.1904 (7.9) | 0.1983 | 0.2216 (5.3) | 16×64: **1.33×** |
| 16 | **0.1679** (4.0) | 0.1953 | 0.1797 (3.1) | 0.1983 | 0.2205 (4.4) | 16×64: **1.31×** |
| 32 | 0.2209 (6.1) | 0.2978 | **0.1869** (16.2) | 0.2052 | 0.2221 (3.7) | 32×64: **1.19×** |
| 64 | 0.4051 (3.9) | 0.5222 | 0.3288 (6.7) | 0.3133 | **0.2278** (4.5) | 64×64 (16×64 0.56×, 32×64 0.69×) |

- **M≤16: 16×64 wins** by ~31–33% over 64×64; **M=32: 32×64 wins** by ~19%; **M=64: 64×64 control wins** (small tiles lose weight reuse; 16×64 0.56×, 32×64 0.69×).
- **Transposed metadata is faster for GEMM** across all small-M cases (row-major 10–35% slower depending on shape/kernel); both layouts are correct. This is the opposite preference from GEMV, confirming layout must be a first-class dispatch input.
- **All three modes (mode comparison at M=16/32, transposed):** exactness PASS for modes 0/1/2; latency within ~0–25% of each other, with mode 2 (signed TC XOR + zero load) generally slightly slower at M=32 (16×64 0.2813 vs 0.2421 mode1; 32×64 0.2209 vs 0.2100; 64×64 0.2414 vs 0.2425). Mode 0 vs mode 1 differences are within run variance.

### 18.4 Findings and disposition

- Small-M GEMM is a **modest win over the 64×64 control** for M≤32 (16×64 1.31–1.33× at M=8/16; 32×64 1.19× at M=32), not a replacement for all shapes. Recommended future thresholds (once integrated behind the planner/registry): M≤16 → 16×64; 17–32 → 32×64; ≥64 → 64×64; M=33–63 should be measured before setting a hard boundary.
- **Chunk256 GEMV remains the M=8 champion:** at M=8 4096² it measured 0.0949 ms vs 16×64 GEMM's 0.1665 ms (1.75× faster than the best small-M GEMM, 2.33× faster than 64×64). Retain chunk256 as a validated experimental candidate; promotion of chunk256 M=8 dispatch is evaluated separately from small-M GEMM integration.
- Both small-M GEMM kernels remain isolated (`kernels/w4a16_smallm.hip`, `tools/build_w4a16_smallm.ps1`, `tests/w4a16_smallm_probe.py`); no production dispatch or embedded blob changes. Kernel capability registry and performance-profile format are recorded in §19 (`docs/KERNEL-REGISTRY.md`, `docs/PERFORMANCE-PROFILE.md`); next in the revised sequence is the shape/layout-aware planner.

---

## 19. Kernel capability registry and performance-profile format (task 4)

- **Static registry (`src/registry.blood`, 160 B `@repr(C)` record):** 20 entries — 11 production, 2 W4A16 opt-in (ids 12=`gemm_nt_w4a16_kernel`, 13=`gemv_nt_w4a16_kernel`), 1 embedded experiment (`coop1`), 6 isolated validated candidates (chunk256/512/1024/2048, 16×64, 32×64; `status=experimental`, not embedded). Pure C ABI: `bloodplugs_registry_count/get/find/name/supports`; no GPU init. W4A16 records carry `group_size=32`, `k_align=32`, modes 0/1/2, layouts (GEMM transposed only; GEMV both), align A/W 16 B, C 4 B, metadata 2 B; W4 GEMV dynamic-LDS cap 64 KiB, chunk dynamic LDS `16×KCHUNK`. Full table/docs: `docs/KERNEL-REGISTRY.md`.
- **Occupancy correction:** the small-M table in §18.1 now uses the SHERLOCK waves-per-SIMD formula; 16×64 is 2 waves/SIMD and 32×64 is 4 (not 8; the probe log's occupancy column used a blocks-only formula and is retained as raw log). All VGPR/static-LDS/spill fields in the registry were checked against the compiled `.s` files.
- **Performance-profile format v1 (`docs/performance-profile.schema.json`, Draft 2020-12):** external JSON record per (device, toolchain, kernel build, shape, layout) with timing/warm-up/distribution, throughput arithmetic, resources, correctness, provenance and kernel module SHA-256; separate from capability, validated against the registry. Validator `tools/validate_profile.py`; 3-measurement seed example `docs/performance-profile.example.json` (W4A16 GEMM 4096³, GEMV 1×4096² row-major, chunk256 8×4096²). Format doc: `docs/PERFORMANCE-PROFILE.md`.
- **Populated profile set + embedded store (task 5):** `profiles/gfx1031-w4a16.json` contains **66 curated W4A16 measurements**, unique per `(kernel, m, n, k, flags)`: W4A16 GEMM 20 (10 Phase-1 large shapes + M=8 chunk round-robin 3 + M=16/32/64 small-M control 3 + 64×64 mode 0/2 comparison 4), W4A16 GEMV 7 (M=1/2/4 decode row-major 5 + M=8 round-robin 2), chunk kernels 15 (id14=3, id15=3, id16=6, id17=3; 12 row-major + 3 chunk1024 transposed), small-M 16×64/32×64 24 (12 each); total 66. All records are `summary_only` (historical logs lack raw per-burst samples); curated exclusions are documented in `docs/PERFORMANCE-PROFILE.md` §4. `tools/build_profile_store.py` validates JSON and generates `src/profile_store.blood`; `src/profiles.blood` exposes `bloodplugs_profile_count/get/id/samples_copy` (152 B `@repr(C)` `PerformanceProfile`, pure metadata, no GPU init). All 66 embedded records match the JSON field-for-field in tests.
- **Validation:** `tests/test_registry_profile.py` PASS (log `docs/registry-profile-test-output.txt`): 20 entries/names/statuses, resources vs asm, occupancy formula, 28 capability-predicate cases, schema validation + 20 negative profile cases, raw-sample consistency, embedded store vs JSON, generator `--check`.

---

## 20. Shape/layout/mode-aware planner (task 6)

- **Implementation (`src/planner.blood`):** `bloodplugs_plan_w4a16(m,n,k,group_size,flags,policy,out)` — pure metadata (no GPU init); uses capability registry + embedded profiles. `bloodplugs_W4a16Plan` is 96 B `@repr(C)`.
- **Policies:** `PLAN_POLICY_EMBEDDED_ONLY=0` mirrors the existing production selector (M≤4 with LDS fit and either metadata layout → GEMV; M≥5 transposed → GEMM; row-major M≥5 rejected) and fills prediction only from an exact measured profile (else `match_kind=1`, `predicted_ms=0`). `PLAN_POLICY_ALLOW_EXPERIMENTAL=1` evaluates exact `(m,n,k,flags)` profiles on all capability-valid W4A16 registry kernels (including isolated chunk/small-M candidates, returned with `embedded=0`), chooses the lowest median (ties: variance, kernel id), and falls back to production policy when no exact profile exists. Never extrapolates shapes or converts metadata.
- **Measured-set results (mode 1):** embedded-only M=8 transposed → 12 GEMM (0.2212 ms exact), row-major M≥5 → `-1`; allow-experimental M=8 row 4096² → **14 chunk256** (0.0949 ms), M=8 row 11008×4096 → 14 chunk256 (0.1891), M=8 row 4096×11008 → 14 chunk256 (0.2292); M=8 **transposed** 4096² → **16 chunk1024 transposed** (0.1226, because chunk256 transposed is unmeasured), and likewise N=11008/K=11008 shapes → 16 chunk1024 (0.2574/0.2920); M=16 trans → 18 16×64 (0.1679), M=32 trans → 19 32×64 (0.1869), M=64 trans → 12 64×64 control (0.2278); mode 2 M=16 → 19 32×64 (0.1849). No exact profile (e.g. 8×512×4096 trans) → policy fallback 12 GEMM, predicted 0.0.
- **Validation:** `tests/test_planner_dll.py` PASS (log `docs/planner-test-output.txt`): 20 embedded-only selector/planner cases, 20 decisions, 8 invalid arguments, all 102 unique `(shape,flags)` groups across the 489 profiles return exact fastest capability-valid candidates, production selector unchanged (M=8 trans → 12; row M≥5 → -1). `blood test` 15/15. Full rules/limits: `docs/SCMU-PLANNER.md`.
- **Production unchanged:** `select_w4_kernel`, `launch_w4a16`, `src/kernel_blob.blood` and `src/w4a16_blob.blood` untouched. Planner winners with `embedded=0` (chunk256/512/1024/2048, 16×64/32×64) require a separate approved promotion (embedding, bridge ids, launcher, C ABI tests) before production can launch them.

---

## 21. Real-model transformer projection validation (task 7; formal validation, no promotion)

- **Harness:** `tests/w4a16_transformer_bench.py`, full report `docs/W4A16-TRANSFORMER-VALIDATION.md`. Real **Llama-3.2-1B-Instruct layer 0** weights from `D:\Llama-3.2-1B-Instruct-Q8_0.gguf` (SHA-256 `432f310a…`, 1.235B params, 16 blocks, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, Q8_0); activations from actual `token_embd` rows RMSNormed with `blk.0.attn_norm`; FP32 dequantised Q8_0 weights quantised to W4A16 symmetric mode 1 (G=32, FP16 scales, pair-interleaved); both metadata layouts prepared. Weight quantisation RMS change ≈ 9.8–10.3% per projection — **kernel exactness vs dequantised reference is not model-quality validation** (see §22/next quality work).
- **Matrix:** 5 projections (QKV N=3072/K=2048, Attention output 2048/2048, Gate 8192/2048, Up 8192/2048, Down 2048/8192) × M={1,2,4,8 decode; 128,512,2048,4096,8192 prefill incl. 4K/8K context} × 2 layouts = **90 workloads**, every capability-valid W4A16 kernel swept = **423 candidate measurements per phase**. HIP events, 9 bursts × inner launches (20/15/8/4/2), round-robin across candidates, raw samples retained, FP64 reference matmul of FP16-dequantised weights, harness zeroes output before every numerical check.
- **Harness bug fixed:** `tests/w4a16_gemv_probe.py::launch_w4_gemm` previously launched a 1-D grid (`gy=1`) and covered only the first 64 rows for M>64; fixed to true 2-D grid `(ceil(N/64), ceil(M/64))`. Early bogus results discarded; all reported numbers are from the fixed harness. Existing M=8 chunk-probe results used `gy=1` legitimately and are unaffected.
- **Machine-readable flow:** `--phase calibrate` emitted `profiles/gfx1031-w4a16-transformer.json` (423 records, schema v1, raw 9-burst samples, model/kernel-build provenance), accepted directly by `tools/validate_profile.py` and merged by `tools/build_profile_store.py` with `profiles/gfx1031-w4a16.json` into **489 embedded profiles** (generator now chunks tables at 32 profiles to fit the Blood resolve-depth limit). No manual transfer.
- **Cold planner result (66-record store):** 60 valid workloads, only 1 exact shape match (Attention output 2048³ = old synthetic 2048³ profile), **59 valid workloads recorded unmeasured**, 30 row-major M≥5 rejected by production fallback. No extrapolation.
- **Validation pass (fresh session, 90 workloads, all 423 candidates exactness PASS):**
  - allow-experimental: **90/90 valid, 90/90 exact predictions, 0 unmeasured**; median E_prediction **0.67%**, mean 2.00%, max 37.62%; fastest kernel **86/90**, within 1% **88/90**, max selected/fastest **1.101×**; prefill regime **50/50 fastest, median E_pred 0.31%** (max 21.35% outlier row M=8192 Down k19).
  - embedded-only: 60 valid / 30 rejected, 60/60 exact, median E_pred 0.93%, max 37.62%; fastest 47/60, max selected/fastest **3.72×** (row M=4 Down GEMV vs chunk1024).
  - Outliers: trans M=1 QKV 37.62% (0.0656 predicted vs 0.0477 ms measured, same kernel); row M=8192 Down 21.35% (27.21 vs 34.59 ms, same k19); trans M=4096 Down 17.49% (10.00 vs 12.12 ms, same k12). Four decode selection misses, all close timings, worst 1.101× (trans M=4 Attention output picked chunk1024 vs faster chunk256).
- **Winners:** M=1 GEMV k13 all projections/layouts; M=2–8 decode chunk kernels win most projections (M=8: chunk512 QKV, chunk256 attn/gate/up, chunk1024 Down in both layouts); M=128–8192 transposed production k12 64×64 GEMM wins **every** projection; small-M k18/k19 win nothing in transposed prefill; row-major prefill executes only k19 and is 1.3–1.7× slower than transposed k12.
- **Cumulative full-layer projection latency (5 projections, 1 layer, HIP events, 9 bursts):** trans embedded 0.2968/0.3420/0.5657/0.8466/1.4311/4.7982/18.6014/36.6785/73.0093 ms; trans allow-exp 0.3036/0.3290/0.3909/0.4162/1.4241/4.7769/18.5689/36.6988/72.9883 ms; row embedded 0.1995/0.2554/0.5081 (M=1/2/4), rejected M≥8; row allow-exp 0.2003/0.2556/0.3302/0.4008/2.0907/6.9597/26.0346/49.7412/97.0159 ms (M=1,2,4,8,128,512,2048,4096,8192). Row allow-exp decode layer up to 2.11× faster than production transposed at M=8; trans production best for prefill.
- **Verdict:** validation phase **successful** for real-model projection numerical contract, planner calibration/accuracy, layout/regime behavior, and production isolation. **No promotion:** production selector/launcher/blobs unchanged; chunk kernels are evidence-backed decode candidates for a separate promotion review, small-M prefill not justified. **Not yet measured:** W4A16 end-to-end model quality (PPL/KL/token agreement vs Q8_0/FP16 on held-out text) and full Blood transformer runtime.
- **Tests:** `tests/test_transformer_validation.py` PASS (`docs/transformer-validation-test-output.txt`), `tests/test_registry_profile.py` PASS (489 store vs JSON, raw samples), `tests/test_planner_dll.py` PASS (489 profiles / 102 groups), `blood test` 15/15.

---

## 22. W4A16 model-quality evaluation (native HIP/Blood path, no torch)

- **Harness:** `tests/w4a16_quality_native.py` + `kernels/w4a16_eval_ops.hip` (RMSNorm, Llama NORM RoPE, causal softmax, SiLU, residual, embedding, NLL/KL/top-5). Projections and LM head run through `bloodplugs.dll` device APIs (`dev_gemm_f16` for Q8-ref; `dev_gemm_w4a16_ex` transposed GEMM for W4A16). Full report `docs/W4A16-MODEL-QUALITY.md`; raw log `docs/w4a16-quality-native-output.txt`; JSON `docs/w4a16-quality-native-report.json`.
- **Setup:** Llama-3.2-1B-Instruct Q8_0 weights; Q8_0-dequantised FP16 reference vs W4A16 symmetric mode 1 G=32 on all 16 layers' QKV/O/Gate/Up/Down projections (embeddings/LM head/norms kept Q8_0-dequantised FP16); held-out WikiText-2 test split (`data/wikitext-2/test.txt`, SHA-256 `d790b833…`), Llama-3.2 tokenizer via llama.cpp, BOS once, first 32,768 tokens → 16 × 2048-token non-overlapping windows = 32,752 predicted tokens.
- **Held-out results:** Q8_ref PPL **12.7604** (NLL 2.5463) vs W4A16 PPL **14.8393** (NLL 2.6973), ΔNLL +0.1509, **PPL +16.29%**. KL(Q8‖W4) mean **0.13919** (median 0.0999, p95 0.404, max 4.627); top-1 agreement **81.38%**; top-5 overlap 78.70%, exact top-5 set 24.37%.
- **Layer-wise:** residual hidden RMS error vs Q8_ref is 11.20% at L0, drops to 5.81% at L1, then grows monotonically to 32.73% at L15 (cosine 0.9938 → 0.9510). Direct per-projection output error (W4A16 on same input): QKV 3.45%, O **10.38%**, Gate 6.09%, Up 8.93%, Down **9.27%** mean RMS relative; O/Down are the sensitive projections.
- **Sequence-level:** 4 raw prompts × 16 greedy tokens: mean matching prefix 3.75/16, token agreement 23.4%, 0/4 exact; first divergence after 2–7 tokens.
- **External cross-check:** `llama-perplexity` 1.2.0-dev build 13599 native Q8_0 under its v1 protocol (BOS at each window start, last 1023 predictions scored) gives final PPL 11.4751; the native Q8_ref forward under the same protocol gives 11.4772 (0.018% final diff, max cumulative chunk diff 0.068%). This validates the forward stack; the main 12.7604 vs 11.4751 difference is the scoring protocol (all 2047 predictions per continuous window vs llama.cpp's last-half protocol).
- **Verdict:** **quality gate NOT passed for the current naive symmetric G=32 quantiser** (+16.3% PPL, early greedy divergence), with the Q8_ref forward externally validated against llama.cpp. Do not promote W4A16 kernels to production yet; next quality work: better group-32 scaling/clipping, mode 0/2 comparison, mixed precision for O/Down. Testing-only dequantisation in the eval harness is allowed; actual DLL use must keep weights quantised natively (W4A16 packed 4.5 bpw + fused LDS dequant, Q8_0 stays Q8_0) — no full-model FP16/FP32 copies in RAM/VRAM.
- **Bring-up fixes:** initial helper RoPE used NeoX split-half; GGUF Llama uses `LLAMA_ROPE_TYPE_NORM` consecutive pairs (fixed). GPU forward vs CPU NumPy reference: layer-wise cosine ≥ 0.99999, identical top-1 IDs. Torch/ROCm verified installed (`torch 2.17.0a0+rocm10.4.0a20261205`, HIP 7.18.26484, gfx1031 available) for optional test-only cross-checks; committed evaluator uses no torch.
- **Tests:** `tests/test_quality_report.py` validates report provenance, PPL/KL/top-k arithmetic, layerwise summaries, sequence divergence arithmetic, external cross-check thresholds (≤0.5% rel diff), and doc consistency.

---

## 23. W4A16 Quality Optimisation v1 (calibration + format experiments)

- **Scope/guardrails:** calibration and quantisation-format experiments only; production kernel engine, production selector, production INT4 c8 blob and production W4A16 blob unchanged; no W4A8/W4A4 started; no-bloat rule preserved (runtime formats stay packed 4-bit + fp16 scales; mode 0 adds fp16 integer zeros; no full-model FP16/FP32 copies in production). Full report: `docs/W4A16-QUANT-OPT.md`, JSON `docs/w4a16-quant-opt-v1-report.json`, raw log `docs/w4a16-quant-opt-v1-output.txt`.
- **Calibration/evaluation separation:** calibration uses WikiText-2 **train** split slice (first 16,384 tokens, BOS once, 8 × 2048 windows; `data/wikitext-2-train/calibration.llama32.tokens.json`, full train SHA-256 `9e9fa1ad…`, slice IDs SHA-256 `9b6da6c4…`); held-out evaluation uses WikiText-2 **test** split only (same 16 × 2048 windows = 32,752 predicted tokens; Q8_ref PPL 12.7604, validated against llama.cpp native Q8_0). Per-layer/projection calibration activation second moments `h_j` are computed by Q8_0 forward over calibration windows only and normalized to mean 1; no test tokens are used for scales, zero points, clipping factors or activation statistics.
- **Formats/rules:** existing W4A16 device API with mode 1 symmetric offset-binary (`z=8`, 4.5 bpw at G32) vs mode 0 asymmetric unsigned affine (`z∈[0,15]` fp16 integer, 5.0 bpw at G32); logical group `G∈{32,64,128}` represented on current G=32 kernel by replicating metadata G/32 times (logical compact bpw: sym 4.5/4.25/4.125, asym 5.0/4.5/4.25; current-kernel expanded metadata stays 60.82 MB sym / 121.63 MB asym for all G at G32-expanded indexing). Rules: `absmax` control; `row_alpha` per-output-channel clipping alpha grid (sym 8 values 0.60..1.00, asym 5 values 0.85..1.05); `group_mse` per-group alpha grid (sym 8 values; asym 5 values + two-stage ±1 integer zero refinement) optionally activation-weighted by `h_j`; all calibration parameters fold into existing fp16 scales/zeros (no extra runtime tensor).
- **14-config results (held-out test):** control `sym-g32-absmax` reproduces PPL 14.8393 (+16.29%), KL 0.13919, top-1 81.38%, hidden L15 32.73%. Best symmetric: `sym-g32-actrowalpha` PPL 14.4418 (+13.18%), KL 0.11285, top-1 82.94%, hidden L15 26.42%, wRMS 9.68%, 4.5 bpw. Best overall: `asym-g32-actgmse` PPL **14.0305 (+9.95%)**, KL **0.08481**, top-1 **84.71%**, top-5 exact 34.01%, hidden L15 **24.84%**, wRMS 8.12%, 5.0 bpw (calibration mean α 0.991, zero offset on 6.74% of groups). Asymmetric absmax G32: PPL 14.1837 (+11.15%), KL 0.09758, top-1 84.08%, hidden 26.58%, wRMS 8.21%.
- **Group size:** calibrated asymmetric G32 14.0305 (+9.95%, 5.0 bpw) → G64 14.2959 (+12.03%, 4.5 bpw, saves 60.82 MB logical metadata) → G128 15.0633 (+18.05%, 4.25 bpw); symmetric absmax G32/G64/G128: PPL 14.8393/15.4620/16.1846. Smaller group is required for quality in v1; current kernel cannot realize compact G>32 metadata savings.
- **Performance (layer-0 gate 8192×2048, HIP events, 7×10 median):** symmetric mode 1 decode M=1 0.0640 ms, M=8 0.1495 ms; asymmetric mode 0 decode M=1 0.0909–0.0957 ms (+42–50%), M=8 0.1819–0.1908 ms (+22–28%) due to the extra zero-point metadata stream; prefill M=128 ~0.335–0.354 ms and M=512 ~1.237–1.252 ms within noise. Mode 0 zero-point compaction (4-bit/int8) or fused metadata would require future kernel-format work.
- **Findings:** (1) asymmetric mode 0 G32 is the largest single quality gain; (2) activation-weighted calibration matters — symmetric group-MSE reduced weight/output RMS and mean KL yet worsened PPL (15.27; NLL worse in 12/16 windows), showing weight-MSE is not a reliable PPL proxy and tail/outlier preservation matters; (3) best config still has O 8.00% and Down 6.96% output RMS error and hidden L15 24.84%; (4) all 14 configs FAIL both strict (ΔPPL≤5%, KL≤0.05, top-1≥95%) and lenient (ΔPPL≤10%, KL≤0.05, top-1≥90%) gates: best meets lenient PPL (+9.95%) but fails KL (0.08481) and top-1 (84.71%).
- **Verdict:** no W4A16 configuration approved for production; production unchanged. Next quantisation-quality v2 (same W4 format first): Hessian/error-feedback weight reconstruction (GPTQ-style) with calibration activations, activation-aware per-input-channel rescaling (AWQ-style; evaluator-only first), tail/KL-aware calibration objective, and possibly G16/outlier-channel protection (needs kernel format support); no W4A8/W4A4.
- **Tests:** `tests/test_quant_opt.py` PASS (baseline bit-equivalence with production quantiser, pack/dequant contract, mode 0/1 + G64/G128 replication, calibration rules, storage bpw math, train/test split provenance); `tests/test_quant_opt_report.py` PASS (14-config matrix, provenance/disjointness, per-config storage/quality/layer/projection/performance/gate arithmetic, control reproduction, doc consistency).

---

## 24. W4A16 Quality Optimisation v2 (GPTQ + AWQ + tail/KL-aware calibration)

- **Scope/guardrails:** evaluator-only algorithms on the existing asymmetric mode-0 G=32 format; production kernel engine, selector, INT4 c8 blob and W4A16 blob unchanged; no bit-width increase (no W4A8/W4A4); no-bloat rule preserved (runtime weights remain packed 4-bit + fp16 scales/zeros; AWQ adds only fp16 per-input-channel activation scales, 524,288 B model-wide = +0.0043 bpw; evaluator-only scale helper kernel; no full-precision weight copies in runtime format). Report `docs/W4A16-QUANT-OPT-V2.md`, JSON `docs/w4a16-quant-opt-v2-report.json`, raw log `docs/w4a16-quant-opt-v2-output.txt`.
- **Calibration/evaluation isolation:** same WikiText-2 train slice (first 16,384 tokens, 8×2048) for activation moments, Hessians, AWQ scales, tail token weights (top-decile calibration Q8 NLL weight 3×, normalized mean 1) and calibration-split diagnostics; held-out WikiText-2 test (16×2048, 32,752 predicted tokens) evaluated once per final config; no test tuning.
- **Algorithms:** (A) blocked GPTQ (block 128, group 32, damp 0.01×mean diag, fp32 damped Hessian inverse via Cholesky; error-compensated asymmetric G=32 quantisation; mathematically identical to sequential GPTQ); (B) AWQ-style per-input-channel scales `s_j=a_j^α/w_j^(1-α)` geometric-mean normalized/clipped [0.1,10], 11 α strengths 0.0..1.0 searched per layer/projection on calibration diagonal-activation output-error proxy; runtime applies `1/s_j` to activations via evaluator kernel, weights quantized as `W·diag(s)`; (C) KL/tail-aware calibration = tail-token-weighted Hessian + tail-weighted asymmetric group-MSE scale/zero selection (two-stage grid); AWQ-scaled Hessian inverse `diag(s) Hinv diag(s)`.
- **Results (held-out):** `v1-asym-g32-actgmse` control PPL 14.0305 (+9.95%), KL 0.08482, top-1 84.71%, hidden L15 24.84% (reproduces v1 within 0.02 pp top-5-set due fp32 moments). `gptq-g32` PPL 14.1634 (+11.00%), KL 0.09467, top-1 84.01%, hidden 22.87% (error compensation lowers most projection output errors but weight RMS rises to 10.17%; not sufficient alone). `awq-g32` PPL 13.4515 (+5.42%), KL 0.04636, top-1 88.67%, hidden 16.52% (largest single gain; selected α 0.3×51, 0.4×29). `gptq-awq-g32` PPL 13.1839 (+3.32%), KL 0.03712, top-1 89.84% (0.16 pp short of lenient), hidden 14.91%. `gptq-kl-g32` PPL 14.2374 (+11.58%), KL 0.08524, top-1 85.08%, hidden 22.10% (KL/tail metrics improve vs GPTQ alone). `combined-kl-g32` PPL **13.1270 (+2.87%)**, KL **0.03420**, top-1 **90.34%**, top-5 exact 50.98%, hidden L15 **13.89%** (cosine 0.99030), tail KL 0.04593, tail top-1 86.05%, tail top-5 exact 44.26%, cal KL 0.02716, cal top-1 91.16%.
- **Gate verdict:** `combined-kl-g32` passes the **lenient** gate (ΔPPL +2.87%≤10%, KL 0.03420≤0.05, top-1 90.34%≥90%) but **fails strict** (top-1 90.34%<95%; ΔPPL and KL pass strict components). Other five configs fail both gates. Lenient pass is not automatic production approval; production remains unchanged and promotion blocked pending strict gate and separate review.
- **Storage/performance:** mode-0 G=32 base 608,174,080 B / 5.000 bpw (486.54 MB packed + 121.63 MB metadata); GPTQ adds none; AWQ total 608,698,368 B / 5.0043 bpw; kernel-expanded metadata 121.63 MB unchanged. W4 gate 8192×2048: decode M=1 0.0902–0.0945 ms, M=8 0.1786–0.1834 ms; prefill M=128 0.3341–0.3393 ms, M=512 1.2506–1.3010 ms. AWQ evaluator scale kernel M=1 0.0080–0.0111 ms, M=8 0.0092–0.0106 ms, M=128 0.0118–0.0133 ms, M=512 0.0220–0.0234 ms; must be fused into adjacent RMSNorm/SiLU/attention-output path before promotion.
- **Tests:** `tests/test_quant_v2.py` PASS (GPTQ blocked equivalence/error reduction, AWQ search bounds/objective, tail weights/second moments, storage overhead); `tests/test_quant_v2_report.py` PASS (provenance/isolation, 6-config matrix, AWQ grid, storage/tail/logit/quality/layer/performance/gate arithmetic, control reproduction, doc/log consistency). No W4A8/W4A4 started.

---

## 25. W4A16 Quality Optimisation v3 (freeze, independent validation, AWQ runtime integration)

- **Scope/guardrails:** freeze `combined-kl-g32`; independent held-out validation; evaluator AWQ fusion; isolated experimental AWQ format/loader/APIs. Production INT4 c8 blob, production W4A16 blob/selector and existing symmetric/mode APIs unchanged; experimental AWQ module/API is separate, opt-in (default off), and existing W4A16 remains fallback; no W4A8/W4A4; no full-precision runtime weight copies. Report `docs/W4A16-QUANT-OPT-V3.md`; manifest `docs/w4a16-v3-frozen-candidate.json`; validation report `docs/w4a16-v3-independent-validation-report.json`; runtime fusion report `docs/w4a16-v3-runtime-integration.json`; plugin benchmark `docs/w4a16-v3-plugin-integration.json`.
- **Frozen candidate:** `combined-kl-g32`; 16 layer artifact files 609,320,896 B, combined digest `f9e9ae946d3001a7…`; parameters mode 0 G=32, AWQ grid 0.0..1.0 (selected 0.3×51, 0.4×29), GPTQ block 128 / damp 0.01 / tail-weighted Hessian / scaled inverse / two-stage asymmetric group MSE; calibration WikiText-2 train slice only; artifact verifies SHA-256 and reproduces v2 WikiText-2 test exactly (PPL 13.126953, KL 0.034204, rel diff 0.0).
- **Independent validation:** new corpora in `data/validation/` (WikiText-2 validation text SHA-256 `f0737ed3…`, PTB test `dd65dff3…`; 16×2048 windows/32,752 predicted tokens each; never used for calibration/config selection). WikiText-2 validation: Q8_ref PPL 10.6698 → W4 10.9623 (+2.74%), KL 0.03184, top-1 90.99%, top-5 set 53.03%, tail KL 0.04459, hidden L15 14.21% → **lenient PASS, strict FAIL**. PTB test: PPL 22.9713 → 23.7813 (+3.53%), KL 0.04901, top-1 87.96%, top-5 set 45.41%, tail KL 0.06073, hidden L15 16.62% → **lenient FAIL (top-1 <90%, tail KL >0.05), strict FAIL**. Greedy 6×16: mean prefix 7.83/16, agreement 48.96%, 2/6 exact. Independent confirmation is **partial**; production promotion remains blocked.
- **Evaluator AWQ fusion (stage 3):** `kernels/w4a16_eval_ops.hip` adds `eval_rmsnorm_scale_kernel` (qkv), `eval_rmsnorm_dual_scale_kernel` (gate+up), `eval_store_head_scale_kernel` (o), `eval_silu_mul_scale_kernel` (down), emulating the two fp16 roundings. Canonical vs fused logits bit-exact (max diff 0 over 262,668,288 entries) and WikiText-2 validation metrics identical (PPL 10.962317, KL 0.031842, top-1 90.987%); eliminates 80 separate scale kernels/forward. Full-forward evaluator timings noisy (Python/launch-orchestration): M=1 61.65→61.29 ms, M=8 73.56→72.57 ms, M=128 83.59→84.53 ms, M=512 164.86→163.05 ms.
- **Experimental plugin integration (stage 4):** new `.w4awq` v1 format/loader/exporter (`tools/w4awq_format.py`, `tools/export_w4a16_awq.py`; frozen archive 80 tensors, 608,745,072 B, SHA-256 `b6ce8861…`, packed 486,539,264 B + scales/zeros 121,634,816 B + AWQ inv_scale 524,288 B). New separate kernel module `kernels/w4a16_awq.hip` → `build/w4a16_awq_gfx1031.hsaco` → `src/w4a16_awq_blob.blood` with `gemm_nt_w4a16_awq_kernel`/`gemv_nt_w4a16_awq_kernel` fusing fp16 `inv_scale` into activation staging (modes 0/1/2, both metadata layouts; bridge kernel IDs 14/15, separate module load). New Blood exports: `bloodplugs_set_w4a16_awq_enabled` (default 0), `bloodplugs_w4a16_awq_select_kernel` (14/15, production selector still 12/13), host/device `bloodplugs_gemm_w4a16_awq(_ex)`, `bloodplugs_dev_gemm_w4a16_awq(_ex)` with K-length fp16 inv_scale and 16B alignment checks. All 80 frozen tensors at M=8 GEMM + 5 layer-0 M=1 GEMV match unchanged W4A16 kernel on fp16 pre-scaled activations with max diff 0.0. Layer-0 5-projection totals (M=1/8/128/512 ms): separate scale+old W4 0.5628/1.0411/1.5998/4.8783 vs AWQ-fused 0.5452/1.0304/1.6453/5.0230 (decode win, ~3% prefill overhead; adjacent-op RMSNorm/SiLU fusion preferred).
- **Tests:** `tests/test_w4awq_format.py` PASS; `tests/test_w4a16_awq_dll.py` PASS; `tests/test_w4a16_v3_reports.py` PASS; `tests/test_w4a16_dll.py` PASS (production fallback unchanged); `tests/test_dll.py` PASS; `blood check` OK, `blood lint` 0 findings, `blood test` 15/15. No W4A8/W4A4 started; no production blob/selector changes.

---

## 26. W4A16 Quality Optimisation v4 (domain-robust calibration + full `.w4awq` model-path validation)

- **Scope/guardrails:** frozen v3 `combined-kl-g32` kept as permanent control; quality gates unchanged; no bit-width increase (no W4A8/W4A4); production INT4 c8 blob/W4A16 blob/selector unchanged; experimental AWQ APIs stay opt-in/default off; no full-precision runtime copies. Report `docs/W4A16-QUANT-OPT-V4.md`; artifacts `docs/w4a16-v4-analysis-report.json`, `docs/w4a16-v4-v4-div2-w2ptb.json`, `docs/w4a16-v4-v4-div3-w2ptb-lit.json`, `docs/w4a16-v4-candidates-report.json`, `docs/w4a16-v4-model-path-report.json`; corpora `data/v4-validation/` (WikiText-103 test text SHA-256 `4f3e427e…`, PTB validation `c9fe6985…`, Gutenberg Pride and Prejudice `67e9d401…`); training-only calibration slices `data/calibration/v4/` (PTB train slice `56cfbe57…`, Gutenberg training books slice `6fb294a7…`).
- **PTB diagnostic (`tests/w4a16_v4_analysis.py`, diagnostic only):** 46% of PTB test rows rare/unseen in the 16k WikiText-2 calibration slice (unseen 28.2%, KL 0.0640, top-1 85.5%; common 0.0350/91.2%); word-start tokens dominate (KL 0.0534, top-1 86.0%). Activation shift PTB/cal normalized channel ratios: qkv p95 1.31/max 3.0/cos 0.9817; o p95 1.97/max 40.0/4.8% >2×/cos 0.9503; gate/up p95 1.34/max 3.3/cos 0.9628; down p95 2.01/max 172.7/5.1% >2×/cos 0.9365. PTB projection error deltas vs WikiText-2 valid: qkv +0.16, o +0.29, gate +0.46, up +0.59, down +0.52 pp. Frozen AWQ α: 0.3×51, 0.4×29.
- **Domain-diverse calibration (training data only, v3 algorithm):** `v4-div2-w2ptb` (4 WikiText-2 train + 4 PTB train windows; 16,384 tokens; α 0.3×49/0.4×31) and `v4-div3-w2ptb-lit` (3 WikiText-2 + 3 PTB + 2 Gutenberg training-book windows; α 0.3×51/0.4×29). Evaluated once on new untouched corpora (PTB test NOT used): control `combined-kl-g32` WikiText-103 test +4.29%/KL 0.04225/top-1 89.28%, PTB valid +3.77%/0.04765/87.66%, Gutenberg +4.98%/0.12845/81.03% (all FAIL lenient); `v4-div2` +5.00%/0.04416/89.28%, +2.22%/0.04138/88.13%, +10.02%/0.14199/80.44% (all FAIL); `v4-div3` +4.54%/0.04378/89.24%, +3.01%/0.03994/88.87%, +5.24%/0.11376/82.03% (all FAIL). No candidate passes lenient on any v4 corpus; control retained, no v4 candidate promoted, production promotion blocked.
- **Full `.w4awq` model-path validation (`tests/w4a16_v4_model_path.py`):** frozen v3 archive through loader; `awq_kernel` (new AWQ module/API) vs `fused_ops` (adjacent-op fusion + existing W4A16 API) logits bit-exact (0/262,668,288 diff); identical quality matching control on 3 v4 corpora; greedy 6×16 prefix 7.83/16, agreement 48.96%, 2/6 exact. Full-forward throughput M=1/8/128/512: `fused_ops` 60.34/77.92/86.71/164.71 ms (16.57/102.68/1476.2/3108.5 tok/s) vs `awq_kernel` 62.15/76.52/89.54/168.18 ms (16.09/104.55/1429.5/3044.3 tok/s). Setup: archive load+verify 0.52 s (0.27 nohash), convert 0.29 s, model init 16.41 s, upload 0.156 s; GPU 5,497→6,101 MB after upload (payload +604 MB; no FP16 copy), peak polled 6,101 MB; system RSS 90→708→2,705 MB after upload, peak working set 6,925 MB.
- **Tests:** `tests/test_w4a16_v4_reports.py` PASS; prior v1/v2/v3/quality/registry/planner/validator/DLL tests PASS; `blood check` OK, `blood lint` 0 findings, `blood test` 15/15. No W4A8/W4A4 started; no production blob/selector changes.

---

## 27. W4A16 Quality Optimisation v5 (outlier-aware O/Down experiments)

- **Scope/guardrails:** frozen v3 `combined-kl-g32` kept as control; only Attention-output (o) and Down projections recalibrated (16 layers × 2), QKV/Gate/Up frozen v3; calibration training data only (4 WikiText-2 train + 4 PTB train windows = 16,384 tokens; cached O/Down activations, 32 fp16 tensors; tail NLL weights 1,638/16,376 threshold 7.3111 weight 3.0); evaluator-only, no production kernel/selector/blob changes; no full-model recalibration; no W4A8/W4A4; no full-precision runtime copies; no held-out tuning; no automatic promotion. Report `docs/W4A16-QUANT-OPT-V5.md`; report JSON `docs/w4a16-v5-experiment-report.json`; log `docs/w4a16-v5-experiment-output.txt`; test `tests/test_w4a16_v5_report.py`; script `tests/w4a16_quant_v5.py`.
- **Control reference:** existing v3/v4 metrics recorded (v3 WikiText-2 validation +2.74%/KL 0.03184/top-1 90.99% lenient pass; PTB test +3.53%/0.04901/87.96% fail; v4 corpora all FAIL). E0 on mixed calibration: O/Down weight RMS 9.62/10.57%, O/Down output error 5.76/3.06%, cal KL 0.03809, top-1 89.69%, PPL Δ +3.49%, tail KL 0.04982, O+Down kernel M1/M128 0.2080/0.6493 ms, full decode M=1 52.25 ms.
- **Experiments:** E0 control; E1 robust AWQ (99% winsorized activation second moment, clip x² at 16× mean, robust tail-weighted group objective, standard clipping grid 0.85–1.05; Down AWQ α mean 0.375, clip mean 0.9992); E2 adaptive clipping (standard AWQ, channel-sensitive tail-weighted objective × clipped max/mean ratio 1..32, widened grid 0.75–1.10; Down α mean 0.3625, clip mean 1.0071); E3 combined reconstruction (robust AWQ + robust tail-weighted sensitivity objective + widened adaptive clipping); E4 outlier protection (E3 + fp16 residual + int32 index for top-16 high-impact input channels per matrix = 512 channels, 2,099,200 B = 0.34% base format / 0.0173 global bpw / 0.0500 O+Down bpw). Outlier channels listed in report `outlier_selection_E4` (O 241 distinct channels over 256 selections, Down 251 over 256; layer 0 O/Down lists recorded).
- **Metrics:** E1 cal KL 0.03517/top-1 89.46%/output 5.33/2.94%/wRMS 9.63/10.62%/kernel 0.2048 ms/full 55.20 ms → reject (top-1 −0.23 pp; full latency 1.056×); E2 0.03380/90.05%/5.32/2.59%/9.55/10.56%/0.2012 ms/54.82 ms → PASS screening (avg error −11.45%, KL −0.00429, top-1 +0.37 pp, kernel 0.967×, full 1.049×); E3 0.03518/89.56%/5.32/2.93%/9.57/10.59%/0.1980 ms/54.95 ms → reject (only full latency 1.052×, within ~5% sequential noise for structurally identical kernels); E4 0.03455/89.53%/5.47/2.55%/9.54/10.58%/0.3050 ms/60.41 ms → reject (kernel 1.466×, full 1.156× real cost of gather+fp16 residual GEMM+add chain). All experiments calibration eval 9.7–9.9 s + benchmark 0.67–0.75 s (<5 min GPU budget); total script 844 s (14.1 min).
- **Validation of E2 (selected):** v4 corpora held out from v5 fitting (already evaluated in v4; not globally unseen/blind for the overall programme) — WikiText-103 test PPL +3.44%, KL 0.04251, top-1 89.15%, tail KL 0.05340, hidden L15 15.27% (FAIL); PTB validation +4.07%, 0.04316, 88.35%, 0.05311, 14.38% (FAIL); Gutenberg Pride and Prejudice +6.07%, 0.12919, 81.07%, 0.16581, 22.80% (FAIL). Lenient and strict gates fail on all three; gates unchanged (lenient PPL≤10%/KL≤0.05/top-1≥90%; strict PPL≤5%/KL≤0.05/top-1≥95%).
- **Post-run review qualifications:** the v4 corpora were held out from v5 fitting but previously evaluated in v4; future work requires a genuinely new blind evaluation corpus. E2's full-decode pass is marginal/near-threshold and inconclusive (1.0493 vs 1.05; median of nine sequential samples without preserved dispersion; documented v4 timing variance), not a proven end-to-end performance improvement. The 11.45% average output-error improvement is an equal-weight average of O (−7.59%) and Down (−15.31%) relative errors, not overall model-error reduction. These are recorded in report `post_run_review`.
- **Decision:** validation fails; **retain frozen v3 `combined-kl-g32` and stop/close the optimisation cycle; no candidate promoted; production promotion remains blocked.** E4 shows Down output-error benefit but runtime cost (reconstruction value, not a production path); E2 shows calibration-only gains but no cross-domain gate passage. Do not start v6 as another AWQ-alpha/clipping/O-Down channel-selection variation; further work only with a materially different hypothesis. No W4A8/W4A4; production INT4 c8 blob/W4A16 blob/selector unchanged; no automatic production promotion.
- **Tests:** `tests/test_w4a16_v5_report.py` PASS; prior v1–v4/quality/registry/planner/validator/AWQ/DLL tests PASS; `blood check` OK, `blood lint` 0 findings, `blood test` 15/15.

---

## 28. W4A16 post-v5 error-propagation diagnostic (Q8_0 reference vs frozen v3)

- **Scope/guardrails:** one controlled GPU diagnostic run; diagnostic-only capture instrumentation, no quantisation/training/parameter search, no production changes, no W4A8/W4A4, no full-precision runtime copies, no automatic promotion. Report `docs/W4A16-ERROR-PROPAGATION-INVESTIGATION.md`; JSON `docs/w4a16-error-propagation-report.json`; CSV `docs/w4a16-error-propagation-results.csv`; log `docs/w4a16-error-propagation-run.log`; schema `docs/w4a16-error-propagation.schema.json`; evidence matrix `docs/w4a16-v1-v5-evidence-matrix.md`; feasibility `docs/w4a16-hypothesis-feasibility.md`; D1/D2 under `data/error-propagation/`.
- **D1/D2:** D1 TinyStoriesV2-GPT4-valid (HF roneneldan/TinyStories, CDLA-Sharing-1.0) first 16,384 tokens = 8×2048 windows, outside v1-v5 history and held out from v5 fitting; inspected, therefore not blind confirmation (`input SHA-256 14679611…`). D2 Databricks Dolly 15k (CC-BY-SA-3.0) flattened first 16,384 tokens, sealed/unevaluated, only manifest hash/status read (`manifest SHA-256 c3c11ce7…`). Model Q8_0 SHA-256 `432f310a…`; frozen v3 combined-kl-g32 digest `f9e9ae94…`.
- **Capture/parity:** diagnostic-only `NativeModel.forward(capture_hook=None)` default adds no normal-path work; 11 capture points/layer (layer input/output, attention/FFN residual before/after add, QKV/O/Gate/Up/Down outputs); 1,408/1,408 records per variant, missing=0, duplicates=0; bounded raw fixture first 4 tokens window0 all 176 points/variant (7.1 MB each); instrumented-vs-uninstrumented logits bit-exact for Q8 and W4 (max abs diff 0.0 over 8,208,384 entries each). GPU time 229.3 s, wall 249.0 s (<30 min target); GPU used 6,101.5 MB; peak working set 7,707.7 MB.
- **D1 results:** Q8 PPL 4.8684 → W4 4.9285 (+1.23%), KL(Q8||W4) mean 0.04016/median 0.02518/p95 0.12268/max 2.6867, top-1 90.02%; all 8 windows first disagree (mean matching prefix 6.625 rows). Absolute hidden-output RMS grows every layer (0.00327→0.09663); relative L0 8.86% → L1 4.21% (scale effect) → L14 13.25% → L15 17.39%; L15 increment 30.1% of final absolute error, 69.9% accumulated before L15. Mean local projection rel RMS: Down 20.94%, O 18.92%, Up 16.58%, Gate 11.05%, QKV 6.33%; all substantial across layers, L15 local means lower than several earlier layers despite hidden step. Frequency buckets: unseen 39.09% KL 0.0485/top-1 88.96%; rare 17.53% 0.0433/88.71%; mid 16.29% 0.0362/90.25%; common 27.10% 0.0285/92.27%.
- **Decision:** broad, early, distributed error across all layers/projections with no localized testable source and no bounded low-cost remedy; prior v4/v5 calibration/outlier/clipping approaches failed cross-domain gates or cost runtime. Under plan §14 outcome 2: **freeze W4A16 research for this cycle; retain frozen v3 reference; D2 remains sealed; production promotion blocked; do not start v6 by default.** D1 aggregate lenient-like numbers on simple TinyStoriesV2 are diagnostic only, not blind confirmation or promotion evidence; strict fails.
- **Tests:** `tests/test_w4a16_error_capture.py` PASS; `tests/test_w4a16_error_report.py` PASS; existing tests PASS.

---

## 29. Production INT4 c8 end-to-end validation and performance baseline (protocol v1)

- **Scope:** benchmark the unchanged production INT4 engine via `bloodplugs_dev_gemm_i4` (production dispatch c8/8x8/8x4/GEMV/control unchanged; production blob/source hashes verified unchanged; W4A16 frozen tag `w4a16-research-frozen-v3`; D2 sealed/untouched). Evaluator-only quantise/dequant helpers in isolated `kernels/int4_eval_ops.hip` (not embedded). Report `docs/PRODUCTION-INT4-C8-BENCHMARK.md`, `docs/production-int4-c8-report.json`, log `docs/production-int4-c8-output.txt`; harness `tests/int4_c8_model.py`, `tests/int4_c8_bench.py`, `tests/test_int4_c8_model.py`, `tests/test_int4_c8_report.py`.
- **Protocol v1:** Q8_0-dequantised FP16 reference vs INT4 candidate using unchanged production INT4 GEMM for all 16 layers QKV/O/Gate/Up/Down + tied LM head; symmetric per-output-row weight scales (`max/7`) + dynamic per-token activation scales (`max/7`), signed [-7,7] nibbles low=even k/high=odd k, exact INT32 GEMM, dequant `C*sx*sw`; no calibration. Embedding lookup remains Q8-dequantised FP16; attention/norm/RoPE/softmax/residual same evaluator ops.
- **Numerical correctness:** production kernel exactness 12/12 bit-exact checks (projections M=1/M=128 paths GEMV/8x4/c8; LM head M=1/M=8 GEMV); quant/dequant probe layer0/O max abs 2.38e-7/rel 4.03e-8; 128-token logits deterministic bit-exact; Q8 reference PPL reproduces 12.760355 (WikiText-2 test) and 4.868444 (D1).
- **Quality baseline (protocol v1, not approved):** WikiText-2 test Q8 12.7604 → INT4 1531.8130 (+11904.47%), KL 4.89578, top-1 12.44%, tail KL 4.67189; D1 4.8684 → 651.0323 (+13272.49%), KL 5.16439, top-1 10.75%; uncalibrated per-row/per-token INT4 is numerically correct but not usable LLM quality; no production promotion/quality approval.
- **Performance:** full-forward median ms Q8→INT4: M=1 53.03→65.66 (0.81×); M=8 84.16→50.13 (1.68×); M=128 100.74→58.37 (1.73×); M=512 205.97→185.85 (1.11×); M=2048 796.14→295.27 (2.70×); raw samples retained. Kernel-only production INT4 at M=2048: qkv 62.89, o 59.47, gate 72.86, up 71.10, down 72.81, LM head 77.22 TOPS; M=512 all c8; M=128 gate/up/LM-head c8, qkv/o/down 8x4; M=1/8 GEMV.
- **Memory:** logical INT4 candidate linear weights 619,893,760 B packed+scales (no FP16 weight copies); evaluator harness (Q8 reference + INT4 coexistence) GPU used 7,224.8 MB/12,868.1 MB, system peak working set 5,307.8 MB; embedding lookup FP16 boundary documented.
- **Tests:** `tests/test_int4_c8_model.py` PASS; `tests/test_int4_c8_report.py` PASS; prior tests PASS. No production blob/kernel/format/selector/planner change; D2 sealed.
