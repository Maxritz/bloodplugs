# RDNA2 LLM Kernel Pack — Kernel Catalogue, Optimal Paths and Extensions

**Status:** Phase 0 design evaluation of every operator family in the plan. Nothing below is implemented in Phase 0 except the standalone build/device query and the float32 test smoke kernel; every operator entry point returns `RDNA2_ERR_UNSUPPORTED` and registry records are `PLANNED, compiled=0, reachable=0`. Entries describe the **target most-optimal RDNA2 gfx1031 path** and **extensions** to implement and validate phase by phase; no unmeasured speedup is claimed.

**Target assumptions (gfx1031 / RX 6700 XT, RDNA2 wave32):** no hardware WMMA/MFMA; the matrix engine is VALU dot instructions (`v_dot2_f32_f16`, `v_dot2_i32_i16`, `v_dot4_i32_i8`, `v_dot8_i32_i4`), VGPR fragments, LDS staging, vectorized global loads (e.g., `uint4`/`ds_read_b128`), conflict-aware LDS strides (e.g., stride 68 dwords), explicit wave barriers, and host-side shape/layout dispatch. No GDS/GWS global barrier, no cross-workgroup spin wait, no cross-WGP LDS assumption. HIP device kernels are compiled with ROCm clang for gfx1031; standalone host code is C/C++.

## 0. Priority and status legend

- **Priorities:** P0 = usable general decoder-LLM backend; P1 = efficient modern models/long context; P2 = optional/specialised.
- **Status:** `PLANNED` (phase 0 catalogue), `PORT` (existing validated semantics to extract), `OPT-IN` (experimental profile after independent revalidation), `EXCLUDED` (not default pack).
- **Blood feasibility:** all device kernels require HIP/ROCm (Blood 0.0.25 has no AMDGPU kernel backend/intrinsics; see [`BLOOD_ASSESSMENT.md`](BLOOD_ASSESSMENT.md)). Reference CPU/packing/dispatch/catalogue logic and optional adapters can be written in Blood.

## 1. Matrix and linear algebra

| Family | Pri | Baseline / reuse | Most-optimal RDNA2 gfx1031 path | Extensions and improvements | Blood feasibility |
|---|---|---|---|---|---|
| Software cooperative matrix tiles | P0 | `kernels/gemm.hip` tile/load/dot patterns | `src/matrix/matrix_primitives_gfx1031.hip`: documented wave32 fragment mapping `(row,col,k)->(lane,VGPR)`, dot wrappers for dot2.f16/dot2.i16/dot4.i8/dot8.i4, explicit LDS tile staging with padded strides, double-buffered software pipeline, vector loads, deterministic reductions (wave shuffle/LDS only where valid) | Reusable primitives for all matrix formats; optional parameterised tile/unroll variants (e.g., 8×8, 8×16, 16×16 accumulators) selected by measured profiles; no fake generic `wmma()` hiding layout details | HIP only |
| Dense GEMM FP16×FP16→FP32/FP16 | P0 | `gemm_nt_f16_kernel` (64×64, 128 threads, double-buffer LDS stride 68, dot2.f16) | Preserve 64×64/8×8-lane 32-acc tile as baseline; vectorize global loads (uint4/half2), swizzled group_m rasterisation for 96 MiB Infinity Cache, two-buffer LDS pipeline, FP32 accumulate, optional FP16 output epilogue | Larger/smaller tiles selected by exact-shape profiles (e.g., 128×64/64×128, small-M 16×64/32×64), fused bias/activation/residual/cast epilogues, caller-stream async launch, strided A/B/C, FP32 reference fallback | HIP only |
| Dense GEMV FP16 / BF16 | P0 | `gemv_nt_f16_kernel` (wave-row GEMV, padded M=1/2/4/8) | Wave-row GEMV reassembling each weight row once across active token rows; LDS staging for activations (60 KiB cap check), vectorized weight loads, FP32 accumulate; M≤4 decode threshold for f16 measured baseline, revisit with profiles | BF16 input path with explicit conversion/rounding semantics; fused dequant/activation epilogue; multi-token batched GEMV (M up to 8/16) with measured crossover; split-K only where CU occupancy is low | HIP only |
| INT4 GEMM (production c8 + fallbacks) | P0 | `gemm_nt_i4_c8_kernel` (128×128×128, 8 waves, 33,792 B LDS, 141 VGPR, 6 waves/SIMD), 8x8/8x4/control fallbacks, i4 GEMV; production blob `src/kernel_blob.blood` | **Protected exact extraction**: c8 cluster body unchanged; keep 16-byte alignment, low/high nibble order, signed two's-complement contract, group_m swizzle; production dispatch boundaries (`M≤8` GEMV if LDS fits; c8 if M,N≥128, c8 blocks≥32, K≥128, K%128==0, aligned; 8x8 if M,N≥2048; control if M<64 or N<64; else 8x4) | Grouped/batched projection variants, split-K/reduction only with caller scratch and measured benefit, fused scale/bias epilogue (quant format explicit), shape profiles; no modification to production c8 code or regression suite | HIP only |
| INT8 GEMM / GEMV | P0 | `gemm_nt_i8_kernel`, `gemv_nt_i8_kernel` (dot4.i8) | Preserve 64×64 tile, 128 threads, exact INT32 accumulation, byte vector loads (`uint4`), LDS double buffer; GEMV wave-row for M≤8 with LDS fit; fused quant-scale epilogue for Q8_0 path | Explicit quant scale/zero handling via epilogue/epilogue descriptor, strided tensors, small-M profiles, grouped GEMM variant | HIP only |
| INT16 GEMM / GEMV | P1 | `gemm_nt_i16_kernel`, `gemv_nt_i16_kernel` (dot2.i16) | Preserve exact 64×64/FP32-safe integer path, 2-byte vector loads, LDS staging; GEMV small-M path; use as higher-precision integer fallback | Scale/epilogue support, strided shapes, optional split-K for low occupancy | HIP only |
| W4A16 G32 GEMM | P0 | `w4a16.hip` `gemm_nt_w4a16_kernel` + `src/w4a16_blob.blood`; exact frozen G32 contract | Extract exact algorithm: pair-interleaved nibble unpack via shift/lop3/pk_add in register, `v_dot2_f32_f16`, FP16 scales/zeros G=32, modes 0/1/2, transposed `[K/32,N]` metadata for GEMM, fused dequant in load path, FP32 accumulate; no full weight dequant in global memory | Optional BF16/fp16 epilogue, caller-stream async, shape-specific tile variants only after profile; keep quant-quality frozen (no restart of W4A16 tuning) | HIP only; packers/reference in C/C++ or Blood |
| W4A16 G32 GEMV | P0 | `gemv_nt_w4a16_kernel`; row-major metadata faster for GEMV; M=1/2/4/8 padded variants | Preserve G32 fused unpack/dequant and fp16×fp16 dot2; coalesced row-major `[N,K/32]` metadata for GEMV, transposed metadata fallback per contract; 64 KiB LDS fit check (padded K staging) | Optional chunked/small-M variants as opt-in profiles only; BF16 activation semantics separate; no AWQ default | HIP only |
| W4A16 chunked GEMV | P1 | `w4a16_chunk.hip` chunk256/512/1024/2048 (not embedded) | Candidate for M=8 decode with large K / LDS cliff: chunk K stages to reduce LDS pressure while reusing weight row; independently revalidate exactness and benchmark vs G32 GEMV/GEMM per shape | Promote only via measured profiles; keep experimental/opt-in | HIP only |
| W4A16 small-M GEMM | P1 | `w4a16_smallm.hip` 16×64 / 32×64 candidates | Candidate for M=16/32 crossover: smaller M tile reduces wasted compute vs 64×64 while sharing weight staging; revalidate modes/layouts/ragged shapes | Opt-in profile entries only after passing parity + benchmark; no default replacement without profiles | HIP only |
| Grouped/batched GEMM | P1 | New (no existing multi-problem kernel) | One launch with per-group problem descriptors (A/B/C offsets, M/N/K arrays) using a persistent/grid-stride block schedule over group tiles; reuse matrix primitives; deterministic tile order; caller-provided offsets/scratch | MoE expert GEMM, multi-projection QKV/MLP batching, variable group sizes, empty groups; optional CU mask? no hidden alloc | HIP only |
| Split-K GEMM + deterministic reduction | P1 | Existing probes `i4_v5_splitk_probe.py`, `i4_v7_streamk_probe.py` (rejected as default; mixed results) | For low-parallelism small-M/large-K shapes: split K into independent partials into **caller-provided** scratch, deterministic reduction order (fixed partition tree/atomic-free) into output; only where profile predicts benefit and full occupancy otherwise | Stream-K/persistent variants as isolated experiments; no spin barriers; explicit scratch pointer/bytes in ABI; deterministic numerics gate | HIP only |
| Fused linear epilogues | P1 | Evaluator/NPU style helpers separate today | Fuse bias, residual, optional activation (SiLU/GeLU/ReLU variants), output cast and scaling in the GEMM/GEMV tile epilogue; preserve exact operation order/FP16 rounding points; avoid extra global write/read | Quantised GEMM scale epilogue (INT4/INT8/GGUF) with explicit scales/zeros; residual+norm fusion only where exact order known; measurable per-shape profiles | HIP only |
| Strided/batched projection (QKV etc.) | P1 | New explicit stride contract; evaluator concatenates QKV on host | Consume caller-specified row byte strides directly in A/B/C/LDS loads (no hidden transpose/copy); support concatenated QKV output layout and batched projection via offsets where beneficial; explicit unsupported-stride errors | Shape profiles per projection layout; optional fused QKV split+RoPE handoff to RoPE kernel; no silent layout conversion | HIP only |

### Quantised format coverage (planned; see [`FORMAT_SUPPORT.md`](FORMAT_SUPPORT.md))

| Tier | Formats | Optimal device path | Phase / status |
|---|---|---|---|
| A | F16, F32, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, W4A16 G32 | Direct block decode into VGPR/LDS fragments for dot2/dot4 paths; no full global dequant in hot path; W4A16 exact G32 preserved | F16/F32/W4A16 G32 Phase 1; Q8_0/Q4/Q5 Phase 5; BF16 conversion semantics planned |
| B | Q2_K..Q6_K | CPU unpack/dequant reference first; sub-block decode in registers/LDS feeding matrix primitives | Phase 5 |
| C | IQ/ternary/FP8 reserved | Not first release; require spec, CPU reference, device path and demand | Reserved only |

## 2. Normalisation and residual kernels

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| RMSNorm | P0 | `eval_rmsnorm_kernel` (one block/row, 256 threads, scalar sum); supports FP32 weight only | One wave/block per row (or multi-row per block for small H): vectorized half2/float4 loads, deterministic warp-shuffle/LDS reduction for sum of squares, `rsqrtf(mean+eps)`, vectorized weight multiply; explicit row stride/H/dtype/eps; separate kernels for hidden-size regimes selected by benchmark | FP16/BF16/FP32 input/output; strided rows; deterministic reduction; optional two-pass/tiled reduction for 16K–32K H; fused variants only after standalone parity | HIP only |
| Fused residual + RMSNorm | P0 | New (can be composed) | Read residual `x` and delta in one pass, add with exact specified rounding/order, write updated residual and normalized output (two outputs) to avoid extra global pass; same deterministic reduction as RMSNorm | Explicit model-specific rounding-order flag; residual output alias safety documented; profile vs separate residual+norm | HIP only |
| LayerNorm | P1 | New | One block/row: vectorized Welford or two-pass mean/variance (stable), warp/LDS deterministic reduction, weight+bias, epsilon; dtype/strides | Optional fused residual/bias/norm only with exact order; BF16/FP16/FP32; small/large H variants | HIP only |
| Gemma-style RMSNorm | P1 | `eval_rmsnorm_kernel` reference | Separate flag/convention for `1 + weight` (or explicit separate path) with no silent default change; same vectorized kernel scaffold | Explicit scale convention field; reference tests for zero/negative weights | HIP only |
| Residual add | P0 | `eval_residual_add_kernel` | Grid-stride vectorized half2/float4 kernel; explicit dtype/stride/optional scale; exact FP16 rounding point; in-place safe | Multi-dtype, strided/broadcast, residual+scale epilogue reuse | HIP only |
| Bias add / scale / cast | P0 | New generic elementwise | Grid-stride vectorized kernels with explicit dtype conversions/rounding, broadcasting, strides; flags for epilogue semantics | Fuse into GEMM epilogue where exact order matches; BF16 cast contract | HIP only |
| Fused residual + bias + norm | P1 | New | Only after standalone ops pass and only where exact model operator order is specified; single-pass load add/norm with explicit fp16 rounding points | Optional profile; refused if rounding order ambiguous | HIP only |

## 3. RoPE and positional kernels

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| RoPE interleaved/NORM | P0 | `eval_rope_pack_qk_kernel` (adjacent pair, NORM) | One workgroup per (batch, position) or per head-block; precompute/load cos/sin once per position/dim (shared LDS or supplied table), vectorized half2 loads/stores, rotate (2i,2i+1), explicit positions/dtype/layout | Standalone Q and K kernels plus fused QKV split+RoPE; explicit position IDs; partial rotary dim | HIP only |
| RoPE NeoX | P0 | New | Split-half pair `(i, i+rotary_dim/2)`, same cos/sin reuse and vectorized path; explicit pair-layout enum | Compare fused QKV+RoPE vs separate; tests against known vectors for both layouts | HIP only |
| Partial RoPE | P0 | New | Rotate only configured `rotary_dim ≤ head_dim`; pass-through remaining dims with vector copies; bounds checked; reject invalid/odd where unsupported | Explicit per-head/per-batch strides; combine with NeoX/NORM; reference edge cases | HIP only |
| RoPE explicit position IDs | P0 | New | Load positions from caller device array (non-contiguous, cache offsets), never infer `position=token index`; one position per token/row | Variable-length batched positions; mask/offset support; tests with shuffled/duplicate positions | HIP only |
| Linear/NTK-scaled RoPE | P1 | New | Parameterised cos/sin computation with explicit scale factor/alpha, or caller-supplied inv_freq/table; preserve exact formula documented with reference vectors | Separate modes enum; no silent default; performance using precomputed cache vs on-the-fly sincos | HIP only |
| Llama 3 frequency scaling | P1 | New | Separate parameterised frequency-scaling mode (low/high frequency bands per Llama 3 formula), explicit parameters, validated against reference vectors | Fused QKV split+RoPE; position-dependent scaling | HIP only |
| YaRN | P1 | New | Explicit beta_fast/beta_slow/scale parameters and ramp function, cos/sin via accurate computation/precomputed table; CPU reference vectors | Chunked/large context; combine with explicit positions | HIP only |
| ALiBi bias | P1 | New | Per-head slope bias added to attention scores in attention kernel or separate score-bias helper; explicit slopes device pointer | Fuse into attention score path; support non-causal/masked variants | HIP only |

## 4. Attention kernels

The evaluator's materialised `T×T` score/probability path is reference-only, not production. Production attention must not store full score/probability matrices.

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| Flash-style prefill attention | P0 | New production implementation; evaluator softmax kernel only reference | Tiled causal attention over KV blocks: each workgroup handles a query tile (e.g., 16–64 rows × head/tile), streams K/V tiles, computes QK^T via `v_dot2_f32_f16`, online running max/normalizer/output accumulator in registers/LDS (no full T×T matrix), weighted V accumulation, final normalize; vectorized K/V loads/staging; GQA mapping | Variable head dims, block sizes tuned by profile, causal/non-causal, additive mask, sliding window, long-context stability | HIP only |
| Causal attention | P0 | evaluator `eval_softmax_causal_kernel` reference | Causal mask integrated into KV tile bounds/predicate; avoid computing upper triangle; correct diagonal tile masks; exact scale/softmax semantics | Optional attention sink/global tokens; combine with sliding window | HIP only |
| GQA attention | P0 | evaluator assumes 32 Q / 8 KV (h//4) | Explicit mapping `kv_head = q_head / group_size` (or provided map) in tiling/workgroup assignment; no hardcoded head counts | MQA (group = num_q_heads), arbitrary head ratios, odd group sizes, batched variable lengths | HIP only |
| MQA attention | P0 | New explicit mode | Same GQA kernel with `num_kv_heads=1`; broadcast loaded K/V tiles across query heads to reuse staging | Fused QKV layout; profile per head ratio | HIP only |
| Decode attention | P0 | New; evaluator uses f16 GEMM per head + materialised probs | One/few query tokens against contiguous KV cache: parallelize over KV blocks/heads, stream K/V tiles, online max/sum/output merge; avoid reading full score matrix; vectorized cache loads | Paged KV, split-KV for long context, GQA/MQA, batch >1 decode, explicit positions/seq_lens | HIP only |
| Paged decode attention | P1 | New | Page table lookup per KV block (`block_tables[batch, block_idx]`), block size explicit, bounds-checked; stream pages without materialising cache copy; online softmax across pages including partial final page | Variable-length sequences, page boundaries, batch; quantized KV INT8 scales later | HIP only |
| Sliding-window attention | P1 | New | KV window bounds `[pos-window+1, pos]` integrated into tile loop; optional global/sink tokens explicit flags; causal interaction tested | Combine with GQA/paged; profile for small windows | HIP only |
| Split-KV decode | P1 | New | Partition KV context into independent chunks; each computes partial (max, sum, output); deterministic merge using stable log-sum-exp in a second kernel; only if profiling shows benefit | Explicit scratch buffers in descriptor/caller; deterministic reduction order; no atomics/spin | HIP only |
| ALiBi/attention bias | P1 | New | Add per-head slope×distance bias before softmax in score tile; optional additive bias tensor/mask; exact scale order documented | Combine with sliding window/causal; tests edges | HIP only |
| Quantised KV attention (INT8 cache) | P1 | New | Per-page/per-head INT8 K/V with scales; dequantize tiles into FP16 fragments before dot2; explicit scale granularity/layout descriptor; CPU reference | FP16 cache first, INT8 after solid; scale dtype/layout versioned | HIP only |
| Variable-length/batched attention | P1 | New | Per-batch `seq_lens`/`q_lens` device pointers, varlen token offsets (`cu_seqlens` style) and block tables; work scheduling skips empty tiles; bounds-safe | Batch packing/unpacking; engine owns scheduling policy | HIP only |

## 5. KV-cache operators

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| KV append/update | P0 | New | Write new K/V rows at supplied positions into contiguous cache; vectorized half2/float4 copy with head-major layout; bounds/position checks before launch | Batch/variable positions, paged scatter, FP16/BF16/FP32 dtypes | HIP only |
| KV scatter to pages | P1 | New | Per-token page lookup via block table and offset `pos % block_size`; vectorized write; coalesced across head_dim; bounds checked | Partial pages, variable block sizes specified; deterministic mapping | HIP only |
| KV gather/reorder | P1 | New | Gather selected pages/indices into contiguous/permuted cache using vectorized copies, explicit index type/layout; no hidden scratch | Beam-search reorder, cache compaction | HIP only |
| KV copy/compaction | P1 | New | Strided/page-aware copy kernels with explicit src/dst mappings; memory-move safe for overlapping ranges if required by documented contract | Defragmentation/prefix caching support; engine owns allocator | HIP only |
| KV quantise/dequantise | P1 | New | INT8 per-page/per-head quantization (scale + symmetric/asymmetric documented) in vectorized kernels; dequant on load for attention; CPU reference | Scale granularity/format layout versioned; test boundary/outlier/zero cases | HIP only |
| KV layout conversion | P1 | New | Head-major ↔ sequence-major ↔ page-major conversions with vectorized transpose/copy kernels; explicit byte strides | Fused conversion with append/gather where beneficial | HIP only |
| Prefix cache hash/metadata | P2 | New | Host-side metadata/indexing policy only; not a GPU shader requirement | Engine-owned; no hidden allocator in library | Host (C++/Blood optional) |

## 6. Activation and elementwise kernels

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| SiLU | P0 | `eval_silu_mul_kernel` reference | Grid-stride vectorized kernel using accurate `exp`/reciprocal in FP32, rounding to output dtype at documented point; no unnecessary intermediate global writes | FP16/BF16/FP32 variants; in-place allowed with documented aliasing | HIP only |
| SwiGLU | P0 | `eval_silu_mul_kernel` (SiLU(gate)*up) | Fused single-pass grid-stride kernel: load gate/up, compute SiLU in FP32, multiply up, single documented FP16 rounding, vectorized half2/float4 loads; preserve exact model order | Optional fused projection epilogue (gate/up + SwiGLU) after standalone parity; scale variant explicit | HIP only |
| GELU (exact/tanh) | P1 | New | Grid-stride FP32 math with explicit enum for exact erf-based vs tanh approximation; deterministic output cast; reference vectors | Fused GeGLU variant; half2 vectorization | HIP only |
| GeGLU | P1 | New | Fused `GELU_exact/tanh(gate)*up` single pass, same rounding discipline as SwiGLU | Optional projection epilogue; dtype variants | HIP only |
| ReLU / squared ReLU | P2 | New | Simple vectorized max / square-max kernels with dtypes | Fused activation epilogue; no extra global pass | HIP only |
| Multiply/add/scale/broadcast | P0 | New | Vectorized grid-stride kernels with explicit broadcast strides, dtype semantics/rounding, optional scalar scale; in-place contract documented | Reuse as epilogue building blocks; strided tensors | HIP only |
| Clamp / softcap | P1 | New | Vectorized clamp and explicit softcap formula (`cap*tanh(x/cap)` or documented variant) with FP32 math/cast | Logit softcap integration in sampling/output path | HIP only |
| Cast and transpose | P0 | New | Vectorized tile transpose via LDS with conflict-free strides; explicit dtype conversion semantics/rounding; no hidden temp allocations (caller provides output) | Strided transpose/copy; fused layout conversions | HIP only |
| Contiguous copy/zero/concat/split | P0 | New | Grid-stride vectorized copy/zero/fill; concat/split via explicit offsets/strides or strided copy kernels; bounds checked | Used for QKV/V layout transforms; no hidden host copies | HIP only |

## 7. Embedding and output-head kernels

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| Token embedding gather | P0 | `eval_embed_gather_kernel` (no bounds checks, one block/row) | Bounds-checked stride-aware gather: validate/guard ids (policy for out-of-range explicit error or clamp documented), vectorized half2/float4 row copy; support table dtype and out dtype; handle negative/out-of-range per error contract | Fused embedding+position/type add; quantized table loaders later; batch token ids | HIP only |
| Position embedding gather | P1 | New | Same gather kernel on position table/rows; explicit position ids | Add embedding fusion; bounds policy | HIP only |
| Embedding add | P1 | New | Vectorized elementwise add of token+position/type outputs in explicit dtype/rounding | Fuse gather+add after standalone parity | HIP only |
| LM head | P0 | Reuse general GEMM/GEMV (evaluator uses `dev_gemm_f16`) | Use general `rdna2_matmul`/`rdna2_matvec_batch` with tied or untied embedding matrix, explicit vocabulary size/dtype/quant format; no separate hardcoded LM-head kernel path | Fused logit bias/softcap/vocab mask where beneficial; quantized LM head via explicit format; shape profiles for 128K vocabs | HIP only; reference/planning in Blood possible |
| Logit bias / softcap | P1 | New | Vectorized add bias per vocab row + explicit softcap formula, FP32 math/cast; support rows/vocab tails | Fuse into LM-head/sampling transforms if exact order preserved | HIP only |
| Vocabulary masking | P1 | New | Apply mask/bias to logits before selection with explicit semantics (masked = -inf or policy enum), handle all-masked rows per documented error/nan policy | Fuse with sampling transform; vocab tail handling | HIP only |

## 8. Softmax and token sampling

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| Row-wise softmax | P0 | `eval_softmax_causal_kernel` only for square causal T×T; logit stats use online softmax reductions | Stable max-subtracted row softmax: one/multiple blocks per row depending on vocab, vectorized loads, deterministic max/sum reduction via wave shuffles/LDS, fast accurate exp; support rows×cols arbitrary/tails; optional scale; FP32 compute with explicit output dtype | Fused temperature/top-k filtering if exact semantics; BF16/FP16/FP32; large-vocab variants | HIP only |
| Greedy/argmax | P0 | `eval_top5_kernel` reference | One-pass deterministic argmax with explicit tie-break (lowest token ID), NaN/Inf policy, one block/row or multi-block reduce for large vocab; return token id and value | Return top-k sorted/unordered explicitly; vocab tails | HIP only |
| Top-K | P0 | `eval_top5_kernel` reference (5 only) | Multi-pass or radix/heap/block-local candidate selection with deterministic tie-break (value desc, id asc documented); write sorted or explicitly unordered; handle k>vocab/edge cases | Top-k per row for batched sampling; fused with softmax/categorical | HIP only |
| Top-P/nucleus | P0 | New | Exact threshold semantics after sorting (or validated equivalent selection); deterministic order/tie rules; handle top_p≤0/≥1/all-masked; CPU reference vectors | Fuse with top-k/temperature; streaming candidate approach if exact | HIP only |
| Temperature | P0 | New | Apply `logits/temperature` (documented temperature=0 -> greedy) before softmax/selection with FP32 compute/cast; validate finite/invalid temperature | Fuse with logits transform/softmax | HIP only |
| Repetition penalty | P0 | New | Engine supplies history token ids/counts; penalty applied before softmax/selection with exact documented formula (positive/negative logits) and deterministic order; no hidden history buffer | Fuse with frequency/presence penalties in one history pass; history length bounds | HIP only |
| Frequency/presence penalty | P1 | New | History count input → apply `logit - freq*count - presence*(count>0)` in one pass; explicit history dtype/length | Combine with repetition penalty; tests duplicate/empty/out-of-range history | HIP only |
| Min-P | P1 | New | Threshold relative to max probability/logit: explicit formula (`keep if p >= min_p * p_max`), applied after temperature/softmax (documented order); deterministic selection | Fuse into sampling pipeline; edge cases min_p=0/1 | HIP only |
| Typical sampling | P2 | New | Entropy-based candidate inclusion with explicit formula/sort order; deterministic tie-break; CPU reference | Standalone after P0 sampling stable | HIP only |
| Random categorical sample | P0 | New | Counter-based deterministic RNG interface (seed+counter/sequence supplied by caller), no hidden global RNG state; cumulative probability/inverse-CDF or explicit documented algorithm; reproducible replay; handle zero probabilities/rounding | Per-row RNG counters for batched sampling; acceptance/rejection helpers later | HIP only; host policy in C++/Blood optional |
| Speculative acceptance helper | P2 | New | Acceptance/rejection calculation with explicit probabilities and caller RNG state; no hidden policy | Later; requires draft/target probability tensors | HIP only |

## 9. Mixture-of-Experts kernels

| Kernel | Pri | Baseline / reuse | Most-optimal RDNA2 path | Extensions | Blood feasibility |
|---|---|---|---|---|---|
| Router projection | P0 (MoE) | Generic GEMM/GEMV | Use general matrix API (quantised/FP16) with caller tensors; no special router kernel | Fused router top-k epilogue maybe later | HIP only |
| Router softmax + top-k | P1 | Reuse softmax/top-k kernels | Row softmax then deterministic top-k selection (`k` explicit, top-1/2/4/8), optional weight normalisation; tie rule documented | Fused router softmax+top-k kernel after standalone parity | HIP only |
| Expert token count/offset | P1 | New | Deterministic count/prefix-sum over top-k expert ids (no atomics or documented deterministic scan), explicit output arrays; capacity policy explicit in descriptor | Capacity/overflow policy enum; tests zero/empty/overflow experts | HIP only |
| Token permutation/pack | P1 | New | Gather/pack token rows into expert-grouped contiguous order using offsets; vectorized row copies; caller-provided buffers; bounds checked | Fuse with grouped GEMM A loading; optional padding/capacity masks | HIP only |
| Grouped expert GEMM | P1 | New (shared with grouped GEMM) | One grouped GEMM launch over per-expert problem descriptors (N/K per expert, token counts), reusing matrix primitives with expert offsets; avoid tiny per-token launches | Mixed expert shapes, quantised experts, capacity slack; profiles | HIP only |
| SwiGLU expert FFN | P1 | Reuse SwiGLU/activation | Gate/up expert projections via grouped GEMM + fused SwiGLU/down grouped GEMM; explicit layouts | Fused epilogues; profile per expert size | HIP only |
| Unpermute and combine | P1 | New | Weighted scatter-add/combine from expert outputs to token positions using indices/weights; deterministic accumulation order documented (or ordered gather+sum avoiding atomics) | Top-k combine weights, capacity masks, batch/variable tokens | HIP only |
| Capacity/overflow handling | P2 | New | Explicit policy field (drop/token-order preserved/overflow marker) implemented in dispatch/metadata; no silent drop | Separate policy tests; engine-visible counts | HIP only |

## 10. Optional non-standard architecture families (P2, separate modules)

These must not delay the decoder P0 set. Each requires its operator equations and tensor layouts documented before any kernel design.

| Module | Planned operators | Optimal path direction | Phase 0 status |
|---|---|---|---|
| MLA (Multi-head Latent Attention) | Latent KV append/cache, latent attention, absorbed/up-projection paths | Reuse matrix primitives + custom tiled latent attention kernels; explicit latent dims/compression layouts | Not implemented; equations/layout spec required |
| Mamba/SSM | Causal depthwise conv1d, selective scan/state update, state gather/scatter | Custom scan kernel with sequential state dependency across time; parallel scan only if numerically equivalent/tolerance proven; CPU reference first | Not implemented |
| Hybrid transformer/SSM | Reuse attention + SSM modules | Modular composition via ABI | Not implemented |
| Vision-language front-end | Patchify/vision projection, basic image tensor transforms | Reuse matrix/conv-like ops; explicit image layout contracts | Not implemented |
| Audio front-end | Feature transforms, projection helpers | Reference + kernels after demand | Not implemented |

## 11. Summary of extension gaps beyond the legacy plugin

Highest-value new capabilities to deliver after Phase 1 matrix extraction: (1) real Flash-style prefill/decode attention with GQA/MQA and paged KV (no full T×T matrix); (2) complete normalisation/RoPE/activation/embedding generic contracts with strides/dtypes and explicit positions; (3) caller-supplied streams/scratch and async ABI with no hidden allocations; (4) explicit GGUF format loaders with device-side block decode; (5) sampling suite with deterministic counter RNG; (6) grouped/MoE execution; (7) measured exact-shape profiles and public registry with honest status labels; (8) optional Blood reference/adapters (host/reference only) while device kernels remain pure RDNA2 ROCm HIP.
