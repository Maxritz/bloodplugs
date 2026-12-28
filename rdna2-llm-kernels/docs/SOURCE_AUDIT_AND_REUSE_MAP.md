# Phase 0 Source Audit and Reuse Map — RDNA2 LLM Kernel Pack

**Date:** 2026-12-28. **Scope:** audit of the existing repository (`C:\Users\rr\Desktop\sources\bloodplugs`) for extraction/refactoring into the standalone `rdna2-llm-kernels` library. **No protected source was modified.** Existing reference baseline commit at audit: `697c234` (with W4A16 freeze tag `w4a16-research-frozen-v3` at `61a5811`).

## 1. Existing source tree inventory

| Area | Files (size) | Role today | Reuse classification |
|---|---|---|---|
| Production HIP kernels | `kernels/gemm.hip` (64,640 B) | f16/i8/i16/i4 GEMM + GEMV; production INT4 c8; embedded in `src/kernel_blob.blood` | **Primary matrix backend to extract with semantics preserved**; c8 body protected |
| Isolated INT4 experiments | `kernels/i4_variants.hip` (12,250), `i4_v2.hip` (14,120), `i4_v3.hip` (17,979), `i4_v4.hip` (8,389), `i4_v5.hip` (9,561), `i4_v6.hip` (9,409), `i4_v7.hip` (13,763), `i4_w64.hip` (8,014) | tested/rejected or experimental tile/split-K/stream-K/wave64 variants | Experimental candidates only; revalidate through new harness before any non-default status |
| W4A16 kernels | `kernels/w4a16.hip` (19,745) + `src/w4a16_blob.blood` (215,875); `w4a16_chunk.hip` (12,431), `w4a16_smallm.hip` (19,678) | G32 weight-only INT4×FP16 GEMM/GEMV; chunked/small-M experiments | Extract G32 GEMM/GEMV exact semantics; small-M/chunk candidates experimental P1; no quant-quality claim |
| Experimental AWQ kernel | `kernels/w4a16_awq.hip` (21,544) + `src/w4a16_awq_blob.blood` (225,704) | fused AWQ activation scaling, opt-in/default off | **Excluded from default pack**; optional experimental feature flag only |
| Evaluator ops | `kernels/w4a16_eval_ops.hip` (18,003), `kernels/int4_eval_ops.hip` (2,793) | RMSNorm, RoPE, SiLU-mul, residual add, embedding gather, V transpose, causal softmax, logit stats, AWQ/outlier/quant helpers | Selective reuse as contract/reference; evaluator-only, not production attention; rewrite contracts + tests before shipping |
| Blood runtime/ABI | `src/lib.blood` (51,252), `src/bridge.blood` (2,407), `src/hip_bridge.c` (20,045), `src/scmu.blood` (7,587) | BloodPlugs C ABI, validation, dispatch, dynamic HIP loading, device API | **Reference only**; new library is standalone C/C++/HIP with caller streams/pointers, no Blood dependency |
| Registry/profiles/planner | `src/registry.blood` (31,687), `src/profiles.blood` (4,168), `src/profile_store.blood` (628,296), `src/planner.blood` (13,086) | 20-entry capability registry, embedded 489-record profiles, W4A16 planner | Port **data model/rules** to C/C++; no Blood dependency; exact measured profiles only, no extrapolation |
| Embedded blobs | `src/kernel_blob.blood` (894,859), `src/w4a16_blob.blood`, `src/w4a16_awq_blob.blood` | generated HSA code objects for BloodPlugs | Protected; do not edit; new pack owns its own code objects/build outputs |
| Build tools | `tools/build_kernels.ps1`, `build_i4_experiments.ps1`, `build_w4a16*.ps1`, `build_w4a16_awq.ps1`, `bench_kernels.py`, `validate_profile.py`, `build_profile_store.py`, `w4awq_format.py`, `export_w4a16_awq.py` | existing compile/bench/profile/format tooling | Reuse build knowledge; new CMake project drives its own builds |
| Tests | 60 files in `tests/` (canonical INT4 bench, DLL/ABI tests, W4A16 probes/validation/quant/error diagnostics, registry/profile/planner tests, transformer validation) | regression baselines and reference fixtures | Preserve existing tests untouched; new pack adds its own CPU references/tests; existing INT4 c8 regression output/performance must not degrade |

## 2. Existing kernel primitives and measured contracts

- **RDNA2 execution substrate:** wave32; VALU dot instructions `v_dot2_f32_f16` (FP16→FP32), `v_dot2_i32_i16` (INT16→INT32), `v_dot4_i32_i8` (INT8→INT32), `v_dot8_i32_i4` (INT4→INT32). No hardware WMMA/MFMA on RDNA2; software cooperative matrix engine uses VGPR fragments, LDS staging, vector loads and host dispatch.
- **Production FP16 GEMM/GEMV:** `gemm_nt_f16_kernel` 64×64 tile, 128 threads (4 wave32), double-buffered LDS stride 68 dwords; `gemv_nt_f16_kernel` wave-row GEMV; device API uses `bloodplugs_dev_gemm_f16[_ex]`; 32-byte alignment checks.
- **INT8/INT16:** `gemm_nt_i8_kernel`/`gemm_nt_i16_kernel` + `gemv_nt_i8_kernel`/`gemv_nt_i16_kernel`; exact integer accumulation; tiles 64×64; sdot4/sdot2.
- **INT4:** production `gemm_nt_i4_c8_kernel` (128×128×128, 256 threads = 8 wave32, 141 VGPR, 33,792 B LDS, 0 spills, 6 waves/SIMD), fallbacks `gemm_nt_i4_8x8_kernel` (64×128 tile), `gemm_nt_i4_8x4_kernel` (64×64), `gemv_nt_i4_kernel` (M≤8), generic `gemm_nt_i4_kernel`; dispatch policy in `src/lib.blood::launch_i4`: GEMV if M≤8 and LDS fits; c8 if M,N≥128, c8 blocks ≥32, K≥128, K%128==0, pointer alignment ok; 8x8 if M,N≥2048; control if M<64 or N<64; else 8x4. **Preserve this c8 code and regression contract.**
- **W4A16:** canonical G=32 pair-interleaved 4-bit weights, fp16 scales/zeros transposed `[K/32,N]` or row-major `[N,K/32]`, modes 0 unsigned/1 symmetric/2 signed two's-complement, fused unpack/dequant in load path, FP16×FP16 dot2 with FP32 accumulate; GEMM (`gemm_nt_w4a16_kernel`) and GEMV (`gemv_nt_w4a16_kernel`); `gemv_nt_w4a16_chunk{256,512,1024,2048}_kernel` and `gemm_nt_w4a16_{16x64,32x64}_kernel` are experimental candidates. Frozen v3 parameter set is protected (do not tune/restart quality cycle).
- **Evaluator helpers:** RMSNorm, fused scale norm variants, RoPE NORM pair rotation, head-store/scale, causal softmax, SiLU-mul/scale, residual add, embedding gather, V transpose, logit stats/top-5. These encode useful arithmetic but not production contracts (e.g., materialised T×T attention is reference-only).

## 3. Source-to-new-library mapping

| Existing source | New pack destination | Extraction rule |
|---|---|---|
| `kernels/gemm.hip` f16/i8/i16/i4 kernels | `src/matrix/gemm_f16.hip`, `gemv_f16.hip`, `gemm_i8.hip`, `gemv_i8.hip`, `gemm_i16.hip`, `gemv_i16.hip`, `gemm_i4_c8.hip`, `gemv_i4.hip` | Move/copy bodies; rename internal symbols with stable public kernel record IDs; preserve arithmetic/rounding exactly; c8 regression must remain byte-identical in output |
| Shared tile/load/compute helpers in `gemm.hip` | `src/matrix/matrix_primitives_gfx1031.hip` | Factor documented wave32 fragments, dot wrappers, LDS staging, vector loads; no pretend generic WMMA API hiding layouts |
| `kernels/w4a16.hip` | `src/matrix/w4a16_gemm.hip`, `w4a16_gemv.hip` + `src/host/packers.cpp`/reference | Exact G32 format/modes/layout/rounding; reference unpack/dequant first; no full global dequant |
| `kernels/w4a16_chunk.hip`, `w4a16_smallm.hip` | `src/matrix/w4a16_chunked.hip`, `w4a16_smallm.hip` | Keep PLANNED/EXPERIMENTAL; opt-in profiles only after parity + benchmarks |
| `kernels/w4a16_awq.hip` | Not in default build; optional extension only | Excluded default; never silently enable |
| `kernels/w4a16_eval_ops.hip` selected ops | `src/ops/rmsnorm.hip`, `layernorm.hip`, `residual.hip`, `rope.hip`, `activations.hip`, `embedding.hip`, `softmax.hip`, `transpose_copy.hip` | Rewrite parameterised contracts (strides/dtypes/positions/eps), add CPU references; discard evaluator-only assumptions |
| `src/registry.blood` | `src/host/registry.cpp`, `include/rdna2_llm/registry.h` | Port capability fields/rules; public operator IDs not internal HIP kernel IDs; status labels reference/experimental/validated/production/planned |
| `src/profiles.blood`, `profile_store.blood`, `planner.blood` | `src/host/profile_db.cpp`, `dispatch.cpp`, `profiles/gfx1031/` | Port measured-profile schema/exact-shape lookup after ABI frozen; no guessed extrapolation; experimental opt-in |
| `src/lib.blood`, `src/hip_bridge.c` | `src/runtime/hip_context.cpp`, `device_query.cpp`, `error.cpp`, `src/host/dispatch.cpp` | Reference for dynamic ROCm loading/error handling; new API uses caller HIP streams and device pointers, async, no hidden allocations/copies/sync |
| `tests/i4_canonical_bench.py`, `tests/test_dll.py` | New `tests/` parity + regression tests + `benchmarks/` | Preserve old tests; add independent CPU references and exactness checks; keep c8 performance baseline comparison |
| `tests/w4a16_*.py`, `w4a16_quant*.py`, `w4a16_error_*.py` | Reference/reference-data only | Keep quantisation quality history frozen; do not restart tuning; D1/D2 policy unchanged (D2 sealed) |
| `tools/*.ps1`, `bench_kernels.py` | New `CMakeLists.txt`, `tools/` build metadata, `benchmarks/` | New build must not require Blood compiler/runtime; record compiler/ROCm/flags/arch/git |

## 4. Phase 0 gap analysis (what does not exist yet)

The audit confirms BloodPlugs is a projection-kernel + evaluator stack, not a complete engine-independent LLM kernel library. Missing families that Phase 1–6 must deliver: general strided/dtype tensor contract; BF16 semantics/path; GGUF Q4/Q5/K-quant device decoders; grouped/batched GEMM and split-K/reduction with caller scratch; fused epilogues; generic RMSNorm/LayerNorm/Gemma/RoPE (NeoX/partial/explicit positions/scaling); real Flash-style prefill attention and direct decode/GQA/MQA/paged KV; KV-cache operators; generic activation/cast/transpose/copy; sampling/sorting/top-K/top-P/min-P/penalties/RNG; MoE router/dispatch/grouped-expert/combine; optional MLA/SSM/multimodal modules; installable CMake package and minimal generic/ggml adapters. Phase 0 establishes the ABI, registry catalogue, build, device query and smoke kernel without implementing these operators.

See [`KERNEL_CATALOGUE.md`](KERNEL_CATALOGUE.md) for the per-family optimal-path/extension evaluation, [`PROTECTED_FILES.md`](PROTECTED_FILES.md) for protected files, and [`TASK_LEDGER.md`](TASK_LEDGER.md) for the implementation ledger.
