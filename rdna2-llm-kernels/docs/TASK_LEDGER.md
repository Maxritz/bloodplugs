# RDNA2 LLM Kernel Pack — Implementation Task Ledger

**Phase 0 status:** complete (2026-12-28). **ABI frozen:** version 1 (`RDNA2_LLM_ABI_VERSION == 1`) for Phase 1 development. Only the lead/integrator may change headers, CMake, registry schema or shared ABI after this freeze. All GPU tests/benchmarks on the RX 6700 XT are serialised under one GPU lock; no simultaneous GPU workloads.

**Status legend:** `DONE` (phase complete with evidence), `NEXT` (ready after dependency), `BLOCKED` (dependency/phase gate), `RESEARCH` (no implementation authorised yet).

## Phase 0 — Repository audit, freeze and ABI design (DONE)

| ID | Task | Owner | Status | Evidence / gate |
|---|---|---|---|---|
| P0.1 | Audit current source/tests and produce source-to-new-library reuse map | Lead | DONE | `docs/SOURCE_AUDIT_AND_REUSE_MAP.md`; all existing kernels/tools/tests classified |
| P0.2 | Mark protected files/kernels/fixtures and W4A16 freeze/D2 policy | Lead | DONE | `docs/PROTECTED_FILES.md`; hashes pinned; tag `w4a16-research-frozen-v3`; no protected file changed |
| P0.3 | Create standalone `rdna2-llm-kernels/` project + CMake build | Lead | DONE | `CMakeLists.txt`; standalone configure/build succeeds with ROCm clang + Ninja, no Blood compiler/runtime |
| P0.4 | Define versioned C ABI, descriptors, error codes, capability/registry/format queries | Lead | DONE | `include/rdna2_llm/*.h`, `docs/API.md`, `docs/FORMAT_SUPPORT.md`, `docs/NUMERICS.md`; ABI version 1 frozen |
| P0.5 | Tiny gfx1031 HIP smoke-test library: device query + vector-add on caller stream | Lead | DONE | `tests/smoke_vector_add.hip`, `tests/smoke_driver.cpp`; smoke vector-add n=4096 mismatches=0; device query reports AMD Radeon RX 6700 XT gfx1031 wavefront 32, CUs 20, supported=1 |
| P0.6 | Prove build/consumers work without Blood compiler/runtime; C and C++ consumers compile | Lead | DONE | `tests/test_abi_c.c`, `tests/test_abi_cpp.cpp`, `tests/test_standalone_dependency.py`; C/C++ exes pass; DLL imports only CRT/system DLLs; core tree has zero forbidden references |
| P0.7 | Evaluate every operator family for most optimal RDNA2 paths/extensions; Blood assessment | Lead | DONE | `docs/KERNEL_CATALOGUE.md`, `docs/BLOOD_ASSESSMENT.md`; Blood 0.0.25 verified and skill read; optional Blood reference adapter tested (3/3) and cdylib built |
| P0.8 | Task ledger with dependencies/owners/acceptance gates | Lead | DONE | this file |

**Phase 0 gate:** PASS (standalone build succeeds; C/C++ consumers compile/link; device query reports actual gfx1031; no protected source or production blob changed; no Blood dependency).

## Phase 1 — Matrix foundation and W4A16 extraction (NEXT after Phase 0 gate)

| ID | Task / kernel family | Priority | Depends on | Owner | Acceptance gates | Status |
|---|---|---|---|---|---|---|
| P1.1 | Software cooperative matrix primitives (`matrix_primitives_gfx1031.hip`): documented wave32 fragments, dot wrappers, LDS staging/pipeline, vector loads | P0 | P0 | Matrix agent | Compile resource report (VGPR/LDS/spills); unit fragment tests vs CPU; no GDS/GWS; works on gfx1031 | NEXT |
| P1.2 | Dense F16 GEMM + GEMV (`gemm_f16.hip`, `gemv_f16.hip`) extraction | P0 | P1.1 | Matrix agent | CPU FP64 reference tolerance; ragged/tails/alignments; strided contract; determinism; kernel/end-to-end blocks vs legacy baseline; async caller stream | NEXT |
| P1.3 | F32 reference/fallback GEMM/GEMV (CPU + GPU fallback path) | P0 | P1.2 | Matrix agent | CPU/GPU parity; explicit dtype/layout errors; used by correctness tests | NEXT |
| P1.4 | INT8 GEMM/GEMV (`sdot4`) extraction + exactness | P0 | P1.1 | Matrix agent | Bit-exact integer reference; ragged/tails/alignment; determinism; legacy parity | NEXT |
| P1.5 | INT16 GEMM/GEMV (`sdot2`) extraction + exactness | P1 | P1.1 | Matrix agent | Bit-exact integer reference; ragged/tails; determinism | NEXT |
| P1.6 | INT4 production c8 + 8x8/8x4/GEMV/control fallbacks extraction; protected regression | P0 | P1.1 | Matrix agent + Lead | **c8 code unchanged**; existing `i4_canonical_bench`/`test_dll` exactness and performance not degraded; all shapes/alignment/tail tests; production dispatch boundaries preserved; protected files untouched | NEXT |
| P1.7 | W4A16 G32 GEMM/GEMV extraction + canonical pack/unpack/dequant reference | P0 | P1.1, P1.2 | W4A16 agent | Exact pair-interleaved/G32/modes 0/1/2/both metadata layouts; raggeds/tails; bit parity with legacy kernel; no full global dequant; no quant-quality changes | NEXT |
| P1.8 | BF16 conversion semantics and BF16 matrix input path (explicit rounding) | P0 (A) | P1.2 | Matrix agent | Documented conversion/reference tests; CPU parity; no unsupported format advertised before pass | NEXT |
| P1.9 | W4A16 chunked GEMV (chunk256/512/1024/2048) and 16×64/32×64 small-M GEMM as opt-in profiles | P1 | P1.7 | W4A16 agent | Independent exactness + shapes; measured vs G32 GEMM/GEMV; opt-in/experimental status and profile entries only if win | BLOCKED (P1.7) |
| P1.10 | Public matrix registry records + shape-aware dispatcher (exact measured profiles, no extrapolation) | P0 | P1.2–P1.7 | Lead | Registry status/compiled/reachable accurate; planner returns unmeasured for unseen shapes; experimental profiles opt-in; no hidden transposes/alloc | NEXT |
| P1.11 | Matrix CPU reference test suite and benchmarks (`test_matmul.py`, `bench_gemm.py`, `bench_gemv.py`) | P0 | P1.2–P1.7 | Audit/test agent | All formats/shapes/alignments/tails/modes; median+min/max raw samples; env metadata + resources | NEXT |
| P1.12 | Optional Blood reference extension: W4A16/GGUF pack/unpack reference + parity harness | P1 | P1.7 | Adapter agent (Blood) | Blood tests/check/lint; parity with C reference; remains optional, not in standalone build | BLOCKED (P1.7) |

**Phase 1 gate:** existing matrix numerical parity retained; W4A16 exactness/format compatibility retained; existing INT4 c8 regression output and performance not degraded; new library calls asynchronous on caller streams; no protected files changed.

## Phase 2 — Core transformer operators (BLOCKED on Phase 1 gate)

| ID | Task / kernel family | Priority | Depends on | Owner | Acceptance gates | Status |
|---|---|---|---|---|---|---|
| P2.1 | RMSNorm standalone + fused residual+RMSNorm + Gemma RMSNorm convention | P0/P1 | P1.2 | Transformer ops agent | CPU parity for H=small/non-power/4K/8K/16K/32K, multi-row; deterministic reduction; dtype/eps/Gemma flag; fused only after standalone | BLOCKED |
| P2.2 | LayerNorm, residual add, bias/scale/cast, fused residual+bias+norm | P0/P1 | P2.1 | Transformer ops agent | CPU parity; explicit order/rounding; strided/dtype matrix | BLOCKED |
| P2.3 | SiLU, SwiGLU, GELU exact/tanh, GeGLU, ReLU variants, clamp/softcap | P0/P1 | P1.2 | Transformer ops agent | CPU reference; exact FP16 rounding point; strided/broadcast; fused vs unfused parity | BLOCKED |
| P2.4 | RoPE NORM/NeoX, partial rotary, explicit position IDs, scaling modes (linear/NTK/YaRN/Llama3), ALiBi helper | P0/P1 | P1.2 | Transformer ops agent | Known-vector CPU reference; non-contiguous positions; all scaling formulas; no token-index assumption | BLOCKED |
| P2.5 | Embedding gather (bounds-checked stride-aware), position gather/add, transpose/copy/concat/split | P0 | P1.2 | Transformer ops agent | CPU parity, ragged/out-of-range policy, dtype/strides, no hidden copies | BLOCKED |
| P2.6 | Stable row softmax + logits transform helpers (bias/softcap/mask) | P0 | P1.2 | Transformer ops agent | CPU parity; vocab tails, all-masked/NaN policy; deterministic reduction; fused/separate parity | BLOCKED |
| P2.7 | Decoder-block model-shaped operator tests (norm→projection→activation→residual, CPU vs GPU composition) | P0 | P2.1–P2.6 | Audit/test agent | CPU parity per op and composed block; rounding-order documentation | BLOCKED |

**Phase 2 gate:** CPU parity for all ops; operation ordering/rounding documented; all claimed strides/dtypes accepted and tested; no unsupported claim.

## Phase 3 — Attention and KV cache (BLOCKED on Phase 2 gate)

| ID | Task / kernel family | Priority | Depends on | Owner | Acceptance gates | Status |
|---|---|---|---|---|---|---|
| P3.1 | Direct decode attention over contiguous KV (GQA/MQA mapping, causal flags) | P0 | P2.4, P2.6 | Attention agent | CPU/high-precision parity; head ratios MQA/GQA; lengths 1/small/medium/long; deterministic | BLOCKED |
| P3.2 | Flash-style tiled causal prefill attention with online softmax (no full T×T matrix) | P0 | P3.1 | Attention agent | CPU/reference parity & softmax stats; causal/mask edges; long-context stability; memory proof no T×T | BLOCKED |
| P3.3 | KV append/update contiguous + strided/head-major layouts | P0 | P1.2 | Attention agent | CPU parity; positions/bounds; dtype/layout tests; no hidden alloc | BLOCKED |
| P3.4 | Paged KV append + paged decode attention (block table/block size, partial pages) | P1 | P3.1–P3.3 | Attention agent | Page boundary/partial final page tests; multi-batch; bounds safety; CPU parity | BLOCKED |
| P3.5 | Sliding-window attention, ALiBi/attention bias, additive mask | P1 | P3.2 | Attention agent | Edge/mask/window tests; causal interaction; CPU parity | BLOCKED |
| P3.6 | Split-KV decode with deterministic log-sum-exp merge (caller scratch) | P1 | P3.1, P3.4 | Attention agent | Stable merge semantics; only added to dispatch if profiling shows benefit; determinism | BLOCKED |
| P3.7 | KV scatter/gather/reorder/copy/compaction + layout conversions | P1 | P3.3 | Attention agent | Page/stride correctness; overlap-safe contract; CPU parity | BLOCKED |
| P3.8 | INT8 KV quantise/dequantise with per-page/per-head scales | P1 | P3.3, P3.4 | Attention agent | CPU parity; outlier/zero/tail cases; scale layout versioned; only after FP16 cache solid | BLOCKED |
| P3.9 | Variable-length/batched attention and KV paths | P1 | P3.2, P3.4 | Attention agent | Variable seq/query boundaries; empty sequences; block table tests | BLOCKED |

**Phase 3 gate:** no materialised full attention matrix in production prefill; CPU/reference parity over required lengths/masks; correct GQA/MQA/page addressing; stable long-context softmax.

## Phase 4 — Sampling and output path (BLOCKED on Phase 2 gate)

| ID | Task / kernel family | Priority | Depends on | Owner | Acceptance gates | Status |
|---|---|---|---|---|---|---|
| P4.1 | Greedy/argmax with deterministic tie-break and NaN/Inf policy | P0 | P2.6 | Sampling agent | CPU parity; ties/all-equal/large-vocab tails; deterministic | BLOCKED |
| P4.2 | Temperature + stable softmax + top-K | P0 | P2.6, P4.1 | Sampling agent | CPU reference; k>vocab, k=0/1, equal-logit tie; sorted/unordered explicit | BLOCKED |
| P4.3 | Top-P with exact threshold semantics/order ties | P0 | P4.2 | Sampling agent | CPU reference; top_p=0/1/edges; all-masked; deterministic order | BLOCKED |
| P4.4 | Repetition/frequency/presence penalties, history handling | P0/P1 | P4.2 | Sampling agent | CPU parity; empty/duplicate/long history; formula documented; bounds | BLOCKED |
| P4.5 | Min-P, optional typical sampling | P1/P2 | P4.2 | Sampling agent | Formula/order documented; CPU edge tests | BLOCKED |
| P4.6 | Seeded categorical sample with explicit counter RNG | P0 | P4.2 | Sampling agent | Deterministic replay; zero probs; no hidden RNG state; CPU reference | BLOCKED |
| P4.7 | Logit bias/softcap/vocab mask integration | P1 | P2.6, P4.1 | Sampling agent | Masked row policy; bias/softcap CPU parity; tail vocab | BLOCKED |
| P4.8 | Speculative acceptance helper | P2 | P4.6 | Sampling agent | Explicit probabilities/RNG state; tests; later if needed | BLOCKED |

**Phase 4 gate:** CPU reference and deterministic replay; all-masked/tie cases correct; no hidden RNG state.

## Phase 5 — Quant-format coverage and MoE (BLOCKED on Phase 1/2 gates)

| ID | Task / kernel family | Priority | Depends on | Owner | Acceptance gates | Status |
|---|---|---|---|---|---|---|
| P5.1 | Format specs + CPU unpack/dequant references: Q8_0, Q4_0/Q4_1, Q5_0/Q5_1 | P0 | P1.12 (optional), P1.2 | Format/audit agent | Independent CPU reference matches authoritative layout; edge/zero/max/tail tests | BLOCKED |
| P5.2 | Device block decoders Q8_0/Q4/Q5 feeding matrix primitives (no global full dequant) | P0 | P5.1, P1.1 | Matrix agent | Device vs CPU reference for each format/tail; determinism; profile | BLOCKED |
| P5.3 | K-quant Q2_K–Q6_K specs + CPU references + device block decoders | P1 | P5.1 | Matrix/formats agent | Independent reference parity each format; no hidden full dequant | BLOCKED |
| P5.4 | Grouped GEMM/layout-support kernels for batched projections/experts | P1 | P1.10 | Matrix agent | Per-group offsets/shapes/empty groups; CPU parity; profile vs separate launches | BLOCKED |
| P5.5 | MoE router softmax/top-k, expert count/offset, token permutation/pack | P1 | P4.2, P5.4 | MoE agent | CPU parity; tie/capacity/overflow policies; deterministic ordering; zero-token experts | BLOCKED |
| P5.6 | Grouped expert GEMM + SwiGLU expert FFN + unpermute/combine | P1 | P5.4, P5.5, P2.3 | MoE agent | CPU reference for top-1/top-2; correct token ordering; capacity/overflow tests; profiles | BLOCKED |
| P5.7 | Optional Blood reference format unpackers/parity harness | P1 | P5.1 | Adapter agent (Blood) | Blood tests/check/lint; parity with C reference; optional only | BLOCKED |

**Phase 5 gate:** independent reference parity per format; no hidden full model dequantisation; correct token ordering across MoE pack/unpack; CPU-matched MoE outputs.

## Phase 6 — Model integration, tuning and packaging (BLOCKED on Phases 1–5)

| ID | Task | Priority | Depends on | Owner | Acceptance gates | Status |
|---|---|---|---|---|---|---|
| P6.1 | Tiny standalone decoder-layer integration example (embedding→norm→QKV→RoPE→GQA attention→O→residual→norm→gate/up→SwiGLU→down→residual→LM head→greedy/top-k/top-P sample) | P0 | P1–P5 | Lead/integration | Real decoder block runs end-to-end using library ops; trace shows selected kernels/fallbacks; no hidden allocs | BLOCKED |
| P6.2 | Generic C integration example and ggml-style adapter (examples only, not core dependency) | P1 | P6.1 | Integration agent | Sample consumer builds/links without source-tree hacks; adapter wraps caller tensors | BLOCKED |
| P6.3 | Kernel profile generation + profile-aware planner (exact-shape, no extrapolation) | P1 | P1.10, P5.4 | Lead | Measured profiles validated schema; planner accuracy/variance documented; unmeasured marked unavailable | BLOCKED |
| P6.4 | Decode/prefill benchmarks on representative transformer shapes, memory/VRAM measurement | P0 | P6.1 | Audit/test agent | Same-run baseline comparison; raw samples/dispersion; environment metadata; profiles committed | BLOCKED |
| P6.5 | Release package: headers, DLL/shared lib, CMake install/export, build metadata, examples/docs; clean external consumer build | P0 | P6.1–P6.4 | Lead | Consumer project links installed package without source-tree hacks; only supported kernels included; versioned ABI | BLOCKED |
| P6.6 | Optional Blood integration adapter/example calling standalone library/HSACO through FFI | P1 | P6.5 | Adapter agent (Blood) | Blood adapter builds/tests; no core dependency; documented limitation | BLOCKED |

**Phase 6 gate:** consumer project links library without source-tree hacks; real decoder block runs end-to-end; selected kernels/fallbacks visible in trace; package contains only supported kernels.

## Cross-cutting and research-only tracks

| ID | Task | Priority | Owner | Status / gate |
|---|---|---|---|---|
| X1 | W4A16 research freeze preserved; no quality tuning/restart; D2 sealed | Constraint | Lead | ONGOING; protected files checked; tag `w4a16-research-frozen-v3` |
| X2 | Optional Blood reference/adapter maintenance (host/reference/packers/tests only) | P1 | Adapter agent | Available; 3/3 tests pass; never required by standalone build |
| X3 | Optional architecture modules MLA/SSM/vision/audio (equations/layout spec first) | P2 | Optional agent | RESEARCH; not started; must not delay P0 set |
| X4 | GPU lock / serialized benchmarks on single RX 6700 XT | Process | All agents | Every GPU run must hold one lock; no concurrent GPU workloads; record env/provenance |
| X5 | Protected-file checksum guard in CI/local test | P0 | Lead | Compare protected files to `docs/PROTECTED_FILES.md` hashes; fail on change |
