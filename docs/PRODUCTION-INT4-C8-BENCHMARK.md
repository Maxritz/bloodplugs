# Production INT4 c8: End-to-End Model Validation and Performance Qualification

**Status:** protocol v1 frozen before GPU run; results populated after the controlled run (see raw report/log).

## Scope and guardrails

- This benchmark exercises the **existing production INT4 engine** through `bloodplugs_dev_gemm_i4` (production blob `src/kernel_blob.blood` / `kernels/gemm.hip` unchanged; production dispatch c8/8x8/8x4/GEMV/control unchanged; no selector/format/planner/W4A16 changes).
- Evaluator-only quantisation/dequantisation helpers live in the isolated `kernels/int4_eval_ops.hip` (not embedded in the production blob).
- No production promotion is claimed by this baseline; W4A16 research remains frozen per [`docs/W4A16-RESEARCH-FREEZE.md`](W4A16-RESEARCH-FREEZE.md). D2 remains sealed and is not opened.

## Protocol v1 (frozen before run)

- **Model:** Llama-3.2-1B-Instruct Q8_0 GGUF (`D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, SHA-256 `432f310a…`), 16 layers, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, vocab 128,256.
- **Reference path:** validated native Q8_0 evaluator (Q8_0-dequantised FP16 projections and LM head via `bloodplugs_dev_gemm_f16`; same attention/norm/RoPE/softmax/residual/logit stack). Expected WikiText-2 test Q8_ref PPL 12.760355; D1 Q8_ref PPL 4.868444.
- **Candidate path:** unchanged production INT4 engine `bloodplugs_dev_gemm_i4` for all 16 layers QKV/O/Gate/Up/Down and the tied LM head; production dispatch automatically selects c8 / 8x8 / 8x4 / GEMV / control per shape (reported per shape and regime).
- **Quantisation protocol v1 (no calibration):** symmetric signed INT4; per-output-row weight scale `sw[n] = max_k |W[n,k]| / 7`; dynamic per-token activation scale `sx[t] = max_k |X[t,k]| / 7`; `q = clip(rint(value/scale), -7, 7)`; packed two's-complement signed nibbles (low nibble = even k, high = odd k, matching the production kernel contract); `C_i32 = qx @ qw^T` via the production INT4 engine; `Y_f32[t,n] = C_i32[t,n] * sx[t] * sw[n]` applied by an evaluator-only dequant kernel.
- **Path boundary:** projections + LM head use INT4; token embedding lookup remains Q8_0-dequantised FP16; attention QK^T/PV, RMSNorm, RoPE, causal softmax, SiLU-mul, residual add and logit statistics are the same FP16/FP32 evaluator operations as the reference. No full-precision runtime copy of INT4 weights is retained in the candidate path (packed 4-bit + fp32 row scales only); the Q8 reference weights coexist only because this evaluator computes reference-vs-candidate metrics in one process.
- **Numerical correctness checks:** production INT4 kernel exactness vs integer reference on real projection shapes (M=1 and M=128) and LM head (M=1,8); evaluator quantise/dequantise probe vs CPU reference (activation packed exactness, output max abs / relative RMS tolerance 1e-5 rel or 1e-4 abs); 128-token INT4 logit determinism across two forwards; Q8 reference PPL consistency on WikiText-2 test and D1.
- **Perplexity corpora:** primary WikiText-2 test (16 × 2048 windows = 32,752 predicted rows, standard project benchmark); secondary D1 TinyStoriesV2-GPT4-valid (8 × 2048 = 16,376 rows; diagnostic/regression corpus, inspected, not blind confirmation). D2 untouched.
- **Performance protocol:** full-forward evaluator wall-clock timing at M = 1, 8, 128, 512, 2048 tokens for Q8 and INT4 paths (2 warmups + 5 sequential samples, raw samples retained, sync before/after; fixed order Q8 then INT4 per M). Kernel-only production INT4 timing on real layer-0 projection shapes (QKV 3072×2048, O 2048×2048, Gate/Up 8192×2048, Down 2048×8192) and LM head 128256×2048 at the same M values (5 bursts × 5 launches, median, HIP events), reporting selected production dispatch path and effective TOPS. VRAM via `hipMemGetInfo`; system memory via psutil RSS/peak working set; logical weight bytes reported separately.
- **Environment/provenance:** GPU identity, driver, ROCm hipconfig, compiler, production blob/source hashes, evaluator helper source/hsaco hashes, DLL hash, git commit, timestamps.

## Results (protocol-v1 controlled run)

Raw report: [`production-int4-c8-report.json`](production-int4-c8-report.json) (schema-validated); raw log: [`production-int4-c8-output.txt`](production-int4-c8-output.txt). Run started 2026-12-27T23:48:09Z at frozen harness commit `b01465c`; total wall time 81.0 s. GPU: AMD Radeon RX 6700 XT (gfx1031), driver `32.0.21045.29003`, ROCm hipconfig `7.18.26491-24f2d5fc1e`, AMD clang `24.0.0git`, `bloodplugs.dll` SHA-256 `d0f2e3c6…`, production blob `src/kernel_blob.blood` and `kernels/gemm.hip` hashes recorded and unchanged; evaluator helper `kernels/int4_eval_ops.hip` isolated and not embedded.

### Numerical correctness and determinism

- **Production kernel exactness:** 12/12 checks bit-exact against integer reference: all five projections at M=1 (GEMV path) and M=128 (qkv/o/down 8x4, gate/up c8), LM head at M=1 and M=8 (GEMV path); max abs diff 0.
- **Evaluator quantise/dequantise probe** (layer-0 O, 16×2048): activation packed nibbles bit-exact vs host reference; activation scale max abs diff 0.0; output max abs diff `2.38e-7`, relative RMS diff `4.03e-8`, passed (tolerance 1e-5 rel / 1e-4 abs).
- **Determinism:** 128-token INT4 forward run twice gives finite logits and bit-exact equality (`max_abs_diff 0.0`).
- **Q8 reference consistency:** measured Q8_ref PPL 12.7604 on WikiText-2 test (expected 12.760355) and 4.8684 on D1 (expected 4.868444); passed. Q8 reference forward stack reproduces the validated baseline.

### Perplexity / quality (protocol-v1 uncalibrated INT4 baseline)

| Corpus | Q8 PPL | INT4 PPL | ΔPPL % | KL(Q8\|\|INT4) mean | Top-1 % | Top-5 set % | Tail KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| WikiText-2 test (16×2048) | 12.7604 | **1531.8130** | **+11904.47** | 4.89578 | 12.44 | 0.015 | 4.67189 |
| D1 TinyStoriesV2 (8×2048, regression/non-blind) | 4.8684 | **651.0323** | **+13272.49** | 5.16439 | 10.75 | 0.012 | 5.43374 |

**Quality assessment:** protocol v1 (symmetric per-output-row weight scales, dynamic per-token activation scales, no calibration) is numerically implemented and deterministic, but end-to-end LLM quality is **not usable**: per-token INT4 activation quantisation and per-row-only weight scales destroy prediction agreement (top-1 ~11–12%, KL ~4.9–5.2, PPL hundreds to thousands). This is a property of the uncalibrated protocol, not a kernel-correctness failure. No production quality approval or promotion is claimed.

### Performance (full-forward evaluator, median of 5 samples; raw samples in report)

| Tokens M | Q8 median ms (tok/s) | INT4 median ms (tok/s) | INT4 speedup vs Q8 |
|---:|---:|---:|---:|
| 1 (decode) | 53.03 (18.9) | **65.66 (15.2)** | 0.81× (slower; helper-launch overhead) |
| 8 (decode) | 84.16 (95.1) | **50.13 (159.6)** | 1.68× |
| 128 (prefill) | 100.74 (1270.5) | **58.37 (2192.9)** | 1.73× |
| 512 (prefill) | 205.97 (2485.8) | **185.85 (2755.0)** | 1.11× |
| 2048 (prefill) | 796.14 (2572.4) | **295.27 (6936.0)** | 2.70× |

Raw sample spread: M=1 Q8 52.71–59.95 ms / INT4 57.34–70.99 ms; M=8 83.29–86.71 / 48.15–55.76; M=128 99.23–104.24 / 56.44–61.11; M=512 171.10–258.93 (42.6% spread) / 163.87–202.52 (20.8%); M=2048 712.92–829.06 (14.6%) / 294.77–295.88 (0.4%). Full-forward timing includes evaluator Python orchestration and all helper kernels; not a kernel-only promise.

**Production kernel-only timing (real layer-0 shapes + LM head, median of 5 bursts × 5 launches, HIP events):**

| Regime | Paths selected by unchanged production dispatch | Layer-0 5 projections sum ms | ×16 layers ms | LM head ms | Representative TOPS |
|---|---:|---:|---:|---:|---|
| M=1 | GEMV all | 0.2516 | 4.03 | 0.3933 (1.34 TOPS) | GEMV 0.19–1.34 |
| M=8 | GEMV all | 0.3199 | 5.12 | 0.4462 (9.42 TOPS) | GEMV 1.39–9.42 |
| M=128 | qkv/o/down 8x4; gate/up c8; LM head c8 | 0.6150 | 9.84 | 1.1627 (57.83 TOPS) | 14.32–57.83 |
| M=512 | all projections + LM head c8 | 1.1733 | 18.77 | 3.5359 (76.07 TOPS) | 34.18–76.07 |
| M=2048 | all projections + LM head c8 | 3.5521 | 56.83 | 13.9337 (77.22 TOPS) | 59.47–77.22 |

At M=2048 individual c8 kernels: qkv 0.4098 ms (62.89 TOPS), o 0.2889 ms (59.47), gate 0.9431 ms (72.86), up 0.9665 ms (71.10), down 0.9438 ms (72.81), LM head 13.9337 ms (77.22 TOPS). At M=128 c8 is selected for gate/up and LM head (29.41/28.92/57.83 TOPS); qkv/o/down use the production 8x4 path because c8 tile count is below the existing 32-block boundary.

### VRAM and memory behaviour

- Logical INT4 candidate linear weights: **619,893,760 B** = projection packed 486,539,264 B + projection row scales 1,507,328 B (16 layers × 23,552 rows × 4 B) + LM-head packed 131,334,144 B + LM-head scales 513,024 B (≈4.01 bpw on projection parameters excluding embedding lookup; no full-precision copy of INT4 weights).
- Q8 reference linear weights (for comparison): 2,471,493,632 B logical (projection FP16 1,946,157,056 B + embedding FP16 525,336,576 B).
- Token embedding lookup remains Q8_0-dequantised FP16 (shared tied table boundary); tied LM head is separately packed INT4 + scales.
- Measured evaluator process (Q8 reference + INT4 candidate coexisting): GPU total 12,868.1 MB, free before init 12,720.1 MB, after model + INT4 quant/upload free 5,495.4 MB → used **7,224.8 MB**; after benchmark unchanged 5,495.4 MB free; system RSS 88.9 MB before init → 2,063.5 MB after model; peak working set **5,307.8 MB**. This is a harness footprint, not a minimal production-only GPU footprint (documented in report `memory.harness_note`).

## Qualification assessment and next steps

- **Numerically validated:** the unchanged production INT4 engine path is exact on representative real projection/LM-head shapes and deterministic end-to-end; Q8 reference reproduces the documented baseline; all correctness checks pass. The production c8 kernel reaches 59–77 TOPS on large prefill shapes in this run and 60–77 TOPS on LM head M=128–2048.
- **Performance baseline:** full-forward INT4 is faster than Q8 from M=8 upward (1.7× at M=8/128, 1.11× at M=512, 2.70× at M=2048) but slower at M=1 (0.81×) because the evaluator helper quantise/dequantise launches dominate small decode; this is a measured baseline, not a kernel redesign.
- **Quality not qualified by protocol v1:** the uncalibrated per-row/per-token symmetric INT4 baseline is far from usable LLM quality (PPL 1531.8 on WikiText-2 test, top-1 12.4%). This benchmark does not promote INT4 model inference or change production dispatch. A production INT4 quantization protocol (e.g., calibrated/finer-granularity scaling, better activation handling) is required before any quality claim; no W4A8/W4A4 format work was started and production INT4 c8 blob remains unchanged.
- **D2 remains sealed and unevaluated**; D1 was used only as diagnostic/regression corpus and is not blind confirmation. W4A16 research remains frozen (`w4a16-research-frozen-v3` tag).

## Deliverables/verification

- Harness: `tests/int4_c8_model.py`, `tests/int4_c8_bench.py`; evaluator-only helpers: `kernels/int4_eval_ops.hip` → `build/int4_eval_ops_gfx1031.hsaco` (git-ignored build artifact; source committed).
- Report/schema: `docs/production-int4-c8-report.json`, `docs/production-int4-c8-report.schema.json`; test `tests/test_int4_c8_report.py`; unit tests `tests/test_int4_c8_model.py`.
