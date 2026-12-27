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

## Results

Populated after the controlled protocol-v1 run (see [`production-int4-c8-report.json`](production-int4-c8-report.json), [`production-int4-c8-output.txt`](production-int4-c8-output.txt)).

## Deliverables/verification

- Harness: `tests/int4_c8_model.py`, `tests/int4_c8_bench.py`; evaluator-only helpers: `kernels/int4_eval_ops.hip` → `build/int4_eval_ops_gfx1031.hsaco` (git-ignored build artifact; source committed).
- Report/schema: `docs/production-int4-c8-report.json`, `docs/production-int4-c8-report.schema.json`; test `tests/test_int4_c8_report.py`; unit tests `tests/test_int4_c8_model.py`.
