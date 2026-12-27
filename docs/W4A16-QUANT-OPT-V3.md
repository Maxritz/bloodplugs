# W4A16 Quality Optimisation v3 — Frozen Candidate, Independent Validation and AWQ Runtime Integration

**Scope:** stage 1 freeze `combined-kl-g32`; stage 2 independent held-out validation; stage 3 AWQ scaling fusion in the evaluator runtime; stage 4 isolated experimental plugin format/loader/APIs and benchmarks. Production INT4 c8 blob, production W4A16 blob/selector and existing symmetric/mode APIs remain unchanged; no bit-width increase (no W4A8/W4A4); no full-precision runtime weight copies. Experimental AWQ APIs are disabled by default and the production selector/APIs remain the fallback. Production promotion remains blocked (see verdict).

**Artifacts:**
- Frozen manifest: [`docs/w4a16-v3-frozen-candidate.json`](w4a16-v3-frozen-candidate.json); freeze harness `tests/w4a16_v3_freeze.py`; binary artifact under `build/w4a16_v3_frozen/combined-kl-g32/` (16 layer files, 609,320,896 B, combined digest `f9e9ae946d3001a7…`; generated deterministically from the committed calibration slice and manifest-pinned SHA-256 digests).
- Independent validation: `tests/w4a16_v3_validate.py`, report [`docs/w4a16-v3-independent-validation-report.json`](w4a16-v3-independent-validation-report.json), log [`docs/w4a16-v3-independent-validation-output.txt`](w4a16-v3-independent-validation-output.txt).
- Corpora audit: `data/validation/README.md`, `data/validation/wikitext2-valid.txt`, `data/validation/ptb-test.txt`.
- Runtime fusion: `kernels/w4a16_eval_ops.hip`, `tests/w4a16_v3_runtime_bench.py`, report [`docs/w4a16-v3-runtime-integration.json`](w4a16-v3-runtime-integration.json), log [`docs/w4a16-v3-runtime-integration-output.txt`](w4a16-v3-runtime-integration-output.txt).
- Experimental plugin integration: `tools/w4awq_format.py`, `tools/export_w4a16_awq.py`, `kernels/w4a16_awq.hip`, `tools/build_w4a16_awq.ps1`, `src/w4a16_awq_blob.blood`, new exports in `src/lib.blood`/`src/bridge.blood`/`src/hip_bridge.c`; tests `tests/test_w4awq_format.py`, `tests/test_w4a16_awq_dll.py`, `tests/w4a16_v3_plugin_bench.py`; export summary [`docs/w4a16-v3-awq-export.json`](w4a16-v3-awq-export.json), benchmark report [`docs/w4a16-v3-plugin-integration.json`](w4a16-v3-plugin-integration.json), log [`docs/w4a16-v3-plugin-integration-output.txt`](w4a16-v3-plugin-integration-output.txt).

## 1. Frozen candidate

`combined-kl-g32` was frozen without further tuning against WikiText-2 test or any other held-out corpus:

- Runtime format: asymmetric mode 0, G=32, canonical pair-interleaved 4-bit nibbles + transposed fp16 scales `[K/32,N]` + transposed fp16 integer zeros `[K/32,N]` + per-input-channel fp16 AWQ inverse activation scales (`K` values per projection); 5.0043 bpw logical (486,539,264 B packed + 121,634,816 B scales/zeros + 524,288 B AWQ scales).
- Calibration: WikiText-2 train slice only (16,384 tokens; text SHA-256 `9e9fa1ad…`, slice IDs SHA-256 `9b6da6c4…`), model SHA-256 `432f310a…`.
- Parameters: AWQ grid `α ∈ {0.0,0.1,…,1.0}` (selected 0.3×51 matrices, 0.4×29), geometric-mean normalised scales clipped `[0.1,10]`; GPTQ block 128, damp 0.01×mean diagonal, tail-weighted Hessian (top-decile calibration Q8 NLL weight 3×, normalized mean 1), scaled inverse `diag(s) Hinv diag(s)`, two-stage asymmetric group-MSE scale/zero fit (`α∈{0.85,0.90,0.95,1.00,1.05}`, zero offsets ±1).
- Frozen artifact: 16 layer pickles (609.3 MB) and manifest with per-layer SHA-256, per-matrix AWQ α selections and combined digest pinned; `tests/w4a16_v3_validate.py` verifies every digest before loading.

## 2. Independent held-out validation

Two corpora never used for calibration or v1/v2 configuration selection were added (Llama-3.2 tokenizer via llama.cpp build 13599, BOS once; first 32,768 tokens = 16 × 2048 windows = 32,752 predicted tokens): WikiText-2 **validation** split (`data/validation/wikitext2-valid.txt`, text SHA-256 `f0737ed3…`, slice IDs SHA-256 `569555f6…`, 262,067 total tokens) and Penn Treebank **test** split (`data/validation/ptb-test.txt`, text SHA-256 `dd65dff3…`, slice IDs SHA-256 `81464a12…`, 98,830 total tokens). WikiText-2 test was re-evaluated only as a frozen-artifact reproducibility check: PPL 13.126953 vs v2 13.126953 (relative diff 0.0) and KL 0.034204 vs 0.034204 (relative diff 0.0); digests verified.

Held-out results (32,752 predicted tokens per corpus):

- **WikiText-2 test (reproducibility):** Q8_ref PPL 12.7604, W4 PPL 13.1270, ΔPPL +2.87%, KL 0.03420, top-1 90.34%, top-5 set 50.98%, tail KL 0.04593, tail top-1 86.05%, tail logit top-5 0.3481, hidden L15 13.89% (cosine 0.99030). Gate: lenient PASS, strict FAIL (top-1 < 95%).
- **WikiText-2 validation (independent 1):** Q8_ref PPL 10.6698, W4 PPL 10.9623, ΔPPL +2.74%, KL 0.03184, top-1 90.99%, top-5 set 53.03%, tail KL 0.04459, tail top-1 86.75%, tail logit top-5 0.3447, hidden L15 14.21%. Gate: **lenient PASS**, strict FAIL (top-1 < 95%).
- **Penn Treebank test (independent 2, different domain):** Q8_ref PPL 22.9713, W4 PPL 23.7813, ΔPPL +3.53%, KL 0.04901, top-1 87.96%, top-5 set 45.41%, tail KL 0.06073, tail top-1 84.68%, tail logit top-5 0.3713, hidden L15 16.62%. Gate: **lenient FAIL** (top-1 87.96% < 90%, tail KL 0.06073 > 0.05), strict FAIL.

Per-projection output RMS relative error (QKV/O/Gate/Up/Down %): test 2.00/5.87/4.19/6.03/6.01; valid 2.05/5.91/4.14/6.00/6.12; PTB 2.21/6.21/4.60/6.59/6.64. Hidden residual trajectory L0/L1/L7/L15 %: test 7.53/2.89/5.28/13.89; valid 8.02/2.93/5.26/14.21; PTB 8.51/2.99/5.88/16.62.

**Greedy sequence-level agreement (Q8_ref vs frozen W4, 6 prompts × 16 tokens):** mean matching prefix 7.83/16, mean token agreement 48.96%, exact matches 2/6. Per prompt prefix/agreement: prompt 0 (capital of France) 13/16, 81.2%; prompt 1 (robot story) 2/16, 12.5%; prompt 2 (sky is blue) 0/16, 0%; prompt 3 (Python add) 16/16, 100% exact; prompt 4 (water boiling point) 16/16, 100% exact; prompt 5 (translate good morning) 0/16, 0%. This is a clear improvement over the original symmetric W4 baseline (4 prompts × 16 tokens: mean prefix 3.75/16, agreement 23.4%, 0/4 exact) and reflects the quality gains.

**Independent confirmation verdict:** the frozen candidate is reproducible and the lenient quality improvement generalises to the WikiText-2 validation split (same dataset family, third held-out split). It does **not** pass the lenient gate on PTB (a different, harder domain): ΔPPL +3.53% and KL 0.04901 are within lenient bounds, but top-1 87.96% < 90% and tail KL 0.06073 > 0.05. Strict gate fails on all corpora (no corpus reaches 95% top-1). Independent confirmation is therefore **partial**, and production promotion remains blocked.

## 3. AWQ scaling fusion in the evaluator runtime (stage 3)

Evaluator helper kernels in `kernels/w4a16_eval_ops.hip` now fold AWQ inverse scaling into the producing operations while emulating the two fp16 roundings of the previous separate path:

- qkv: `eval_rmsnorm_scale_kernel` (RMSNorm output × qkv inv_scale).
- gate + up: `eval_rmsnorm_dual_scale_kernel` (one RMSNorm launch writes gate-scaled and up-scaled outputs).
- o: `eval_store_head_scale_kernel` (attention head store × o inv_scale).
- down: `eval_silu_mul_scale_kernel` (SiLU × gate output × down inv_scale).

`eval_channel_scale_copy_kernel` remains only for canonical reference checks; fused W4 forward launches zero separate scale kernels (eliminating 80 launches/forward for 16 layers × 5 projections).

**Bit-exact verification:** canonical vs fused logits on one 2,048-token window: max absolute difference **0.0** over 262,668,288 entries (bit-exact). Full 16-window WikiText-2 validation metrics are identical: PPL 10.962317, KL 0.031842, top-1 90.987%.

**Full W4 forward timing (interleaved bursts, HIP events, evaluator includes attention/LM head/Python launch orchestration; high variance, interpret with caution):** M=1 canonical 61.65 → fused 61.29 ms (saved 0.36 ms, 1.006×; variance 13.1%/6.0%); M=8 73.56 → 72.57 ms (saved 0.99 ms, 1.014×; variance 11.0%/13.5%); M=128 83.59 → 84.53 ms (−0.93 ms, 0.989×; variance 23.1%/34.3% — noise-dominated); M=512 164.86 → 163.05 ms (saved 1.81 ms, 1.011×; variance 7.2%/1.9%). The exact per-launch kernel costs are clearer in the plugin projection benchmark below.

## 4. Experimental W4A16+AWQ plugin integration (stage 4, isolated/opt-in)

**Separate format and loader:** `tools/w4awq_format.py` defines the experimental `.w4awq` v1 archive (64-byte header, JSON directory with per-payload SHA-256, 16-byte aligned payloads: packed 4-bit weights, transposed fp16 scales/zeros, fp16 `inv_scale[K]` per input channel). `tools/export_w4a16_awq.py` exported the frozen candidate to 80 tensors (`build/w4a16_v3_frozen/combined-kl-g32.w4awq`, 608,745,072 B, SHA-256 `b6ce88614566e4c8556b997bbcd508fab265a77b8ccf0f21c0e326ba40a567c2`; packed 486,539,264 B + scales/zeros 121,634,816 B + AWQ inverse scales 524,288 B). The loader verified every payload digest on roundtrip.

**Separate kernel module and C ABI:** `kernels/w4a16_awq.hip` (compiled to `build/w4a16_awq_gfx1031.hsaco`, 56,352 B and embedded separately as `src/w4a16_awq_blob.blood`) adds a fused AWQ variant of the W4A16 GEMM/GEMV kernels: `gemm_nt_w4a16_awq_kernel`, `gemv_nt_w4a16_awq_kernel`. It multiplies activation half2 pairs by fp16 `inv_scale` during A/X staging (no separate scale kernel; fp16 rounding matches the old pre-scale pass bit-for-bit). Production `kernels/w4a16.hip`/`src/w4a16_blob.blood` and the INT4 c8 blob are untouched.

New experimental Blood exports (bridge kernel IDs 14/15, separate module loader, separate opt-in flag default 0):
- `bloodplugs_set_w4a16_awq_enabled(v)`, `bloodplugs_w4a16_awq_select_kernel(m,n,k,group_size,flags)` (returns 14 GEMM / 15 GEMV, same policy; production selector still returns 12/13 and is unchanged).
- Host: `bloodplugs_gemm_w4a16_awq`, `bloodplugs_gemm_w4a16_awq_ex` (extra `inv_scale: [f16]` length K).
- Device: `bloodplugs_dev_gemm_w4a16_awq`, `bloodplugs_dev_gemm_w4a16_awq_ex` (extra device pointer `inv_scale`, 16-byte aligned).

**Validation:** `tests/test_w4awq_format.py` PASS (roundtrip exact, rejects bad magic/hash/truncation); `tests/test_w4a16_awq_dll.py` PASS (flag default off, selectors/fallback, host/device APIs, all modes 0/1/2, GEMV/GEMM, wrong-length/misaligned rejections, existing W4A16 API unchanged); `tests/w4a16_v3_plugin_bench.py` loaded the 80-tensor archive through the new loader and verified **all 80 frozen tensors** at M=8 GEMM plus layer-0 5 projections at M=1 GEMV against the unchanged W4A16 kernel on fp16 pre-scaled activations: **max abs diff 0.0, passed**.

**Projection benchmark (layer-0 real shapes qkv 3072×2048, o 2048×2048, gate/up 8192×2048, down 2048×8192; 5 projections summed; GPU kernel time, median of 9 bursts; counts ×16 layers for projection-stack total):**
- M=1: old W4 pre-scaled 0.5457 ms; separate scale+old W4 0.5628 ms; **AWQ fused 0.5452 ms** (0.969× vs separate; scale alone 0.0457 ms). ×16 layers: 9.0052 → 8.7227 ms.
- M=8: old W4 1.0345 ms; separate 1.0411 ms; **AWQ fused 1.0304 ms** (0.990×; scale alone 0.0533 ms). ×16: 16.6574 → 16.4860 ms.
- M=128: old W4 1.5833 ms; separate 1.5998 ms; **AWQ fused 1.6453 ms** (1.028×; scale alone 0.0819 ms). ×16: 25.5973 → 26.3256 ms.
- M=512: old W4 4.8444 ms; separate 4.8783 ms; **AWQ fused 5.0230 ms** (1.030×; scale alone 0.1478 ms). ×16: 78.0523 → 80.3681 ms.

Fusing scaling inside the W4 kernel removes the separate scale kernel and wins ~1–3% at decode M=1/8 and matches pre-scaled kernel cost there, but adds ~3–4% at prefill M=128/512 because `inv_scale` is loaded per A/X stage. The better production design is therefore the stage-3 approach: fold scaling into RMSNorm/SiLU/attention-output operations (bit-exact, no extra projection-kernel overhead) where the full runtime owns those ops; the standalone AWQ kernel/API remains useful for generic callers. No planner/profile-store entries or production selector changes were made.

## 5. Verdict and next steps

- **Freeze:** complete (`combined-kl-g32`; deterministic manifest + verified artifact digests).
- **Independent quality confirmation:** **partial**. Lenient gate reproduces on WikiText-2 validation (+2.74% PPL, KL 0.03184, top-1 90.99%, hidden L15 14.21%, tail KL 0.04459). PTB test is worse (PPL +3.53%, KL 0.04901, top-1 87.96%, tail KL 0.06073): lenient fails on top-1/tail KL; strict fails on all corpora (top-1 never reaches 95%).
- **Runtime integration:** AWQ scaling fusion in the evaluator is bit-exact (0 logit diff, identical 16-window quality metrics) and eliminates 80 separate scale kernels per forward. The isolated `.w4awq` export/loader + AWQ kernel module + host/device C ABI are validated bit-exact against the unchanged production W4A16 kernel on all 80 frozen tensors; default flags are off and the production selector/W4A16 blob/INT4 c8 blob are unchanged.
- **Production promotion remains blocked:** strict quality gate not met; lenient does not generalise to PTB. Continue evaluator-only quality work (domain/top-1 robustness and tail KL on PTB-style text) and, once a candidate meets strict/lenient consistently, integrate AWQ scaling into the actual full runtime's RMSNorm/SiLU/attention-output producers and add measured profiles/planner support. No W4A8/W4A4 work started; no production blob/selector changes.
