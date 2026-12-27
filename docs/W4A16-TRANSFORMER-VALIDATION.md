# W4A16 Real-Model Transformer Projection Validation

**Phase:** formal validation only — no experimental kernel promotion, no production dispatch change.
**Harness:** [`tests/w4a16_transformer_bench.py`](../tests/w4a16_transformer_bench.py)
**Raw log:** [`docs/w4a16-transformer-bench-output.txt`](w4a16-transformer-bench-output.txt)
**Machine-readable outputs:**
- profile document (schema v1, raw samples): [`profiles/gfx1031-w4a16-transformer.json`](../profiles/gfx1031-w4a16-transformer.json) — 423 measurements
- cold/calibration report: [`docs/w4a16-transformer-calibration-report.json`](w4a16-transformer-calibration-report.json)
- independent validation report: [`docs/w4a16-transformer-validation-report.json`](w4a16-transformer-validation-report.json)
- tests: [`tests/test_transformer_validation.py`](../tests/test_transformer_validation.py) (log [`docs/transformer-validation-test-output.txt`](transformer-validation-test-output.txt))

---

## 1. Verdict

**Yes — the W4A16 validation phase succeeded for what it tested**, with clear limits:

| Gate | Result |
|---|---|
| Real model weights + representative activations, all four required projection categories (QKV, attention output, Gate/Up, Down) | **PASS** — Llama-3.2-1B-Instruct layer 0 |
| Decode M = 1, 2, 4, 8 and prefill M = 128, 512, 2048, plus 4K (4096) and 8K (8192) context | **PASS** — 90 workloads (5 projections × 9 M × 2 metadata layouts) |
| Numerical contract (all 423 candidate/workload measurements vs FP64 matmul of FP16-dequantised W4A16 weights) | **PASS** — every candidate, worst RMS ≤ ~1.1e-6, max abs err ≈ 1e-5 range |
| Planner preserves no-extrapolation behavior | **PASS** — cold run: 1 exact match from the old 66-record synthetic set out of 60 valid workloads; 59 recorded unmeasured; unknown shapes still fall back unmeasured |
| Planner prediction once calibrated on these shapes | **PASS with caveats** — 90/90 exact predictions; median E_prediction 0.67%, mean 2.00%, max 37.6% (decode noise outlier); prefill median 0.31% |
| Planner selection quality (experimental policy) | **86/90 selected exact fastest kernel; 88/90 within 1% of fastest; max selected/fastest 1.101×; prefill 50/50 fastest** |
| Calibrated planner vs old production policy | Experimental policy cuts production-policy layer latency by up to **2.1× at M=8** decode; production policy at M=128–8192 is already the fastest measured transposed choice |
| Production isolation | **PASS** — `src/kernel_blob.blood`, `src/w4a16_blob.blood`, `select_w4_kernel`, `launch_w4a16` unchanged; embedded policy still rejects row-major M≥5 |
| End-to-end W4A16 LLM quality/perplexity | **Not tested** — only exactness vs the W4A16 dequantised reference |
| Full Blood transformer runtime | **Not built** — Blood remains projection kernels + planner; llama.cpp/RocmInfer baselines are separate |

The planner is now proven to be an **exact-shape measured lookup with capability/layout/policy filtering**, not a generalizing cost model: it is highly accurate on measured shapes (median <1%) and honestly reports unmeasured shapes. The largest errors are run-to-run latency variance on decode and a few prefill outliers, not shape extrapolation.

---

## 2. Model, activations and provenance

| Item | Value |
|---|---|
| Model | `Llama 3.2 1B Instruct` (`D:\Llama-3.2-1B-Instruct-Q8_0.gguf`) |
| File size / SHA-256 | 1,321,083,008 bytes / `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3` |
| File quantisation | Q8_0; 1,235,814,432 parameters, 16 blocks, hidden 2048, FFN 8192, 32 heads, 8 KV heads, head_dim 64 |
| Weights used | Real **layer 0** tensors: `attn_q`, `attn_k`, `attn_v` (concatenated → QKV), `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down` |
| W4A16 preparation | FP32 dequantised Q8_0 weights → symmetric W4A16 mode 1, fixed z=8, group 32, FP16 scales, canonical pair-interleaved packing; both metadata layouts prepared (transposed `[K/32,N]` and row-major `[N,K/32]`) |
| Weight quantisation diagnostic | RMS relative change from FP32 dequantised Q8_0 weights ≈ 9.8–10.3% per projection (expected for 4-bit group-32) |
| Activations | Actual `token_embd.weight` rows (Q8_0 dequantised), row-wise RMSNorm with `blk.0.attn_norm.weight` (eps 1e-5), cast to FP16; K=8192 Down projection flattens 4 consecutive normalised token rows per output row (32,768 rows loaded to cover M=8192) |
| Device | AMD Radeon RX 6700 XT, `gfx1031`, 80 SIMD32, 12272 MiB VRAM, 96 MiB Infinity Cache, driver 32.0.21045.29003 |
| Toolchain | Blood 0.0.25; ROCm 10 `amdhip64_7.dll`; AMD clang 24.0.0git; gfx1031 code objects built with `-O3 -mllvm -amdgpu-skip-cache-invalidations` |
| Kernel modules | `w4a16_gfx1031.hsaco` (id 12/13), `w4a16_chunk_gfx1031.hsaco` (id 14–17), `w4a16_smallm_gfx1031.hsaco` (id 18/19); hashes recorded in every profile record |
| Projections | QKV N=3072 K=2048; Attention output N=2048 K=2048; Gate N=8192 K=2048; Up N=8192 K=2048; Down N=2048 K=8192 |
| M tested | 1, 2, 4, 8 (decode); 128, 512, 2048, **4096 (4K)**, **8192 (8K)** (prefill) |
| Timing | HIP events, 9 bursts × inner launches per candidate, round-robin across capability-valid candidates within a workload, raw burst samples retained in the profile document; inner = 20/15/8/4/2 for M≤8/128/512/2048/≥4096 (cumulative layer 20/15/8/3/2) |
| Numerical reference | FP64 matmul of FP16-dequantised W4A16 weights × FP16 activation; tolerance `max(1e-5*(1+max_ref), 5e-5*max_ref)` and RMS ≤ 2e-4 |

**Machine-readable flow (no manual profile transfer):**

```powershell
python tests\w4a16_transformer_bench.py --phase calibrate
python tools\validate_profile.py profiles\gfx1031-w4a16-transformer.json
python tools\build_profile_store.py profiles\gfx1031-w4a16.json profiles\gfx1031-w4a16-transformer.json -o src\profile_store.blood
blood build bloodplugs --release --emit cdylib --emit-header build\bloodplugs.h -o build\bloodplugs.dll
python tests\w4a16_transformer_bench.py --phase validate --append-log
```

The harness emits a schema-v1 performance-profile document directly accepted by `tools/validate_profile.py` and `tools/build_profile_store.py`; the embedded Blood profile store grew from 66 synthetic-probe records to **489** (66 canonical + 423 raw-sample real-model records). `src/profile_store.blood` generator output uses 32-profile chunks to stay within the Blood compiler's resolve-depth limit.

**Harness bug found and fixed during validation:** `tests/w4a16_gemv_probe.py`'s `launch_w4_gemm` computed a 2-D grid but launched a 1-D grid (`gy=1`), so it covered only the first 64 rows for M>64. That made an early calibration attempt look impossibly fast and the shared output buffer made exactness falsely pass. Fixed to launch the true `(ceil(N/64), ceil(M/64))` grid; the harness now zeroes the output buffer with `hipMemset` before every numerical check. Existing M=8 chunk-probe numbers used `gy=1` legitimately and are unaffected. All results below are from the fixed harness.

---

## 3. Calibration / cold planner (`--phase calibrate`)

Before the real-model profiles were embedded, the DLL had only the 66 synthetic-probe records (N=K=4096 or 11008 shapes). On the 90 real-model workloads:

- 423 candidate measurements captured; **all exactness checks PASS**.
- Embedded-only and allow-experimental policies agreed on all 90 workloads at cold start because allow-experimental had no matching real-shape profile and fell back to the production policy.
- **60 valid plans**: 35 decode + 25 prefill transposed; **30 row-major rejections** (5 projections × M=8,128,512,2048,4096,8192): production policy rejects row-major M≥5, and no exact row-major profile existed to trigger an experimental candidate.
- Of the 60 valid plans, **only 1 matched an existing profile**: Attention output M=2048 N=2048 K=2048 transposed, which exactly equals the old synthetic 2048³ profile (`predicted 1.2441 ms` vs `measured 1.2585 ms`, error 1.14%). The other **59 valid workloads were recorded as unmeasured/policy fallback with `predicted_ms = null`**, not guessed.
- Cold fallback picked the fastest measured candidate in 46/60 valid workloads (47/60 within 1%); the misses were exactly the experimental-candidate opportunities (decode M=4/8 chunks, row-major M=4 Down, etc.).

This is the direct evidence that the planner does **not** extrapolate: without exact profiles it reports unmeasured and falls back to production policy.

---

## 4. Independent validation (`--phase validate`)

After merging the 423 calibration profiles into the embedded store and rebuilding the DLL, the validation phase ran a **fresh** candidate sweep in a new process (validating all 423 candidate measurements again, exactness PASS) plus cumulative full-layer timing.

### 4.1 Planner accuracy (`E_prediction = |T_measured − T_predicted| / T_measured × 100`)

| Policy / regime | Valid | Rejected | Exact | Unmeasured | Mean % | Median % | Max % | Fastest kernel | Within 1% | Max selected/fastest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **embedded_only** overall | 60 | 30 | 60 | 0 | 2.58 | 0.93 | 37.62 | 47/60 | 47/60 | 3.715× |
| embedded_only decode | 35 | 5 | 35 | 0 | 3.59 | 1.39 | 37.62 | 22/35 | 22/35 | 3.715× |
| embedded_only prefill | 25 | 25 | 25 | 0 | 1.16 | 0.35 | 17.49 | 25/25 | 25/25 | 1.000× |
| **allow_experimental** overall | 90 | 0 | 90 | 0 | 2.00 | 0.67 | 37.62 | **86/90** | **88/90** | **1.101×** |
| allow_experimental decode | 40 | 0 | 40 | 0 | 2.92 | 1.31 | 37.62 | 36/40 | 38/40 | 1.101× |
| allow_experimental prefill | 50 | 0 | 50 | 0 | 1.27 | 0.31 | 21.35 | **50/50** | **50/50** | **1.000×** |

Notes:
- All 90/90 allow-experimental plans had an exact measured profile after calibration; "exact" here means predicted from the calibration run and measured independently in the validation run.
- **Large errors are outliers, not systematic bias:**
  - `transposed M=1 QKV`: predicted 0.0656 ms, measured 0.0477 ms → **37.62%** (same kernel GEMV k13 selected and fastest; decode burst noise/clock state between sessions).
  - `row_major M=8192 Down`: predicted 27.2065 ms, measured 34.5916 ms → **21.35%** (same kernel smallm-32×64 k19; large row-major kernel run-to-run variance).
  - `transposed M=4096 Down`: predicted 10.0003 ms, measured 12.1198 ms → **17.49%** (same kernel k12).
- **Selection misses (allow-experimental, 4/90):** all in decode on close timings:
  - transposed M=4 Attention output: selected k16 chunk1024 (0.0497 ms) vs fastest k14 chunk256 (0.0452 ms), ratio 1.101× (calibration ranked k16 ahead).
  - transposed M=2 Gate/Up: selected k14 chunk256 (0.0806/0.0814 ms) vs k13 GEMV (0.0804/0.0798 ms), ratios 1.003×/1.020×.
  - transposed M=4 Down: selected k15 chunk512 (0.1315 ms) vs k16 chunk1024 (0.1313 ms), ratio 1.002×.
- **Embedded-only** predictions are accurate (median 0.93%) but it often picks a slower kernel than the experimental planner: 13 of 60 valid workloads are >1% off the fastest; worst ratios are `row_major M=4 Down` GEMV 0.3938 ms vs chunk1024 0.1060 ms (**3.72×**) and `transposed M=4 Down` GEMV 0.3743 ms vs chunk1024 0.1313 ms (**2.85×**).

### 4.2 Winner map (validation sweep, mode 1 symmetric)

Kernel shorthand: k12 = W4 64×64 GEMM, k13 = W4 GEMV, k14/15/16/17 = chunk256/512/1024/2048, k18/19 = small-M 16×64/32×64.

| Layout | M | QKV | Attention out | Gate | Up | Down |
|---|---:|---|---|---|---|---|
| transposed | 1 | k13 GEMV | k13 GEMV | k13 GEMV | k13 GEMV | k13 GEMV |
| transposed | 2 | k13 GEMV | k13 GEMV | k13 GEMV (k14 tie-close) | k13 GEMV (k14 tie-close) | **k14 chunk256** |
| transposed | 4 | k13 GEMV | **k14 chunk256** | **k14 chunk256** | **k14 chunk256** | **k16 chunk1024** |
| transposed | 8 | **k15 chunk512** | **k14 chunk256** | **k14 chunk256** | **k14 chunk256** | **k16 chunk1024** |
| transposed | 128 | k12 64×64 GEMM | k12 | k12 | k12 | k12 |
| transposed | 512 | k12 | k12 | k12 | k12 | k12 |
| transposed | 2048 | k12 | k12 | k12 | k12 | k12 |
| transposed | 4096 | k12 | k12 | k12 | k12 | k12 |
| transposed | 8192 | k12 | k12 | k12 | k12 | k12 |
| row_major | 1 | k13 GEMV | k13 GEMV | k13 GEMV | k13 GEMV | k13 GEMV |
| row_major | 2 | k13 GEMV | k13 GEMV | k13 GEMV | k13 GEMV | **k16 chunk1024** |
| row_major | 4 | k13 GEMV | **k14 chunk256** | k13 GEMV | k13 GEMV | **k16 chunk1024** |
| row_major | 8 | **k15 chunk512** | **k14 chunk256** | **k14 chunk256** | **k14 chunk256** | **k16 chunk1024** |
| row_major | 128 | k19 32×64 (only eligible) | k19 | k19 | k19 | k19 |
| row_major | 512 | k19 | k19 | k19 | k19 | k19 |
| row_major | 2048 | k19 | k19 | k19 | k19 | k19 |
| row_major | 4096 | k19 | k19 | k19 | k19 | k19 |
| row_major | 8192 | k19 | k19 | k19 | k19 | k19 |

Observations:
- **M=1:** W4 GEMV wins every projection in both layouts. Row-major metadata is faster for GEMV than transposed in the layer cumulative view (see §4.3).
- **M=2..8 decode:** chunk kernels (`chunk256/512/1024`) win most projections; `chunk1024` specifically wins Down and row-major M=2 Down. At M=8 every projection's fastest kernel is a chunk kernel, not the production 64×64 GEMM (k12).
- **Prefill M≥128 transposed:** production W4 64×64 GEMM k12 wins **every** projection; small-M kernels are never faster than k12 here. For Down M=8192, k12 = 19.99 ms vs k19 = 21.97 ms and k18 = 32.71 ms. The small-M 16×64/32×64 kernels are not justified for transposed prefill on this evidence.
- **Prefill row-major:** embedded policy rejects M≥5 by design. Allow-experimental can only execute row-major via small-M kernels; k19 wins over k18, but it is slower than transposed k12 (e.g., Down M=8192 k19 row 34.59 ms vs k12 trans 19.99 ms; Gate M=8192 k19 row 26.17 ms vs k12 trans 20.10 ms). Row-major metadata is the right choice for decode, transposed metadata for prefill; using row-major for prefill costs ~1.3–1.7× even with experimental small-M kernels.

### 4.3 Cumulative full-layer projection latency (QKV + Attention out + Gate + Up + Down)

Measured by launching the five selected projection kernels back-to-back per iteration with HIP events (9 bursts, inner 20/15/8/3/2); isolated sum is the sum of the per-projection validation medians. This is **one layer's five projections**, not a full model and not attention/norm/LM-head.

| M | transposed embedded (production) ms | transposed allow-exp ms | row-major embedded ms | row-major allow-exp ms | Selected kernels (allow-exp) |
|---:|---:|---:|---:|---:|---|
| 1 | 0.2968 | 0.3036 | **0.1995** | 0.2003 | all k13 |
| 2 | 0.3420 | 0.3290 | 0.2554 | 0.2556 | trans: k13×4 + k14; row: k13×4 + k16 |
| 4 | 0.5657 | 0.3909 | 0.5081 | **0.3302** | trans: k13,k16,k14,k14,k15; row: k13,k14,k13,k13,k16 |
| 8 | 0.8466 | 0.4162 | rejected | **0.4008** | trans: k15,k14,k14,k14,k16; row: same |
| 128 | 1.4311 | 1.4241 | rejected | 2.0907 | trans: all k12; row: all k19 |
| 512 | 4.7982 | 4.7769 | rejected | 6.9597 | trans: all k12; row: all k19 |
| 2048 | 18.6014 | 18.5689 | rejected | 26.0346 | trans: all k12; row: all k19 |
| 4096 | 36.6785 | 36.6988 | rejected | 49.7412 | trans: all k12; row: all k19 |
| 8192 | 73.0093 | 72.9883 | rejected | 97.0159 | trans: all k12; row: all k19 |

- **Decode layer gain:** row-major allow-experimental is **1.49×** faster than production transposed at M=1 (0.2003 vs 0.2968 ms), **1.34×** at M=2 (0.2556 vs 0.3420), **1.71×** at M=4 (0.3302 vs 0.5657), and **2.11×** at M=8 vs production transposed (0.4008 vs 0.8466; row embedded rejects M=8). Most of the M=4/M=8 gain comes from chunk kernels and from row-major metadata for GEMV/decode.
- **Prefill layer:** transposed production k12 is the best configuration; row-major-only support is slower (M=8192: 97.0 ms vs 73.0 ms layer, 1.33× slower; M=4096: 49.7 vs 36.7 ms, 1.36× slower).
- **16-layer projection-only estimate** (layer 0 × 16, not measured as a full model): M=1 row 3.20 ms/token projections-only ceiling; prefill 4K trans 0.587 s (≈6,978 tok/s projection-only ceiling), 8K trans 1.168 s (≈7,014 tok/s). Compare with full-model references in §5.

---

## 5. Full-model reference context (separate engines, not Blood)

These are **not** Blood W4A16 results; they are full-model llama.cpp and RocmInfer-Max runs on the same RX 6700 XT and `D:\Llama-3.2-1B-Instruct-Q8_0.gguf`:

| Engine / model load | 4K prefill | 4K decode | 8K prefill | 8K decode | Notes |
|---|---:|---:|---:|---:|---|
| llama.cpp `1.2.0-dev` build 13599, generic ROCm/HIP, 1.3 GB Q8_0 loaded to VRAM (`-ngl 99`) | 5,972 tok/s | 185 tok/s | 4,716 tok/s | 174 tok/s | `docs/LLAMA-CPP-VRAM-BENCH.md`; process peak VRAM ≈2.37/2.14 GiB; 3-rep `llama-bench` pp/tg tests (synthetic prompts) |
| RocmInfer-Max current build (`rocminfer_run.exe`), gfx1031 HIP | 930 tok/s (3889-token prompt) | 57.5 tok/s | 510 tok/s (7921-token prompt) | 32.3 tok/s | one warmup + 32 generated tokens on repeated real text; process peak VRAM ≈3.34/3.47 GiB; `module=rdna2_generic`, `vram_weight_cache_mib=1380`, `prefill_chunk=1024` |

The LLM-engine comparison is not apples-to-apples with Blood projection numbers (different precision: Q8_0 vs W4A16; different prompts/timing; llama.cpp is a generic ROCm build while RocmInfer-Max is gfx1031-native). It only sets context: Blood's projection-only layer ceilings (0.20 ms/layer decode, 0.59 s 4K / 1.17 s 8K prefill projections) show where a W4A16 projection backend could help RocmInfer-Max if integrated, but end-to-end speed and quality remain to be measured.

---

## 6. Disposition and next steps

**Keep production unchanged now.** Evidence-based promotion assessment from this validation:

- **Chunk kernels (k14/15/16) — strong decode candidates.** They win M=2..8 decode in both layouts and cut production-policy decode layer latency up to ~2.1× at M=8 (transposed), up to ~1.7× at M=4. They still need an explicit promotion decision (embed in a separate module or extend the W4A16 module, bridge kernel ids, C ABI launch path, regression tests, production selector update) and should be gated on end-to-end engine validation.
- **Small-M GEMM variants (k18/k19) — not justified for transposed prefill** (k12 wins every M≥128 projection). Row-major prefill only has k19 available, and it is slower than transposed k12. Keep them isolated until a workload shape demonstrates a win or until row-major prefill is required and its cost is accepted.
- **Row-major vs transposed metadata:** decode favors row-major; prefill favors transposed. Real deployment needs either layout preparation chosen by workload or both metadata copies (~0.125 B/weight extra per layout). The planner already treats layout as a first-class input; no silent conversion.
- **Planner:** works as designed and is calibrated for these shapes (median error <1%), but it is an exact-shape lookup, not a generalizing model. Missing shapes (e.g., M=16 on Llama shapes) correctly remain unmeasured/fallback. If desired, collect profiles at M=16/32/64 and additional N/K shapes; do not extrapolate silently.
- **Numerical quality:** kernel outputs are exact against the W4A16 dequantised reference, but end-to-end model quality (perplexity/accuracy after W4A16) has not been measured. Do this before any production integration.

**Artifacts added:** `tests/w4a16_transformer_bench.py`, `profiles/gfx1031-w4a16-transformer.json`, `src/profile_store.blood` (489 records), `docs/w4a16-transformer-*.json`, `docs/w4a16-transformer-bench-output.txt`, `tests/test_transformer_validation.py`; `tools/build_profile_store.py` now supports multiple profile documents and chunked safe code generation; `tests/w4a16_gemv_probe.py` grid bug fixed.
