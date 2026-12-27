# W4A16 Quality Optimisation v1 — Calibration, Formats and Held-Out Evaluation

**Scope:** quantisation representation and calibration experiments only. Production kernel engine, production selector, production INT4 c8 blob and production W4A16 blob are unchanged; no W4A8/W4A4 work was started; the no-bloat rule remains non-negotiable (runtime weights stay packed 4-bit + fp16 group metadata; no full-model FP16/FP32 copies in RAM/VRAM). Temporary dequantisation is used only for evaluation/calibration.

**Artifacts:**
- Harness: [`tests/w4a16_quant_opt.py`](../tests/w4a16_quant_opt.py)
- Quantisation library: [`tests/w4a16_quant.py`](../tests/w4a16_quant.py)
- Native evaluator (reused): [`tests/w4a16_quality_native.py`](../tests/w4a16_quality_native.py), [`kernels/w4a16_eval_ops.hip`](../kernels/w4a16_eval_ops.hip)
- Report: [`docs/w4a16-quant-opt-v1-report.json`](w4a16-quant-opt-v1-report.json) · raw log: [`docs/w4a16-quant-opt-v1-output.txt`](w4a16-quant-opt-v1-output.txt)
- Tests: [`tests/test_quant_opt.py`](../tests/test_quant_opt.py), [`tests/test_quant_opt_report.py`](../tests/test_quant_opt_report.py)

## 1. Experimental design and data separation

| Item | Value |
|---|---|
| Model | Llama-3.2-1B-Instruct Q8_0 GGUF (`D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, SHA-256 `432f310a…`), 16 layers, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, vocab 128256 |
| Calibration corpus | WikiText-2 **train** split, raw text 10,797,148 B, SHA-256 `9e9fa1ad…`; first **16,384 tokens** (BOS once, 8 × 2048 windows) stored in `data/wikitext-2-train/calibration.llama32.tokens.json` (IDs SHA-256 `9b6da6c4…`). Used only for calibration/activation statistics. |
| Held-out evaluation | WikiText-2 **test** split (`data/wikitext-2/test.txt`, SHA-256 `d790b833…`), first 32,768 tokens = 16 × 2048-token windows → **32,752 predicted tokens**. Never used for fitting scales, zero points, clipping factors, or activation statistics. |
| Reference | Q8_0-dequantised FP16 forward via `bloodplugs_dev_gemm_f16` + validated native BOS/attention/LLM-head stack; previous native quality report (`docs/w4a16-quality-native-report.json`) cross-checked against llama.cpp native Q8_0 to 0.018% final PPL. |
| Variant runtime | All 16 layers' QKV / Attention-out (`o`) / Gate / Up / Down projections quantised with the candidate format; embeddings / LM head / norms stay Q8_0-dequantised FP16. Projections run through the existing `bloodplugs_dev_gemm_w4a16_ex` device API with mode 0/1 and metadata replicated for logical G>32. |
| Metrics per config | Held-out NLL/PPL, ΔPPL, KL(Q8‖W4), top-1/top-5 agreement, per-layer hidden-state error, per-projection output error, per-projection weight reconstruction error, quantised model bytes/bpw + metadata overhead, representative decode/prefill kernel latency (layer-0 gate shape 8192×2048, HIP events, 7 bursts × 10 launches). |
| Calibration objective | Per-input-channel activation second moment `h_j = mean(x_j^2)` over calibration windows (diagonal Hessian approximation), normalized to mean 1; weighted MSE `Σ_j h_j (w_j - ŵ_j)^2`; no test data. |

## 2. Quantisation formats and calibration rules

The kernel contract is unchanged: 4-bit pair-interleaved nibbles, dequant `rn_f16(scale_f16 * (u_ob - z))`; metadata is read per 32 K elements. Logical group size `G ∈ {32,64,128}` means one scale/zero is shared by G consecutive K channels; for the current G=32 kernel, experiments replicate each group's metadata `G/32` times. Runtime logical format sizes assume compact G metadata; the "kernel-expanded" column shows what the unchanged current kernel actually stores/reads.

- **Mode 1 (symmetric offset-binary):** `u ∈ [0,15]`, fixed `z=8`, `q=u-8 ∈ [-8,7]`; zero metadata not stored.
- **Mode 0 (asymmetric unsigned affine):** `u ∈ [0,15]`, integer zero point `z ∈ [0,15]` stored as fp16; scale and zero per group.

| Rule | Description | Runtime metadata change |
|---|---|---|
| `absmax` | Mode 1: `scale = max(|w|)/7`; mode 0: `scale=(max-min)/15`, `z=round(-min/scale)` clipped 0..15. Baseline/control. | none |
| `row_alpha` | Per-output-channel clipping/scale multiplier `alpha_n` chosen from a fixed grid (symmetric 8 values 0.60/0.70/0.75/0.80/0.85/0.90/0.95/1.00; asymmetric 5 values 0.85/0.90/0.95/1.00/1.05) to minimise row MSE (optionally activation-weighted). Folded into per-group fp16 scales; no extra tensor. | none |
| `group_mse` | Per-group scale multiplier chosen from grid (symmetric 8 values 0.60..1.00; asymmetric 5 values 0.85..1.05 + two-stage ±1 integer zero-point refinement) minimising group MSE (optionally activation-weighted). Folded into existing per-group scales/zeros; no extra tensor. | none |
| Activation weighting | For `row_alpha`/`group_mse`, errors weighted by calibration input-channel second moments `h_j`; quantisation parameters change but runtime format is identical. A full per-input-channel activation rescaling (AWQ-style) would require runtime activation scaling and is not part of v1. | none |

## 3. Experiment matrix and storage overhead (all 16 layers' 5 projection weights)

Projection weights: 973,078,528 parameters → 486.54 MB packed at 4 bits. Logical metadata overhead and total logical bpw:

| Config | Mode | G | Calibration | Metadata MB | Total MB | bpw (logical) | Current-kernel metadata MB | Current-kernel bpw |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `sym-g32-absmax` | 1 | 32 | absmax | 60.82 | 547.36 | 4.500 | 60.82 | 4.500 |
| `asym-g32-absmax` | 0 | 32 | absmax | 121.63 | 608.17 | 5.000 | 121.63 | 5.000 |
| `sym-g64-absmax` | 1 | 64 | absmax | 30.41 | 516.95 | 4.250 | 60.82 | 4.500 |
| `sym-g128-absmax` | 1 | 128 | absmax | 15.20 | 501.74 | 4.125 | 60.82 | 4.500 |
| `asym-g64-absmax` | 0 | 64 | absmax | 60.82 | 547.36 | 4.500 | 121.63 | 5.000 |
| `asym-g128-absmax` | 0 | 128 | absmax | 30.41 | 516.95 | 4.250 | 121.63 | 5.000 |
| `sym-g32-rowalpha` | 1 | 32 | row alpha (weight MSE) | 60.82 | 547.36 | 4.500 | 60.82 | 4.500 |
| `sym-g32-actrowalpha` | 1 | 32 | row alpha (activation-weighted) | 60.82 | 547.36 | 4.500 | 60.82 | 4.500 |
| `sym-g32-gmse` | 1 | 32 | group MSE | 60.82 | 547.36 | 4.500 | 60.82 | 4.500 |
| `sym-g32-actgmse` | 1 | 32 | group MSE (activation-weighted) | 60.82 | 547.36 | 4.500 | 60.82 | 4.500 |
| `asym-g32-gmse` | 0 | 32 | group MSE | 121.63 | 608.17 | 5.000 | 121.63 | 5.000 |
| `asym-g32-actgmse` | 0 | 32 | group MSE (activation-weighted) | 121.63 | 608.17 | 5.000 | 121.63 | 5.000 |
| `asym-g64-actgmse` | 0 | 64 | group MSE (activation-weighted) | 60.82 | 547.36 | 4.500 | 121.63 | 5.000 |
| `asym-g128-actgmse` | 0 | 128 | group MSE (activation-weighted) | 30.41 | 516.95 | 4.250 | 121.63 | 5.000 |

*Note:* current kernel has fixed G=32 metadata indexing, so G=64/128 experiments run with replicated metadata; the logical format sizes would require kernel support for compact G metadata in a future promotion phase. Asymmetric G=32 costs 5.0 bpw (0.5 bpw above the 4.5 bpw W4A16 baseline); asymmetric G=64 restores 4.5 bpw, G=128 reaches 4.25 bpw.

## 4. Results

Held-out quality, weight reconstruction, storage and gate status (Q8_ref PPL 12.7604, NLL 2.5463; all 14 configurations evaluated on the same 32,752 test tokens):

| Config | Mode | G | Calibration | bpw | wRMS % | PPL | ΔPPL % | KL(Q8‖W4) | Top-1 % | Top-5 set % | Hidden L15 % | Gate |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sym-g32-absmax` (control) | 1 | 32 | absmax | 4.500 | 9.98 | 14.8393 | +16.29 | 0.13919 | 81.38 | 24.37 | 32.73 | FAIL |
| `asym-g32-absmax` | 0 | 32 | absmax | 5.000 | 8.21 | 14.1837 | +11.15 | 0.09758 | 84.08 | 31.74 | 26.58 | FAIL |
| `sym-g64-absmax` | 1 | 64 | absmax | 4.250 | 11.18 | 15.4620 | +21.17 | 0.17805 | 79.27 | 20.41 | 34.45 | FAIL |
| `sym-g128-absmax` | 1 | 128 | absmax | 4.125 | 12.34 | 16.1846 | +26.84 | 0.23205 | 76.86 | 16.23 | 38.86 | FAIL |
| `asym-g64-absmax` | 0 | 64 | absmax | 4.500 | 9.33 | 14.6402 | +14.73 | 0.12634 | 82.12 | 26.60 | 29.87 | FAIL |
| `asym-g128-absmax` | 0 | 128 | absmax | 4.250 | 10.42 | 15.7555 | +23.47 | 0.18865 | 78.63 | 20.42 | 36.16 | FAIL |
| `sym-g32-rowalpha` | 1 | 32 | row alpha (wt) | 4.500 | 9.56 | 15.6049 | +22.29 | 0.17461 | 79.26 | 21.00 | 30.48 | FAIL |
| `sym-g32-actrowalpha` | 1 | 32 | row alpha (act.) | 4.500 | 9.68 | 14.4418 | +13.18 | 0.11285 | 82.94 | 28.55 | 26.42 | FAIL |
| `sym-g32-gmse` | 1 | 32 | group MSE (wt) | 4.500 | 8.95 | 15.2749 | +19.71 | 0.14602 | 80.97 | 23.48 | 28.54 | FAIL |
| `sym-g32-actgmse` | 1 | 32 | group MSE (act.) | 4.500 | 9.30 | 15.2737 | +19.70 | 0.12905 | 81.82 | 26.25 | 25.13 | FAIL |
| `asym-g32-gmse` | 0 | 32 | group MSE (wt) | 5.000 | 7.97 | 14.1837 | +11.15 | 0.09474 | 84.14 | 31.89 | 25.80 | FAIL |
| `asym-g32-actgmse` | 0 | 32 | group MSE (act.) | 5.000 | 8.12 | **14.0305** | **+9.95** | **0.08481** | **84.71** | **34.01** | **24.84** | FAIL |
| `asym-g64-actgmse` | 0 | 64 | group MSE (act.) | 4.500 | 9.19 | 14.2959 | +12.03 | 0.11353 | 83.00 | 28.25 | 27.68 | FAIL |
| `asym-g128-actgmse` | 0 | 128 | group MSE (act.) | 4.250 | 10.11 | 15.0633 | +18.05 | 0.14912 | 80.83 | 24.55 | 31.40 | FAIL |

*Gate definitions:* strict = ΔPPL ≤ 5%, mean KL ≤ 0.05, top-1 ≥ 95%; lenient = ΔPPL ≤ 10%, mean KL ≤ 0.05, top-1 ≥ 90%. **No configuration passed either gate.** `sym-g32-absmax` reproduces the validated native quality report exactly (PPL 14.8393, KL 0.13919, top-1 81.38%, hidden L15 32.73%).

Representative kernel latency and metadata (layer-0 gate shape 8192×2048; HIP events, 7 bursts × 10 launches, median ms; prefill differences are within run-to-run noise, decode differences are systematic mode-0 zero-point metadata reads):

| Config | Decode M=1 ms | Decode M=8 ms | Prefill M=128 ms | Prefill M=512 ms | Logical metadata MB | Kernel-expanded metadata MB |
|---|---:|---:|---:|---:|---:|---:|
| `sym-g32-absmax` | 0.0640 | 0.1495 | 0.3410 | 1.2419 | 60.82 | 60.82 |
| `asym-g32-absmax` | 0.0909 | 0.1819 | 0.3351 | 1.2370 | 121.63 | 121.63 |
| `sym-g64-absmax` | 0.0620 | 0.1461 | 0.3364 | 1.2397 | 30.41 | 60.82 |
| `sym-g128-absmax` | 0.0611 | 0.1448 | 0.3362 | 1.2417 | 15.20 | 60.82 |
| `asym-g64-absmax` | 0.0916 | 0.1825 | 0.3379 | 1.2458 | 60.82 | 121.63 |
| `asym-g128-absmax` | 0.1110 | 0.2172 | 0.3581 | 1.2659 | 30.41 | 121.63 |
| `sym-g32-rowalpha` | 0.0652 | 0.1487 | 0.3394 | 1.2421 | 60.82 | 60.82 |
| `sym-g32-actrowalpha` | 0.0643 | 0.1500 | 0.3392 | 1.2439 | 60.82 | 60.82 |
| `sym-g32-gmse` | 0.0644 | 0.1497 | 0.3462 | 1.2441 | 60.82 | 60.82 |
| `sym-g32-actgmse` | 0.0648 | 0.1462 | 0.3372 | 1.2414 | 60.82 | 60.82 |
| `asym-g32-gmse` | 0.0951 | 0.1837 | 0.3436 | 1.2523 | 121.63 | 121.63 |
| `asym-g32-actgmse` | 0.0936 | 0.1908 | 0.3540 | 1.2510 | 121.63 | 121.63 |
| `asym-g64-actgmse` | 0.0957 | 0.1862 | 0.3420 | 1.2514 | 60.82 | 121.63 |
| `asym-g128-actgmse` | 0.1144 | 0.2131 | 0.3632 | 1.2679 | 30.41 | 121.63 |

Per-projection error for key configurations (weight RMS relative aggregate % for QKV/O/Gate/Up/Down; output error mean RMS relative % on the same Q8 layer input; hidden-state residual error at L0/L1/L7/L15 %):

| Config | Weight RMS % (QKV/O/Gate/Up/Down) | Output error % (QKV/O/Gate/Up/Down) | Hidden L0/L1/L7/L15 % |
|---|---|---|---|
| `sym-g32-absmax` | 10.17/9.84/9.90/9.89/10.02 | 3.45/10.38/6.09/8.93/9.27 | 11.20/5.81/10.99/32.73 |
| `asym-g32-absmax` | 8.29/8.15/8.17/8.18/8.23 | 2.83/8.55/5.03/7.36/7.65 | 9.29/7.25/10.57/26.58 |
| `sym-g32-actrowalpha` | 9.97/9.49/9.53/9.51/9.83 | 3.30/9.81/5.84/8.49/8.70 | 10.69/5.13/9.36/26.42 |
| `sym-g32-gmse` | 9.13/8.82/8.88/8.87/8.99 | 3.29/9.33/5.53/8.02/8.52 | 10.45/16.71/18.57/28.54 |
| `sym-g32-actgmse` | 9.79/9.24/9.03/9.02/9.54 | 2.83/8.85/5.36/7.85/7.61 | 9.45/6.99/10.66/25.13 |
| `asym-g32-gmse` | 8.05/7.91/7.93/7.93/7.99 | 2.79/8.31/4.90/7.16/7.47 | 9.04/6.97/10.46/25.80 |
| `asym-g32-actgmse` | 8.34/8.09/8.00/8.00/8.22 | 2.53/8.00/4.80/7.05/6.96 | 8.69/4.46/8.60/24.84 |
| `asym-g64-actgmse` | 9.47/9.10/9.07/9.05/9.29 | 2.92/9.11/5.46/8.00/7.96 | 9.83/6.50/10.55/27.68 |
| `asym-g128-actgmse` | 10.46/10.27/9.96/9.92/10.18 | 3.31/10.48/6.03/8.80/8.86 | 10.91/5.35/10.82/31.40 |

## 5. Analysis and next quantisation work

### 5.1 Asymmetric vs symmetric INT4

At identical G=32 absmax calibration, **asymmetric mode 0 is the largest single quality gain**: PPL 14.1837 vs 14.8393 (ΔPPL +11.15% vs +16.29%), KL 0.09758 vs 0.13919, top-1 84.08% vs 81.38%, top-5 exact set 31.74% vs 24.37%, hidden L15 26.58% vs 32.73%; per-window NLL improves on 16/16 held-out windows. The cost is +0.5 bpw (121.63 MB vs 60.82 MB metadata; 5.0 vs 4.5 bpw) and a systematic decode penalty in the current kernel: M=1 gate GEMV 0.0909 ms vs 0.0640 ms (+42%), M=8 0.1819 ms vs 0.1495 ms (+22%), because mode 0 reads a second fp16 metadata stream (zeros) per 32-element group. Prefill GEMM latency is essentially unchanged (~within noise).

### 5.2 Calibration: per-output-channel and per-group scale rules

- **Symmetric G32:** activation-weighted per-output-channel clipping (`sym-g32-actrowalpha`) is the best symmetric configuration: PPL 14.4418 (+13.18%), KL 0.11285, top-1 82.94%, hidden L15 26.42% at 4.5 bpw and symmetric decode speed (0.0643 ms M=1). Weight-only row calibration (`sym-g32-rowalpha`) is much worse (+22.29% PPL, KL 0.17461) despite lower weight RMS (9.56% vs 9.68%) — activation weighting matters.
- **Symmetric per-group MSE does not transfer to PPL:** both `sym-g32-gmse` and `sym-g32-actgmse` reduce weight RMS (8.95%/9.30% vs 9.98%) and every projection's output RMS (e.g. O 10.38% → 9.33%/8.85%, Down 9.27% → 8.52%/7.61%) and lower mean KL (0.13919 → 0.12905 for activation-weighted), yet PPL worsens to 15.27 (+19.7%) and NLL is worse in 12/16 held-out windows. In these symmetric runs group-level clipping (mean α 0.908/0.895, min 0.75/0.62) lowers average reconstruction error but clips outliers/tail-sensitive weights; perplexity is tail-sensitive even when mean KL/top-1 improve. **Weight/output RMS MSE is not a sufficient calibration objective.**
- **Asymmetric G32:** weight-only per-group MSE (`asym-g32-gmse`) lowers weight RMS to 7.97% and KL to 0.09474 but leaves PPL at 14.1837. Activation-weighted per-group MSE (`asym-g32-actgmse`) is the best overall result: PPL **14.0305 (+9.95%)**, KL **0.08481**, top-1 **84.71%**, top-5 exact **34.01%**, hidden L15 **24.84%**, weight RMS 8.12%, 5.0 bpw, at no extra runtime metadata beyond mode 0. Calibration parameters are modest (mean α 0.991, range 0.85–1.05; zero offset applied to 6.74% of groups; mean offset −0.067).
- Remaining sensitive projections on the best config: output RMS error is **Attention-output `o` 8.00%** and **Down 6.96%**, then Up 7.05%, Gate 4.80%, QKV 2.53%. Hidden-state divergence accumulates from 8.69% (L0) to 24.84% (L15), cosine 0.97198.

### 5.3 Group size 32 vs 64 vs 128 and memory overhead

Smaller groups are clearly better for quality here, and the effect was measured rather than assumed:

- Symmetric absmax: G32 → G64 → G128 gives PPL 14.8393 → 15.4620 → 16.1846, KL 0.13919 → 0.17805 → 0.23205, hidden L15 32.73% → 34.45% → 38.86%; logical metadata falls 60.82 → 30.41 → 15.20 MB (4.5 → 4.25 → 4.125 bpw).
- Asymmetric absmax: G32 → G64 → G128 gives PPL 14.1837 → 14.6402 → 15.7555, KL 0.09758 → 0.12634 → 0.18865, hidden L15 26.58% → 29.87% → 36.16%; logical metadata 121.63 → 60.82 → 30.41 MB (5.0 → 4.5 → 4.25 bpw).
- With the best asymmetric calibration (`actgmse`): G32 **14.0305 (+9.95%, 5.0 bpw)** > G64 14.2959 (+12.03%, 4.5 bpw) > G128 15.0633 (+18.05%, 4.25 bpw). Going G32→G64 saves 60.82 MB logical metadata (0.5 bpw) but costs +2.08 percentage points of held-out PPL increase, +0.0287 KL and +2.3 points of hidden L15 error. **G32 is required for quality in v1.**
- The unchanged current kernel replicates G>32 metadata per 32-block, so measured kernel-expanded metadata and runtime are identical to G32 for the same mode (e.g. asym G64/G128 still read 121.63 MB-equivalent metadata and show mode-0 decode latency). Logical metadata savings of compact G>32 or compressed integer zero points require a future kernel format change; they are not realized today.

### 5.4 Gate assessment and what must change next

**Verdict: no configuration passed the quality gate; W4A16 features remain not approved for production promotion.** The best configuration (`asym-g32-actgmse`) meets the lenient ΔPPL bound (+9.95% ≤ +10%) but fails KL 0.08481 vs ≤0.05 (1.7× over) and top-1 84.71% vs ≥90% (5.3 points short); strict gates are further away. The production selector, kernel engine and blobs remain unchanged.

What the measurements establish about necessary quantisation changes before promotion:

1. **Asymmetric mode 0 with G32 is necessary** (symmetric calibration alone tops out at +13.18% PPL at 4.5 bpw; asymmetric absmax reaches +11.15%, activation-weighted per-group MSE +9.95%). Any production path must account for the +0.5 bpw zero-point metadata and current ~+22–42% decode metadata-read cost; compact integer zeros (4-bit/int8 instead of fp16) or a fused metadata layout would be a kernel-format change, not a calibration change, and is deferred.
2. **Calibration-time scale selection alone is not enough.** The best format/calibration still misses KL/top-1 gates by a wide margin; next quantisation-quality v2 should test **calibration-only weight reconstruction improvements** that keep the same W4 runtime format:
   - **Hessian/error-feedback weight reconstruction (GPTQ-style)** using calibration activations, updating remaining columns to compensate quantisation error, rather than independent per-group scale/zero selection (v1 only uses diagonal activation weighting).
   - **Activation-aware per-input-channel rescaling (AWQ-style)** — scaling weight columns and inverse-scaling projection inputs; requires runtime activation scaling or folding into adjacent operations, so evaluation needs an evaluator-only transform first and kernel work later if it wins.
   - **Tail/KL-aware calibration objective** on the calibration split (e.g. calibrate to output/logit distribution or protect outlier magnitudes) because weight MSE and mean KL improvements did not monotonically improve PPL.
3. **Finer grouping (G16) or outlier-channel protection is a likely next format lever** given the strong G32 vs G64 quality gap, but it changes scale metadata size and needs kernel support; no W4A8/W4A4 or wider bit-widths were started or assumed.
4. **Re-evaluate finalists with the full quality harness** including greedy sequence-level agreement and the llama.cpp Q8_0 cross-check (the cross-check already validates the reference; v1 sweep omitted greedy sequences because the core matrix targeted the metrics above).

**Roadmap status:** kernel implementation, registry/planner, real-model projection validation, and native quality evaluator remain complete; naive symmetric G=32 failed (not approved); quantisation optimisation v1 completed (14 configurations, held-out evaluation, calibration/evaluation split preserved, production untouched); quality re-evaluation of v2 candidates and production promotion remain pending/blocked.
