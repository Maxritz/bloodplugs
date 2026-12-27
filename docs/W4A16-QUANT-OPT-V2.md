# W4A16 Quality Optimisation v2 — GPTQ, AWQ and Tail/KL-Aware Calibration

**Scope:** evaluator-only algorithmic experiments; production kernel engine, production selector, production INT4 c8 blob and production W4A16 blob are unchanged; no bit-width increase (W4A16 only; no W4A8/W4A4); no-bloat rule preserved. Temporary FP16/FP32 weight copies are used only inside the calibration/evaluation harness, never in a runtime representation.

**Artifacts:**
- Harness: [`tests/w4a16_quant_opt_v2.py`](../tests/w4a16_quant_opt_v2.py)
- Algorithms: [`tests/w4a16_quant_v2.py`](../tests/w4a16_quant_v2.py)
- Updated native evaluator helpers: [`kernels/w4a16_eval_ops.hip`](../kernels/w4a16_eval_ops.hip) (isolated evaluator kernels only)
- Report: [`docs/w4a16-quant-opt-v2-report.json`](w4a16-quant-opt-v2-report.json) · raw log: [`docs/w4a16-quant-opt-v2-output.txt`](w4a16-quant-opt-v2-output.txt)
- Tests: [`tests/test_quant_v2.py`](../tests/test_quant_v2.py), [`tests/test_quant_v2_report.py`](../tests/test_quant_v2_report.py)

## 1. Calibration and held-out data (unchanged splits)

| Item | Value |
|---|---|
| Model | Llama-3.2-1B-Instruct Q8_0 GGUF (`D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, SHA-256 `432f310a…`), 16 layers, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, vocab 128256 |
| Calibration corpus | WikiText-2 **train** split slice: first 16,384 tokens, BOS once, 8 × 2048 windows (`data/wikitext-2-train/calibration.llama32.tokens.json`, full train SHA-256 `9e9fa1ad…`, slice IDs SHA-256 `9b6da6c4…`). Used only for activation moments, Hessians, token tail weights, AWQ scales, GPTQ reconstruction and calibration-split diagnostics. |
| Held-out evaluation | WikiText-2 **test** split (`data/wikitext-2/test.txt`, SHA-256 `d790b833…`), 16 × 2048 windows = 32,752 predicted tokens. Never used for fitting scales, Hessians, token weights or selecting configurations. |
| Runtime format | Existing asymmetric mode 0, G=32: pair-interleaved 4-bit packed weights + transposed fp16 scales + transposed fp16 integer zeros (5.0 bpw in the 16-layer projection format). GPTQ changes only quantized weights/scales/zeros. AWQ adds per-input-channel fp16 activation scales applied on the evaluator activation path (0.52 MB model-wide → +0.0043 bpw; no persistent full-precision weight copy). |
| Reference | Q8_0-dequantised FP16 forward via the validated native stack (Q8_ref PPL 12.7604 on the held-out windows; llama.cpp native Q8_0 cross-check 0.018% final PPL diff in the v1 quality report). |

## 2. v2 algorithms

### A. GPTQ-style Hessian-aware reconstruction (`gptq-g32`)

- Calibration activations for each projection input are collected over the 8 calibration windows (`X ∈ R^{16384×K}`).
- Hessian `H = XᵀX / T`, damped by `0.01 × mean(diag(H))`, inverted in fp32 (`H⁻¹`).
- **Blocked GPTQ** (block 128, group 32, mathematically identical to column-sequential GPTQ; verified against a naive reference and tested for error-compensation improvement in `tests/test_quant_v2.py`):
  - per group of 32 columns, fp16 group scale/zero are fit on current residual weights (asymmetric absmax for `gptq-g32`: `scale=(max-min)/15`, `zero=round(-min/scale)` clipped 0..15);
  - each column is quantized to 0..15 and its kernel-exact dequantized error is propagated into the remaining columns via `H⁻¹` (`err = (w-q)/H⁻¹_jj`; inner-block update, then BLAS GEMM update of remaining blocks);
  - group metadata is stored in the existing transposed fp16 layout and packed with the canonical pair-interleaved nibble format.
- Weight RMS vs original weights can be **higher** than independent quantization because GPTQ deliberately adds correlated error compensation; the objective is layer output error under the calibration Hessian, not independent weight MSE.

### B. AWQ-style activation-aware rescaling (`awq-g32`)

- Calibration-only grid search over 11 scaling strengths `α ∈ {0.0,0.1,…,1.0}` per layer/projection:
  `s_j = a_j^α / w_j^(1-α)`, normalized to geometric mean 1, clipped to `[0.1, 10]`, where `a_j = sqrt(mean(x_j²))` is the calibration activation RMS and `w_j = sqrt(mean_i W_ij²)` the weight column RMS.
- Selection objective: diagonal-activation calibration output-error proxy `Σ_{n,j} h_j (W_nj − dequant(W·diag(s))_nj / s_j)² / N` using the unweighted calibration second moment `h_j`. The chosen per-channel scale is stored as fp16 `inv_scale_j = 1/s_j`.
- Runtime semantics: weight columns are represented as `W' = W·diag(s)` (quantized in the existing W4 format), and the projection input is multiplied by `inv_scale` via the evaluator helper kernel `eval_channel_scale_copy_kernel`; `x' W'ᵀ = x Wᵀ`. The output-quality evaluation uses this activation path; production kernel/selector/blobs are untouched. AWQ-only (`awq-g32`) then applies the v1 asymmetric G=32 activation-weighted group-MSE quantizer to `W'` using `h'_j = h_j/s_j²`.

### C. Tail/KL-aware calibration (`gptq-kl-g32`, `combined-kl-g32`)

- Calibration objective is no longer plain weight MSE:
  - Per-token weights `ω_t` are derived from the **calibration-split** Q8_0 NLL: the highest-NLL 10% tokens (hardest / tail tokens) get weight 3.0, all others 1.0; weights are normalized to mean 1 (position 0 uses 1.0). No held-out test data is used.
  - **Tail-weighted Hessian:** `H_tail = Σ_t ω_t x_t x_tᵀ / Σ_t ω_t` replaces the unweighted Hessian in GPTQ error compensation; for `combined-kl-g32` the scaled coordinate system `x' = x/s` uses `H_tail' = diag(1/s) H_tail diag(1/s)` (implemented via `H_tail'⁻¹ = diag(s) H_tail⁻¹ diag(s)`).
  - **Tail-weighted group scale/zero selection:** at each 32-column group, a two-stage asymmetric search (5 clipping multipliers 0.85–1.05 and ±1 zero refinement) minimizes `Σ_j h_j^tail (w_j − ŵ_j)²` with `h_j^tail` the token-weighted calibration second moment (or `h_j^tail / s_j²` in AWQ-scaled coordinates).
- Tracked distribution metrics (both held-out test and calibration split diagnostics):
  - NLL, perplexity, mean/median/p95/max KL(Q8‖W4), top-1 agreement, top-5 overlap/exact set.
  - **Tail set:** rows whose Q8_ref NLL is ≥ the 90th percentile of Q8_ref NLL over the evaluated windows. `tail_kl_mean`, `tail_nll`, `tail_top1_agreement`, `tail_top5_set_equal`.
  - **Tail-logit error:** mean absolute logit difference at the Q8_ref top-5 token ids over tail rows (`tail_logit_error_top5`), plus top-1 id error, all-vocab mean absolute logit error, and mean of per-row max absolute vocab logit error (`tail_logit_error_max_abs`); overall analogues also reported.
  - Per-projection output error, per-layer hidden-state divergence.

## 3. Control matrix

| Configuration | GPTQ | AWQ | KL/tail-aware | Purpose |
|---|---:|---:|---:|---|
| `v1-asym-g32-actgmse` | no | no | no | v1 best control |
| `gptq-g32` | yes | no | no | Hessian-aware reconstruction |
| `awq-g32` | no | yes | no | Activation-aware rescaling |
| `gptq-awq-g32` | yes | yes | no | Combined approach |
| `gptq-kl-g32` | yes | no | yes | Distribution/tail-aware reconstruction |
| `combined-kl-g32` | yes | yes | yes | Best combined candidate |

Quality gates retained exactly: strict = ΔPPL ≤ 5%, mean KL ≤ 0.05, top-1 ≥ 95%; lenient = ΔPPL ≤ 10%, mean KL ≤ 0.05, top-1 ≥ 90%. The lenient gate is not automatic production approval.

## 4. Results

### 4.1 Held-out quality

Q8_ref PPL 12.7604, NLL 2.5463; 32,752 predicted tokens. Gates: strict = deltaPPL <= 5%, KL <= 0.05, top-1 >= 95%; lenient = deltaPPL <= 10%, KL <= 0.05, top-1 >= 90%.

| Config | GPTQ | AWQ | KL/tail | bpw | PPL | dPPL % | KL | Top-1 % | Top-5 set % | Hidden L15 % | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `v1-asym-g32-actgmse` | no | no | no | 5.000 | 14.0305 | +9.95 | 0.08482 | 84.71 | 33.99 | 24.84 | FAIL |
| `gptq-g32` | yes | no | no | 5.000 | 14.1634 | +11.00 | 0.09467 | 84.01 | 31.71 | 22.87 | FAIL |
| `awq-g32` | no | yes | no | 5.004 | 13.4515 | +5.42 | 0.04636 | 88.67 | 44.63 | 16.52 | FAIL |
| `gptq-awq-g32` | yes | yes | no | 5.004 | 13.1839 | +3.32 | 0.03712 | 89.84 | 48.84 | 14.91 | FAIL |
| `gptq-kl-g32` | yes | no | yes | 5.000 | 14.2374 | +11.58 | 0.08524 | 85.08 | 35.45 | 22.10 | FAIL |
| `combined-kl-g32` | yes | yes | yes | 5.004 | 13.1270 | +2.87 | 0.03420 | 90.34 | 50.98 | 13.89 | PASS lenient; FAIL strict |

The v2 control reproduces the v1 best within 0.02 percentage points on top-5 exact set (PPL 14.0305, KL 0.0848, top-1 84.71%); the tiny difference comes from fp32 calibration-moment accumulation vs fp64 in v1.

### 4.2 Tail, logit and calibration-split diagnostics

Tail set = hardest 10% of held-out rows under Q8_ref NLL (3,276 rows; threshold NLL 6.6358; Q8 tail mean NLL 8.7010).

| Config | Tail KL | Tail top-1 % | Tail top-5 set % | Tail logit top-5 | Overall logit top-5 | Overall mean abs logit | Overall max-abs logit (mean) | Cal PPL | Cal KL | Cal top-1 % | Cal tail KL |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `v1-asym-g32-actgmse` | 0.11181 | 78.85 | 28.66 | 0.4962 | 0.5366 | 0.4357 | 2.5617 | 16.0787 | 0.08552 | 85.03 | 0.11313 |
| `gptq-g32` | 0.12656 | 77.17 | 27.41 | 0.5394 | 0.5727 | 0.4523 | 2.6121 | 16.2857 | 0.08680 | 84.91 | 0.11522 |
| `awq-g32` | 0.06031 | 83.79 | 38.80 | 0.3899 | 0.4455 | 0.3218 | 1.9394 | 15.5426 | 0.04785 | 88.83 | 0.06233 |
| `gptq-awq-g32` | 0.05115 | 85.32 | 42.86 | 0.3468 | 0.3723 | 0.2941 | 1.7660 | 15.0531 | 0.03057 | 90.77 | 0.04196 |
| `gptq-kl-g32` | 0.10934 | 79.21 | 30.62 | 0.4860 | 0.5250 | 0.4180 | 2.4610 | 16.2439 | 0.07622 | 85.92 | 0.10263 |
| `combined-kl-g32` | 0.04593 | 86.05 | 44.26 | 0.3481 | 0.3741 | 0.2806 | 1.6851 | 15.0624 | 0.02716 | 91.16 | 0.03711 |

AWQ scale grid (11 strengths 0.0..1.0 by 0.1, 80 layer/projection selections): selected alpha 0.3 for 51 matrices and 0.4 for 29; per-projection mean alpha QKV 0.40, O 0.31, Gate 0.32, Up 0.30, Down 0.36; scales clipped within [0.1, 10.0]. Mean relative objective by alpha: 0.0 1.240, 0.1 1.149, 0.2 1.057, 0.3 1.006, 0.4 1.001, 0.5 1.019, 0.6 1.057, 0.7 1.119, 0.8 1.207, 0.9 1.326, 1.0 1.481. ALPHA SELECTION USED CALIBRATION SPLIT ONLY.

### 4.3 Per-projection output error, weight reconstruction and hidden-state divergence

Output error = mean RMS relative projection output error vs Q8_ref on the same Q8 layer input (%). Weight RMS = aggregate relative weight reconstruction error vs original Q8-dequantised weights (higher for GPTQ is expected because error compensation intentionally perturbs weights).

| Config | Output error QKV/O/Gate/Up/Down % | Weight RMS QKV/O/Gate/Up/Down % | Hidden L0 / L1 / L7 / L15 % | Hidden L15 cosine |
|---|---|---|---|---|
| `v1-asym-g32-actgmse` | 2.53/8.00/4.80/7.05/6.96 | 8.34/8.09/8.00/8.00/8.22 | 8.69/4.46/8.60/24.84 | 0.97199 |
| `gptq-g32` | 2.25/6.52/4.37/6.38/7.09 | 10.49/9.75/9.80/9.82/10.86 | 8.43/6.89/9.99/22.87 | 0.97640 |
| `awq-g32` | 2.35/7.42/4.69/6.73/6.13 | 8.98/8.16/8.13/8.06/8.44 | 8.08/2.21/5.64/16.52 | 0.98631 |
| `gptq-awq-g32` | 2.07/6.06/4.29/6.17/6.25 | 10.99/9.85/9.91/9.85/10.79 | 7.73/2.67/5.35/14.91 | 0.98890 |
| `gptq-kl-g32` | 2.08/6.20/4.24/6.20/6.63 | 10.33/9.59/9.60/9.62/10.60 | 7.95/3.89/7.86/22.10 | 0.97729 |
| `combined-kl-g32` | 2.00/5.87/4.19/6.03/6.01 | 10.86/9.62/9.71/9.63/10.57 | 7.53/2.89/5.28/13.89 | 0.99030 |

### 4.4 Storage and performance

Runtime format is unchanged asymmetric mode 0 G=32: 486.54 MB packed 4-bit weights + 121.63 MB fp16 scales/zeros logical metadata = 608.17 MB (5.000 bpw) for 973,078,528 projection weights across 16 layers. GPTQ adds no storage. AWQ adds fp16 per-input-channel activation scales: 262,144 values = 524,288 B = +0.0043 bpw (total 608.70 MB, 5.0043 bpw); kernel-expanded W4 metadata remains 121.63 MB because G=32. No persistent full-precision weight copy exists in the runtime representation.

Representative layer-0 gate projection 8192x2048, HIP events, 7 bursts x 10 launches, median ms:

| Config | Decode M=1 | Decode M=8 | Prefill M=128 | Prefill M=512 | AWQ scale M=1 | AWQ scale M=8 | AWQ scale M=128 | AWQ scale M=512 |
|---|---|---|---|---|---|---|---|---|
| `v1-asym-g32-actgmse` | 0.0902 | 0.1786 | 0.3367 | 1.2506 | - | - | - | - |
| `gptq-g32` | 0.0922 | 0.1809 | 0.3355 | 1.2968 | - | - | - | - |
| `awq-g32` | 0.0911 | 0.1795 | 0.3341 | 1.2940 | 0.00799 | 0.00920 | 0.01178 | 0.02200 |
| `gptq-awq-g32` | 0.0941 | 0.1834 | 0.3393 | 1.3010 | 0.00992 | 0.01058 | 0.01328 | 0.02338 |
| `gptq-kl-g32` | 0.0917 | 0.1800 | 0.3368 | 1.2985 | - | - | - | - |
| `combined-kl-g32` | 0.0945 | 0.1824 | 0.3384 | 1.2933 | 0.01107 | 0.01042 | 0.01332 | 0.02333 |

W4 kernel timing is essentially identical across all mode-0 configurations within noise. AWQ's evaluator-only activation-scale kernel costs ~0.008-0.011 ms at M=1 and 0.010-0.013 ms at M=8; production would need to fold this scaling into the adjacent RMSNorm / SiLU-mul / attention-output path (or a fused kernel) before promotion, which is not done in this evaluator-only phase.

## 5. Analysis and verdict

### 5.1 Gate verdict

**`combined-kl-g32` passes the lenient quality gate** (held-out ΔPPL +2.87% <= 10%, mean KL 0.03420 <= 0.05, top-1 90.34% >= 90%; Q8_ref PPL 12.7604 -> 13.1270). It does **not** pass the strict gate: top-1 is 90.34% vs >= 95% required (ΔPPL +2.87% and KL 0.03420 satisfy the strict components). All five other configurations fail both gates (`awq-g32` fails lenient only on top-1 88.67% < 90%; `gptq-awq-g32` fails only on top-1 89.84% < 90% and has tail KL 0.05115). Per the standing rule, the lenient pass is **not automatic production approval**; production kernel engine/selector/blobs remain unchanged and promotion remains blocked pending the strict gate and a separate promotion review.

### 5.2 Remaining findings and next steps

- **GPTQ + AWQ synergy (`gptq-awq-g32`):** once GPTQ operates in AWQ-scaled coordinates with the scaled Hessian, it adds a large gain over AWQ alone: PPL +3.32%, KL 0.03712, top-1 89.84% (0.16 pp short of lenient), tail KL 0.05115, hidden L15 14.91%; output errors O 6.06%, Down 6.25%. This confirms Experiment A needs activation-aware rescaling to be effective.
- **Experiment C (KL/tail-aware):** on GPTQ alone, tail-weighted Hessian + group MSE improved KL (0.09467 -> 0.08524), top-1 (84.01% -> 85.08%), tail KL (0.12656 -> 0.10934), tail top-1 (77.17% -> 79.21%), overall top-5 logit error (0.5727 -> 0.5250) and hidden L15 (22.87% -> 22.10%), though PPL was slightly worse (+11.58% vs +11.00%). On top of GPTQ+AWQ, `combined-kl-g32` improved PPL 13.1839 -> 13.1270, KL 0.03712 -> 0.03420, top-1 89.84% -> 90.34%, top-5 exact 48.84% -> 50.98%, tail KL 0.05115 -> 0.04593, tail top-1 85.32% -> 86.05%, hidden L15 14.91% -> 13.89%, calibration KL 0.03057 -> 0.02716 and calibration top-1 90.77% -> 91.16%; tail/overall top-5 logit error was essentially tied (0.3481 vs 0.3468; 0.3741 vs 0.3723) while max-abs logit error improved (1.685 vs 1.766). KL-aware calibration provides a consistent distribution/tail improvement and pushed the combined config across the lenient gate.
- **Tail diagnostics:** for `combined-kl-g32`, tail-set (hardest 10% under Q8) metrics remain worse than overall: tail KL 0.04593 vs 0.03420, tail top-1 86.05% vs 90.34%, tail top-5 set 44.26% vs 50.98%. Tail mean NLL is actually slightly below Q8 (8.671 vs 8.701) while overall PPL remains higher, showing aggregate PPL and tail KL capture different failure modes; both are tracked rather than optimising PPL or aggregate KL alone.
- **Calibration split check (no test tuning):** calibration-only metrics rank the same families as held-out test (control GPTQ 0.0868/KL, AWQ 0.0479, GPTQ+AWQ 0.0306, combined+KL 0.0272; calibration top-1 85.03% / 88.83% / 90.77% / 91.16%). All scale/Hessian/token-weight/AWQ choices came from the WikiText-2 train slice; the test split was evaluated once per final configuration.
- **Remaining strict-gate gap** for `combined-kl-g32`: top-1 must rise from 90.34% to >= 95% while maintaining ΔPPL <= 5% and KL <= 0.05 (the latter two already pass). Per-projection output errors remain largest for O 5.87%, Up 6.03%, Down 6.01%, Gate 4.19%, QKV 2.00%; hidden L15 13.89%, cosine 0.99030. Next quality work (v3, still evaluator-only): refine AWQ (finer alpha grid / per-group or per-output-channel calibration, tail-aware AWQ objective), combine GPTQ with activation-weighted per-group scale selection rather than absmax for the non-KL variants, calibrate the tail-weight strength on the calibration split, and evaluate whether per-projection precision/config selection is needed; AWQ activation scaling must be fused into the adjacent production path before any promotion. No W4A8/W4A4 or production runtime changes are proposed at this stage.

### 5.3 What each experiment established

- **Experiment A (GPTQ alone, `gptq-g32`):** Hessian error compensation reduced most projection output errors (O 8.00% -> 6.52%, Up 7.05% -> 6.38%, QKV 2.53% -> 2.25%, Gate 4.80% -> 4.37%; Down slightly worse 6.96% -> 7.09%) and hidden L15 (24.84% -> 22.87%) and cut max KL (4.462 -> 3.373), but PPL (+11.00% vs +9.95%), KL (0.0947 vs 0.0848), top-1 (84.01% vs 84.71%) and tail KL (0.1266 vs 0.1118) were slightly worse than the v1 control. Weight RMS rose to 10.17% (error compensation perturbs weights to cancel correlated output errors). GPTQ with plain absmax group scales is therefore not sufficient by itself; it works much better in AWQ-scaled input coordinates.
- **Experiment B (AWQ alone, `awq-g32`):** largest single improvement. PPL 13.4515 (+5.42% vs +9.95% control), KL 0.04636 (passes <= 0.05), top-1 88.67% (+3.96 pp), top-5 exact 44.63% (+10.6 pp), tail KL 0.06031 (from 0.11181), hidden L15 16.52% (from 24.84%), Down output error 6.96% -> 6.13%. It fails lenient only on top-1 (< 90%) and strict also on ΔPPL (> 5%). The calibration-only alpha grid selected 0.3/0.4 for all 80 matrices (mean 0.336), with the best aggregate relative objective at 0.4/0.3; this adds only 0.0043 bpw and a small activation-scale path.
