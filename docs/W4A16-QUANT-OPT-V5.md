# W4A16 Quality Optimisation v5 — Outlier-Aware Calibration Experiments (O and Down)

**Scope and guardrails:** evaluator-only 25-minute-style experiment plan on top of the frozen v3 `combined-kl-g32` control. Only the Attention-output (`o`) and Down (`down`) projections are recalibrated; `qkv`, `gate` and `up` stay frozen v3 weights. Calibration uses **training data only** (cached WikiText-2 train + PTB train activations); no held-out corpus is read for optimisation or screening. No production kernel, selector or blob changes; No W4A8/W4A4; no full-precision runtime weight copies; No automatic production promotion; quality gates unchanged.

Script/report: `tests/w4a16_quant_v5.py`; report [`docs/w4a16-v5-experiment-report.json`](w4a16-v5-experiment-report.json); log [`docs/w4a16-v5-experiment-output.txt`](w4a16-v5-experiment-output.txt); test `tests/test_w4a16_v5_report.py`. Evaluator-only HIP helpers added to `kernels/w4a16_eval_ops.hip` (`eval_gather_cols_kernel`, `eval_add_f32_kernel`) and an opt-in outlier-residual path in `tests/w4a16_quality_native.py`; production `src/` and blobs are untouched.

## 1. Control, calibration data and cached activations

- **Frozen control:** v3 `combined-kl-g32`, manifest [`docs/w4a16-v3-frozen-candidate.json`](w4a16-v3-frozen-candidate.json), artifact unchanged. Previously measured control reference metrics recorded in the report (not recomputed or used for v5 tuning): WikiText-2 validation PPL +2.74%, KL 0.03184, top-1 90.99% (lenient pass, strict fail); PTB test PPL +3.53%, KL 0.04901, top-1 87.96%, tail KL 0.06073 (lenient fail); WikiText-2 test PPL +2.87%, KL 0.03420, top-1 90.34%; v4 untouched corpora: WikiText-103 test +4.29%/KL 0.04225/top-1 89.28% (FAIL), PTB validation +3.77%/0.04765/87.66% (FAIL), Gutenberg Pride and Prejudice +4.98%/0.12845/81.03% (FAIL).
- **Mixed training calibration slice (16,384 tokens, 8 × 2,048 windows):** 4 WikiText-2 train windows (8,192 tokens) + 4 PTB train windows (8,192 tokens), both training splits only (`data/wikitext-2-train/calibration.llama32.tokens.json`, `data/calibration/v4/ptb-train.tokens.json`). Tail token weights from Q8 reference NLL: 1,638/16,376 tail rows (10.00%, threshold NLL 7.3111), tail weight 3.0, mean normalised 1.0.
- **Cached calibration activations:** 32 fp16 tensors (O inputs `attn_out` and Down inputs `SiLU(gate)*up`, both `[16384, 2048]` for O and `[16384, 8192]` for Down, 16 layers), cached under `build/w4a16_v5_cache/` in 19.4 s; Q8 reference forward passes only, no held-out corpora.
- **Control E0 on the mixed calibration slice:** O/Down projection RMS error 9.62%/10.57%, O/Down output error 5.76%/3.06%, calibration KL 0.03809, top-1 89.69%, tail KL 0.04982, PPL delta +3.49%; O+Down kernel latency 0.2080 ms (M=1) / 0.6493 ms (M=128); full 1-token decode forward 52.25 ms.

## 2. Outlier channels identified

Outlier channel selection (E4 score, recorded in report `outlier_selection_E4`): calibration mean(x²) × weight column RMS² × min(max(x²)/mean(x²), 64) over input channels, top-16 per layer/projection, preserving channel indices. 32 matrices (16 layers × O/Down) × 16 = **512 protected channels** (O 256 selections across 241 distinct channels; Down 256 selections across 251 distinct channels; most channels selected in only one layer). Example layer 0: O channels `[69, 133, 155, 407, 443, 669, 1353, 1481, 1548, 1564, 1591, 1692, 1841, 1905, 1969, 2033]`; Down channels `[300, 867, 971, 1091, 1622, 3153, 3696, 4285, 4548, 4675, 6106, 6925, 7262, 7284, 7651, 7711]`. E4 stores the fp16 residual (N×16) + int32 index (16) = 65,600 B per matrix, 2,099,200 B total (0.34% of the 608,698,368 B base projection format; 0.0173 global bpw / 0.0500 O+Down bpw).

## 3. Five experiments and parameters

All candidates use the existing asymmetric mode-0 G=32 format (packed 4-bit + transposed fp16 scales/zeros + per-input-channel fp16 AWQ inverse scales), GPTQ block 128, tail-weighted scaled Hessian, fp16 inv_scale. AWQ alpha grids select from v3-style search; O AWQ alpha mean 0.306 (0.3×15, 0.4×1) for E1-E4.

| ID | Experiment | Change (O and Down only) | AWQ statistic | Clipping grid / selected params | Outlier budget | Extra bytes |
|---|---|---|---|---|---:|---:|
| E0 | Frozen control | v3 `combined-kl-g32` parameters | inherited v3 (O alpha 0.3×15/0.4×1; Down 0.3×7/0.4×9) | inherited tailmse grid 0.85–1.05, z offsets −1..+1 | 0 | 0 |
| E1 | Robust AWQ | 99%-winsorized activation second moment: clip each token x² at 16× channel mean (4× RMS) for AWQ scales and tail-weighted robust group objective | winsorized99 (h_rob); Down alpha mean 0.375 (0.3×5/0.4×10/0.5×1) | standard 0.85–1.05; alpha mean 0.9992, nonzero z 2.40% | 0 | 0 |
| E2 | Adaptive clipping | channel-sensitive group objective (tail-weighted second moment × clipped max/mean ratio 1..32) with widened clipping grid | standard RMS (h_u); Down alpha mean 0.3625 (0.3×6/0.4×10) | widened 0.75–1.10; alpha mean 1.0071, nonzero z 1.90% | 0 | 0 |
| E3 | Combined reconstruction | GPTQ + robust AWQ + KL/tail-aware group objective (winsorized tail-weighted second moment × channel sensitivity) + adaptive clipping | winsorized99 (h_rob); Down alpha mean 0.375 (0.3×5/0.4×10/0.5×1) | widened 0.75–1.10; alpha mean 1.0071, nonzero z 1.87% | 0 | 0 |
| E4 | Outlier protection | E3 weights + fp16 residual columns for top-16 high-impact input channels per matrix | E3 (winsorized99) | E3 widened 0.75–1.10 | 16/matrix (512 total) | 2,099,200 |

Clipping alpha histograms (all 10,485,760 per-group fits across 16 layers × O/Down): E1 top values 1.0 (5.04M), 1.05 (2.73M), 0.95 (2.60M); E2 top values 1.0 (4.82M), 0.95 (2.44M), 1.05 (2.10M), 1.10 (1.03M); E3/E4 identical to E2 clipping objective (E4 reuses E3 weights). Full histograms and per-matrix AWQ alphas are in the report.

## 4. Results (same report structure for all five experiments)

Calibration metrics on the 8 training windows (16,376 predicted tokens); projection errors are RMS relative to Q8-reference on a 2,048-token calibration subset; kernel latency measured with HIP events on layer-0 O/Down tensors via the W4 device API; full decode forward is median 1-token W4 forward (all 16 layers + LM head) on the evaluator path.

| ID | Proj RMS O / Down (%) | O output err / Down output err (%) | Cal KL | Cal top-1 (%) | Cal PPL Δ (%) | Tail KL | O+Down kernel M=1 / M=128 (ms) | Full decode fwd M=1 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 9.62 / 10.57 | 5.76 / 3.06 | 0.03809 | 89.69 | +3.49 | 0.04982 | 0.2080 / 0.6493 | 52.25 |
| E1 | 9.63 / 10.62 | 5.33 / 2.94 | 0.03517 | 89.46 | +1.62 | 0.04696 | 0.2048 / 0.6340 | 55.20 |
| E2 | 9.55 / 10.56 | 5.32 / 2.59 | 0.03380 | 90.05 | +3.23 | 0.04481 | 0.2012 / 0.6323 | 54.82 |
| E3 | 9.57 / 10.59 | 5.32 / 2.93 | 0.03518 | 89.56 | +2.71 | 0.04760 | 0.1980 / 0.6439 | 54.95 |
| E4 | 9.54 / 10.58 | 5.47 / 2.55 | 0.03455 | 89.53 | +2.59 | 0.04646 | 0.3050 / 0.7475 | 60.41 |

Timing: cache 19.4 s, shared tail Hessians 106.2 s, shared reference output errors 3.8 s; exclusive quantisation E1 160.5 s, E2 168.9 s, E3 87.6 s, E4 5.6 s; calibration eval 9.7–9.9 s and kernel benchmark 0.67–0.75 s per experiment (all `within_5min_gpu_budget` true); total script wall time 844 s (14.1 min) including the E2 independent validation.

**Observations:** E1/E3 reduce output error and calibration KL/tail KL versus control but improve O/Down weight-space RMS only marginally (E1 slightly worse); E2 improves both O and Down output errors (O −7.59%, Down −15.31%), calibration KL (−0.00429), top-1 (+0.37 pp) and tail KL, and passes all screening rules; E4 gives the strongest Down output error (−16.59%) and second-best O (−5.01%) with improved KL/tail KL, at the cost of 2.1 MB metadata and measurable runtime overhead. E1 and E3 rejected on full-forward single-token latency ratios 1.056/1.052; both are structurally identical to control (no extra kernels) and their device O/Down kernel ratios are 0.984/0.952, so those full-forward differences are within sequential-run timing noise (~5%); E1 also fails the calibration top-1 rule (−0.23 pp > 0.2 pp limit). E4's kernel-latency ratio 1.466 and full-decode ratio 1.156 are real overhead from 3 extra launches per O/Down projection (gather + fp16 residual GEMM + fp32 add).

## 5. Screening, selection and independent held-out validation

Predeclared screening rules: improve both O and Down output errors; average improvement ≥1.0%; calibration KL degradation ≤+0.002; top-1 drop ≤0.2 pp; metadata ≤1% base format (6,086,983 B); O/Down kernel latency and full decode-forward latency ≤1.05× control. Screening outcomes: E1 reject (top-1 −0.23 pp; full latency 1.056×), **E2 pass (all rules; avg error −11.45%, KL −0.00429, top-1 +0.37 pp, kernel latency 0.967×, full latency 1.049×)**, E3 reject (only full latency 1.052×), E4 reject (kernel latency 1.466×, full latency 1.156×; avg error −10.80% and metadata within limit). E2 was selected as the best (sole) screening-pass candidate and validated once on the untouched v4 corpora (not used for optimisation or screening; PTB test not used):

| E2 corpus | Q8 PPL | W4 PPL | ΔPPL % | KL | Top-1 % | Top-5 set % | Tail KL | Hidden L15 % | Lenient / Strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| WikiText-103 test | 13.8337 | 14.3100 | +3.44 | 0.04251 | 89.15 | 46.99 | 0.05340 | 15.27 | FAIL / FAIL |
| PTB validation | 24.9094 | 25.9228 | +4.07 | 0.04316 | 88.35 | 46.22 | 0.05311 | 14.38 | FAIL / FAIL |
| Gutenberg Pride and Prejudice | 18.0322 | 19.1276 | +6.07 | 0.12919 | 81.07 | 28.44 | 0.16581 | 22.80 | FAIL / FAIL |

Against control on the same corpora (control FAIL lenient everywhere): E2 improves WikiText-103 PPL (+4.29→+3.44) but KL/top-1 are slightly worse (0.04225→0.04251, 89.28→89.15); improves PTB validation KL (0.04765→0.04316), top-1 (87.66→88.35), tail KL (0.05745→0.05311) and hidden L15 (15.08→14.38) but PPL is slightly worse (+3.77→+4.07); Gutenberg is mostly slightly worse (PPL +4.98→+6.07, KL 0.12845→0.12919, top-1 81.03→81.07). No corpus passes the lenient gate (all top-1 <90%), strict fails everywhere. Gates are unchanged (lenient: PPL delta ≤10%, KL ≤0.05, top-1 ≥90%; strict: PPL ≤5%, KL ≤0.05, top-1 ≥95%).

## 6. Decision and constraints

- **Final decision:** independent held-out validation of E2 fails the quality gates on all v4 corpora; **retain frozen v3 `combined-kl-g32` and stop this optimisation cycle.** No candidate is promoted; production promotion remains blocked; No automatic production promotion.
- **Constraints honoured:** evaluator-only changes; O/Down only (no full-model recalibration); five-minute max GPU per experiment (actual calibration eval+benchmark ~10.4–10.6 s); no production kernel changes; no selector or blob changes; No W4A8/W4A4; no full-precision runtime weight copies in the runtime format (E4 fp16 residuals are small metadata for 16 channels/matrix, not weight copies); no held-out test-set tuning; no automatic production promotion.
- **What was learned:** adaptive clipping (E2) is the best calibration-only candidate (improves output errors, KL, top-1 and tail KL) and moves PTB validation quality, but cannot clear the cross-domain top-1 gate alone; outlier protection (E4) substantially reduces Down output error with only 0.34% metadata, but its extra gather/GEMM/add kernel chain costs ~15% full decode latency in the evaluator, so future work would need a fused/production-grade implementation and should still first solve domain-robust quality; robust AWQ (E1) and combined reconstruction (E3) improve projection output errors and KL but not weight-space error or cross-domain robustness. No W4A8/W4A4; production INT4 c8 blob/W4A16 blob/selector unchanged.
