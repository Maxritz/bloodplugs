# W4A16 Quality Optimisation v4 — Domain-Robust Calibration and Full Model-Path Validation

**Scope:** preserve frozen v3 `combined-kl-g32` as permanent control; diagnose the PTB domain shift; test domain-diverse calibration using **training data only**; evaluate v4 candidates on **new untouched corpora** (WikiText-103 test, PTB validation, Gutenberg Pride and Prejudice); validate the complete `.w4awq` model path through the experimental loader/module/API and adjacent-operation fusion; measure quality, throughput, memory and loading overhead. Quality gates are unchanged. No bit-width increase (no W4A8/W4A4); production INT4 c8 blob, W4A16 blob/selector and existing APIs remain unchanged; AWQ APIs remain opt-in/default off and production promotion remains blocked unless the evidence meets both domain-robust quality and end-to-end benefit gates.

## 1. Workstream A: PTB domain-shift diagnostic on frozen v3 control

Script `tests/w4a16_v4_analysis.py`; report [`docs/w4a16-v4-analysis-report.json`](w4a16-v4-analysis-report.json); log [`docs/w4a16-v4-analysis-output.txt`](w4a16-v4-analysis-output.txt). Diagnostic only — PTB test was not used to tune any v4 candidate.

**Token classes (PTB test, 32,752 rows, Q8_ref vs frozen v3 W4):**
- Surface classes: `word_start` 23,840 rows (KL 0.0534, top-1 86.0%, highest divergence), `punctuation` 4,211 (KL 0.0348, top-1 92.6%), `word_continuation` 3,478 (KL 0.0362, top-1 95.5%), `whitespace` 1,201 (KL 0.0474, top-1 89.3%), `mixed` 22.
- Calibration-frequency classes (relative to the 16,384-token WikiText-2 train slice): **unseen in calibration** 9,224 rows (28.2%; KL 0.0640, top-1 85.5%), **rare 1–4** 5,884 rows (18.0%; KL 0.0567, top-1 86.2%), **mid 5–49** 4,354 (KL 0.0495, top-1 85.7%), **common ≥50** 13,290 (KL 0.0350, top-1 91.2%). Over 46% of PTB rows are rare/unseen in the WikiText-2 calibration slice.
- Worst token rows concentrate in high-KL rare/word-start tokens; see report `worst_ptb_rows_by_kl`.

**Activation distribution shift (normalized per-channel PTB / WikiText-2-train second-moment ratio):**
- qkv: median 1.005, p95 1.31, max 3.0, channels >2× 0.2%, cosine to calibration 0.9817.
- o: median 0.950, p95 1.97, **max 40.0**, channels >2× 4.8%, cosine 0.9503.
- gate/up: median 0.993, p95 1.34, max 3.3, >2× 0.3%, cosine 0.9628.
- **down: median 0.966, p95 2.01, max 172.7, channels >2× 5.1%, cosine 0.9365.**
Attention-output and down inputs show the largest activation-distribution shift (consistent with their larger PTB projection errors: +0.29 pp and +0.52 pp vs WikiText-2 validation). AWQ α selections in frozen v3 are 0.3 for 51 matrices and 0.4 for 29 (mean per projection: qkv 0.40, o 0.31, gate 0.32, up 0.30, down 0.36); top shifted channels and their frozen AWQ inv_scale values are listed in the report. Per-projection error deltas PTB − WikiText-2 validation: qkv +0.16, o +0.29, gate +0.46, up +0.59, down +0.52 pp.

**Diagnosis:** the WikiText-2 train calibration slice underrepresents PTB-like vocabulary (46% rare/unseen rows; word-start tokens dominate divergence) and activation tails, especially in o/down input channels (5% channels >2× activation with extreme outliers up to 40×/173×). The next section tests domain-diverse calibration on training data only.

## 2. Workstream A: domain-diverse calibration candidates

Calibration used training data only (`tests/w4a16_v4_calibrate.py`; slices in `data/calibration/v4/`):
- `v4-div2-w2ptb`: 4 WikiText-2 train windows (8,192 tokens) + 4 PTB train windows (8,192 tokens) = 16,384 tokens; 8 windows. Tail weights: WikiText-2 train 724/8,192, PTB train 914/8,192 (pooled threshold NLL 7.3111). AWQ α: 0.3×49, 0.4×31.
- `v4-div3-w2ptb-lit`: 3 WikiText-2 train windows (6,144 tokens) + 3 PTB train windows (6,144) + 2 Gutenberg training-book windows (4,096; Moby Dick + Sherlock Holmes, distinct from the Pride and Prejudice evaluation book) = 16,384 tokens. Tail weights: WikiText-2 503/6,144, PTB 663/6,144, Gutenberg 472/4,096. AWQ α: 0.3×51, 0.4×29.
- Both candidates reused the exact v3 algorithm (same AWQ grid, GPTQ block 128/damp 0.01/tail-weighted Hessian/scaled inverse/two-stage asymmetric group MSE); only calibration distribution changed. Artifacts verified per-layer SHA-256; held-out corpora were not read by the calibration script.

**Evaluation on untouched v4 corpora** (`tests/w4a16_v4_evaluate.py`; report [`docs/w4a16-v4-candidates-report.json`](w4a16-v4-candidates-report.json); PTB **test** was NOT evaluated here or used for selection):

| Candidate / corpus | Q8 PPL | W4 PPL | ΔPPL % | KL | Top-1 % | Top-5 set % | Tail KL | Hidden L15 % | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Control `combined-kl-g32`** | | | | | | | | | |
| WikiText-103 test | 13.8337 | 14.4271 | +4.29 | 0.04225 | 89.28 | 47.00 | 0.05411 | 15.16 | FAIL |
| PTB validation | 24.9094 | 25.8486 | +3.77 | 0.04765 | 87.66 | 45.54 | 0.05745 | 15.08 | FAIL |
| Gutenberg Pride and Prejudice | 18.0322 | 18.9307 | +4.98 | 0.12845 | 81.03 | 28.52 | 0.16428 | 22.54 | FAIL |
| **`v4-div2-w2ptb`** | | | | | | | | | |
| WikiText-103 test | 13.8337 | 14.5248 | +5.00 | 0.04416 | 89.28 | 46.10 | 0.05447 | 16.01 | FAIL |
| PTB validation | 24.9094 | 25.4616 | **+2.22** | **0.04138** | 88.13 | 45.94 | **0.04920** | 14.20 | FAIL (top-1 88.13 < 90; PPL/KL pass) |
| Gutenberg Pride and Prejudice | 18.0322 | 19.8393 | +10.02 | 0.14199 | 80.44 | 27.24 | 0.18398 | 23.08 | FAIL |
| **`v4-div3-w2ptb-lit`** | | | | | | | | | |
| WikiText-103 test | 13.8337 | 14.4614 | +4.54 | 0.04378 | 89.24 | 46.33 | 0.05601 | 15.26 | FAIL |
| PTB validation | 24.9094 | 25.6592 | +3.01 | **0.03994** | **88.87** | **48.51** | **0.04914** | **14.07** | FAIL (top-1 88.87 < 90; PPL/KL pass) |
| Gutenberg Pride and Prejudice | 18.0322 | 18.9771 | +5.24 | **0.11376** | **82.03** | **30.61** | **0.14301** | **21.48** | FAIL |

**Findings:** On the new untouched corpora, none of the three frozen candidates passes the lenient gate on any corpus (control also fails all three: top-1 89.28/87.66/81.03; Gutenberg has large KL 0.128 and top-1 81.03). Domain-diverse calibration shows mixed effects: `v4-div2-w2ptb` improves PTB validation PPL (+3.77→+2.22), KL (0.04765→0.04138), tail KL (0.05745→0.04920) and hidden L15 (15.08→14.20) but degrades Gutenberg (+4.98→+10.02 PPL, KL 0.128→0.142); `v4-div3-w2ptb-lit` improves PTB validation top-1 (87.66→88.87), KL (0.03994), tail KL (0.04914), hidden (14.07) and Gutenberg KL/top-1/tail KL/hidden (0.11376/82.03/0.14301/21.48 vs 0.12845/81.03/0.16428/22.54) with a small WikiText-103 PPL regression (+4.29→+4.54). Neither candidate satisfies the predeclared selection rule (lenient gate across all v4 corpora) and neither dominates the control; **control `combined-kl-g32` remains the reference, no v4 candidate is promoted, and no tuning against these new corpora or PTB test was performed.** Greedy sequence agreement (6×16) on new corpora/test prompts: control mean prefix 7.83/16, agreement 48.96%, 2/6 exact; `v4-div2` 6.33/16, 45.83%, 2/6; `v4-div3` 5.67/16, 41.67%, 1/6 (sequences are prompt-only, same fixed prompts as v3).

## 3. Workstreams B/C: AWQ runtime integration and full `.w4awq` model-path validation

Script `tests/w4a16_v4_model_path.py`; report [`docs/w4a16-v4-model-path-report.json`](w4a16-v4-model-path-report.json); log [`docs/w4a16-v4-model-path-output.txt`](w4a16-v4-model-path-output.txt). It loads the frozen v3 archive (`build/w4a16_v3_frozen/combined-kl-g32.w4awq`, 80 tensors, 608,745,072 B, SHA-256 `b6ce8861…`) through the `.w4awq` loader, uploads via the experimental format loader to the model path, and validates two W4 runtime paths on the three untouched v4 corpora:

- **`awq_kernel`:** unfused activations, projections call the separate experimental AWQ module/API `bloodplugs_dev_gemm_w4a16_awq_ex` (kernel IDs 14/15, module loaded from `src/w4a16_awq_blob.blood`).
- **`fused_ops`:** AWQ inverse scaling folded into `eval_rmsnorm_scale_kernel` (qkv), `eval_rmsnorm_dual_scale_kernel` (gate+up), `eval_store_head_scale_kernel` (o), `eval_silu_mul_scale_kernel` (down); projections call the unchanged production W4A16 API `bloodplugs_dev_gemm_w4a16_ex`.

**End-to-end numerical parity:** one 2,048-token window logits `awq_kernel` vs `fused_ops`: max abs diff **0.0**, non-equal entries **0 / 262,668,288** (bit-exact). Full-forward quality on all three v4 corpora is identical for both modes and reproduces the control numbers above (WikiText-103 test PPL 14.4271/KL 0.04225/top-1 89.28%; PTB validation 25.8486/0.04765/87.66%; Gutenberg 18.9307/0.12845/81.03%; gates FAIL on all, as for control). Greedy 6×16 in `awq_kernel` mode: mean prefix 7.83/16, agreement 48.96%, 2/6 exact.

**Full-forward decode/prefill throughput** (interleaved bursts; full W4 forward includes 16 layers + LM head + attention helper kernels + Python orchestration; high variance noted):

| Tokens M | `awq_kernel` ms (tok/s) | `fused_ops` ms (tok/s) | Variance (awq/fused) |
|---:|---:|---:|---:|
| 1 (decode) | 62.149 (16.09) | **60.341 (16.57)** | 7.1% / 8.5% |
| 8 (decode) | 76.519 (104.55) | 77.916 (102.68) | 8.4% / 7.6% |
| 128 (prefill) | 89.543 (1429.5) | **86.709 (1476.2)** | 5.2% / 5.7% |
| 512 (prefill) | 168.184 (3044.3) | **164.712 (3108.5)** | 13.4% / 5.6% |

`fused_ops` is ~3% faster at M=1/M=128 and ~2% faster at M=512 (M=8 within noise), consistent with eliminating 80 separate activation-scale launches; evaluator Python/launch overhead dominates absolute numbers (the GPU projection-kernel benchmark in v3 is the cleaner kernel-level comparison).

**Memory and setup overhead:** archive load+verify 0.52 s (0.27 s without hash verification), tensor conversion 0.29 s, model Q8 init 16.41 s, 80-tensor upload to device 0.156 s → total setup 17.38 s. GPU (RX 6700 XT, 12,868 MB total): used after model init 5,497 MB, after `.w4awq` upload 6,101 MB (upload adds 604 MB, matching the packed 4-bit + fp16 metadata + AWQ scale payload; no full-precision weight copy), peak polled during full forward 6,101 MB. System RAM: RSS 90 MB before init → 708 MB after archive load → 2,705 MB after device upload → peak working set 6,925 MB (GGUF reader/Q8 host buffers + archive + Python buffers; no host FP16 copy of W4 weights).

## 4. Verdict and next steps

- **Quality:** the frozen v3 candidate fails the lenient gate on all three new untouched v4 corpora (WikiText-103 test top-1 89.28%; PTB validation 87.66%; Gutenberg 81.03%/KL 0.128). Domain-diverse calibration (`v4-div2-w2ptb`, `v4-div3-w2ptb-lit`) gives mixed local improvements (PTB validation PPL/KL/top-1/tail and Gutenberg KL/top-1/tail/hidden with div3) but no candidate passes lenient on all v4 corpora and none dominates control; no v4 candidate is promoted. **No candidate meets the cross-domain quality gate; production promotion remains blocked and gates are not relaxed.**
- **Runtime/model path:** the `.w4awq` archive/loader/module/API path is validated end-to-end: bit-exact parity between `awq_kernel` and `fused_ops`, full-forward PPL/KL/top-k/tail/layerwise/greedy metrics matching the control on three corpora, complete model-path memory/setup measurements, and decode/prefill throughput. Adjacent-op fusion (`fused_ops`) remains the preferred direction and is slightly faster end-to-end; the standalone AWQ module/API is retained for generic callers and disabled by default. The experimental plugin is not yet a production-capable inference path because the quality gate is not met across domains.
- **Next quality work:** longer/more representative training-only calibration (the 16k-token slice is very small: 46% of PTB rows are unseen/rare), domain-aware gradient/Hessian weighting, outlier-channel protection in o/down, and vocabulary-robust tail calibration; evaluate on additional untouched domains before promotion. No W4A8/W4A4; no production INT4 c8 blob/W4A16 blob/selector changes; no full-precision runtime copies.
