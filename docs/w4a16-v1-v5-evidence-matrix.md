# W4A16 v1–v5 Evidence Matrix (Workstream D)

**Status:** Consolidated evidence audit for the W4A16 post-v5 error-propagation diagnostic phase.  
**Method:** Read-only analysis of existing v1–v5 reports, logs, manifests, documentation and data-provenance files in this repository. No model evaluation was launched, no GPU code was run, no inference/quantisation code or existing file was modified.  
**Decision context:** Frozen v3 `combined-kl-g32` remains the W4A16 research reference; production promotion is blocked; production INT4 c8 blob, production W4A16 blob and production W4A16 selector remain unchanged; no new AWQ-alpha/clipping sweep, no O/Down-only recalibration, no W4A8/W4A4, no production changes and no automatic promotion are in scope (`W4A16-NEXT-STEPS-PARALLEL-PLAN.md` §11).

**Evidence conventions used in this document**

- **Measured** = numeric result recorded in a cited v1–v5 report, log, manifest or data-provenance file.
- **Derived** = arithmetic on cited numbers; the source numbers and arithmetic are stated and labelled.
- **Interpretation** = an explanation, attribution or recommendation offered by the prior docs or by this audit; it is not treated as causal proof.
- **KL direction:** all reported KL values are `KL(Q8_ref || W4A16)` unless explicitly stated otherwise (`docs/W4A16-QUANT-OPT-V2.md` §2; `docs/w4a16-quant-opt-v2-report.json` `quality.tail_and_logit.definition`; `docs/w4a16-v3-independent-validation-report.json` `corpora.*.quality.tail_and_logit.definition`).
- **Quality gates (as recorded in reports):** lenient = ΔPPL ≤10%, mean KL ≤0.05, top-1 ≥90%; strict = ΔPPL ≤5%, mean KL ≤0.05, top-1 ≥95%. Lenient is not automatic production approval (`docs/W4A16-QUANT-OPT-V2.md` §3; `docs/w4a16-quant-opt-v2-report.json` `configs.*.gate`). The v3 and v5 narratives additionally cite tail KL >0.05 as a lenient-failure condition for PTB, while the JSON gate booleans are the recorded gate outputs (`docs/W4A16-QUANT-OPT-V3.md` §2; `docs/W4A16-QUANT-OPT-V5.md` §4–5; `docs/w4a16-v3-independent-validation-report.json` `corpora.*.gate`).

---

## 1. Model, evaluation protocol and corpus provenance

### 1.1 Model and evaluation stack

| Item | Recorded value | Source |
|---|---|---|
| Model | Llama-3.2-1B-Instruct Q8_0 GGUF, `D:\Llama-3.2-1B-Instruct-Q8_0.gguf` | `docs/W4A16-MODEL-QUALITY.md` §1; `docs/w4a16-quality-native-report.json` |
| Model SHA-256 / size | `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3` / 1,321,083,008 B | `docs/w4a16-v3-frozen-candidate.json` `model`; `docs/W4A16-TRANSFORMER-VALIDATION.md` §2 |
| Architecture | 16 layers, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, vocab 128,256 | `docs/W4A16-MODEL-QUALITY.md` §1 |
| Projection shapes | QKV 3072×2048; O 2048×2048; Gate 8192×2048; Up 8192×2048; Down 2048×8192 | `docs/W4A16-TRANSFORMER-VALIDATION.md` §2 |
| Projection parameter count | 973,078,528 parameters across 16 layers × 5 projections | `docs/W4A16-QUANT-OPT.md` §3; `docs/w4a16-quant-opt-v2-report.json` `configs[0].storage.projection_params` |
| Tokenizer | Llama-3.2 via llama.cpp `llama-tokenize` 1.2.0-dev build 13599; BOS included once | `docs/W4A16-MODEL-QUALITY.md` §1; `docs/W4A16-QUANT-OPT-V3.md` §2 |
| Reference (`Q8_ref`) | Q8_0 GGUF weights dequantised to FP16; all 16 layers' projections run via `bloodplugs_dev_gemm_f16`; embeddings / LM head / norms kept Q8_0-dequantised FP16 | `docs/W4A16-MODEL-QUALITY.md` §1; `docs/w4a16-quality-native-report.json` `variants` |
| W4A16 candidate path | All 16 layers' QKV / O / Gate / Up / Down projections quantised with the candidate format and run through the existing W4A16 device API (evaluator-only; production code untouched) | `docs/W4A16-QUANT-OPT.md` §1; `docs/W4A16-QUANT-OPT-V2.md` §1 |
| Evaluator | Native HIP/Blood evaluator, no PyTorch/torch; helper kernels in `kernels/w4a16_eval_ops.hip` | `docs/W4A16-QUANT-OPT.md` §1; `docs/W4A16-QUANT-OPT-V2.md` §1; `docs/w4a16-v3-independent-validation-report.json` `method` |
| Held-out evaluation protocol | First 32,768 tokens = 16 non-overlapping 2048-token windows; each predicts positions 1..2047 = **32,752 predicted tokens** per corpus | `docs/W4A16-MODEL-QUALITY.md` §1; `docs/w4a16-v3-independent-validation-report.json` `evaluation`; `docs/W4A16-QUANT-OPT-V4.md` §2; `docs/W4A16-QUANT-OPT-V5.md` §4 |
| Layer-wise / per-projection protocol | Measured on **window 0** (2,048 tokens); hidden-state error at each layer output; projection output error evaluated on the same Q8 layer input and averaged over 16 layers | `docs/w4a16-v3-independent-validation-report.json` `corpora.*.quality.layerwise.window = 0`; `docs/w4a16-v4-candidates-report.json`; `docs/w4a16-v5-experiment-report.json`; `docs/w4a16-quality-native-report.json` `layerwise`; `docs/W4A16-MODEL-QUALITY.md` §3 |
| Q8_ref external cross-check | Under llama.cpp v1 protocol (per-window BOS replacement; last 1023 of each 2048 predictions scored): harness final PPL 11.4772 vs llama.cpp native Q8_0 11.4751 = 0.018% relative difference; max cumulative chunk diff 0.068% | `docs/W4A16-MODEL-QUALITY.md` §2; `docs/w4a16-quality-native-report.json` `external_reference_check` |
| Tail-set definition | Evaluated rows whose Q8_ref NLL is ≥ the 90th percentile of Q8_ref NLL over the same evaluated windows (3,276 rows, 10.00% on 32,752-token held-out evaluations) | `docs/W4A16-QUANT-OPT-V2.md` §4.2; `docs/w4a16-quant-opt-v2-report.json` `configs[0].quality.tail_and_logit`; `docs/w4a16-v3-independent-validation-report.json` `corpora.*.quality.tail_and_logit` |
| Provenance per phase | GPU: AMD Radeon RX 6700 XT gfx1031; ROCm 10, AMD clang 24.0.0git; git commits: v1 `bdc30e3`, v2 `43f2cb5`, v3 freeze/validation `708cd21` (manifest provenance), v4 model-path `b719cf9`, v5 `91af20e` | `docs/w4a16-quant-opt-v1-report.json` `provenance`; `docs/w4a16-quant-opt-v2-report.json` `provenance`; `docs/w4a16-v3-frozen-candidate.json` `provenance`; `docs/w4a16-v4-model-path-report.json` `provenance`; `docs/w4a16-v5-experiment-report.json` `provenance` |

*Protocol note:* Different corpora have different Q8_ref PPL values (for example 12.7604 on WikiText-2 test, 10.6698 on WikiText-2 validation, 22.9713 on PTB test, 13.8337 on WikiText-103 test, 24.9094 on PTB validation, 18.0322 on Gutenberg Pride and Prejudice); ΔPPL, KL and top-1 are only compared within the same corpus/protocol (`docs/w4a16-v3-independent-validation-report.json`; `docs/w4a16-v4-candidates-report.json`).

### 1.2 Corpora and calibration slices

**Calibration data**

| ID / use | Source and split | Size / slice | SHA-256 | First used / role | Source |
|---|---|---|---|---|---|
| C0 – WikiText-2 train calibration slice | WikiText-2 **train** raw text | 10,797,148 B text; 2,470,962 total tokens; slice first 16,384 tokens = 8×2048 windows | text `9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f`; full IDs `953b3191445fa64d92592cce369249482260800116c4d89afe1b9ea850104a16`; slice IDs `9b6da6c4ee09af5be7066aa1b92f916b6aaca0e7204c6d367e7580f5292b875a` | v1/v2/v3 calibration only (scales, zero points, clipping, activation moments, Hessians, AWQ scales, tail weights, GPTQ reconstruction); also v2 calibration-split diagnostic | `docs/W4A16-QUANT-OPT.md` §1; `docs/w4a16-quant-opt-v1-report.json` `calibration`; `docs/w4a16-v3-frozen-candidate.json` `calibration`; `data/wikitext-2-train/README.md` |
| C1 – PTB train slice | Penn Treebank **train** raw text, `ptb.train.txt` | 5,101,618 B text; 1,103,139 tokens; slice first 8,192 tokens = 4×2048 windows | text `fcea919f6cf83f35d4d00c6cbf08040d13d4155226340912e2fef9c9c4102cbf`; slice IDs `56cfbe5792d5dce91a13180527da3bd02daa712789f28786850eaf24b9ccf615` | v4 calibration (`v4-div2-w2ptb`, `v4-div3-w2ptb-lit`) and v5 calibration only; training split only | `data/calibration/v4/README.md`; `docs/w4a16-v5-experiment-report.json` `calibration.sources`; `docs/w4a16-v4-v4-div2-w2ptb.json` `calibration.sources` |
| C2 – Gutenberg training-books slice | Project Gutenberg Moby Dick (`2701-0.txt`) + Adventures of Sherlock Holmes (`1661-0.txt`), header/footer stripped and joined | 1,822,285 B text; 449,035 tokens; slice first 4,096 tokens = 2×2048 windows | Moby `f12eb530…`; Sherlock `b9c105a5…`; joined text `d7952775fd88e77767afbfc13819b6f3086cd17cda07d2c7e71152456baf6662`; slice IDs `6fb294a70c403a9bd13f5de957eb07fd181c32c2897b9b0b9be3f0f20f6a4470` | v4 calibration (`v4-div3-w2ptb-lit`) only; distinct training books from the Pride and Prejudice evaluation book | `data/calibration/v4/README.md`; `docs/w4a16-v4-v4-div3-w2ptb-lit.json` `calibration.sources` |

**Calibration mixtures**

| Mixture | Composition | Tail-weighting facts | Source |
|---|---|---|---|
| v3 frozen calibration | WikiText-2 train slice: 8×2048 = 16,384 tokens | Tail 1,638/16,376 scored tokens (10.00%), threshold NLL 6.8861, weight 3.0, normalized mean 1 | `docs/w4a16-v3-frozen-candidate.json` `calibration.token_tail_weighting`; `docs/w4a16-v3-freeze-output.txt` |
| `v4-div2-w2ptb` | 4 WikiText-2 train windows + 4 PTB train windows = 16,384 tokens (8 windows) | Tail: WikiText-2 724/8,192, PTB 914/8,192; pooled threshold NLL 7.3111 | `docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-calibrate-output.txt` |
| `v4-div3-w2ptb-lit` | 3 WikiText-2 train + 3 PTB train + 2 Gutenberg training-book windows = 16,384 tokens (8 windows) | Tail: WikiText-2 503/6,144; PTB 663/6,144; Gutenberg 472/4,096; threshold NLL 7.3912 | `docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-calibrate-output.txt` |
| v5 mixed calibration slice | 4 WikiText-2 train windows (8,192 tokens) + 4 PTB train windows (8,192 tokens) = 16,384 tokens (8 windows) | Combined slice IDs `afe39dbe…`; tail 1,638/16,376 (10.00%), threshold NLL 7.311127, weight 3.0, normalized mean 1 | `docs/w4a16-v5-experiment-report.json` `calibration`; `docs/W4A16-QUANT-OPT-V5.md` §1 |

**Evaluation corpora**

| ID | Corpus / split | Size / tokens | Evaluation slice | SHA-256 (text; slice IDs) | Use / blindness status | Source |
|---|---|---|---|---|---|---|
| E0 | WikiText-2 **test** | 1,256,449 B; 299,668 tokens | 16×2048 windows; 32,752 predicted tokens | text `d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0`; full IDs `960b76a638223a61aefa4d7fa72ea275c33e86e8c8a8c482345a3487e7830fc8`; slice IDs (v3 report) `9eafc2509c56567a5fc2f39aad9b018a6d83bcf02f80ec98995228765317bab3` | Held-out for v1/v2; v3 reproducibility check only; never used for calibration | `docs/W4A16-MODEL-QUALITY.md` §1; `data/wikitext-2/README.md`; `docs/w4a16-v3-independent-validation-report.json` `corpora.wikitext2-test.corpus` |
| E1 | WikiText-2 **validation** | 1,121,681 B; 262,067 tokens | 32,768 tokens; 32,752 predicted | text `f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8`; slice IDs `569555f632c8b41486614e2bddba0367445febc950c6bf076f6af62152d37f05` | Added in v3 as independent held-out corpus 1; never used for calibration or v1/v2 selection | `data/validation/README.md`; `docs/w4a16-v3-independent-validation-report.json` `corpora.wikitext2-valid.corpus` |
| E2 | Penn Treebank **test** | 449,945 B; 98,830 tokens | 32,768 tokens; 32,752 predicted | text `dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0`; slice IDs `81464a12245645faf432f22867e0d9811f0d2f5bf2f42fdc450e96f38c2fcf47` | Added in v3 as independent held-out corpus 2; v3 held-out evaluation; v4 workstream-A diagnostic only (not used for v4 candidate selection or tuning); not evaluated in v4 candidates or v5 validation | `data/validation/README.md`; `docs/w4a16-v3-independent-validation-report.json`; `docs/W4A16-QUANT-OPT-V4.md` §1–2; `docs/W4A16-QUANT-OPT-V5.md` §5 |
| E3 | WikiText-103 **test** | parquet 732,610 B (SHA-256 `5f1bea06…`), extracted text 1,290,547 B; 288,937 tokens | 32,768 tokens; 32,752 predicted | text `4f3e427e4aff23acff917a8a51aeae21bf12832256e26914c8fc250dcef4103c`; slice IDs `ee59128a1859dc623b7908273e167315f6f12685c9c3318ba1ed7d188bcf592f` | Untouched v4 evaluation corpus; reused for v5 E2 validation. **Held out from v5 fitting but already evaluated in v4; not globally unseen or blind for the programme** | `data/v4-validation/README.md`; `data/v4-validation/provenance.json`; `docs/W4A16-QUANT-OPT-V5.md` §5–6; `docs/w4a16-v5-experiment-report.json` `post_run_review.validation_corpora_qualification` |
| E4 | PTB **validation** | 399,782 B; 87,133 tokens | 32,768 tokens; 32,752 predicted | text `c9fe6985fe0d4ccb578183407d7668fc6066c20700cb4cf87d8ff1cc34df1bf2`; slice IDs `0c827518456f60dea4772245f9ee05319a6836c79894f6e332a8cea14ea2ee1f` | Untouched v4 evaluation corpus; reused for v5 E2 validation; same not-globally-unseen qualification | `data/v4-validation/README.md`; `data/v4-validation/provenance.json`; `docs/W4A16-QUANT-OPT-V5.md` §5–6 |
| E5 | Gutenberg *Pride and Prejudice* | 752,485 B; 173,033 tokens | 32,768 tokens; 32,752 predicted | text `67e9d40149510250a4acf3c43fc6ef0f68d11677924e349bdda18f5456ce9c05`; slice IDs `20d747b77929ecf23c41093b0862c21a52684355a5424af1179ac6352496599a` | Untouched v4 evaluation corpus; reused for v5 E2 validation; same not-globally-unseen qualification | `data/v4-validation/README.md`; `data/v4-validation/provenance.json`; `docs/W4A16-QUANT-OPT-V5.md` §5–6 |

*Blindness note (measured/recorded):* v5's own report records that E3–E5 “were held out from v5 fitting but were already evaluated in v4, so they are not globally unseen or blind for the overall programme” and recommends a genuinely new blind evaluation corpus in future (`docs/w4a16-v5-experiment-report.json` `post_run_review`; `docs/W4A16-QUANT-OPT-V5.md` §6). In the proposed diagnostic plan, D1 is for layer attribution and hypothesis selection and loses blind-confirmation status once inspected; D2 is sealed and unevaluated (`W4A16-NEXT-STEPS-PARALLEL-PLAN.md` §3 Workstream B, §6, §10).

---

## 2. Consolidated quality metrics, v1–v5

### 2.1 Held-out evaluation master table

All rows below are the same held-out protocol: 16×2048 windows, 32,752 predicted tokens, `KL(Q8 || W4)`, hidden L15 from window 0. `N/R` = not recorded in that phase's report (v1 reports predate the tail/logit diagnostic block introduced in v2). Gate label is lenient / strict as recorded in the cited report.

| Phase / config | Corpus | Q8 PPL | W4 PPL | ΔPPL % | KL mean | Top-1 % | Top-5 set % | Tail KL | Tail top-1 % | Hidden L15 % | Gate lenient / strict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pre-v1 baseline `sym-g32-absmax` (reference) | E0 WT2-test | 12.7604 | 14.8393 | +16.29 | 0.13919 | 81.38 | 24.37 | N/R | N/R | 32.73 | not passed |
| v1 `sym-g32-absmax` (control) | E0 WT2-test | 12.7604 | 14.8393 | +16.29 | 0.13919 | 81.38 | 24.37 | N/R | N/R | 32.73 | FAIL / FAIL |
| v1 `asym-g32-absmax` | E0 WT2-test | 12.7604 | 14.1837 | +11.15 | 0.09758 | 84.08 | 31.74 | N/R | N/R | 26.58 | FAIL / FAIL |
| v1 `sym-g64-absmax` | E0 WT2-test | 12.7604 | 15.4620 | +21.17 | 0.17805 | 79.27 | 20.41 | N/R | N/R | 34.45 | FAIL / FAIL |
| v1 `sym-g128-absmax` | E0 WT2-test | 12.7604 | 16.1846 | +26.84 | 0.23205 | 76.86 | 16.23 | N/R | N/R | 38.86 | FAIL / FAIL |
| v1 `asym-g64-absmax` | E0 WT2-test | 12.7604 | 14.6402 | +14.73 | 0.12634 | 82.12 | 26.60 | N/R | N/R | 29.87 | FAIL / FAIL |
| v1 `asym-g128-absmax` | E0 WT2-test | 12.7604 | 15.7555 | +23.47 | 0.18865 | 78.63 | 20.42 | N/R | N/R | 36.16 | FAIL / FAIL |
| v1 `sym-g32-rowalpha` | E0 WT2-test | 12.7604 | 15.6049 | +22.29 | 0.17461 | 79.26 | 21.00 | N/R | N/R | 30.48 | FAIL / FAIL |
| v1 `sym-g32-actrowalpha` | E0 WT2-test | 12.7604 | 14.4418 | +13.18 | 0.11285 | 82.94 | 28.55 | N/R | N/R | 26.42 | FAIL / FAIL |
| v1 `sym-g32-gmse` | E0 WT2-test | 12.7604 | 15.2749 | +19.71 | 0.14602 | 80.97 | 23.48 | N/R | N/R | 28.54 | FAIL / FAIL |
| v1 `sym-g32-actgmse` | E0 WT2-test | 12.7604 | 15.2737 | +19.70 | 0.12905 | 81.82 | 26.25 | N/R | N/R | 25.13 | FAIL / FAIL |
| v1 `asym-g32-gmse` | E0 WT2-test | 12.7604 | 14.1837 | +11.15 | 0.09474 | 84.14 | 31.89 | N/R | N/R | 25.80 | FAIL / FAIL |
| v1 `asym-g32-actgmse` | E0 WT2-test | 12.7604 | 14.0305 | +9.95 | 0.08481 | 84.71 | 34.01 | N/R | N/R | 24.84 | FAIL / FAIL |
| v1 `asym-g64-actgmse` | E0 WT2-test | 12.7604 | 14.2959 | +12.03 | 0.11353 | 83.00 | 28.25 | N/R | N/R | 27.68 | FAIL / FAIL |
| v1 `asym-g128-actgmse` | E0 WT2-test | 12.7604 | 15.0633 | +18.05 | 0.14912 | 80.83 | 24.55 | N/R | N/R | 31.40 | FAIL / FAIL |
| v2 `v1-asym-g32-actgmse` (control) | E0 WT2-test | 12.7604 | 14.0305 | +9.95 | 0.08482 | 84.71 | 33.99 | 0.11181 | 78.85 | 24.84 | FAIL / FAIL |
| v2 `gptq-g32` | E0 WT2-test | 12.7604 | 14.1634 | +11.00 | 0.09467 | 84.01 | 31.71 | 0.12656 | 77.17 | 22.87 | FAIL / FAIL |
| v2 `awq-g32` | E0 WT2-test | 12.7604 | 13.4515 | +5.42 | 0.04636 | 88.67 | 44.63 | 0.06031 | 83.79 | 16.52 | FAIL / FAIL |
| v2 `gptq-awq-g32` | E0 WT2-test | 12.7604 | 13.1839 | +3.32 | 0.03712 | 89.84 | 48.84 | 0.05115 | 85.32 | 14.91 | FAIL / FAIL |
| v2 `gptq-kl-g32` | E0 WT2-test | 12.7604 | 14.2374 | +11.58 | 0.08524 | 85.08 | 35.45 | 0.10934 | 79.21 | 22.10 | FAIL / FAIL |
| v2 `combined-kl-g32` | E0 WT2-test | 12.7604 | 13.1270 | +2.87 | 0.03420 | 90.34 | 50.98 | 0.04593 | 86.05 | 13.89 | PASS / FAIL |
| v3 frozen `combined-kl-g32` (reproducibility) | E0 WT2-test | 12.7604 | 13.1270 | +2.87 | 0.03420 | 90.34 | 50.98 | 0.04593 | 86.05 | 13.89 | PASS / FAIL |
| v3 frozen `combined-kl-g32` (independent 1) | E1 WT2-valid | 10.6698 | 10.9623 | +2.74 | 0.03184 | 90.99 | 53.03 | 0.04459 | 86.75 | 14.21 | PASS / FAIL |
| v3 frozen `combined-kl-g32` (independent 2) | E2 PTB-test | 22.9713 | 23.7813 | +3.53 | 0.04901 | 87.96 | 45.41 | 0.06073 | 84.68 | 16.62 | FAIL / FAIL |
| v4 control `combined-kl-g32` | E3 WT103-test | 13.8337 | 14.4271 | +4.29 | 0.04225 | 89.28 | 47.00 | 0.05411 | 84.46 | 15.16 | FAIL / FAIL |
| v4 control `combined-kl-g32` | E4 PTB-valid | 24.9094 | 25.8486 | +3.77 | 0.04765 | 87.66 | 45.54 | 0.05745 | 83.70 | 15.08 | FAIL / FAIL |
| v4 control `combined-kl-g32` | E5 Gutenberg P&P | 18.0322 | 18.9307 | +4.98 | 0.12845 | 81.03 | 28.52 | 0.16428 | 73.57 | 22.54 | FAIL / FAIL |
| v4 `v4-div2-w2ptb` | E3 WT103-test | 13.8337 | 14.5248 | +5.00 | 0.04416 | 89.28 | 46.10 | 0.05447 | 85.44 | 16.01 | FAIL / FAIL |
| v4 `v4-div2-w2ptb` | E4 PTB-valid | 24.9094 | 25.4616 | +2.22 | 0.04138 | 88.13 | 45.94 | 0.04920 | 84.49 | 14.20 | FAIL / FAIL |
| v4 `v4-div2-w2ptb` | E5 Gutenberg P&P | 18.0322 | 19.8393 | +10.02 | 0.14199 | 80.44 | 27.24 | 0.18398 | 72.80 | 23.08 | FAIL / FAIL |
| v4 `v4-div3-w2ptb-lit` | E3 WT103-test | 13.8337 | 14.4614 | +4.54 | 0.04378 | 89.24 | 46.33 | 0.05601 | 84.98 | 15.26 | FAIL / FAIL |
| v4 `v4-div3-w2ptb-lit` | E4 PTB-valid | 24.9094 | 25.6592 | +3.01 | 0.03994 | 88.87 | 48.51 | 0.04914 | 85.38 | 14.07 | FAIL / FAIL |
| v4 `v4-div3-w2ptb-lit` | E5 Gutenberg P&P | 18.0322 | 18.9771 | +5.24 | 0.11376 | 82.03 | 30.61 | 0.14301 | 75.49 | 21.48 | FAIL / FAIL |
| v5 `E2` adaptive clipping (v4 corpus reused) | E3 WT103-test | 13.8337 | 14.3100 | +3.44 | 0.04251 | 89.15 | 46.99 | 0.05340 | 84.28 | 15.27 | FAIL / FAIL |
| v5 `E2` adaptive clipping (v4 corpus reused) | E4 PTB-valid | 24.9094 | 25.9228 | +4.07 | 0.04316 | 88.35 | 46.22 | 0.05311 | 84.74 | 14.38 | FAIL / FAIL |
| v5 `E2` adaptive clipping (v4 corpus reused) | E5 Gutenberg P&P | 18.0322 | 19.1276 | +6.07 | 0.12919 | 81.07 | 28.44 | 0.16581 | 73.99 | 22.80 | FAIL / FAIL |

**Sources for table 2.1**

- pre-v1 baseline: `docs/W4A16-MODEL-QUALITY.md` §2–3; `docs/w4a16-quality-native-report.json` `perplexity_and_distribution`, `layerwise`.
- v1: `docs/W4A16-QUANT-OPT.md` §4 (table and gate definitions); `docs/w4a16-quant-opt-v1-report.json` `configs[*].quality`, `layerwise`.
- v2: `docs/W4A16-QUANT-OPT-V2.md` §4.1–4.3; `docs/w4a16-quant-opt-v2-report.json` `configs[*].quality.perplexity_and_distribution`, `tail_and_logit`, `layerwise`; `docs/w4a16-quant-opt-v2-output.txt`.
- v3: `docs/W4A16-QUANT-OPT-V3.md` §2; `docs/w4a16-v3-independent-validation-report.json` `corpora.*.quality`, `corpora.*.gate`; `docs/w4a16-v3-independent-validation-output.txt`.
- v4: `docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-candidates-report.json` `summary.per_candidate`; `docs/w4a16-v4-candidates-output.txt`.
- v5 E2 validation: `docs/W4A16-QUANT-OPT-V5.md` §5; `docs/w4a16-v5-experiment-report.json` `decision.independent_validation`; `docs/w4a16-v5-experiment-output.txt`.

### 2.2 Phase progression summary (measured)

| Phase | Best candidate by lenient-gate proximity | Held-out outcome | Key recorded finding | Source |
|---|---|---|---|---|
| v1 | `asym-g32-actgmse` | WT2-test: +9.95% PPL, KL 0.08481, top-1 84.71%; FAIL lenient (KL >0.05, top-1 <90%); all 14 configs FAIL both gates | Asymmetric mode 0 G32 gave the largest v1 gain; group size G32 > G64 > G128 | `docs/W4A16-QUANT-OPT.md` §4–5; `docs/w4a16-quant-opt-v1-report.json` |
| v2 | `combined-kl-g32` | WT2-test: +2.87% PPL, KL 0.03420, top-1 90.34%; PASS lenient, FAIL strict (top-1 <95%); other 5 FAIL both | AWQ the largest single gain; GPTQ+AWQ synergy; KL/tail-aware objective adds consistent tail/KL gain | `docs/W4A16-QUANT-OPT-V2.md` §4–5; `docs/w4a16-quant-opt-v2-report.json` |
| v3 | frozen `combined-kl-g32` | WT2-test PASS lenient; WT2-valid PASS lenient (+2.74%, KL 0.03184, top-1 90.99%); PTB-test FAIL lenient (+3.53%, KL 0.04901, top-1 87.96%, tail KL 0.06073); strict FAIL all three | Independent confirmation partial; frozen artifact reproduces v2 WT2-test exactly (PPL 13.126953, KL 0.034204, rel diff 0.0) | `docs/W4A16-QUANT-OPT-V3.md` §2, §5; `docs/w4a16-v3-independent-validation-report.json` |
| v4 | control `combined-kl-g32` / `v4-div2-w2ptb` / `v4-div3-w2ptb-lit` | All three candidates FAIL lenient on all three new corpora (E3–E5); no candidate passes lenient on any v4 corpus | Domain-diverse calibration has mixed effects: div2 improves PTB-valid but worsens Gutenberg PPL to +10.02%; div3 improves PTB-valid/Gutenberg KL/top-1 but not enough | `docs/W4A16-QUANT-OPT-V4.md` §2, §4; `docs/w4a16-v4-candidates-report.json` `summary` |
| v5 | `E2` adaptive clipping (sole screening pass) | Calibration-slice gains: O output error −7.59%, Down −15.31% (equal-weight average −11.45%); validation on E3–E5 FAIL lenient and strict on all three | Calibration-only gains do not clear cross-domain gates; E4 strongest Down output error (−16.59%) but kernel latency ratio 1.466× and full-decode 1.156×; v5 cycle closed, frozen v3 retained | `docs/W4A16-QUANT-OPT-V5.md` §4–6; `docs/w4a16-v5-experiment-report.json` `experiments`, `decision`, `post_run_review` |

### 2.3 v1 experiment matrix details (storage, weight RMS, per-config)

The v1 report records 14 configurations on E0 WT2-test. All share Q8_ref PPL 12.7604 / NLL 2.5463. Storage and weight reconstruction (from `docs/W4A16-QUANT-OPT.md` §3–4 and `docs/w4a16-quant-opt-v1-report.json` `configs`):

| Config | Mode | G | Calibration rule | Logical bpw | Weight RMS % | Metadata MB (logical / kernel-expanded) | Decode M=1 ms (layer-0 gate 8192×2048) | Decode M=8 ms | Prefill M=128 ms | Prefill M=512 ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `sym-g32-absmax` | 1 | 32 | absmax | 4.500 | 9.98 | 60.82 / 60.82 | 0.0640 | 0.1495 | 0.3410 | 1.2419 |
| `asym-g32-absmax` | 0 | 32 | absmax | 5.000 | 8.21 | 121.63 / 121.63 | 0.0909 | 0.1819 | 0.3351 | 1.2370 |
| `sym-g64-absmax` | 1 | 64 | absmax | 4.250 | 11.18 | 30.41 / 60.82 | 0.0620 | 0.1461 | 0.3364 | 1.2397 |
| `sym-g128-absmax` | 1 | 128 | absmax | 4.125 | 12.34 | 15.20 / 60.82 | 0.0611 | 0.1448 | 0.3362 | 1.2417 |
| `asym-g64-absmax` | 0 | 64 | absmax | 4.500 | 9.33 | 60.82 / 121.63 | 0.0916 | 0.1825 | 0.3379 | 1.2458 |
| `asym-g128-absmax` | 0 | 128 | absmax | 4.250 | 10.42 | 30.41 / 121.63 | 0.1110 | 0.2172 | 0.3581 | 1.2659 |
| `sym-g32-rowalpha` | 1 | 32 | row alpha (weight MSE) | 4.500 | 9.56 | 60.82 / 60.82 | 0.0652 | 0.1487 | 0.3394 | 1.2421 |
| `sym-g32-actrowalpha` | 1 | 32 | row alpha (activation-weighted) | 4.500 | 9.68 | 60.82 / 60.82 | 0.0643 | 0.1500 | 0.3392 | 1.2439 |
| `sym-g32-gmse` | 1 | 32 | group MSE (weight) | 4.500 | 8.95 | 60.82 / 60.82 | 0.0644 | 0.1497 | 0.3462 | 1.2441 |
| `sym-g32-actgmse` | 1 | 32 | group MSE (activation) | 4.500 | 9.30 | 60.82 / 60.82 | 0.0648 | 0.1462 | 0.3372 | 1.2414 |
| `asym-g32-gmse` | 0 | 32 | group MSE (weight) | 5.000 | 7.97 | 121.63 / 121.63 | 0.0951 | 0.1837 | 0.3436 | 1.2523 |
| `asym-g32-actgmse` | 0 | 32 | group MSE (activation) | 5.000 | 8.12 | 121.63 / 121.63 | 0.0936 | 0.1908 | 0.3540 | 1.2510 |
| `asym-g64-actgmse` | 0 | 64 | group MSE (activation) | 4.500 | 9.19 | 60.82 / 121.63 | 0.0957 | 0.1862 | 0.3420 | 1.2514 |
| `asym-g128-actgmse` | 0 | 128 | group MSE (activation) | 4.250 | 10.11 | 30.41 / 121.63 | 0.1144 | 0.2131 | 0.3632 | 1.2679 |

*Measured pass-through:* The v1 control `sym-g32-absmax` reproduces the pre-v1 quality report exactly (PPL 14.8393, KL 0.13919, top-1 81.38%, hidden L15 32.73%); Q8_ref 12.7604 (`docs/W4A16-QUANT-OPT.md` §4).

### 2.4 v2 tail, logit and calibration-split diagnostics

**Held-out E0 WT2-test tail/logit metrics** (tail set = 3,276 rows, 10.00%; threshold Q8 NLL 6.63578; Q8 tail mean NLL 8.7010; source `docs/W4A16-QUANT-OPT-V2.md` §4.2 and `docs/w4a16-quant-opt-v2-report.json` `configs[*].quality.tail_and_logit`):

| Config | Tail KL | Tail top-1 % | Tail top-5 set % | Tail logit top-5 | Overall logit top-5 | Overall mean abs logit | Overall mean max-abs logit |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1-asym-g32-actgmse` | 0.11181 | 78.85 | 28.66 | 0.4962 | 0.5366 | 0.4357 | 2.5617 |
| `gptq-g32` | 0.12656 | 77.17 | 27.41 | 0.5394 | 0.5727 | 0.4523 | 2.6121 |
| `awq-g32` | 0.06031 | 83.79 | 38.80 | 0.3899 | 0.4455 | 0.3218 | 1.9394 |
| `gptq-awq-g32` | 0.05115 | 85.32 | 42.86 | 0.3468 | 0.3723 | 0.2941 | 1.7660 |
| `gptq-kl-g32` | 0.10934 | 79.21 | 30.62 | 0.4860 | 0.5250 | 0.4180 | 2.4610 |
| `combined-kl-g32` | 0.04593 | 86.05 | 44.26 | 0.3481 | 0.3741 | 0.2806 | 1.6851 |

*Read-out identities (measured):* For `combined-kl-g32`, tail metrics are worse than overall: tail KL 0.04593 vs overall KL 0.03420; tail top-1 86.05% vs overall 90.34%; tail top-5 set 44.26% vs overall 50.98%. Tail mean NLL is slightly below Q8 (8.671 vs 8.701) while overall PPL is higher (13.1270 vs 12.7604), showing aggregate PPL and tail KL capture different failure modes (`docs/W4A16-QUANT-OPT-V2.md` §5.2; `docs/w4a16-v3-independent-validation-report.json` `corpora.wikitext2-test.quality.tail_and_logit`).

**Calibration-split diagnostic (WikiText-2 train slice, 8×2048 windows, 16,376 predicted tokens; Q8 PPL 14.6406; not a held-out gate; source `docs/W4A16-QUANT-OPT-V2.md` §4.2 and `docs/w4a16-quant-opt-v2-report.json` `configs[*].calibration_split`, `calibration_split_tail_and_logit`):**

| Config | Cal W4 PPL | Cal ΔPPL % | Cal KL | Cal top-1 % | Cal tail KL | Cal tail top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| `v1-asym-g32-actgmse` | 16.0787 | +9.82 | 0.08552 | 85.03 | 0.11313 | 79.24 |
| `gptq-g32` | 16.2857 | +11.24 | 0.08680 | 84.91 | 0.11522 | 78.14 |
| `awq-g32` | 15.5426 | +6.16 | 0.04785 | 88.83 | 0.06233 | 83.70 |
| `gptq-awq-g32` | 15.0531 | +2.82 | 0.03057 | 90.77 | 0.04196 | 85.23 |
| `gptq-kl-g32` | 16.2439 | +10.95 | 0.07622 | 85.92 | 0.10263 | 79.91 |
| `combined-kl-g32` | 15.0624 | +2.88 | 0.02716 | 91.16 | 0.03711 | 86.57 |

*Calibration-split check (recorded interpretation):* calibration-only metrics rank the same families as held-out E0 (control → GPTQ → AWQ → GPTQ+AWQ → combined+KL for KL/top-1); all AWQ/Hessian/token-weight choices used the WikiText-2 train slice and E0 was evaluated once per final configuration (`docs/W4A16-QUANT-OPT-V2.md` §5.2).

### 2.5 v3 frozen candidate and validation details

**Frozen artifact and parameters** (`docs/w4a16-v3-frozen-candidate.json`; `docs/W4A16-QUANT-OPT-V3.md` §1):

- Candidate `combined-kl-g32`; format = asymmetric mode 0, G=32, pair-interleaved 4-bit nibbles + transposed fp16 scales and zeros + per-input-channel fp16 AWQ inverse activation scales; 5.0043 bpw logical: 486,539,264 B packed + 121,634,816 B scales/zeros + 524,288 B AWQ scales = 608,698,368 B (`docs/W4A16-QUANT-OPT-V3.md` §1; `docs/w4a16-v3-frozen-candidate.json`; `docs/w4a16-v3-awq-export.json`).
- Calibration = WikiText-2 train slice only (16,384 tokens); AWQ alpha selected 0.3×51 matrices, 0.4×29; GPTQ block 128, damp 0.01×mean diagonal, tail-weighted Hessian (top-decile calibration Q8 NLL weight 3×), scaled inverse `diag(s) Hinv diag(s)`, two-stage asymmetric group-MSE scale/zero fit (`docs/w4a16-v3-frozen-candidate.json` `frozen_parameters`; `docs/W4A16-QUANT-OPT-V3.md` §1).
- Frozen artifact: 16 layer files, 609,320,896 B, combined digest `f9e9ae946d3001a7c638c88c2e99a6a0ebd5794124d87ff9684a0887f723d213`; every digest verified before loading; v3 validation reproduces v2 E0 WT2-test PPL 13.126953 vs 13.126953 and KL 0.034204 vs 0.034204 (relative diff 0.0) (`docs/w4a16-v3-frozen-candidate.json` `artifact`; `docs/w4a16-v3-independent-validation-report.json` `frozen_manifest`; `docs/w4a16-v3-independent-validation-output.txt`).

**Greedy sequence-level agreement** (6 prompts × 16 tokens, frozen v3 vs Q8_ref): mean matching prefix 7.83/16, mean token agreement 48.96%, exact matches 2/6 (prompts 3 and 4 exact; prefix/agreement 13/16 81.2%, 2/16 12.5%, 0/16 0%, 16/16 100%, 16/16 100%, 0/16 0%) (`docs/W4A16-QUANT-OPT-V3.md` §2; `docs/w4a16-v3-independent-validation-output.txt`). Pre-v1 baseline on 4 different prompts × 16 tokens was mean prefix 3.75/16, agreement 23.4%, 0/4 exact; prompt sets differ, so treat as directional context rather than a directly matched comparison (`docs/W4A16-MODEL-QUALITY.md` §4; `docs/W4A16-QUANT-OPT-V3.md` §2).

**Frozen v3 tail and logit metrics** (`docs/w4a16-v3-independent-validation-report.json` `corpora.*.quality.tail_and_logit`):

| Corpus | Tail KL | Tail top-1 % | Tail top-5 set % | Tail logit top-5 | Overall logit top-5 | Overall mean max-abs logit | Overall max-abs p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 WT2-test | 0.04593 | 86.05 | 44.26 | 0.3481 | 0.3741 | 1.6851 | 2.5079 |
| E1 WT2-valid | 0.04459 | 86.75 | 46.89 | 0.3447 | 0.3664 | 1.6676 | — |
| E2 PTB-test | 0.06073 | 84.68 | 42.70 | 0.3713 | 0.3890 | 1.8616 | — |

*Per-corpus PPL triptych (measured):* E0 12.7604→13.1270 (+2.87%); E1 10.6698→10.9623 (+2.74%); E2 22.9713→23.7813 (+3.53%). PTB test is the only one of the v3 corpora where lenient fails (top-1 87.96% <90%; tail KL 0.06073 >0.05 per v3 narrative); strict fails all three because top-1 never reaches 95% (`docs/W4A16-QUANT-OPT-V3.md` §2; `docs/w4a16-v3-independent-validation-report.json`).

### 2.6 v4 candidates, PTB diagnostic and full model path

**v4 candidate outcomes (E3–E5, held out from calibration; not evaluated on PTB test):**

- No candidate passes the lenient gate on any v4 corpus; control also fails all three (`docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-candidates-report.json` `summary`).
- `v4-div2-w2ptb`: improves E4 PTB-valid PPL (+3.77→+2.22), KL (0.04765→0.04138), tail KL (0.05745→0.04920), hidden L15 (15.08→14.20), but degrades E3 (KL 0.04225→0.04416, hidden L15 15.16→16.01) and E5 (PPL +4.98→+10.02, KL 0.12845→0.14199, top-1 81.03→80.44) (`docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-candidates-report.json`).
- `v4-div3-w2ptb-lit`: improves E4 PTB-valid top-1 (87.66→88.87), KL (0.04765→0.03994), tail KL (0.05745→0.04914), hidden L15 (15.08→14.07); improves E5 Gutenberg KL/top-1/tail KL/hidden (0.12845→0.11376, 81.03→82.03, 0.16428→0.14301, 22.54→21.48) with small E3 PPL regression (+4.29→+4.54) (`docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-candidates-report.json`).
- Greedy 6×16 on fixed prompts: control 7.83/16, 48.96%, 2/6 exact; div2 6.33/16, 45.83%, 2/6; div3 5.67/16, 41.67%, 1/6 (`docs/W4A16-QUANT-OPT-V4.md` §2; `docs/w4a16-v4-candidates-report.json` `candidates.*.sequence_level`).

**v4 PTB test diagnostic (frozen v3 control, diagnostic only; not used to tune v4 candidates):**

- Token-frequency classes relative to the 16,384-token WikiText-2 train slice: unseen in calibration 9,224 rows (28.2%) KL 0.0640 / top-1 85.5%; rare 1–4 5,884 rows (18.0%) KL 0.0567 / top-1 86.2%; mid 5–49 4,354 rows KL 0.0495 / top-1 85.7%; common ≥50 13,290 rows (40.6%) KL 0.0350 / top-1 91.2% (`docs/W4A16-QUANT-OPT-V4.md` §1; `docs/w4a16-v4-analysis-report.json` `token_calibration_frequency_classes`).
- Surface classes: word_start 23,840 rows (72.8%) KL 0.0534 / top-1 86.0%; punctuation 4,211 rows KL 0.0348 / top-1 92.6%; word_continuation 3,478 rows KL 0.0362 / top-1 95.5%; whitespace 1,201 rows KL 0.0474 / top-1 89.3%; mixed 22 rows KL 0.0848 / top-1 72.7% (`docs/w4a16-v4-analysis-report.json` `token_surface_classes`; `docs/w4a16-v4-analysis-output.txt`).
- Worst PTB rows by KL include `' time'` (row 27,673, window 13, pos 1,063; KL 4.1290, Q8 NLL 11.519, word_start, mid_5_49), `' lamb'` (row 27,640; KL 1.7317, unseen_in_cal, word_start), etc. (`docs/w4a16-v4-analysis-report.json` `worst_ptb_rows_by_kl`).
- Activation distribution shift and projection deltas: see §3 below.
- Over 46% of PTB rows are rare/unseen in WikiText-2 calibration (28.2% + 18.0% = 46.2%, derived from the two class fractions) (`docs/w4a16-v4-analysis-report.json`; `docs/W4A16-QUANT-OPT-V4.md` §1).

**v4 full `.w4awq` model-path validation** (`docs/W4A16-QUANT-OPT-V4.md` §3; `docs/w4a16-v4-model-path-report.json`):

- Frozen v3 archive `combined-kl-g32.w4awq` = 608,745,072 B, SHA-256 `b6ce88614566e4c8556b997bbcd508fab265a77b8ccf0f21c0e326ba40a567c2`, 80 tensors, loader SHA-256 verified.
- `awq_kernel` vs `fused_ops` logits on one 2,048-token window: max abs diff 0.0, 0 / 262,668,288 non-equal entries (bit-exact); full-forward quality on E3–E5 identical between modes and matches control.
- Full-forward throughput (interleaved bursts, high variance noted): `fused_ops` 60.34 / 77.92 / 86.71 / 164.71 ms (16.57 / 102.68 / 1476.2 / 3108.5 tok/s) vs `awq_kernel` 62.15 / 76.52 / 89.54 / 168.18 ms (16.09 / 104.55 / 1429.5 / 3044.3 tok/s) at M=1/8/128/512; fused ~3% faster at M=1/128, ~2% at M=512, M=8 within noise (`docs/W4A16-QUANT-OPT-V4.md` §3; `docs/w4a16-v4-model-path-report.json` `full_forward_performance`).
- Setup/memory: archive load+verify 0.52 s (0.27 s without hash), convert 0.29 s, model init 16.41 s, upload 0.156 s, total 17.38 s; GPU used 5,497 MB after init → 6,101 MB after `.w4awq` upload (upload adds ~604 MB, no full-precision copy), peak polled 6,101 MB; system RSS 90 MB → 708 MB → 2,705 MB after upload, peak working set 6,925 MB (`docs/W4A16-QUANT-OPT-V4.md` §3; `docs/w4a16-v4-model-path-report.json` `setup_overhead`, `memory`).

### 2.7 v5 calibration experiments, screening and E2 validation

**v5 E0–E4 calibration-slice metrics** (mixed training slice: 4 WikiText-2 train + 4 PTB train windows = 16,384 tokens, 8×2048 windows, 16,376 predicted tokens; calibration diagnostic only, not a held-out gate). Projection RMS = weight-space reconstruction RMS relative to Q8; output error = RMS relative projection output error vs Q8 on a 2,048-token calibration subset; kernel latency on layer-0 O/Down tensors; full decode forward = median 1-token W4 forward (`docs/W4A16-QUANT-OPT-V5.md` §4; `docs/w4a16-v5-experiment-report.json` `experiments`):

| ID | Proj RMS O / Down % | O output err % / Down output err % | Cal KL | Cal top-1 % | Cal PPL Δ % | Cal tail KL | O+Down kernel M=1 / M=128 ms | Full decode M=1 ms | Metadata added B | Screening |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| E0 control | 9.62 / 10.57 | 5.76 / 3.06 | 0.03809 | 89.69 | +3.49 | 0.04982 | 0.2080 / 0.6493 | 52.25 | 0 | reference |
| E1 robust AWQ | 9.63 / 10.62 | 5.33 / 2.94 | 0.03517 | 89.46 | +1.62 | 0.04696 | 0.2048 / 0.6340 | 55.20 | 0 | reject: top-1 −0.23 pp >0.2 pp limit; full latency ratio 1.056 >1.05 |
| E2 adaptive clipping | 9.55 / 10.56 | 5.32 / 2.59 | 0.03380 | 90.05 | +3.23 | 0.04481 | 0.2012 / 0.6323 | 54.82 | 0 | pass all screening rules; selected candidate |
| E3 combined reconstruction | 9.57 / 10.59 | 5.32 / 2.93 | 0.03518 | 89.56 | +2.71 | 0.04760 | 0.1980 / 0.6439 | 54.95 | 0 | reject: full latency ratio 1.052 >1.05 |
| E4 outlier protection | 9.54 / 10.58 | 5.47 / 2.55 | 0.03455 | 89.53 | +2.59 | 0.04646 | 0.3050 / 0.7475 | 60.41 | 2,099,200 | reject: kernel ratio 1.466 >1.05; full ratio 1.156 >1.05 |

*Screening delta metrics (v5 report `experiments.*.screening`; `docs/W4A16-QUANT-OPT-V5.md` §4–5):*

| ID | O error change % | Down error change % | Equal-weight avg change % | KL delta | Top-1 delta pp | Kernel latency ratio | Full decode ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | −7.48 | −3.92 | −5.70 | −0.00293 | −0.23 | 0.984 | 1.056 |
| E2 | −7.59 | −15.31 | −11.45 | −0.00429 | +0.37 | 0.967 | 1.0493 |
| E3 | −7.57 | −4.21 | −5.89 | −0.00292 | −0.13 | 0.952 | 1.052 |
| E4 | −5.01 | −16.59 | −10.80 | −0.00354 | −0.16 | 1.466 | 1.156 |

*Qualifications recorded by v5 (measured/reported):* (a) the 11.45% figure is the equal-weight average of O (−7.59%) and Down (−15.31%) relative output-error improvements on the calibration subset; it is not an 11.45% reduction in overall model error (`docs/W4A16-QUANT-OPT-V5.md` §5; `docs/w4a16-v5-experiment-report.json` `post_run_review.metric_qualification`); (b) E2's full-decode screening pass is marginal/near-threshold (ratio 1.0493 vs 1.05; margin 0.00072; median of 9 sequential forward samples without preserved dispersion), and E1/E3 have structurally identical kernels to control with ratios ~1.05 within documented v4 timing variance, so no proven end-to-end performance improvement is claimed (`docs/w4a16-v5-experiment-report.json` `post_run_review.runtime_qualification`); (c) E4's kernel ratio 1.466 and full-decode ratio 1.156 are interpreted as real overhead from 3 extra launches per O/Down projection (gather + fp16 residual GEMM + fp32 add) (`docs/W4A16-QUANT-OPT-V5.md` §4; `docs/w4a16-v5-experiment-report.json`).

**v5 E2 validation on E3–E5 (v4 corpora held out from v5 fitting, already evaluated in v4; not globally unseen/blind):** see master table row values; all FAIL lenient/strict. Against control on the same corpora: E3 PPL improves (+4.29→+3.44) but KL/top-1 slightly worse (0.04225→0.04251, 89.28→89.15); E4 PTB-valid improves KL (0.04765→0.04316), top-1 (87.66→88.35), tail KL (0.05745→0.05311), hidden L15 (15.08→14.38) but PPL slightly worse (+3.77→+4.07); E5 Gutenberg mostly slightly worse (PPL +4.98→+6.07, KL 0.12845→0.12919, top-1 81.03→81.07) (`docs/W4A16-QUANT-OPT-V5.md` §5; `docs/w4a16-v4-candidates-report.json` `summary`; `docs/w4a16-v5-experiment-report.json`).

**v5 calibration data/timing facts** (`docs/w4a16-v5-experiment-report.json` `calibration`, `precompute`, `experiments.*.timing`; `docs/W4A16-QUANT-OPT-V5.md` §4): cached 32 fp16 activation tensors (16 layers × O and Down inputs) in 19.4 s; shared tail Hessians 106.2 s; shared reference output errors 3.8 s; exclusive quantisation E1 160.5 s, E2 168.9 s, E3 87.6 s, E4 5.6 s; calibration eval 9.7–9.9 s and kernel benchmark 0.67–0.75 s per experiment; total script wall 844.0 s (14.1 min). Calibration slice Q8 PPL 18.9942; E0-E4 calibration W4 PPL 19.6563 / 19.3023 / 19.6078 / 19.5081 / 19.4863 (from `experiments.*.metrics.calibration_ppl` and `calibration_q8_ppl`; `docs/w4a16-v5-experiment-report.json`).

**v5 E4 outlier selection and storage** (measured): 32 matrices (16 layers × O/Down) × 16 protected channels = 512 channels; O 256 selections across 241 distinct channels, Down 256 selections across 251 distinct channels (most channels selected in only one layer); per matrix storage N×16 fp16 residuals + int32 index 16 = 65,600 B (O: 2048×16×2 + 64 = 65,600 B; Down N=2048 likewise), total 2,099,200 B = 0.34% of 608,698,368 B base, 0.0173 global bpw / 0.0500 O+Down bpw; selection score = calibration `mean(x²) × weight_column_RMS² × min(max(x²)/mean(x²), 64)` (`docs/W4A16-QUANT-OPT-V5.md` §2; `docs/w4a16-v5-experiment-report.json` `experiments.E4.parameters.outlier_budget`, `metrics`, `outlier_selection_E4`). Layer-0 O channels `[69, 133, 155, 407, 443, 669, 1353, 1481, 1548, 1564, 1591, 1692, 1841, 1905, 1969, 2033]`; layer-0 Down channels `[300, 867, 971, 1091, 1622, 3153, 3696, 4285, 4548, 4675, 6106, 6925, 7262, 7284, 7651, 7711]`. Across the report list, O selections in layers 10, 11, 14 and 15 concentrate in narrow bands (for example layer 15 O channels are all within 896–959, and layer 14 O channels are mostly 897–999 plus 755 and 1382), while other layers are spread; this is a direct observation from the recorded channel indices, not a causal claim (`docs/w4a16-v5-experiment-report.json` `outlier_selection_E4`).

---

## 3. Projection sensitivity and activation-distribution shift

### 3.1 Per-projection output RMS relative error (%, vs Q8 on same layer input)

| Phase / config | Corpus | QKV | O | Gate | Up | Down | Source |
|---|---|---:|---:|---:|---:|---:|---|
| pre-v1 `sym-g32-absmax` | E0 WT2-test | 3.45 | 10.38 | 6.09 | 8.93 | 9.27 | `docs/W4A16-MODEL-QUALITY.md` §3; `docs/w4a16-quality-native-report.json` `layerwise.projection_error_by_projection` |
| v1 `sym-g32-absmax` | E0 WT2-test | 3.45 | 10.38 | 6.09 | 8.93 | 9.27 | `docs/W4A16-QUANT-OPT.md` §4; `docs/w4a16-quant-opt-v1-report.json` |
| v1 `sym-g32-actrowalpha` | E0 WT2-test | 3.30 | 9.81 | 5.84 | 8.49 | 8.70 | `docs/W4A16-QUANT-OPT.md` §4 |
| v1 `asym-g32-absmax` | E0 WT2-test | 2.83 | 8.55 | 5.03 | 7.36 | 7.65 | `docs/W4A16-QUANT-OPT.md` §4 |
| v1 `asym-g32-actgmse` | E0 WT2-test | 2.53 | 8.00 | 4.80 | 7.05 | 6.96 | `docs/W4A16-QUANT-OPT.md` §4; `docs/w4a16-quant-opt-v1-report.json` |
| v2 `gptq-g32` | E0 WT2-test | 2.25 | 6.52 | 4.37 | 6.38 | 7.09 | `docs/W4A16-QUANT-OPT-V2.md` §4.3 |
| v2 `awq-g32` | E0 WT2-test | 2.35 | 7.42 | 4.69 | 6.73 | 6.13 | `docs/W4A16-QUANT-OPT-V2.md` §4.3 |
| v2 `gptq-awq-g32` | E0 WT2-test | 2.07 | 6.06 | 4.29 | 6.17 | 6.25 | `docs/W4A16-QUANT-OPT-V2.md` §4.3 |
| v2 `combined-kl-g32` | E0 WT2-test | 2.00 | 5.87 | 4.19 | 6.03 | 6.01 | `docs/W4A16-QUANT-OPT-V2.md` §4.3; `docs/w4a16-quant-opt-v2-report.json` |
| v3 frozen `combined-kl-g32` | E1 WT2-valid | 2.05 | 5.91 | 4.14 | 6.00 | 6.12 | `docs/W4A16-QUANT-OPT-V3.md` §2; `docs/w4a16-v3-independent-validation-report.json` |
| v3 frozen `combined-kl-g32` | E2 PTB-test | 2.21 | 6.21 | 4.60 | 6.59 | 6.64 | `docs/W4A16-QUANT-OPT-V3.md` §2; `docs/w4a16-v3-independent-validation-report.json` |
| v4 control `combined-kl-g32` | E3 WT103-test | 2.13 | 5.96 | 4.40 | 6.25 | 6.40 | `docs/w4a16-v4-candidates-report.json` |
| v4 control `combined-kl-g32` | E4 PTB-valid | 2.15 | 6.08 | 4.44 | 6.40 | 6.44 | `docs/w4a16-v4-candidates-report.json` |
| v4 control `combined-kl-g32` | E5 Gutenberg P&P | 2.40 | 6.55 | 4.96 | 6.93 | 7.18 | `docs/w4a16-v4-candidates-report.json` |
| v5 `E2` validation | E3 WT103-test | 2.13 | 6.08 | 4.40 | 6.25 | 6.59 | `docs/w4a16-v5-experiment-report.json` `decision.independent_validation` |
| v5 `E2` validation | E4 PTB-valid | 2.15 | 5.74 | 4.44 | 6.40 | 5.94 | `docs/w4a16-v5-experiment-report.json` `decision.independent_validation` |
| v5 `E2` validation | E5 Gutenberg P&P | 2.40 | 6.56 | 4.96 | 6.93 | 7.27 | `docs/w4a16-v5-experiment-report.json` `decision.independent_validation` |

*Measured ordering:* Across every listed config/corpus, QKV has the lowest output RMS relative error, and O and Down are among the highest (with Up/Gate intermediate); O is largest on E0/E1/E2/E3/E5 control; Down is largest on v2 `gptq-g32` and v5 `E2` E3/E4/E5 in the rows above. On pre-v1 baseline E0, O has the largest mean RMS relative error (10.38%) and Down the largest max absolute error (4.810) (`docs/W4A16-MODEL-QUALITY.md` §3). These are non-interventional per-projection measurements on the same Q8 layer input; they measure local reconstruction error, not causal contribution to final-logit divergence.

*Projection error range across layers (frozen v3, E0 WT2-test window 0; `docs/w4a16-v3-independent-validation-report.json` `corpora.wikitext2-test.quality.layerwise.projection_error_per_layer`):* QKV 1.40% (L0) to 2.25% (L13); O 3.71% (L0) to 7.71% (L10); Gate 3.40% (L4) to 5.76% (L0); Up 3.65% (L15) to 6.62% (L0); Down 1.00% (L1) to 7.07% (L12). On PTB-test window 0: O 4.19% (L0) to 8.12% (L10); Down 1.04% (L1) to 7.97% (L11); Gate 3.67% (L8) to 6.34% (L0); Up 4.14% (L15) to 7.26% (L1); QKV 1.56% (L0) to 2.57% (L14) (`docs/w4a16-v3-independent-validation-report.json`).

### 3.2 Weight reconstruction RMS relative error (%, vs original Q8-dequantised weights)

| Config | QKV | O | Gate | Up | Down | Source |
|---|---:|---:|---:|---:|---:|---|
| v1 `sym-g32-absmax` | 10.17 | 9.84 | 9.90 | 9.89 | 10.02 | `docs/W4A16-QUANT-OPT.md` §4 |
| v1 `asym-g32-actgmse` | 8.34 | 8.09 | 8.00 | 8.00 | 8.22 | `docs/W4A16-QUANT-OPT.md` §4 |
| v2 `gptq-g32` | 10.49 | 9.75 | 9.80 | 9.82 | 10.86 | `docs/W4A16-QUANT-OPT-V2.md` §4.3 |
| v2 `awq-g32` | 8.98 | 8.16 | 8.13 | 8.06 | 8.44 | `docs/W4A16-QUANT-OPT-V2.md` §4.3 |
| v2 `combined-kl-g32` | 10.86 | 9.62 | 9.71 | 9.63 | 10.57 | `docs/W4A16-QUANT-OPT-V2.md` §4.3 |

*Measured note:* GPTQ variants have higher weight RMS than independent quantisation because error compensation deliberately perturbs weights to cancel correlated output errors (`docs/W4A16-QUANT-OPT-V2.md` §1.A, §4.3). In v1 symmetric calibration, group-MSE/activation-weighted group-MSE reduced weight RMS (e.g., `sym-g32-gmse` 8.95% and `sym-g32-actgmse` 9.30% vs 9.98% for control) and projection output RMS (e.g., O 10.38→9.33/8.85%, Down 9.27→8.52/7.61%) yet PPL worsened to +19.71/+19.70% (`docs/W4A16-QUANT-OPT.md` §4–5.2; `docs/w4a16-quant-opt-v1-report.json`). v5 E0–E4 O/Down weight RMS are 9.54–9.63% / 10.56–10.62% (table in §2.7; `docs/w4a16-v5-experiment-report.json`).

### 3.3 Hidden-state residual trajectory (window 0; layer output residual stream, % RMS relative)

| Config / corpus | L0 | L1 | L7 | L12 | L13 | L14 | L15 | L14→L15 increase (derived) | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pre-v1 `sym-g32-absmax` E0 | 11.20 | 5.81 | 10.99 | 16.28 | 18.44 | 21.38 | 32.73 | +11.35 pp | `docs/W4A16-MODEL-QUALITY.md` §3; `docs/w4a16-quality-native-report.json` |
| v1 `asym-g32-actgmse` E0 | 8.69 | 4.46 | 8.60 | 12.26 | 13.84 | 16.07 | 24.84 | +8.77 pp | `docs/W4A16-QUANT-OPT.md` §4; `docs/w4a16-quant-opt-v1-report.json` |
| v2 `combined-kl-g32` E0 | 7.53 | 2.89 | 5.28 | 7.78 | 8.94 | 10.37 | 13.89 | +3.52 pp | `docs/w4a16-quant-opt-v2-report.json`; `docs/W4A16-QUANT-OPT-V2.md` §4.3 |
| frozen v3 E0 (same artifact) | 7.53 | 2.89 | 5.28 | 7.78 | 8.94 | 10.37 | 13.89 | +3.52 pp | `docs/w4a16-v3-independent-validation-report.json` |
| frozen v3 E1 WT2-valid | 8.02 | 2.93 | 5.26 | 7.98 | 9.19 | 10.69 | 14.21 | +3.53 pp | `docs/w4a16-v3-independent-validation-report.json` |
| frozen v3 E2 PTB-test | 8.51 | 2.99 | 5.88 | 9.18 | 10.63 | 12.57 | 16.62 | +4.05 pp | `docs/w4a16-v3-independent-validation-report.json` |
| v4 control E3 WT103-test | 8.30 | 4.89 | 6.43 | 8.64 | 9.77 | 11.51 | 15.16 | +3.65 pp | `docs/w4a16-v4-candidates-report.json` |
| v4 control E4 PTB-valid | 8.02 | 2.94 | 5.61 | 8.57 | 9.90 | 11.50 | 15.08 | +3.58 pp | `docs/w4a16-v4-candidates-report.json` |
| v4 control E5 Gutenberg P&P | 9.74 | 3.09 | 6.07 | 11.22 | 13.39 | 15.85 | 22.54 | +6.69 pp | `docs/w4a16-v4-candidates-report.json` |
| v5 E2 validation E3 | 8.38 | 4.11 | 5.99 | 8.49 | 9.72 | 11.44 | 15.27 | +3.83 pp | `docs/w4a16-v5-experiment-report.json` |
| v5 E2 validation E4 | 7.83 | 2.54 | 5.30 | 8.20 | 9.47 | 10.98 | 14.38 | +3.40 pp | `docs/w4a16-v5-experiment-report.json` |
| v5 E2 validation E5 | 9.78 | 2.72 | 5.94 | 11.21 | 13.39 | 15.89 | 22.80 | +6.91 pp | `docs/w4a16-v5-experiment-report.json` |

*Measured:* In all listed trajectories the error drops from L0 to L1, then rises with depth; the largest single-layer increase in L12–L15 occurs at L14→L15 (for example +3.52 pp on WT2-test, +4.05 pp on PTB-test, +6.69 pp on Gutenberg from L14 to L15; derived from the cited per-layer values). Cosine similarity at L15 for v3 frozen is 0.99030 (E0), 0.98985 (E1), 0.98623 (E2) (`docs/w4a16-v3-independent-validation-report.json`); for v5 E2 validation it is 0.98828/0.98963/0.97428 on E3/E4/E5 (`docs/w4a16-v5-experiment-report.json`). *Interpretive caveat:* the trajectory is a cumulative residual-stream measurement on one window; a large L15 value is consistent with downstream amplification of earlier perturbations as well as late-layer sensitivity, and prior reports do not separate those mechanisms.

### 3.4 v4 activation-distribution shift: PTB test vs WikiText-2-train calibration second moments

Metric in the v4 analysis report: normalized per-channel PTB / WikiText-2-train second-moment ratio (`norm_ratio_*`); `frac_channels_gt_2` / `gt_4`; cosine between PTB and calibration second-moment vectors; `mean_sq_ratio_over_cal_all` (source `docs/w4a16-v4-analysis-report.json` `activation_shift_by_projection`; `docs/W4A16-QUANT-OPT-V4.md` §1; `docs/w4a16-v4-analysis-output.txt`):

| Projection | Median ratio | p95 ratio | Max ratio | Channels >2× | Channels >4× | Cosine mean | Cosine min | Mean-sq ratio over cal (all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV | 1.005 | 1.31 | 3.0 | 0.2% | 0.0% | 0.9817 | 0.9585 | 1.0095 |
| O | 0.950 | 1.97 | 40.0 | 4.8% | 0.76% | 0.9503 | 0.9105 | 1.0404 |
| Gate | 0.993 | 1.34 | 3.3 | 0.3% | 0.0% | 0.9628 | 0.9229 | 1.0090 |
| Up | 0.993 | 1.34 | 3.3 | 0.3% | 0.0% | 0.9628 | 0.9229 | 1.0090 |
| Down | 0.966 | 2.01 | 172.7 | 5.1% | 0.70% | 0.9365 | 0.6267 | 0.9637 |

*Gate and Up share the same input tensor in the report, hence identical rows (`docs/w4a16-v4-analysis-report.json`).* Examples of top shifted channels (`top_ptb_over_cal_channels`; `awq_inv_scale`/`awq_alpha` from frozen v3): layer 12 Down channel 2937 ratio 172.65× (cal mean sq 0.00858 → PTB 1.476; valid/cal ratio 1.297; AWQ inv_scale 0.576, alpha 0.3); layer 13 Down channel 6153 132.60× (valid/cal 2.19; inv_scale 1.025, alpha 0.4); layer 13 Down channel 698 101.66×; layer 1 Down channel 5608 37.78×; layer 1 Down channel 3987 36.86×; layer 14 O channel 1080 39.98× (valid/cal 1.139; inv_scale 1.056, alpha 0.3) (`docs/w4a16-v4-analysis-report.json` `top_ptb_over_cal_channels`).

*Measured PTB vs WikiText-2 validation projection-error deltas* (PTB − WT2-valid, percentage points; `docs/w4a16-v4-analysis-report.json` `ptb_vs_wikitext2_valid_projection_error`; `docs/W4A16-QUANT-OPT-V4.md` §1): QKV +0.16 (PTB mean 2.21% vs WT2-valid 2.05%); O +0.29 (6.21 vs 5.91); Gate +0.46 (4.60 vs 4.14); Up +0.59 (6.59 vs 6.00); Down +0.52 (6.64 vs 6.12). Worst-layer PTB values: QKV 2.57% L14; O 8.12% L10; Gate 6.34% L0; Up 7.26% L1; Down 7.97% L11; L15 hidden error PTB 16.62% vs WT2-valid 14.21% (`docs/w4a16-v4-analysis-report.json`).

*Frozen v3 AWQ alpha selections* (`docs/w4a16-v4-analysis-report.json` `awq_alpha_selections_by_projection`; `docs/w4a16-v3-frozen-candidate.json` `awq_alpha_histogram`): overall 0.3×51, 0.4×29; by projection mean alpha QKV 0.40 (0.4×16), O 0.30625 (0.3×15, 0.4×1), Gate 0.31875 (0.3×13, 0.4×3), Up 0.30 (0.3×16), Down 0.35625 (0.3×7, 0.4×9). v2 AWQ grid mean relative objective by alpha: 0.0 1.240, 0.1 1.149, 0.2 1.057, 0.3 1.006, 0.4 1.001, 0.5 1.019, 0.6 1.057, 0.7 1.119, 0.8 1.207, 0.9 1.326, 1.0 1.481; scales clipped [0.1, 10] (`docs/W4A16-QUANT-OPT-V2.md` §4.2; `docs/w4a16-quant-opt-v2-report.json` `awq_calibration`).

### 3.5 Outlier evidence summary (measured, v4/v5)

- The largest activation-distribution shifts and extreme channels occur in O and Down projection inputs (max PTB/cal ratios 40.0× O, 172.7× Down; channels >2× 4.8% O, 5.1% Down; cosine mean 0.9503 O, 0.9365 Down) relative to QKV/Gate/Up (max 3.0–3.3×, >2× 0.2–0.3%, cosine 0.9817/0.9628) (`docs/w4a16-v4-analysis-report.json`).
- v5 E4 outlier protection selected top-16 high-impact input channels per O/Down matrix (512 total; mostly layer-specific selections), stored 2,099,200 B, reduced Down output error from 3.06% to 2.55% (−16.59%) and O from 5.76% to 5.47% (−5.01%), with calibration KL 0.03809→0.03455 and tail KL 0.04982→0.04646, but kernel latency ratio 1.466× and full-decode ratio 1.156×; E4 was rejected on runtime (`docs/W4A16-QUANT-OPT-V5.md` §2, §4–5; `docs/w4a16-v5-experiment-report.json`).
- v5 E1 robust-AWQ (99%-winsorized activation second moment, clip x² at 16× channel mean) produced O/Down projection RMS 9.63/10.62% (vs control 9.62/10.57%) and output errors 5.33/2.94% (vs 5.76/3.06%), cal KL 0.03517 vs 0.03809, but top-1 89.46% vs 89.69% (−0.23 pp) and was rejected on screening rules (`docs/W4A16-QUANT-OPT-V5.md` §3–5).
- v5 E2 adaptive clipping (channel-sensitive group objective × clipped max/mean ratio 1..32, widened clipping grid 0.75–1.10) gave O/Down projection RMS 9.55/10.56%, output errors 5.32/2.59%, cal KL 0.03380, cal top-1 90.05%, no metadata cost; validation on E3–E5 failed gates as in master table (`docs/W4A16-QUANT-OPT-V5.md` §3–5).

---

## 4. Directly measured findings versus interpretations

### 4.1 Directly measured findings (with sources)

1. **No v1 candidate passed either gate; v2's `combined-kl-g32` passed lenient only on WikiText-2 test; frozen v3 reproduced that result exactly and passed lenient on WikiText-2 validation but failed lenient on PTB test; v4/v5 candidates failed lenient on every v4 corpus** (`docs/W4A16-QUANT-OPT.md` §4; `docs/W4A16-QUANT-OPT-V2.md` §4–5; `docs/W4A16-QUANT-OPT-V3.md` §2; `docs/W4A16-QUANT-OPT-V4.md` §2; `docs/W4A16-QUANT-OPT-V5.md` §5; corresponding JSON reports).
2. **Best measured held-out improvements across phases (WikiText-2 test, same protocol):** pre-v1 symmetric control PPL 14.8393 (+16.29%)/KL 0.13919/top-1 81.38% → v2/v3 `combined-kl-g32` PPL 13.1270 (+2.87%)/KL 0.03420/top-1 90.34%/tail KL 0.04593/hidden L15 13.89% (`docs/W4A16-MODEL-QUALITY.md` §2; `docs/W4A16-QUANT-OPT-V2.md` §4.1; `docs/w4a16-quant-opt-v2-report.json`; `docs/w4a16-v3-independent-validation-report.json`).
3. **Asymmetric mode 0 G=32 is a large v1 quality gain:** at G32 absmax, PPL 14.1837 (+11.15%) vs 14.8393 (+16.29%), KL 0.09758 vs 0.13919, top-1 84.08% vs 81.38%, hidden L15 26.58% vs 32.73%; logical cost 5.0 vs 4.5 bpw and current-kernel decode M=1 gate 0.0909 vs 0.0640 ms (+42%) on the layer-0 gate shape (`docs/W4A16-QUANT-OPT.md` §4–5.1; `docs/w4a16-quant-opt-v1-report.json`).
4. **v1 group-size ordering:** G32 > G64 > G128 for both symmetric and asymmetric configs (symmetric absmax PPL 14.8393/15.4620/16.1846; asymmetric absmax 14.1837/14.6402/15.7555; asymmetric actgmse 14.0305/14.2959/15.0633), with logical metadata 60.82/30.41/15.20 MB symmetric and 121.63/60.82/30.41 MB asymmetric; current kernel replicates G>32 metadata so kernel-expanded metadata stays at G32 size (`docs/W4A16-QUANT-OPT.md` §3, §5.3; `docs/w4a16-quant-opt-v1-report.json`).
5. **Calibration-rule effects:** symmetric group-MSE reduced weight/output RMS and mean KL but worsened PPL (`sym-g32-actgmse` PPL 15.2737 (+19.70%), KL 0.12905 vs control 14.8393 (+16.29%), KL 0.13919); asymmetric activation-weighted group-MSE was v1 best (`asym-g32-actgmse`: 14.0305 (+9.95%), KL 0.08481, top-1 84.71%, wRMS 8.12%, mean alpha 0.991, zero offset on 6.74% of groups); activation-weighted row clipping was best symmetric rule (`sym-g32-actrowalpha` 14.4418 (+13.18%), KL 0.11285, 4.5 bpw) (`docs/W4A16-QUANT-OPT.md` §4–5.2; `docs/w4a16-quant-opt-v1-report.json`).
6. **v2 individual effects (E0 WT2-test):** GPTQ alone reduced most projection errors (O 8.00→6.52%, Up 7.05→6.38%, QKV 2.53→2.25%, Gate 4.80→4.37%; Down slightly worse 6.96→7.09%) and hidden L15 24.84→22.87%, but PPL/KL/top-1 were slightly worse than control (14.1634/+11.00%/0.09467/84.01% vs 14.0305/+9.95%/0.08482/84.71%); AWQ alone was the largest single improvement (13.4515/+5.42%/KL 0.04636/top-1 88.67%/tail KL 0.06031/hidden L15 16.52%); GPTQ+AWQ reached 13.1839/+3.32%/KL 0.03712/top-1 89.84%; adding KL/tail-aware calibration (`combined-kl-g32`) reached 13.1270/+2.87%/KL 0.03420/top-1 90.34%/tail KL 0.04593/hidden L15 13.89% (`docs/W4A16-QUANT-OPT-V2.md` §4.1–4.3, §5.3; `docs/w4a16-quant-opt-v2-report.json`).
7. **AWQ overhead and fusion:** AWQ adds 524,288 B fp16 per-input-channel activation scales model-wide (+0.0043 bpw; total 608,698,368 B / 5.0043 bpw); evaluator separate scale kernel cost 0.0080–0.0111 ms at M=1 and 0.0092–0.0106 ms at M=8 for the layer-0 gate shape; fusing AWQ scaling into RMSNorm/SiLU/attention-output helpers was bit-exact (max abs diff 0.0 over 262,668,288 logits entries; identical WT2-valid quality PPL 10.962317, KL 0.031842, top-1 90.987%) and eliminates 80 separate scale kernels per forward (`docs/W4A16-QUANT-OPT-V2.md` §4.4; `docs/W4A16-QUANT-OPT-V3.md` §3; `docs/w4a16-v3-runtime-integration.json`; `docs/w4a16-v3-frozen-candidate.json`).
8. **Projection sensitivity ordering:** in pre-v1/v1 symmetric runs on WT2-test, output RMS relative error is QKV 3.45%, O 10.38%, Gate 6.09%, Up 8.93%, Down 9.27%; in v2/v3 best config on WT2-test it is 2.00/5.87/4.19/6.03/6.01%; across v3 E1 WT2-valid and E2 PTB-test the same ordering persists with all projections ~0.1–0.6 pp higher on PTB; PTB-vs-WT2-valid deltas are QKV +0.16, O +0.29, Gate +0.46, Up +0.59, Down +0.52 pp (`docs/W4A16-MODEL-QUALITY.md` §3; `docs/W4A16-QUANT-OPT.md` §4; `docs/W4A16-QUANT-OPT-V2.md` §4.3; `docs/W4A16-QUANT-OPT-V3.md` §2; `docs/w4a16-v4-analysis-report.json`).
9. **Hidden trajectory is non-monotonic at the start then grows with depth (window 0):** frozen v3 E0/E1/E2 L0 7.53/8.02/8.51%, L1 2.89/2.93/2.99%, L15 13.89/14.21/16.62%; the largest L12–L15 increment is L14→L15 (+3.52/+3.53/+4.05 pp derived); v4/v5 show the same shape (e.g., E5 Gutenberg L14 15.85% → L15 22.54% control and 15.89→22.80% E2) (`docs/w4a16-v3-independent-validation-report.json`; `docs/w4a16-v4-candidates-report.json`; `docs/w4a16-v5-experiment-report.json`).
10. **Tail metrics are worse than aggregate metrics on held-out corpora:** for v3 `combined-kl-g32` E0 WT2-test tail KL 0.04593 vs overall KL 0.03420, tail top-1 86.05% vs overall 90.34%; E1 tail KL 0.04459, tail top-1 86.75%; E2 PTB-test tail KL 0.06073, tail top-1 84.68% (`docs/w4a16-v3-independent-validation-report.json`; `docs/W4A16-QUANT-OPT-V3.md` §2). Tail NLL can be below Q8 while overall PPL is higher (E0 tail mean NLL W4 8.671 vs Q8 8.701; overall PPL 13.1270 vs 12.7604) (`docs/w4a16-v3-independent-validation-report.json`; `docs/W4A16-QUANT-OPT-V2.md` §5.2).
11. **PTB token classes (v4 diagnostic, frozen v3):** 28.2% of 32,752 PTB rows unseen in the 16,384-token WikiText-2 calibration slice, 18.0% rare (1–4 occurrences), 13.3% mid (5–49), 40.6% common (≥50); KL is highest for unseen (0.0640) and rare (0.0567) and lowest for common (0.0350); top-1 85.5%/86.2%/85.7%/91.2% respectively; word_start tokens are 72.8% of rows with KL 0.0534/top-1 86.0% (`docs/w4a16-v4-analysis-report.json` `token_calibration_frequency_classes`, `token_surface_classes`; `docs/W4A16-QUANT-OPT-V4.md` §1).
12. **PTB activation shift is concentrated in O and Down inputs:** O max norm ratio 40.0×, 4.8% channels >2×, cosine mean 0.9503; Down max 172.7×, 5.1% >2×, cosine mean 0.9365; QKV/Gate/Up max ≤3.3×, >2× ≤0.3%, cosine mean 0.9628–0.9817 (`docs/w4a16-v4-analysis-report.json`; `docs/W4A16-QUANT-OPT-V4.md` §1).
13. **Domain-diverse calibration had mixed effects in v4:** none of control/div2/div3 passes lenient on E3–E5; div2 improves E4 PPL/KL/tail/hidden but degrades E5 PPL to +10.02%; div3 improves E4 top-1/KL/tail/hidden and E5 KL/top-1/tail/hidden with E3 PPL regression; no v4 candidate promoted (`docs/W4A16-QUANT-OPT-V4.md` §2, §4; `docs/w4a16-v4-candidates-report.json` `summary`).
14. **v5 E2 gains and limits:** on the mixed training calibration slice E2 improves O/Down output errors by −7.59%/−15.31% (equal-weight avg −11.45%), cal KL −0.00429, cal top-1 +0.37 pp, tail KL 0.04982→0.04481, zero metadata, kernel ratio 0.967, full-decode ratio 1.0493 (near-threshold); on E3–E5 validation it fails both gates everywhere; E4 has stronger Down output error (−16.59%) but real latency overhead (kernel 1.466×, full 1.156×); decision retains frozen v3 and closes the v5 cycle (`docs/W4A16-QUANT-OPT-V5.md` §4–6; `docs/w4a16-v5-experiment-report.json`).
15. **Runtime/storage baseline:** frozen v3 archive `.w4awq` 608,745,072 B, SHA-256 `b6ce8861…`; 16-layer frozen artifact 609,320,896 B; 80-tensor archive; full model path setup 17.38 s; GPU 5,497→6,101 MB after upload; `awq_kernel` vs `fused_ops` bit-exact; full-forward fused_ops 60.34 ms M=1 (16.57 tok/s), 164.71 ms M=512 (3108.5 tok/s), with documented variance (`docs/w4a16-v3-frozen-candidate.json`; `docs/w4a16-v3-awq-export.json`; `docs/w4a16-v4-model-path-report.json`; `docs/W4A16-QUANT-OPT-V4.md` §3).

### 4.2 Interpretations drawn in prior reports (not causal proof)

- *Interpretation:* weight/output MSE is not a sufficient calibration objective; tail-sensitive weights/outliers matter, because symmetric group-MSE reduced RMS/KL but worsened PPL (`docs/W4A16-QUANT-OPT.md` §5.2). This is an interpretation of the measured non-monotonicity; it does not establish that clipping outliers causes the PPL change.
- *Interpretation:* AWQ activation-aware rescaling is necessary for GPTQ to be effective in the scaled coordinate system, and KL/tail-aware calibration gives consistent tail/distribution gains (`docs/W4A16-QUANT-OPT-V2.md` §5.2–5.3). These are explanations of measured ablations; the individual mechanisms are not separately proven.
- *Interpretation:* the WikiText-2 train calibration slice underrepresents PTB-like vocabulary and activation tails, especially in O/Down input channels (`docs/W4A16-QUANT-OPT-V4.md` §1). The token-frequency and activation-shift statistics are measured, but the causal claim that calibration underrepresentation *causes* the PTB divergence is not established by the existing reports; furthermore, in the measured v4 numbers the projection-error deltas on PTB are larger for Gate (+0.46 pp) and Up (+0.59 pp), whose activation shift is small, than for O (+0.29 pp), whose activation shift is large, so activation-shift magnitude alone does not order projection-error shifts.
- *Interpretation:* O and Down are “sensitive projections” and quality work should prioritise them (`docs/W4A16-MODEL-QUALITY.md` §3; `docs/W4A16-QUANT-OPT.md` §5.2). This follows from larger local output-error RMS and (for v1/v2) priority attention; it is not a causal attribution of final-logit divergence to O/Down, because v1–v5 did not perform per-projection error ablations or decompose final-logit divergence by projection. v5's O/Down-only replacement experiment changes parameters and measures end-to-end outcomes, but does not attribute individual projections' errors causally.
- *Interpretation:* hidden-state error “compounds through layers” and late-layer divergence is related to accumulated error (`docs/W4A16-MODEL-QUALITY.md` §3; `docs/W4A16-QUANT-OPT-V3.md` §2). The trajectory is measured on one window; it alone does not separate gradual accumulation from a few sensitive layers.
- *Interpretation:* E2's calibration gains are insufficient for cross-domain robustness and E4's reconstruction value does not justify its current gather/residual-GEMM/add runtime chain (`docs/W4A16-QUANT-OPT-V5.md` §6). The measurements support the screening rejection; the broader claim about a future format remains an assessment.
- *Explicit non-claim:* correlation between projection error and activation shift, token rarity, or hidden-state error in the existing reports is not causation; the plan requires D1 diagnostic evidence and warns that correlation between a projection's error and final-logit divergence is not sufficient to establish that the projection alone caused the divergence (`W4A16-NEXT-STEPS-PARALLEL-PLAN.md` §9).

### 4.3 Questions not answerable from existing v1–v5 evidence

Existing reports do not contain the per-layer/per-projection/per-token capture data required to answer the proposed D1 diagnostic questions directly:

1. Whether error accumulates gradually across many layers or concentrates in a few layers, separated from window-0 residual-stream magnitude and from downstream amplification (existing layerwise data is window 0 only; no per-layer intervention or residual error before/after residual additions).
2. Which projections contribute most to final-logit divergence (existing evals measure local projection error on same Q8 input and full-model output metrics separately; no per-projection error injection/removal or causal decomposition).
3. Teacher-forced first-disagreement positions per sequence and the fraction of sequences with no disagreement (existing greedy metrics use 4 or 6 short prompts × 16 tokens; no teacher-forced first-disagreement statistic).
4. Per-token frequency relationship using an independent frequency source (v4's calibration-frequency classes are derived from the 16k calibration slice itself and are not an independent frequency source as required for D1).
5. Whether rare/unusual tokens are disproportionately affected at the per-layer activation level (v4 has per-token KL/top-1 classes and per-layer/aggregate activation second moments, but not per-layer per-token joint captures).
6. Whether activation-distribution shift at a specific layer/projection drives local error or is downstream of earlier hidden-state error (all activation/second-moment analyses are separate forward diagnostics, not paired per-token layer captures).
7. D1/D2 corpora do not exist yet in the v1–v5 evidence; all existing corpora have documented prior uses, and the only candidate new-corpus plan is Workstream B in the parallel plan (`W4A16-NEXT-STEPS-PARALLEL-PLAN.md` §3).

---

## 5. Citation index

Primary source files used for quantitative claims:

- `docs/W4A16-MODEL-QUALITY.md` / `docs/w4a16-quality-native-report.json` / `docs/w4a16-quality-native-output.txt` (pre-v1 baseline, protocol, external Q8 cross-check, layerwise, greedy sequences).
- `docs/W4A16-QUANT-OPT.md` / `docs/w4a16-quant-opt-v1-report.json` / `docs/w4a16-quant-opt-v1-output.txt` (v1: 14 configs, formats, calibration rules, storage, latency).
- `docs/W4A16-QUANT-OPT-V2.md` / `docs/w4a16-quant-opt-v2-report.json` / `docs/w4a16-quant-opt-v2-output.txt` (v2: GPTQ/AWQ/tail-KL, tail/logit metrics, calibration-split diagnostics, storage).
- `docs/W4A16-QUANT-OPT-V3.md` / `docs/w4a16-v3-frozen-candidate.json` / `docs/w4a16-v3-independent-validation-report.json` / `docs/w4a16-v3-independent-validation-output.txt` / `docs/w4a16-v3-freeze-output.txt` / `docs/w4a16-v3-runtime-integration.json` / `docs/w4a16-v3-plugin-integration.json` / `docs/w4a16-v3-awq-export.json` (v3 freeze, validation, fusion, plugin).
- `docs/W4A16-QUANT-OPT-V4.md` / `docs/w4a16-v4-analysis-report.json` / `docs/w4a16-v4-analysis-output.txt` / `docs/w4a16-v4-v4-div2-w2ptb.json` / `docs/w4a16-v4-v4-div3-w2ptb-lit.json` / `docs/w4a16-v4-calibrate-output.txt` / `docs/w4a16-v4-candidates-report.json` / `docs/w4a16-v4-candidates-output.txt` / `docs/w4a16-v4-model-path-report.json` / `docs/w4a16-v4-model-path-output.txt` (v4 PTB diagnostic, domain-diverse calibration, candidate evaluation, model-path validation).
- `docs/W4A16-QUANT-OPT-V5.md` / `docs/w4a16-v5-experiment-report.json` / `docs/w4a16-v5-experiment-output.txt` (v5 E0–E4 calibration experiments, screening, E2 validation, decision).
- `docs/W4A16-TRANSFORMER-VALIDATION.md` / `docs/W4A16-SPEC.md` (architecture/projection shapes, format contract, planner/runtime context).
- `data/validation/README.md`, `data/v4-validation/README.md`, `data/v4-validation/provenance.json`, `data/calibration/v4/README.md`, `data/wikitext-2/README.md`, `data/wikitext-2-train/README.md` (corpus and calibration-slice provenance).
- `C:\Users\rr\Downloads\W4A16-NEXT-STEPS-PARALLEL-PLAN.md` (diagnostic plan scope, deliverables, decision rules, exclusions).
