# W4A16 Error-Propagation Investigation (post-v5 diagnostic)

**Status:** completed post-run analysis. **Decision under plan section 14:** **freeze W4A16 research** for this optimisation cycle (outcome 2). Frozen v3 `combined-kl-g32` remains the research reference; D2 is sealed and unevaluated; production promotion remains blocked; production INT4 c8, W4A16 blobs/selector/format/planner defaults and quantisation parameters are unchanged.

**Scope and guardrails:** one controlled diagnostic GPU run comparing Q8_0 reference with frozen v3 `combined-kl-g32` on D1, with diagnostic-only forward capture; no quantisation optimisation, no new AWQ-alpha/clipping/O-Down search, no W4A8/W4A4, no new sparse residual/outlier runtime path, no production/kernel changes, no full-precision runtime weights, no D2 evaluation, no automatic promotion.

**Artifacts:**
- Report: [`docs/w4a16-error-propagation-report.json`](w4a16-error-propagation-report.json) (schema-validated against [`docs/w4a16-error-propagation.schema.json`](w4a16-error-propagation.schema.json); 5.1 MB including capture manifest/records and per-layer details).
- Results CSV: [`docs/w4a16-error-propagation-results.csv`](w4a16-error-propagation-results.csv) (2,541,152 B; 1,408 layer-point rows + 16,376 token-logit rows; SHA-256 `54d50ffb…`).
- Run log: [`docs/w4a16-error-propagation-run.log`](w4a16-error-propagation-run.log).
- Synthetic schema example (not a model run): [`docs/w4a16-error-propagation-example-synthetic.json`](w4a16-error-propagation-example-synthetic.json).
- D1/D2: [`data/error-propagation/`](../data/error-propagation/) and [`README.md`](../data/error-propagation/README.md).
- Workstream D: [`w4a16-v1-v5-evidence-matrix.md`](w4a16-v1-v5-evidence-matrix.md), [`w4a16-hypothesis-feasibility.md`](w4a16-hypothesis-feasibility.md).
- Code/tests: `tests/w4a16_quality_native.py` (diagnostic-only `capture_hook` default `None`), `tests/w4a16_error_capture.py`, `tests/w4a16_error_corpora.py`, `tests/w4a16_error_diagnostic.py`, `tests/w4a16_error_report.py`, `tests/test_w4a16_error_capture.py`, `tests/test_w4a16_error_report.py`.

## 1. Datasets, models and frozen protocol

- **Reference:** Llama-3.2-1B-Instruct Q8_0 GGUF `D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, SHA-256 `432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3`, Q8_0-dequantised FP16 weights via `bloodplugs_dev_gemm_f16`.
- **Candidate:** frozen v3 `combined-kl-g32`, manifest [`docs/w4a16-v3-frozen-candidate.json`](w4a16-v3-frozen-candidate.json) (manifest SHA-256 recorded in report), 16 frozen layer files verified with layer SHA-256 and combined digest `f9e9ae946d3001a7…`; mode 0, G=32, 4-bit, existing W4A16 device API + evaluator AWQ scale path.
- **D1 (diagnostic corpus):** TinyStoriesV2-GPT4-valid from HF `roneneldan/TinyStories` (valid split, licence CDLA-Sharing-1.0), raw text SHA-256 `6874bae9…`, 22,502,601 B; first 16,384 tokens of the BOS-tokenized file (8 × 2,048 windows, 16,376 teacher-forced prediction rows). Manifest `data/error-propagation/d1-tinystories-v2-valid.manifest.json`; immutable tokenised input `d1-tinystories-v2-valid.tokens.json` (SHA-256 `14679611…`, slice IDs SHA-256 `cd7e4b3d…`). Outside the v1-v5 corpus history and held out from v5 fitting; **inspected during this diagnostic, so not blind confirmation data**.
- **D2 (sealed confirmation corpus):** Databricks Dolly 15k from HF `databricks/databricks-dolly-15k` (CC-BY-SA-3.0), deterministic flattening of instruction/context/response in file order, first 16,384 BOS-tokenized tokens (8 × 2,048 windows). Manifest `data/error-propagation/d2-dolly-15k.manifest.json`; **sealed and unevaluated** (`manifest_sha256` recorded in report; no D2 token was passed through either model and no D2 result exists). Intended only for a future frozen protocol after a materially different hypothesis.
- **Tokenizer:** Llama-3.2 via llama.cpp `llama-tokenize` 1.2.0-dev (build 13599, commit 06a0bf671); BOS included once.
- **Input alignment:** both paths receive identical token IDs per window; per-window token-ID SHA-256 recorded; teacher-forced mask rows 0..2046 (row r predicts token ids[r+1]); 8 × 2047 = 16,376 scored rows.
- **Frequency source (declared, independent of candidate outputs):** fixed pre-existing WikiText-2 train 16,384-token calibration slice (`data/wikitext-2-train/calibration.llama32.tokens.json`, SHA-256 `7d724165…`); buckets unseen=0, rare 1–4, mid 5–49, common ≥50.

## 2. Instrumentation, capture integrity and parity

`NativeModel.forward(..., capture_hook=None)` is diagnostic-only; when `capture_hook` is None, the normal inference path adds no synchronisation or capture work. Capture points (11 per layer; 16 layers × 11 × 8 windows = 1,408 records per variant):

- Hidden/residual: `layer_input`, `attn_residual_before_add`, `attn_residual_after_add`, `ffn_residual_before_add`, `ffn_residual_after_add`, `layer_output` (float16).
- Projection outputs: `qkv_output` (3072-wide), `o_output`, `gate_output` (8192), `up_output` (8192), `down_output` (float32).
- Every record carries variant, window, layer, point, shape, dtype, token count, byte size and SHA-256; coverage validation rejects missing/duplicate/misaligned records explicitly. **All 1,408/1,408 records per variant were captured, missing=0, duplicates=0, extra=0; layers 0–15 and all 5 projection points and 6 hidden points covered.** Full tensors are streamed into host metrics; a bounded raw fixture (first 4 tokens of window 0, all 176 points/layers per variant, 16 MiB budget) is stored under `build/w4a16_error_run/raw_fixture_{q8_ref,w4a16_v3}.npz` with SHA-256 in the report (7,125,387 B / 7,125,698 B).
- **Parity (instrumented vs uninstrumented, 64-token D1 prefix, logits shape [64, 128256], 8,208,384 entries per path):** Q8 `max_abs_diff = 0.0`, bit-exact; W4A16 `max_abs_diff = 0.0`, bit-exact; tolerance 1e-6. Parity passed for both paths.

## 3. Run conditions (single GPU, no competing GPU workloads)

GPU: AMD Radeon RX 6700 XT (gfx1031); driver `32.0.21045.29003`; ROCm hipconfig `7.18.26491-24f2d5fc1e`; evaluator `build/bloodplugs.dll` SHA-256 `d0f2e3c6…`, `build/w4a16_eval_ops_gfx1031.hsaco` SHA-256 `b2e2f78d…`; evaluator freeze commit `19c3543`. Model init + frozen v3 upload 16.5 s. Parity 0.67 s; D1 capture/compare/stats 228.6 s; **measured GPU-dependent work 229.3 s (3.8 min)**, total wall time 249.0 s (4.2 min), within the 30-min GPU target. GPU memory used after model+upload 6,101.5 MB / 12,868.1 MB; system RSS after model 2,690 MB, peak working set 7,707.7 MB.

## 4. Metric definitions (recorded in report)

- **RMS error:** RMS of element-wise `W4 − Q8`; **relative RMS:** `rms_error / max(Q8 reference RMS, eps)` with `eps = 1e-8`.
- **Cosine:** global cosine between flattened corresponding tensors plus per-token cosine mean/min/std across feature dimension.
- **KL:** `KL(Q8_ref || W4A16)` (direction explicit), temperature 1.0, full 128,256 vocabulary, stable log-softmax, rows 0..2046 per window.
- **Top-1 agreement:** fraction of scored rows with equal argmax token id.
- **First disagreement:** earliest teacher-forced row position where argmax IDs differ; sequences with none reported separately.
- Projection errors retained separately for QKV, O, Gate, Up, Down and per layer; never collapsed without retaining individual values. Per-token records are in the CSV; per-layer/per-window point aggregates and capture records/hashes are in the JSON.

## 5. D1 results

### 5.1 Final-logit metrics and first disagreement

| Metric | Value |
|---|---:|
| Scored rows (8 × 2047) | 16,376 |
| Q8_ref PPL / W4A16 PPL | 4.8684 / 4.9285 |
| ΔPPL | **+1.23%** |
| KL(Q8_ref \|\| W4A16) mean / median / p95 / max | **0.04016** / 0.02518 / 0.12268 / 2.6867 |
| Top-1 agreement | **90.02%** (14,742 / 16,376) |
| Sequences with no disagreement | 0 / 8 (fraction 0.0) |
| Mean matching prefix rows | 6.625 (first-disagreement row positions: 0, 7, 2, 21, 0, 2, 10, 11) |

D1 is a simple low-PPL synthetic-story corpus; frozen v3's aggregate numbers here would satisfy the lenient PPL/KL/top-1 thresholds if gates were applied (lenient is not production approval), while strict top-1 (<95%) fails. D1 is diagnostic and no longer blind; it is **not** a gate validation, confirmation, or promotion result.

### 5.2 Hidden-state trajectory (mean over 8 windows; full per-window values in report)

| Layer | Input rel % | Output abs RMS | Output rel % | Output cosine | Per-token cos min |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.00327 | 8.86 | 0.99607 | 0.98747 |
| 1 | 8.86 | 0.01267 | 4.21 | 0.99972 | 0.95298 |
| 2 | 4.21 | 0.01460 | 4.79 | 0.99942 | 0.93620 |
| 3 | 4.79 | 0.01681 | 5.45 | 0.99904 | 0.91761 |
| 4 | 5.45 | 0.01856 | 5.96 | 0.99872 | 0.91010 |
| 5 | 5.96 | 0.02049 | 6.50 | 0.99836 | 0.90026 |
| 6 | 6.50 | 0.02200 | 6.92 | 0.99803 | 0.89356 |
| 7 | 6.92 | 0.02357 | 7.33 | 0.99772 | 0.88230 |
| 8 | 7.33 | 0.02567 | 7.80 | 0.99733 | 0.88938 |
| 9 | 7.80 | 0.02883 | 8.37 | 0.99679 | 0.89031 |
| 10 | 8.37 | 0.03207 | 8.98 | 0.99618 | 0.88633 |
| 11 | 8.98 | 0.03742 | 9.77 | 0.99537 | 0.88536 |
| 12 | 9.77 | 0.04437 | 10.74 | 0.99431 | 0.88160 |
| 13 | 10.74 | 0.05413 | 11.93 | 0.99290 | 0.87864 |
| 14 | 11.93 | 0.06752 | 13.25 | 0.99120 | 0.85833 |
| 15 | 13.25 | 0.09663 | 17.39 | 0.98498 | 0.79964 |

- Absolute output RMS error grows monotonically at every layer: 0.00327 → 0.01267 → … → 0.06752 (L14) → 0.09663 (L15).
- Relative output error starts at 8.86% at L0, dips to 4.21% at L1 while absolute error grows (hidden-state magnitude increases), rises steadily from L2 (4.79%) to L14 (13.25%), then steps +4.14 pp to 17.39% at L15. Per-window L15 relative error is 16.80–18.11%; absolute 0.0947–0.0991.
- L15's absolute increment is 0.02911 = **30.1%** of final absolute hidden error; **69.9%** accumulated before L15 across the earlier layers.

### 5.3 Residual-stream and residual-add increments (mean relative error, %; abs RMS in parentheses)

| Layer | Attn before → after add | FFN before → after add | Layer output |
|---:|---:|---:|---:|
| 0 | 0.00 → 5.35 (0.0000→0.0014) | 5.35 → 8.86 (0.0014→0.0033) | 8.86 |
| 1 | 8.86 → 9.64 (0.0033→0.0045) | 9.64 → 4.21 (0.0045→0.0127) | 4.21 |
| 2 | 4.21 → 4.47 | 4.47 → 4.79 | 4.79 |
| 3 | 4.79 → 5.22 | 5.22 → 5.45 | 5.45 |
| 4 | 5.45 → 5.99 | 5.99 → 5.96 | 5.96 |
| 5 | 5.96 → 6.52 | 6.52 → 6.50 | 6.50 |
| 6 | 6.50 → 7.19 | 7.19 → 6.92 | 6.92 |
| 7 | 6.92 → 7.69 | 7.69 → 7.33 | 7.33 |
| 8 | 7.33 → 8.11 | 8.11 → 7.80 | 7.80 |
| 9 | 7.80 → 8.53 | 8.53 → 8.37 | 8.37 |
| 10 | 8.37 → 8.84 | 8.84 → 8.98 | 8.98 |
| 11 | 8.98 → 9.38 | 9.38 → 9.77 | 9.77 |
| 12 | 9.77 → 9.94 | 9.94 → 10.74 | 10.74 |
| 13 | 10.74 → 10.93 | 10.93 → 11.93 | 11.93 |
| 14 | 11.93 → 11.88 | 11.88 → 13.25 | 13.25 |
| 15 | 13.25 → 12.92 | 12.92 → 17.39 (0.0698→0.0966) | 17.39 |

Both attention and FFN residual additions contribute across layers; relative values can decrease when the residual-stream scale grows, so absolute increments are reported alongside relative (see report `layer_metrics.residual_stream` with both metrics and per-window values). The largest single residual step is L15's FFN addition (+4.47 pp relative; absolute 0.0698→0.0966).

### 5.4 Local projection reconstruction error (mean over 16 layers × 8 windows)

| Projection | RMS abs | RMS rel % | Global cosine | Per-token cos mean / min | Max layer mean rel % | Min layer mean rel % |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 0.10974 | 6.33 | 0.99785 | 0.99786 / 0.98304 | L8 8.32 | L0 1.69 |
| O | 0.01134 | 18.92 | 0.98116 | 0.98088 / 0.91020 | L10 24.57 | L0 6.64 |
| Gate | 0.06043 | 11.05 | 0.99383 | 0.99360 / 0.94245 | L13 13.14 | L0 8.52 |
| Up | 0.04724 | 16.58 | 0.98583 | 0.98566 / 0.91399 | L8 19.95 | L0 9.81 |
| Down | 0.02129 | 20.94 | 0.97602 | 0.97450 / 0.85203 | L6 27.31 | L1 4.13 |

Per-layer projection relative error means (QKV / O / Gate / Up / Down %) are retained in report `projection_metrics.per_projection.*.per_layer` and in the CSV. All five projections show substantial error across many layers; at L15 local means are lower (6.81 / 16.44 / 12.44 / 10.45 / 11.69%) than several earlier layers even though the L15 hidden-output step occurs there.

### 5.5 Token-frequency buckets (declared independent source)

| Bucket | Rows | Fraction | Mean KL(Q8\|\|W4) | Mean NLL Q8 / W4 | Top-1 % | Mean source frequency |
|---|---:|---:|---:|---:|---:|---:|
| unseen (0) | 6,402 | 39.09% | 0.04848 | 1.9453 / 1.9630 | 88.96 | 0 |
| rare (1–4) | 2,870 | 17.53% | 0.04325 | 1.9141 / 1.9362 | 88.71 | 2.10 |
| mid (5–49) | 2,667 | 16.29% | 0.03620 | 1.4369 / 1.4420 | 90.25 | 17.31 |
| common (≥50) | 4,437 | 27.10% | 0.02854 | 0.9331 / 0.9354 | 92.27 | 250.83 |

Rare/unseen target tokens have higher mean KL and lower top-1 than common tokens, but all buckets diverge; the largest per-token KL rows (up to 2.6867) are unseen target IDs (e.g. 8862, 91, 728). Per-token records with target IDs, source counts, buckets, KL, NLL and top-1 IDs are in the CSV.

## 6. Answers to the diagnostic questions

1. **Gradual accumulation or concentrated?** Broad, distributed accumulation across all layers with a late amplification step at L15. Absolute hidden-output error grows every layer (0.00327→0.09663); relative error rises steadily from L2 (4.79%) to L14 (13.25%) and steps to 17.39% at L15; 69.9% of final absolute error accumulated before L15. No small subset of layers dominates.
2. **Which projections contribute most?** By mean local relative output error the order is **Down (20.94%) > O (18.92%) > Up (16.58%) > Gate (11.05%) > QKV (6.33%)**; all five are substantial across layers. This is local reconstruction error on the same inputs, not a causal decomposition of final-logit divergence; no single projection's error was isolated by intervention.
3. **Steady growth or sudden step?** Both: monotonic absolute accumulation across layers, steady relative growth after L1, and an additional step at L15 (+4.14 pp relative; +30.1% of final absolute error), most visible in the L15 FFN residual addition. Early relative dip at L1 is a residual-scale effect (absolute error grows).
4. **Rare/unusual tokens disproportionately affected?** Associatively yes but modestly and not exclusively: unseen/rare mean KL 0.0485/0.0433 vs common 0.0285; top-1 88.96/88.71% vs 92.27%; all buckets diverge and common tokens remain a large share of divergence (27.1% of rows).
5. **Where do predictions first disagree?** Every one of the 8 windows has a first disagreement; mean matching prefix is 6.625 rows out of 2,047 (0/8 sequences with no disagreement); earliest positions are 0, 7, 2, 21, 0, 2, 10, 11.
6. **Local reconstruction, residual propagation, or broader activation-distribution shift?** The measured pattern is dominated by local projection reconstruction error present from layer 0 and broadly distributed, propagating/accumulating through residual additions (especially FFN residual additions and L15), with a token-frequency association on top. D1 does not causally separate activation-distribution shift from local reconstruction/propagation; it does not identify one localized projection/layer or rare-token subpopulation as the sole source.

## 7. Observations vs interpretations vs unresolved questions

**Observations** are the measured numbers and integrity facts in sections 1–5 and the report's top-level `observations` list (including parity, capture completeness, hash-verified corpora/models, run timing/memory). They are the primary evidence.

**Interpretations** (explicitly not causal proof; report top-level `interpretations`):
- Broad early accumulation across all 16 layers with a late L15 amplification step is consistent with distributed 4-bit representation/quantisation error accumulation, not a localized layer defect; layer-sensitive precision allocation would need many layers and its storage/runtime cost (one fp16 layer +83.59 MB = 13.73% of base, derived in Workstream D) is not justified and conflicts with current scope.
- The large local errors across Down/O/Up/Gate/QKV and the distributed residual propagation do not support selecting a single projection or a narrow O/Down-only fix; prior O/Down experiments (v4/v5) already failed cross-domain gates.
- Rare/unseen token association is real but modest and not exclusive; prior domain-diverse/robust/clipped calibration and outlier-protection attempts (v4/v5) did not clear cross-domain gates or incurred unjustified runtime cost. D1 does not provide a materially different, specific, low-cost activation-distribution remedy.
- D1's aggregate lenient-like numbers on simple TinyStoriesV2 (PPL +1.23%, KL 0.0402, top-1 90.02%) versus prior PTB/Gutenberg failures illustrates corpus dependence; it is not blind confirmation or promotion evidence and strict fails.

**Unresolved questions** (report top-level `unresolved_questions`): no layer-replacement/projection-injection causal decomposition; only one diagnostic corpus and limited independent frequency source; per-projection input activations/calibration-vs-D1 covariance not captured for all projections; per-token hidden-state metrics not persisted for every token/layer (streamed aggregates + bounded raw fixture + per-token logit CSV); D2 remains sealed and unevaluated.

## 8. Final decision and next conditions

Per plan section 14 choose **outcome 2: freeze W4A16 research** for this optimisation cycle.

- **Reason:** D1 shows diffuse/early representation-wide error (absolute hidden error accumulates across all layers; 69.9% before L15; all five projections show large local errors; rare-token association is modest) with no single localized, testable source and no plausible bounded remedy within current storage/runtime and scope limits. Prior calibration/outlier/clipping avenues did not pass cross-domain gates. A new optimisation cycle is not justified by this evidence.
- **Actions:** frozen v3 `combined-kl-g32` retained as reference; complete evidence/v1-v5 matrix/feasibility analysis retained; D1 is now inspected and non-blind; **D2 remains sealed and unevaluated**; production INT4 c8, W4A16 blobs/selector/format/planner defaults and quantisation parameters unchanged; no automatic promotion; do not start v6 by default.
- **Conditions to reopen:** only a materially different hypothesis with a frozen protocol, explicit cost limits within future scope, and a genuinely new blind confirmation corpus (D2 may be opened only after that future candidate/protocol freeze; it must not be used to select or tune this diagnostic phase).

## 9. Verification and deviations

- Tests: `tests/test_w4a16_error_capture.py` PASS (capture points, fixture coverage, bounded raw retention, missing/duplicate/misaligned errors, metric definitions, KL direction/masking, parity fields, diagnostic flag]; `tests/test_w4a16_error_report.py` PASS (D1/D2 manifests/hashes/sealed status, aggregation/joining, final-logit/first-disagreement, frequency buckets, schema negative cases, synthetic example, live report/CSV/log/raw references). Existing v3/v4/v5/quality report tests and production checks remain PASS.
- Deviations recorded in report `run_status.deviations_from_plan`: full raw tensors are streamed/hashed to per-window/per-layer metrics with only a bounded raw fixture persisted; frequency source is the fixed pre-existing 16k WikiText-2 train calibration slice (independent of candidate outputs); GPU time is measured elapsed GPU-dependent work excluding model load/upload, with wall time recorded separately.
