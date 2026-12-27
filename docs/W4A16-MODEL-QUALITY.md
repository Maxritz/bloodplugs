# W4A16 Model-Quality Evaluation (native HIP/Blood path)

**Scope:** testing/measurement only — no production dispatch or blob changes. Temporary dequantisation in the evaluation harness is allowed; production code must keep weights in their native quantised format (see §5).

**Harness:** [`tests/w4a16_quality_native.py`](../tests/w4a16_quality_native.py) (no PyTorch; Python ctypes/NumPy orchestration)
**Kernels:** [`kernels/w4a16_eval_ops.hip`](../kernels/w4a16_eval_ops.hip) (RMSNorm, NORM RoPE/head pack, causal softmax, SiLU-mul, residual add, embedding gather, NLL/KL/top-5)
**Report:** [`docs/w4a16-quality-native-report.json`](w4a16-quality-native-report.json) · **raw log:** [`docs/w4a16-quality-native-output.txt`](w4a16-quality-native-output.txt)

## 1. Test design

| Item | Value |
|---|---|
| Model | Llama-3.2-1B-Instruct Q8_0 (`D:\Llama-3.2-1B-Instruct-Q8_0.gguf`, SHA-256 `432f310a…`), 16 layers, hidden 2048, FFN 8192, 32 heads / 8 KV, head_dim 64, vocab 128256 |
| Corpus | WikiText-2 test split (raw text, 1,256,449 B, SHA-256 `d790b833…`), hosted copy from pytorch/examples, saved at `data/wikitext-2/test.txt` |
| Tokenizer | Llama-3.2 tokenizer via `llama.cpp` `llama-tokenize` 1.2.0-dev build 13599; whole corpus tokenized once with BOS (299,668 tokens) |
| Evaluation slice | first 32,768 tokens → 16 non-overlapping windows × context 2048; each window predicts positions 1..2047 → **32,752 predicted tokens** |
| Reference (`q8_ref`) | Q8_0 GGUF weights dequantised to FP16 for testing; all 16 layers' projections via `bloodplugs_dev_gemm_f16`; embeddings/LM head/norms identical across variants |
| W4A16 variant | all 16 layers' QKV / Attention-out / Gate / Up / Down projections quantised with canonical symmetric mode 1, G=32, pair-interleaved packing + transposed FP16 scales; projections via `bloodplugs_dev_gemm_w4a16_ex`; embeddings/LM head/norms kept Q8_0-dequantised FP16 |
| Forward | native HIP/Blood only (no PyTorch): attention per head uses `bloodplugs_dev_gemm_f16` (QK^T and PV) + helper softmax; logits via tied `token_embd` through `dev_gemm_f16`; NLL/KL/top-5 computed on GPU ([`eval_logit_stats_kernel`], [`eval_top5_kernel`]) |
| External cross-check | `llama-perplexity` 1.2.0-dev build 13599 native Q8_0 kernels under its v1 protocol (per-window BOS replacement, last 1023 predictions of each 2048-token window scored); harness reproduces the protocol with Q8_ref: final cumulative PPL **11.4772 vs 11.4751** (0.018% diff; max per-chunk cumulative diff 0.068%, 16/16 chunks < 0.07%) |
| Timing | engine run: model load + buffers ~20 s; 16 windows × (Q8 + W4 forward + stats) ~19 s; full evaluation including layer-wise + 4×16 greedy tokens + cross-check **97.4 s** (llama.cpp cross-check alone 8.0 s) |

**RoPE fix during bring-up:** the first native run produced implausible PPL (~1668). Root cause: the helper rotated RoPE pairs as NeoX half-split `(i, i+32)`, while GGUF-format Llama uses `LLAMA_ROPE_TYPE_NORM` consecutive pairs `(2i, 2i+1)` after conversion (`llama-model.cpp`). Fixed in `eval_rope_pack_qk_kernel`; GPU forward then matched an independent NumPy CPU forward layer-by-layer (hidden cosine ≥ 0.99999, top-1 IDs identical). All numbers below are after the fix.

## 2. Held-out results (Q8_0 reference vs W4A16 symmetric G=32)

| Metric | Q8_0 reference | W4A16 G=32 | Delta |
|---|---:|---:|---:|
| Mean NLL (32,752 tokens) | 2.5463 | 2.6973 | **+0.1509** |
| Perplexity | **12.7604** | **14.8393** | +2.0789 (**+16.29%**) |
| Mean KL(Q8 ‖ W4) | — | **0.13919 nats** | median 0.09987, p95 0.40420, max 4.6274 |
| Top-1 agreement | — | **81.38%** | — |
| Top-5 overlap (mean set intersection / 5) | — | **78.70%** | — |
| Top-5 set exact match | — | **24.37%** | — |

Per-window NLL/KL/top-1 ranges: Q8 NLL 2.17–2.84, W4 NLL 2.30–3.00, KL 0.109–0.168, top-1 78.9–84.8% across all 16 windows (stable, no single-window anomaly).

*Reference caveat and external validation:* the Q8_0 reference is a matched-forward FP16 reinterpretation of the Q8_0 weights (to isolate projection quantisation with identical code/attention/embeddings), so its PPL is not directly comparable to llama.cpp's default number: llama.cpp v1 perplexity scores only the last 1023 predictions per window and replaces every window's first token with BOS, whereas the main table scores all 2047 predictions per window over the continuous corpus. Running the Q8_ref forward under llama.cpp's exact v1 protocol reproduces llama.cpp's native Q8_0 result: final cumulative PPL **11.4772** vs **11.4751** (0.018% relative difference; maximum cumulative difference across the 16 chunks 0.068%). The forward stack is therefore validated against llama.cpp's native Q8_0 implementation, not just against NumPy.

## 3. Layer-wise error (window 0, 2048 tokens)

Hidden-state residual error (W4A16 vs Q8 reference, layer output residual stream): after the first layer (11.20%) it drops to 5.81% at L1 and then grows monotonically with depth to 32.73% at L15:

| Layer | RMS relative | Cosine |
|---:|---:|---:|
| 0 | 11.20% | 0.99378 |
| 1 | 5.81% | 0.99850 |
| 2 | 6.90% | 0.99781 |
| 3 | 8.02% | 0.99696 |
| 4 | 9.36% | 0.99576 |
| 5 | 9.89% | 0.99528 |
| 6 | 10.47% | 0.99467 |
| 7 | 10.99% | 0.99411 |
| 8 | 11.52% | 0.99350 |
| 9 | 12.46% | 0.99233 |
| 10 | 13.09% | 0.99152 |
| 11 | 14.59% | 0.98937 |
| 12 | 16.28% | 0.98670 |
| 13 | 18.44% | 0.98287 |
| 14 | 21.38% | 0.97691 |
| 15 | 32.73% | 0.95099 |

Direct per-projection output error (W4A16 on the **same** Q8 layer input, averaged over 16 layers):

| Projection | Mean RMS rel | Max RMS rel | Mean cosine | Min cosine | Max abs err |
|---|---:|---:|---:|---:|---:|
| QKV | **3.45%** | 4.22% | 0.99939 | 0.99911 | 0.723 |
| Attention output (`o`) | **10.38%** | 13.48% | 0.99449 | 0.99105 | 0.507 |
| Gate | 6.09% | 7.78% | 0.99811 | 0.99699 | 1.493 |
| Up | 8.93% | 9.68% | 0.99598 | 0.99536 | 1.456 |
| Down | 9.27% | 11.04% | 0.99560 | 0.99396 | 4.810 |

**Sensitive projections:** Attention-output (largest output-error %) and Down (largest absolute error and similar high RMS); Up/Gate are intermediate; QKV is the most tolerant. Hidden error compounds through layers, so quality-preserving work should prioritise the O and Down projections (or better group-32 quantisation / mixed precision) first.

## 4. Sequence-level evaluation (greedy, 4 prompts × 16 tokens, raw completion prompts)

| Prompt | Matching prefix | Token agreement | First divergence |
|---|---:|---:|---:|
| `The capital of France is` | 2/16 | 12.5% | 2 |
| `Once upon a time, a small robot … One day,` | 6/16 | 37.5% | 6 |
| `Explain in simple terms why the sky is blue:` | 0/16 | 0.0% | 0 |
| `Write a Python function that adds two numbers: …` | 7/16 | 43.8% | 7 |
| **Mean** | **3.75/16** | **23.4%** | — |

No prompt matched exactly; after 2–7 tokens greedy trajectories diverge. This is consistent with the 81.4% teacher-forced top-1 agreement compounding over autoregressive steps.

## 5. Verdict and no-bloat architecture rule

**Quality gate: NOT PASSED for the current naive symmetric G=32 quantiser.** The Q8_ref forward is externally validated against llama.cpp native Q8_0 (0.018% final PPL difference under the identical protocol), so the measured gap is attributable to W4A16 projection quantisation, not harness error. W4A16 roughly preserves local prediction (top-1 81.4%, KL 0.139) but increases PPL by **16.3%** and greedy sequences diverge early. It is not production-ready; improve quantisation quality before promoting kernels.

**No-bloat requirement for actual use (`bloodplugs.dll`):**

- The evaluation harness dequantises Q8_0 weights to FP16 temporarily for testing only. That is **not** the production design.
- Production loading must consume quantised tensors **in place**: a Q8_0 model stays Q8_0; W4A16 models store only packed 4-bit weights + FP16 scales/zeros metadata (~4.5 bpw, the allowed reduction), with dequantisation fused inside kernels/LDS — **no full-model FP16/FP32 weight copies in RAM or VRAM**, no hidden FP16 assembly buffers.
- The DLL must eventually expose native paths for the quant formats it accepts (e.g. Q8_0 matmul for the reference/engine path as well as W4A16) so callers do not need to dequantise the model themselves.
- Evaluation-only temporary buffers/approaches must never leak into production dispatch or weight loading.

**Next quality work (needed before promotion):** improve group-32 weight quantisation (MSE-optimal clipping/scales, modes 0/2 comparison, possibly mixed precision for O/Down), re-run this harness, and compare against the validated Q8_ref baseline. Torch/ROCm is installed (`2.17.0a0+rocm10.4.0a20261205`, HIP 7.18.26484, RX 6700 XT available) and may be used as an optional test-only probe; the committed evaluator is native HIP/Blood (no torch).
