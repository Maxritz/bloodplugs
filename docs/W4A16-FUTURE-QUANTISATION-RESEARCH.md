# W4A16 Future Quantisation Research (Research Only, No Implementation)

**Status:** research-only notes; W4A16 research is frozen (see [`W4A16-RESEARCH-FREEZE.md`](W4A16-RESEARCH-FREEZE.md)). **No v6 implementation, no GPU run, no production/format/kernel changes, and no D2 evaluation are authorised by this document.** It records the directions requested after the v5/diagnostic freeze and defers all implementation until a hypothesis has measurable expected benefits and a pre-frozen protocol.

## Why these directions, and what they are not

The post-v5 D1 error-propagation diagnostic showed broad, early, distributed 4-bit error accumulation across all 16 layers (69.9% of final absolute hidden error before L15; L15 amplifies existing error) and large local projection errors across all five projections (mean relative RMS: Down 20.94%, O 18.92%, Up 16.58%, Gate 11.05%, QKV 6.33%), with only a modest rare/unseen-token association (`docs/W4A16-ERROR-PROPAGATION-INVESTIGATION.md`). Frozen v3 `combined-kl-g32` remains the research reference. E2 adaptive clipping remains the best v5 calibration experiment but is not promoted. **None of the three directions below is preselected or implemented.**

These directions are explicitly **not** another W4A16 parameter sweep: no AWQ-alpha search, no clipping-threshold search, no O/Down-only recalibration, no selective outlier-residual path using the expensive v5 E4 implementation, no larger calibration sweep to improve D1 numbers, no automatic promotion.

## Workstream C — three research-only directions

### 1. Orthogonal channel transformations
- **Hypothesis:** an orthogonal mixing `Q` (`Q^T Q = I`) before 4-bit quantisation can spread channel outliers and reduce group-wise quantisation error while preserving total L2 energy; folding `Q` into adjacent operations (RMSNorm output / attention head store / SiLU-mul) could avoid extra runtime launches.
- **Invariants / constraints:** `(W Q^T)(Q x) = W x` before quantisation; G=32 asymmetric group quantisation and AWQ diagonal scales are not invariant under general mixing, so quantisation/AWQ must be refit in the rotated basis. Per-head O rotations are foldable; general Down rotations do not commute with `SiLU(gate)*up`; dense rotations exceed no-bloat limits.
- **What must be shown before any implementation:** D1/calibration evidence that channel/group outlier concentration is a material, localisable error source; offline simulation showing a foldable transform reduces quantisation error under the frozen format; a folding design per projection with no material extra launches/memory; storage/runtime budget; explicit scope approval. See detailed feasibility notes in [`w4a16-hypothesis-feasibility.md`](w4a16-hypothesis-feasibility.md) §3.1.

### 2. Selective mixed-precision allocation
- **Hypothesis:** allocate higher precision to a small subset of sensitive layers or projections rather than uniformly upgrading the model.
- **Invariants / constraints:** final-logit error is a propagated functional of per-layer perturbations, not additive in local RMS error; a late-layer step may be amplification of earlier errors rather than a localised cause. Current production W4 kernel supports only 4-bit mode 0/1/2 at G=32; mixed precision requires a new format/kernel/loader/selector pathway, which is outside current scope (no W4A8/W4A4, no full-precision runtime copies, no production changes). Illustrative derived costs: one fp16 layer ≈ +83.59 MB (13.73% of the 608.7 MB base); one 8-bit payload layer ≈ +22.77 MB (3.74%); one O projection at fp16 ≈ +5.77 MB; one Down projection at fp16 ≈ +23.06 MB (see feasibility §3.2).
- **What must be shown before any implementation:** D1-style diagnostics supporting concentration in a small subset of layers/projections (not observed as a dominant localized source in the current diagnostic: 69.9% of absolute error accumulated before L15), a controlled layer/projection replacement/intervention protocol quantifying end-to-end benefit per cost, agreed storage/runtime budget, and explicit scope/format/kernel authorisation.

### 3. Error-aware precision allocation across layers and projections
- **Hypothesis:** combine measured per-layer/per-projection error sensitivity with a precision/capacity allocation policy across all five projections and 16 layers (for example, allocating bits or scales to the operators that contribute most to final-logit divergence), instead of uniform bit-width per operator.
- **Invariants / constraints:** allocation must be based on end-to-end sensitivity/intervention evidence, not local RMS correlation alone; the diagnostic measured local errors and hidden/residual error propagation but did not perform projection injection/removal causal decomposition. Any allocation mechanism must respect no-bloat rules, avoid full-precision runtime weight copies and expensive per-token outlier paths, and remain separate from production until explicitly approved.
- **What must be shown before any implementation:** a frozen sensitivity methodology; evidence that allocation reduces final-logit KL/PPL/top-1 across domains at lower storage/runtime cost than uniform 4-bit; explicit format/engine implications; pre-registered protocol with a genuine blind confirmation corpus (D2 sealed, only after candidate freeze).

## Preserved controls and data policy

- Frozen v3 `combined-kl-g32` remains the reference; v5 reports/E2 and D1 diagnostic evidence are preserved; D1 is no longer blind confirmation material.
- **D2** (`data/error-propagation/d2-dolly-15k.*`, manifest SHA-256 `c3c11ce7…`) remains **sealed and unevaluated**. Do not use it for calibration, threshold selection, exploratory tuning or routine experimentation; open it only for one controlled evaluation of a future frozen candidate/protocol.
- No implementation is authorised by this research note; any future proposal must state measurable expected benefits and a frozen evaluation plan before code, format or production changes.
