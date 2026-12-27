# SCMU Shape/Layout/Mode-Aware Planner (W4A16, v1)

**Source:** `src/planner.blood` (C ABI in `build/bloodplugs.h`).
**Inputs:** static capability registry (`src/registry.blood`) + embedded measured profiles (`src/profiles.blood`, `src/profile_store.blood` generated from `profiles/gfx1031-w4a16.json`).
**Tests / log:** `python tests/test_planner_dll.py`, [`docs/planner-test-output.txt`](planner-test-output.txt).
**Related:** [`docs/KERNEL-REGISTRY.md`](KERNEL-REGISTRY.md), [`docs/PERFORMANCE-PROFILE.md`](PERFORMANCE-PROFILE.md).

The planner is a **pure host query**: it never calls `bloodplugs_init`, loads HIP, launches kernels, or modifies the existing production dispatch. It separates three questions:

1. **Capability (validity):** can a kernel execute this `(m,n,k,flags)` under its registry contract?
2. **Measurement (speed):** if an exact profile exists for this shape, layout and quantisation mode, which eligible kernel measured fastest?
3. **Fallback (safety):** when no exact measurement exists, use the existing production W4A16 policy rather than extrapolating or guessing.

Capability never implies preference; a profile never overrides capability; the planner never rewrites metadata layouts.

---

## 1. C ABI

```c
typedef struct bloodplugs_W4a16Plan {
    uint64_t m, n, k;
    double predicted_ms;         /* exact profile median_ms; 0.0 on fallback */
    double variance_pct;         /* exact profile range/median %; 0.0 on fallback */
    uint32_t kernel_id;          /* chosen registry kernel id (12..19 for W4A16) */
    uint32_t kernel_flags;       /* request flags: bits 0-1 mode, bit 2 metadata row */
    uint32_t arithmetic;         /* ARITH_W4A16 = 4 */
    uint32_t execution;          /* EXEC_GEMM / EXEC_BATCHED_GEMV / EXEC_SMALL_M_GEMM */
    uint32_t quant_mode;         /* 0 unsigned, 1 symmetric, 2 signed two's-complement */
    uint32_t meta_layout;        /* 1 transposed [K/32,N], 2 row-major [N,K/32] */
    uint32_t status;             /* 1 opt_in, 2 experimental */
    uint32_t embedded;           /* 1 = loadable by plugin; 0 = isolated experimental candidate */
    uint32_t profile_index;      /* matching profile store index, or PLAN_NO_PROFILE (0xFFFFFFFF) */
    uint32_t match_kind;         /* 0 exact measured, 1 production-policy fallback */
    uint32_t candidates_considered;
    uint32_t candidates_rejected;
    uint32_t policy;             /* policy used for this plan */
} bloodplugs_W4a16Plan;          /* sizeof == 96, alignof == 8 */

int32_t bloodplugs_plan_w4a16(uint64_t m, uint64_t n, uint64_t k,
                              uint64_t group_size, uint64_t flags,
                              uint64_t policy, bloodplugs_W4a16Plan *out);
```

Returns `0` on success (including fallback), `-1` (`ERR_ARGS`) for invalid shape/group/flags/policy or a row-major M≥5 request without a fallback path, `-8` (`ERR_NOT_FOUND`) only if a registry entry is unexpectedly missing. `group_size` must be 32, `K ≥ 32` and `K % 32 == 0`, `m,n ≥ 1`, `flags` 0..7 with mode ≠ 3.

Policies:

| Policy | Value | Eligible candidates | Behavior |
|---|---:|---|---|
| `PLAN_POLICY_EMBEDDED_ONLY` | 0 | Only the kernel chosen by the existing production `select_w4_kernel` (12 GEMM or 13 GEMV) | Same accept/reject result as production (M≤4 with LDS fit + either metadata layout → GEMV; M≥5 transposed → GEMM; row-major M≥5 → `-1`). If an exact profile for that kernel/shape/flags exists, `match_kind=exact` and `predicted_ms` is filled; otherwise `match_kind=fallback` and `predicted_ms=0.0`. This is the default safe policy. |
| `PLAN_POLICY_ALLOW_EXPERIMENTAL` | 1 | All W4A16 registry kernels including validated isolated experimental candidates (14–19, `embedded=0`), filtered by `registry_supports(kernel_id,m,n,k,flags)==1` | Among exact `(m,n,k,flags)` profile matches on eligible kernels, select the lowest `median_ms` (ties: lower variance, then lower kernel id). If no exact profile exists, fall back to the production policy (transposed M≥5 → GEMM; row-major M≥5 with no measured candidate → `-1`); never extrapolate. |

`match_kind`: `PLAN_MATCH_EXACT_MEASURED=0`, `PLAN_MATCH_POLICY_FALLBACK=1`. `profile_index`: `PLAN_NO_PROFILE=0xFFFFFFFF` on fallback, otherwise an index into the embedded profile store (`bloodplugs_profile_get/profile_id`).

`candidates_considered` / `candidates_rejected`:

- In embedded-only mode: `considered` = number of exact profiles for the policy kernel (0 or 1), `rejected` = 0 (other kernels are not candidates under this policy).
- In allow-experimental mode: `considered` = exact `(m,n,k,flags)` profiles whose kernel is eligible and capability-valid; `rejected` = exact matches skipped because the kernel was not eligible/capability-valid (currently 0 in the W4A16 profile set). Fallback with no exact matches reports `0/0`.

---

## 2. Selection behavior on the measured profile set

Commands: `python tests/test_planner_dll.py` (raw log [`docs/planner-test-output.txt`](planner-test-output.txt)).

Representative results (mode 1 symmetric unless noted; `flags = mode | (4 if row metadata)`):

| Shape (M×N×K) | flags | Policy | Chosen kernel | embedded | Match | predicted_ms | Considered | Why |
|---|---|---:|---|---:|---|---:|---:|---|
| 1×4096×4096 | 5 | embedded | 13 GEMV | 1 | exact | 0.0358 | 1 | production GEMV; measured row-major profile |
| 1×4096×4096 | 1 | embedded | 13 GEMV | 1 | fallback | 0.0 | 0 | transposed decode has no stored profile; policy picks GEMV |
| 4×4096×4096 | 5 | embedded | 13 GEMV | 1 | exact | 0.1126 | 1 | production GEMV |
| 8×4096×4096 | 1 | embedded | 12 GEMM | 1 | exact | 0.2212 | 1 | production M=8 GEMM (unchanged) |
| 8×4096×4096 | 5 | embedded | — | — | rc=-1 | — | 0 | row-major M≥5 rejected by production policy |
| 16×4096×4096 | 1 | embedded | 12 GEMM | 1 | exact | 0.2205 | 1 | 64×64 GEMM |
| 8×4096×4096 | 5 | allow-exp | 14 chunk256 | 0 | exact | 0.0949 | 7 | fastest measured: chunk256 (row) vs chunk512/1024/2048, small-M 16×64/32×64, GEMV |
| 8×11008×4096 | 5 | allow-exp | 14 chunk256 | 0 | exact | 0.1891 | 5 | chunk256 row beats chunk512/1024/2048 and GEMV |
| 8×4096×11008 | 5 | allow-exp | 14 chunk256 | 0 | exact | 0.2292 | 4 | chunk256 row beats other chunks |
| 8×4096×4096 | 1 | allow-exp | 16 chunk1024 | 0 | exact | 0.1226 | 4 | transposed metadata: only chunk1024 was measured transposed (chunk256/512/2048 transposed are unmeasured → not chosen) |
| 8×11008×4096 | 1 | allow-exp | 16 chunk1024 | 0 | exact | 0.2574 | 2 | chunk1024 transposed vs W4A16 GEMM |
| 8×4096×11008 | 1 | allow-exp | 16 chunk1024 | 0 | exact | 0.2920 | 2 | chunk1024 transposed vs W4A16 GEMM |
| 16×4096×4096 | 1 | allow-exp | 18 16×64 | 0 | exact | 0.1679 | 3 | small-M 16×64 beats 32×64 and 64×64 |
| 32×4096×4096 | 1 | allow-exp | 19 32×64 | 0 | exact | 0.1869 | 3 | 32×64 wins at M=32 |
| 64×4096×4096 | 1 | allow-exp | 12 64×64 | 1 | exact | 0.2278 | 3 | control wins at M=64 |
| 64×4096×4096 | 5 | allow-exp | 19 32×64 | 0 | exact | 0.3133 | 2 | row-major: 32×64 row beats 16×64 row (64×64 row unsupported) |
| 16×4096×4096 | 2 | allow-exp | 19 32×64 | 0 | exact | 0.1849 | 3 | mode 2 measured: 32×64 beats 16×64's 0.2092 |
| 32×4096×4096 | 0 | allow-exp | 19 32×64 | 0 | exact | 0.2033 | 3 | mode 0 measured: 32×64 beats 16×64/64×64 |
| 8×512×4096 | 1 | allow-exp | 12 GEMM | 1 | fallback | 0.0 | 0 | no exact profile; production policy fallback |
| 8×512×4096 | 5 | allow-exp | — | — | rc=-1 | — | 0 | no exact measured row candidate; fallback rejects row-major M≥5 |

Key layout observation: **the planner is layout-aware, not just shape-aware.** At M=8 transposed metadata it selects chunk1024 transposed (`0.1226 ms`) rather than chunk256 (`0.0949 ms` row), because chunk256 transposed was never measured and the planner never extrapolates or silently converts metadata. All 102 unique `(shape, flags)` groups in the 489-record embedded profile set (66 canonical synthetic + 423 real-model transformer records) were checked: the planner returns an exact candidate at least as fast as every measured record in the group and capability-valid for every chosen kernel.

### 2.1 Real-model transformer calibration (Llama-3.2-1B, 4K/8K)

Formal real-model validation (`docs/W4A16-TRANSFORMER-VALIDATION.md`) tested 90 workloads (5 projections × M=1,2,4,8,128,512,2048,4096,8192 × 2 layouts) with real layer-0 weights:

- **Before calibration (66-record store):** only 1/60 valid workloads had an exact shape match; 59/60 were recorded **unmeasured** (`predicted_ms=null`, policy fallback), 30 row-major M≥5 rejected. No extrapolation.
- **After calibration (adding 423 raw-sample records via the harness-emitted profile document):** allow-experimental predicted **90/90** workloads exactly, median `E_prediction` **0.67%**, max **37.6%** (decode noise outlier), selected fastest **86/90**, within 1% **88/90**, max selected/fastest **1.101×**; prefill **50/50** fastest, median error 0.31%. Embedded-only: 60/60 exact, median 0.93%, max selected/fastest 3.72× (production GEMV vs chunk1024 on row-major M=4 Down).
- **Decisions:** M=1 GEMV k13 everywhere; M=2–8 decode chunk kernels win most projections; M=128–8192 transposed production k12 64×64 GEMM wins all projections; row-major prefill executes only experimental k19 and is slower than transposed k12. Unknown shapes (e.g., M=16 on Llama shapes) still correctly return unmeasured/fallback.

---

## 3. Production integration status

- **Production dispatch is unchanged.** `bloodplugs_w4a16_select_kernel(8,4096,4096,32,1)` still returns `12` (GEMM); `(…,flags=5)` still returns `-1`; `launch_w4a16` and the embedded blobs (`src/kernel_blob.blood`, `src/w4a16_blob.blood`) are untouched. The planner currently exposes the recommended candidate (including isolated experimental winners with `embedded=0`) and predicted latency.
- **Promotion is a separate approved change.** Before production can execute a planner recommendation with `embedded=0`, the winning kernel must be added to an embedded module, given a bridge kernel id/launch path, validated through the C ABI, and the production selector updated with explicit approval. Until then, callers using embedded-only policy get today's production behavior (plus measured predictions where profiles exist).
- **Planner limits:** exact shape/flags matching only (no interpolation/extrapolation), W4A16 only, one device profile (`gfx1031`) in the current store; selection ranks median (ties break on variance then kernel id). The real-model validation shows this is a calibrated exact-shape lookup, not a generalizing cost model: median error <1% on measured shapes, with run-to-run variance outliers up to 37.6% and four close decode selection misses (worst 1.10×). Extending to INT4/FP16 and a predictive cost model for unseen shapes is subsequent work.

---

## 4. Tests

`tests/test_planner_dll.py` (pure metadata; no GPU init) covers:

- 20 embedded-only cases against `bloodplugs_w4a16_select_kernel` (same return code or same kernel id; exact vs fallback prediction).
- 20 policy-decision cases with expected kernel id, predicted latency, match kind, embedded flag and considered count, including mode 0/1/2 and both metadata layouts.
- 8 invalid-argument rejections (M=0, N=0, K=16/48, group=16, flags=8, mode=3, policy=2).
- All 102 unique `(shape, flags)` groups across the 489 embedded profiles: planner returns an exact candidate no slower than any measured profile in the group, capability-valid for the chosen kernel, and consistent with the requested metadata layout.
- Production selector spot checks (M=8 transposed → 12; row-major M≥5 → -1; etc.).
- Blood-native planner tests in `src/planner.blood` (`blood test` runs 15 tests total).
