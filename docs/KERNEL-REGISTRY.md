# SCMU Kernel Capability Registry (v1)

**Source of truth:** `src/registry.blood` (C ABI generated into `build/bloodplugs.h`).
**Tests:** `python tests/test_registry_profile.py` (log: [`docs/registry-profile-test-output.txt`](registry-profile-test-output.txt)).
**Related:** measured performance is stored separately — see [`docs/PERFORMANCE-PROFILE.md`](PERFORMANCE-PROFILE.md) (489-record W4A16 profile set: 66 canonical + 423 real-model transformer records, embedded via `src/profiles.blood` / `src/profile_store.blood`; `bloodplugs_profile_count/get/id/samples_copy` C ABI). The planner that consumes both: [`docs/SCMU-PLANNER.md`](SCMU-PLANNER.md).

The registry declares **what a kernel can execute** under its contract. It does not declare what the dispatcher prefers. Capability is pure host metadata: reading it does not call `bloodplugs_init`, load HIP, initialise the GPU, or enable the W4A16 feature flag.

> Capability ≠ dispatch preference. Example: `gemv_nt_w4a16_kernel` can execute `M=8, K=4096` (within its 64 KiB dynamic-LDS cap), but the measured production policy sends M≥5 to `gemm_nt_w4a16_kernel`. A planner must filter by status/availability, then choose by measured profiles.

---

## 1. C ABI

```c
typedef struct bloodplugs_KernelCapability {
    uint32_t kernel_id;                /* stable id; matches bridge kernel ids for 0..13 */
    uint32_t status;                   /* 0 production, 1 opt_in, 2 experimental */
    uint32_t arithmetic;               /* ARITH_* */
    uint32_t execution;                /* EXEC_* */
    uint32_t layouts;                  /* LAYOUT_* bitmask */
    uint32_t quant_modes;              /* bits 0/1/2: unsigned/symmetric/signed-TC (W4A16) */
    uint32_t acc_type;                 /* 0 I32, 1 F32 */
    uint32_t k_align;                  /* required K divisibility (1 = any) */
    uint32_t group_size;               /* 0 non-quantised, 32 W4A16 */
    uint32_t tile_m, tile_n, tile_k;   /* 0 where no such tile (full-K GEMV) */
    uint32_t workgroup_size;           /* threads per block */
    uint32_t waves_per_block;          /* workgroup_size / 32 */
    uint32_t vgpr;
    uint32_t lds_static_bytes;
    uint32_t lds_dynamic_max_bytes;    /* 0 if none; 64 KiB cap for GEMV; chunk bytes for chunked */
    uint32_t spills;
    uint32_t reg_occupancy;            /* VGPR-limited waves/SIMD */
    uint32_t lds_occupancy;            /* LDS-limited waves/SIMD using static + dynamic max */
    uint32_t occupancy_waves_per_simd; /* min(reg, lds, threads), capped at 16 */
    uint32_t align_a, align_b, align_c, align_meta; /* bytes */
    uint32_t architectures;            /* ARCH_GFX1031 = 1 */
    uint32_t flags;                    /* CAP_FLAG_* */
    uint64_t min_m, max_m, min_n, max_n, min_k, max_k;
} bloodplugs_KernelCapability;         /* sizeof == 160, alignof == 8 */
```

Functions (all pure metadata reads):

```c
uint64_t bloodplugs_registry_count(void);                         /* 20 */
int32_t  bloodplugs_registry_get(uint64_t index, bloodplugs_KernelCapability *out);   /* 0 or -1 (ERR_ARGS) */
int32_t  bloodplugs_registry_find(uint32_t kernel_id, bloodplugs_KernelCapability *out); /* 0 or -8 (ERR_NOT_FOUND) */
uint64_t bloodplugs_registry_name(uint32_t kernel_id, uint8_t *out, size_t out_len);
/* copies min(name length, out_len) ASCII bytes, not NUL-terminated; returns bytes written; 0 if unknown/empty */
int32_t  bloodplugs_registry_supports(uint32_t kernel_id, uint64_t m, uint64_t n,
                                      uint64_t k, uint64_t flags);
/* 1 supported, 0 not, -8 unknown id. Pure capability predicate; see §4. */
```

`bloodplugs_registry_supports` does **not** check dispatch preference, the W4A16 feature flag, status/embedded flags, or pointer alignment; callers must check those separately. `flags` follows the W4A16 bit convention (bits 0–1 quantisation mode, bit 2 metadata layout) for W4A16 kernels, and must be 0 for non-W4 kernels.

---

## 2. Constants

| Group | Constants |
|---|---|
| Status | `STATUS_PRODUCTION=0`, `STATUS_OPT_IN=1`, `STATUS_EXPERIMENTAL=2` |
| Arithmetic | `ARITH_I4I4=0`, `ARITH_I8I8=1`, `ARITH_I16I16=2`, `ARITH_F16F16=3`, `ARITH_W4A16=4` |
| Execution | `EXEC_GEMM=0`, `EXEC_GEMV=1`, `EXEC_BATCHED_GEMV=2`, `EXEC_SMALL_M_GEMM=3` |
| Accumulator | `ACC_I32=0`, `ACC_F32=1` |
| Layouts | `LAYOUT_NT_ROW_MAJOR=1` (standard NT row-major operands), `LAYOUT_W4_META_TRANSPOSED=2` (`[K/32,N]`), `LAYOUT_W4_META_ROW=4` (`[N,K/32]`). W4A16 both = 7. |
| Quant modes | `QUANT_MODES_W4A16=7` (bits 0/1/2) |
| Architecture | `ARCH_GFX1031=1` |
| Capability flags | `CAP_FLAG_DETERMINISTIC=1`, `CAP_FLAG_NO_ATOMICS=2`, `CAP_FLAG_RAGGED_MN=4`, `CAP_FLAG_EMBEDDED=8`, `CAP_FLAG_FEATURE_FLAG=16`, `CAP_FLAG_DISPATCHED=32`, `CAP_FLAG_C16_WHEN_N4=64` |
| Error | `ERR_NOT_FOUND=-8` (registry); other errors shared with `lib.blood` (`ERR_ARGS=-1`) |

`CAP_FLAG_EMBEDDED` means the code object is embedded/loadable by the plugin. Ids 14–19 are validated experimental candidates built in isolated `.hsaco` files; they are **not** embedded and have no production launch path. `CAP_FLAG_FEATURE_FLAG` marks the W4A16 opt-in (`bloodplugs_set_w4a16_enabled(1)`). `CAP_FLAG_DISPATCHED` marks kernels reachable by the current production dispatch (not merely callable through an explicit C ABI function).

---

## 3. Occupancy convention

Waves per SIMD32 across a 4-SIMD32 WGP (the SHERLOCK formula):

```text
reg  = min(16, floor(1024 / vgpr))
lds  = min(16, floor(131072 / (lds_static + lds_dynamic_max)) * waves_per_block / 4)
thr  = min(16, floor(2048 / workgroup_size) * waves_per_block / 4)
occ  = min(reg, lds, thr)
```

For GEMV kernels `lds_dynamic_max_bytes` is the 64 KiB launch cap, so the stored `occupancy_waves_per_simd` is the worst-case dynamic-LDS value (2 for the 128-thread GEMV kernels); actual occupancy is higher for small-M decode (e.g. `gemv_nt_w4a16_kernel` M=1 K=4096 uses 8 KiB → 16 waves/SIMD). `bloodplugs_registry_supports()` enforces the 64 KiB cap for the requested shape.

Correction note: the small-M GEMM probe (`docs/w4a16-smallm-probe-output.txt`) printed occupancy using a blocks-only formula and reported 8 for the 1-wave 16×64 and 2-wave 32×64 kernels. The correct waves/SIMD values are **2** and **4** respectively (11 blocks × 1 wave / 4 SIMDs; 9 × 2 / 4); the measured latencies are unchanged. See `docs/W4A16-SPEC.md` §18.1.

---

## 4. Capability predicate

`bloodplugs_registry_supports(kernel_id, m, n, k, flags)` returns 1 when:

1. `kernel_id` exists.
2. `m,n,k` are nonzero and within `[min,max]` per dimension.
3. `k % k_align == 0` (when `k_align > 1`).
4. Layout/quantisation is within the capability:
   - W4A16: `flags <= 7`, mode in `quant_modes`, metadata layout bit supported (`flags & 4` selects row-major `[N,K/32]`, otherwise transposed `[K/32,N]`).
   - Other: `flags == 0` and `LAYOUT_NT_ROW_MAJOR`.
5. Shape-specific dynamic LDS (if the kernel uses any) plus static LDS is `<= 65536` bytes.

It does not reject a kernel because another kernel is faster, because the feature flag is off, or because the kernel is experimental/not embedded. Pointer alignment is also the launcher's responsibility (see the alignment fields; `CAP_FLAG_C16_WHEN_N4` on `c8` means C must be 16-byte aligned when `N % 4 == 0`; W4A16 requires 16-byte aligned A/W, 2-byte metadata, 4-byte C).

---

## 5. Entries (20)

### Production kernels (11, embedded and dispatched)

| ID | Symbol | Arithmetic | Exec | Layouts | K align | Tile (M×N×K) | Block/waves | VGPR | LDS static | Dyn max | Occ | Notes |
|---:|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 0 | `gemm_nt_f16_kernel` | F16F16 | GEMM | NT | 1 | 64×64×32 | 128 / 4 | 117 | 17,408 | 0 | 7 | FP32 accum |
| 1 | `gemm_nt_i8_kernel` | I8I8 | GEMM | NT | 1 | 64×64×64 | 128 / 4 | 117 | 17,408 | 0 | 7 | exact I32 |
| 2 | `gemm_nt_i4_kernel` | I4I4 | GEMM | NT | 8 | 64×64×128 | 128 / 4 | 117 | 17,408 | 0 | 7 | control / tiny-shape fallback |
| 3 | `gemm_nt_i16_kernel` | I16I16 | GEMM | NT | 1 | 64×64×32 | 128 / 4 | 117 | 17,408 | 0 | 7 | exact I32 |
| 5 | `gemv_nt_f16_kernel` | F16F16 | BATCHED_GEMV | NT | 1 | 8×1×0 | 128 / 4 | 54 | 0 | 65,536 | 2 | M≤8 kernel contract; f16 auto-dispatch M≤4 |
| 6 | `gemv_nt_i8_kernel` | I8I8 | BATCHED_GEMV | NT | 1 | 8×1×0 | 128 / 4 | 54 | 0 | 65,536 | 2 | M≤8 |
| 7 | `gemv_nt_i4_kernel` | I4I4 | BATCHED_GEMV | NT | 8 | 8×1×0 | 128 / 4 | 54 | 0 | 65,536 | 2 | M≤8 |
| 8 | `gemv_nt_i16_kernel` | I16I16 | BATCHED_GEMV | NT | 1 | 8×1×0 | 128 / 4 | 54 | 0 | 65,536 | 2 | M≤8; i16 auto-dispatch M≤4 |
| 9 | `gemm_nt_i4_8x8_kernel` | I4I4 | GEMM | NT | 8 | 64×128×128 | 128 / 4 | 180 | 25,600 | 0 | 5 | large M,N fallback |
| 10 | `gemm_nt_i4_8x4_kernel` | I4I4 | GEMM | NT | 8 | 64×64×128 | 128 / 4 | 117 | 17,408 | 0 | 7 | small-shape fallback |
| 11 | `gemm_nt_i4_c8_kernel` | I4I4 | GEMM | NT | 128 | 128×128×128 | 256 / 8 | 141 | 33,792 | 0 | 6 | production INT4 engine; M,N≥128; A/B 16B aligned; C 16B when N%4==0 (`CAP_FLAG_C16_WHEN_N4`) |

Ids 9–11 (and control id 2) require `K % 8 == 0`; c8 additionally requires `M,N ≥ 128`, `K ≥ 128`, `K % 128 == 0`. `align_a/align_b` are 16 for 8x8/8x4/c8 (vector staging path), 1 for the control and 2 for f16/i16.

### Experimental embedded kernel (1)

| ID | Symbol | Status | Arithmetic | Exec | Layouts | K align | Tile | Block/waves | VGPR | LDS | Occ | Notes |
|---:|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| 4 | `gemm_nt_i4_coop1_kernel` | experimental | I4I4 | GEMM | NT | 8 | 64×64×64 | 512 / 16 | 86 | 8,704 | 11 | embedded; reachable only via explicit `bloodplugs_gemm_i4_*_coop1` experiment API; not dispatched |

### W4A16 opt-in kernels (2, embedded, feature flag + dispatched)

| ID | Symbol | Arithmetic | Exec | Layouts | Quant modes | K align | Tile (M×N×K) | Block/waves | VGPR | LDS static | Dyn max | Occ | Align (A/B/C/meta) |
|---:|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 12 | `gemm_nt_w4a16_kernel` | W4A16 | GEMM | NT + meta transposed | 0/1/2 | 32 | 64×64×32 | 128 / 4 | 115 | 17,408 | 0 | 7 | 16/16/4/2 |
| 13 | `gemv_nt_w4a16_kernel` | W4A16 | BATCHED_GEMV | NT + meta transposed + row-major | 0/1/2 | 32 | 8×1×0 | 128 / 4 | 62 | 0 | 65,536 | 2 | 16/16/4/2 |

- Both require `K ≥ 32`, `K % 32 == 0`, group size 32.
- W4A16 GEMM supports only transposed metadata `[K/32,N]`; W4A16 GEMV supports both layouts. Production dispatch: M≤4 (and dynamic LDS ≤ 64 KiB) → GEMV; M≥5 → GEMM with transposed metadata (row-major rejected). Capability itself allows W4 GEMV up to M=8 when the LDS cap fits.
- Dynamic LDS for W4 GEMV is `MT * padded_kd * 4`, where `MT ∈ {1,2,4,8}` is `gemv_mt(M)` and `padded_kd = ceil((K/2)/512)*512`.

### Validated isolated experimental candidates (6, NOT embedded; `status=experimental`)

| ID | Symbol | Arithmetic | Exec | Layouts | K align | Tile (M×N×K) | Block/waves | VGPR | LDS static | Dyn max | Occ | Align (A/B/C/meta) |
|---:|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| 14 | `gemv_nt_w4a16_chunk256_kernel` | W4A16 | BATCHED_GEMV | both metadata | 32 | 8×1×256 | 128 / 4 | 107 | 0 | 4,096 | 9 | 16/16/4/2 |
| 15 | `gemv_nt_w4a16_chunk512_kernel` | W4A16 | BATCHED_GEMV | both metadata | 32 | 8×1×512 | 128 / 4 | 96 | 0 | 8,192 | 10 | 16/16/4/2 |
| 16 | `gemv_nt_w4a16_chunk1024_kernel` | W4A16 | BATCHED_GEMV | both metadata | 32 | 8×1×1024 | 128 / 4 | 98 | 0 | 16,384 | 8 | 16/16/4/2 |
| 17 | `gemv_nt_w4a16_chunk2048_kernel` | W4A16 | BATCHED_GEMV | both metadata | 32 | 8×1×2048 | 128 / 4 | 99 | 0 | 32,768 | 4 | 16/16/4/2 |
| 18 | `gemm_nt_w4a16_16x64_kernel` | W4A16 | SMALL_M_GEMM | both metadata | 32 | 16×64×32 | 32 / 1 | 128 | 11,264 | 0 | 2 | 16/16/4/2 |
| 19 | `gemm_nt_w4a16_32x64_kernel` | W4A16 | SMALL_M_GEMM | both metadata | 32 | 32×64×32 | 64 / 2 | 117 | 13,312 | 0 | 4 | 16/16/4/2 |

- All six require `K ≥ 32`, `K % 32 == 0`, group size 32, and support modes 0/1/2 and both metadata layouts. Chunk kernels support M≤8 with fixed MT=8 staging (`lds_dynamic = 16 × KCHUNK`). Small-M kernels handle arbitrary ragged M/N and both layouts; transposed metadata is faster for GEMM.
- They live in isolated modules (`build/w4a16_chunk_gfx1031.hsaco`, `build/w4a16_smallm_gfx1031.hsaco`) and are not loadable through the production plugin. Registry ids 14–19 only prepare the planner/experiment record and must not be dispatched until promoted (new blob + launcher + tests).

---

## 6. Tests and usage

`tests/test_registry_profile.py` verifies through `build/bloodplugs.dll` (without `bloodplugs_init`):

- 20 entries, unique names, get/find round-trip, truncated/empty name buffers, out-of-range errors.
- Status/flag census: 11 production + 2 opt-in + 7 experimental; embedded 0–13; feature flag 12–13; dispatched 13 kernels; isolated 14–19.
- Every VGPR/static-LDS/spill value against the compiled `.s` files (when `build/` is present), and occupancy against the formula.
- 28 capability-predicate cases covering c8 contract limits, W4A16 layout/quant/LDS limits, generic GEMV LDS caps, chunk/small-M contracts, and unknown id.
- Profile format validation, 20 negative cases, and the embedded 489-record profile store vs `profiles/gfx1031-w4a16.json` + `profiles/gfx1031-w4a16-transformer.json` (see `docs/PERFORMANCE-PROFILE.md`; transformer validation in `docs/W4A16-TRANSFORMER-VALIDATION.md`).

```c
#include "bloodplugs.h"
uint64_t n = bloodplugs_registry_count();
bloodplugs_KernelCapability cap;
if (bloodplugs_registry_find(12, &cap) == 0) {
    /* cap.status == 1 (opt-in), cap.lds_static_bytes == 17408, ... */
}
if (bloodplugs_registry_supports(12, 8, 4096, 4096, 1) == 1) { /* supported */ }
```
