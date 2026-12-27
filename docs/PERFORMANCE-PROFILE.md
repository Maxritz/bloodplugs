# SCMU Performance Profile Format (v1)

**Schema:** [`docs/performance-profile.schema.json`](performance-profile.schema.json) (JSON Schema Draft 2020-12).
**Validator:** [`tools/validate_profile.py`](../tools/validate_profile.py) — `python tools/validate_profile.py <profile.json>`.
**Canonical datasets:** [`profiles/gfx1031-w4a16.json`](../profiles/gfx1031-w4a16.json) (66 synthetic-probe records) + [`profiles/gfx1031-w4a16-transformer.json`](../profiles/gfx1031-w4a16-transformer.json) (423 raw-sample real Llama-3.2-1B layer-0 transformer records emitted by the validation harness) → **489 records embedded** into `bloodplugs.dll` via generated `src/profile_store.blood`.
**Seed example:** [`docs/performance-profile.example.json`](performance-profile.example.json) (3 real W4A16 log records).
**Related:** static capability declarations live in [`docs/KERNEL-REGISTRY.md`](KERNEL-REGISTRY.md); the planner consuming both is [`docs/SCMU-PLANNER.md`](SCMU-PLANNER.md).

Performance profiles record **measured** behaviour on a specific device, toolchain and kernel build. They are separate from the capability registry (architecture §9.2):

- **Capability** answers *can this kernel execute this shape/layout?* It is compiled into the DLL (`src/registry.blood`) and is not changed by measurements.
- **Performance profile** answers *how fast was this kernel on this device for this shape/layout, and how was that measured?* It is external JSON data and must cross-check against the registry, never override it.
- A profile for a kernel never implies dispatch preference for other shapes, and capability never implies a profile exists.

---

## 1. File format

- UTF-8 JSON, one object per file, extension `.json`.
- `format` is the literal `"bloodplugs.performance-profile"`; `schema_version` is `1`.
- All timings are **milliseconds** (kernel-only unless `timing.method` says otherwise). Throughput units are explicit in field names.
- `measurements` is a non-empty array; `profile_id` values must be unique within a file.
- Unknown fields are rejected (`additionalProperties: false`) so typos are caught immediately.

```json
{
  "format": "bloodplugs.performance-profile",
  "schema_version": 1,
  "created_utc": "2026-12-27T17:02:58Z",
  "generator": "tests/w4a16_probe.py + hand curation",
  "notes": "optional document notes",
  "device": { "name": "AMD Radeon RX 6700 XT", "architecture": "gfx1031",
              "cu_count": 40, "simd_count": 80, "clock_mhz": 2424,
              "infinity_cache_bytes": 100663296, "vram_bytes": 12884901888 },
  "toolchain": { "rocm": "10", "hip_runtime": "amdhip64_7.dll",
                 "compiler": "AMD clang 24.0.0git (HIP 7.18)",
                 "compiler_flags": ["--offload-arch=gfx1031", "-O3"] },
  "measurements": [ { "...": "one measurement, see §2" } ]
}
```

### Top-level fields

| Field | Required | Meaning |
|---|---|---|
| `format` | yes | Literal `bloodplugs.performance-profile` |
| `schema_version` | yes | `1` |
| `created_utc` | yes | Document creation timestamp, `YYYY-MM-DDTHH:MM:SSZ` |
| `generator` | yes | What produced the document (harness/tool/curation) |
| `notes` | no | Free-form caveats |
| `device` | yes | `name`, `architecture` (`gfx1031`), `cu_count`, `simd_count`, `clock_mhz`; optional `infinity_cache_bytes`, `vram_bytes` |
| `toolchain` | yes | `rocm`, `hip_runtime`, `compiler`; optional `compiler_flags` array |
| `measurements` | yes | Non-empty array of measurement records |

Profiles are device- and toolchain-specific. A profile measured on another architecture (or with a different clock/cache configuration) belongs in a separate document; the validator currently accepts only architectures present in the registry (`gfx1031`).

---

## 2. Measurement record

Required fields: `profile_id`, `kernel_id`, `kernel`, `arithmetic`, `execution`, `shape`, `layout`, `kernel_build`, `timing`, `throughput`, `resources`, `correctness`, `provenance`.

### Identity and shape

| Field | Type | Rules |
|---|---|---|
| `profile_id` | string | Unique id, `[A-Za-z0-9][A-Za-z0-9._-]*` |
| `kernel_id` | integer | Stable registry id (`bloodplugs_registry_find`) |
| `kernel` | string | Must equal the registry symbol name for `kernel_id` |
| `arithmetic` | enum | `I4I4`, `I8I8`, `I16I16`, `F16F16`, `W4A16` — must match registry |
| `execution` | enum | `GEMM`, `GEMV`, `BATCHED_GEMV`, `SMALL_M_GEMM` — must match registry |
| `shape` | object | `m`, `n`, `k` integers ≥ 1 |
| `layout` | object | See below |

### `layout`

| Field | Enum / type | Rules |
|---|---|---|
| `weight_packing` | `plain_row_major`, `packed_signed_i4_low_first`, `w4a16_pair_interleaved` | W4A16 must use `w4a16_pair_interleaved`; I4I4 uses `packed_signed_i4_low_first`; others `plain_row_major` |
| `metadata` | `not_applicable`, `transposed_k32_n`, `row_major_n_k32` | W4A16 must use one of the two metadata layouts; others `not_applicable` |
| `quant_mode` | `not_quantized`, `unsigned`, `symmetric`, `signed_twos_complement` | W4A16 only; maps to flags mode 0/1/2 |
| `group_size` | integer ≥ 0 | 32 for W4A16, 0 otherwise |
| `flags` | integer ≥ 0 | W4A16: `mode | (4 if metadata == row_major_n_k32 else 0)`, i.e. 0..7; others 0 |

The validator checks that `flags` low bits equal `quant_mode`, bit 2 equals the metadata layout, and the capability supports that layout/mode. `row_major_n_k32` is `[N, K/32]`; `transposed_k32_n` is `[K/32, N]`.

### `kernel_build`

| Field | Type | Meaning |
|---|---|---|
| `module` | string | Code-object basename, e.g. `w4a16_gfx1031.hsaco`, `gemm_gfx1031.hsaco`, `w4a16_chunk_gfx1031.hsaco` |
| `bytes` | integer ≥ 1 | Exact code-object size |
| `sha256` | 64 lowercase hex chars | SHA-256 of the code object |

If `build/<module>` exists when validating, `bytes` and `sha256` are rechecked; otherwise the validator warns. This ties every measurement to an exact kernel build, not just a source commit.

### `timing`

| Field | Required | Meaning |
|---|---|---|
| `method` | yes | `hip_events`, `wall_clock_amortized`, or `other` |
| `statistic` | yes | `median_of_burst_means`, `median_of_individual_launches`, `minimum`, or `other` |
| `warmup_launches` | yes | Number of warm-up launches for the measured candidate (≥ 0) |
| `warmup_policy` | no | Description, e.g. clock ramp or round-robin warm-up |
| `bursts` | yes | Number of measurement bursts (≥ 1) |
| `launches_per_burst` | yes | Launches inside each burst (≥ 1) |
| `median_ms` | yes | Reported median latency (> 0) |
| `min_ms`, `max_ms` | no | Observed range (> 0) |
| `variance_pct` | conditional | `(max - min) / median × 100`; required for `summary_only` |
| `samples_ms` | conditional | Raw per-burst (or per-launch) samples; required for `raw_samples` |
| `distribution` | yes | `raw_samples` (preferred for new measurements) or `summary_only` (legacy logs that recorded only median + variance) |

Rules enforced by the validator:

- `raw_samples` requires `samples_ms`. When `statistic == median_of_burst_means`, `len(samples_ms) == bursts`; when `median_of_individual_launches`, `len(samples_ms) == bursts * launches_per_burst`.
- If `samples_ms` is present, `median_ms` must match `median(samples_ms)`, `min_ms`/`max_ms` must match the sample extrema, and `variance_pct` (if present) must match `(max-min)/median × 100` (0.25 percentage-point tolerance).
- `summary_only` requires `variance_pct`; raw samples must not be fabricated from a summary. Existing historical logs fall into this category.
- If `min_ms`/`max_ms` are present, `min_ms ≤ median_ms ≤ max_ms`.

New measurements should always capture `samples_ms` (9 bursts is the project convention) so distribution and regression checks are possible; `summary_only` is only for importing older logs.

### `throughput`

At least one non-negative number field:

| Field | Formula checked by the validator |
|---|---|
| `tflops` / `tops` | `2 * m * n * k / (median_ms * 1e9)` (within 2%) |
| `effective_packed_gbs` | W4A16: `(n * (k/2) + 2 * n * (k/32)) / (median_ms * 1e6)` — packed weights + scales (within 2%); cache-resident values may exceed DRAM bandwidth and should be noted |
| `tokens_per_second` | `m * 1e3 / median_ms` (within 2%) |

### `resources`

Required: `vgpr`, `lds_static_bytes`, `lds_dynamic_bytes`, `spills`, `workgroup_size`.
Optional: `waves_per_block`, `occupancy_waves_per_simd`, `reg_occupancy`, `lds_occupancy`.

Validator rules:

- `vgpr`, `lds_static_bytes`, `spills`, `workgroup_size` (and `waves_per_block` if present) must equal the capability record for `kernel_id`.
- `lds_dynamic_bytes` must equal the shape-specific dynamic LDS demand: 0 for GEMM/small-M, `gemv_mt(m) * kd * 4` for generic GEMV, `gemv_mt(m) * ceil((k/2)/512)*512 * 4` for W4A16 GEMV, and `16 * tile_k` for chunked W4A16 GEMV; it must be ≤ 64 KiB.
- Occupancy fields, when present, must match the declared formula using VGPR, `lds_static_bytes + lds_dynamic_bytes`, workgroup size and `waves_per_block` (see `docs/KERNEL-REGISTRY.md` §3).

### `correctness`

Required: `passed` (boolean), `checks` (integer ≥ 1), `reference` (string), `deterministic` (boolean). Optional: `max_abs_err`, `max_rms_rel` (numbers ≥ 0).

The validator rejects any stored profile with `passed != true` or `deterministic != true`. Failing or non-deterministic measurements stay in experiment logs, not in the performance-profile set. A correctness summary may cover the probe's full exactness matrix; note that in `provenance.notes` when it is not specific to the profiled shape.

### `provenance`

Required: `harness` (test script/tool), `log` (path relative to repo root), `measured_utc` (`YYYY-MM-DD` or timestamp).
Optional: `git_commit` (7–40 lowercase hex chars), `notes`.

The validator warns (does not fail) when the log path or `build/<module>` is absent from a checkout, because generated build artifacts and external logs may not be present. In this repository both are expected to exist.

---

## 3. Capability cross-check

For every measurement the validator loads `build/bloodplugs.dll` and calls the registry (pure metadata, no GPU init):

1. `kernel_id` must exist and `kernel` must equal the registry name.
2. `arithmetic` and `execution` must equal the capability record.
3. `layout` and `flags` must be compatible with the capability's layouts, quantisation modes and alignment/group rules.
4. `bloodplugs_registry_supports(kernel_id, m, n, k, flags)` must return 1 (shape bounds, K alignment, capability layout/quant mode, dynamic-LDS cap).
5. Static resources must match and dynamic resources/occupancy must match the shape formula.

A shape the kernel *cannot* execute is a validation error. A shape it *can* execute but where the production dispatcher would choose a different kernel is allowed — profiles describe measurements, not policy. Experimental registry entries (ids 14–19, `status=experimental`, not embedded) may appear in profiles as measured candidates; planners must filter them by registry status/`CAP_FLAG_EMBEDDED` before any dispatch decision. The seed example includes `gemv_nt_w4a16_chunk256_kernel` for this reason.

---

## 4. Embedded profile store and C ABI

The canonical W4A16 profile set is [`profiles/gfx1031-w4a16.json`](../profiles/gfx1031-w4a16.json): **66 measured records** curated from the four W4A16 logs, one per unique `(kernel_id, m, n, k, flags)` tuple, all validated against the schema and the registry.

| Kernel id | Kernel | Profiles | Covers |
|---:|---|---:|---|
| 12 | `gemm_nt_w4a16_kernel` | 20 | 10 Phase-1 large shapes (1024³–4096³, 128/512 prefill shapes) + M=8 chunk round-robin + M=16/32/64 small-M control + mode 0/2 comparisons at M=16/32 |
| 13 | `gemv_nt_w4a16_kernel` | 7 | 5 Phase-3 row-major decode shapes (M=1,2,4 incl. 11008-wide) + M=8 chunk round-robin (2 shapes) |
| 14–17 | `gemv_nt_w4a16_chunk{256,512,1024,2048}_kernel` | 3 + 3 + 6 + 3 | M=8 round-robin on (4096², 11008×4096, 4096×11008) row-major; id 16 also transposed at all three shapes |
| 18 | `gemm_nt_w4a16_16x64_kernel` | 12 | M=8/16/32/64 × row/transposed mode 1 + M=16/32 transposed modes 0/2 |
| 19 | `gemm_nt_w4a16_32x64_kernel` | 12 | same as id 18 |

Curated exclusions (still in the raw logs): the 8×4096² W4A16 GEMM outlier from the Phase-3 decode table (`0.4568 ms`, superseded by the chunk round-robin `0.2212 ms`), duplicate W4A16 GEMM small-M rows from the Phase-3 log (superseded by the small-M probe), duplicate mode-1 rows from the small-M mode comparison (the M sweep is canonical), and GEMV transposed-metadata timings lacking recorded variance. Phases/timestamps/provenance are kept per record; all imported records are `summary_only` because historical logs did not store raw per-burst arrays.

**Transformer dataset (schema v1, 423 records):** `profiles/gfx1031-w4a16-transformer.json` is emitted automatically by `tests/w4a16_transformer_bench.py --phase calibrate` from real Llama-3.2-1B-Instruct layer-0 weights and representative activations (5 projections × M={1,2,4,8,128,512,2048,4096,8192} × 2 metadata layouts, every capability-valid W4A16 kernel = 423 records; all `distribution=raw_samples` with 9 burst samples, kernel-build SHA-256, model provenance and exactness results). It is consumed directly by `tools/validate_profile.py` and `tools/build_profile_store.py` with no manual transfer; see [`docs/W4A16-TRANSFORMER-VALIDATION.md`](W4A16-TRANSFORMER-VALIDATION.md).

**Generated Blood store:** `tools/build_profile_store.py` reads one or more JSON documents (after schema + live DLL registry validation), checks profile ids are unique across inputs, and writes `src/profile_store.blood` using 32-profile dispatch chunks (required by the Blood compiler's resolve-depth limit); `--check` verifies the generated file is current. Default inputs are `profiles/gfx1031-w4a16.json` + `profiles/gfx1031-w4a16-transformer.json`. The hand-written `src/profiles.blood` exposes:

```c
typedef struct bloodplugs_PerformanceProfile {
    uint64_t m, n, k;
    double median_ms, variance_pct, min_ms, max_ms;
    double tflops, effective_packed_gbs, tokens_per_second;
    uint32_t kernel_id, arithmetic, execution, quant_mode, meta_layout, flags;
    uint32_t vgpr, lds_static_bytes, lds_dynamic_bytes, spills;
    uint32_t workgroup_size, waves_per_block, occupancy_waves_per_simd;
    uint32_t correctness_checks, sample_count, distribution, passed, deterministic;
} bloodplugs_PerformanceProfile;                 /* sizeof == 152, alignof == 8 */

uint64_t bloodplugs_profile_count(void);                                  /* 489 (66 canonical + 423 transformer) */
int32_t  bloodplugs_profile_get(uint64_t index, bloodplugs_PerformanceProfile *out); /* 0 or -1 */
uint64_t bloodplugs_profile_id(uint64_t index, uint8_t *out, size_t out_len); /* bytes written; 0 if invalid/empty */
uint64_t bloodplugs_profile_samples_copy(uint64_t index, double *out, size_t out_len); /* samples copied; 0 if summary_only */
```

Field conventions: `quant_mode` is 0/1/2 for W4A16 and `3` (`PROFILE_QUANT_NONE`) for non-quantised kernels; `meta_layout` is 0 none, 1 transposed `[K/32,N]`, 2 row-major `[N,K/32]`; `distribution` is 0 `summary_only`, 1 `raw_samples`; `min_ms`/`max_ms` and unrecorded throughput fields are `0.0`; `passed` and `deterministic` are 1 for every stored record. All profile queries are pure metadata reads (no GPU initialisation or launches).

Workflow when profiles change:

```powershell
python tools\validate_profile.py profiles\gfx1031-w4a16.json profiles\gfx1031-w4a16-transformer.json
python tools\build_profile_store.py profiles\gfx1031-w4a16.json profiles\gfx1031-w4a16-transformer.json -o src\profile_store.blood
# rebuild the DLL so the embedded data is current
blood build bloodplugs --release --emit cdylib --emit-header build\bloodplugs.h -o build\bloodplugs.dll
python tools\build_profile_store.py --check
```

## 5. Validation and example

```powershell
python tools\validate_profile.py docs\performance-profile.example.json
# docs/performance-profile.example.json: PASS (3 measurements; schema + registry cross-check)
python tools\validate_profile.py profiles\gfx1031-w4a16.json
# profiles/gfx1031-w4a16.json: PASS (66 measurements; schema + registry cross-check)
python tools\validate_profile.py profiles\gfx1031-w4a16-transformer.json
# profiles/gfx1031-w4a16-transformer.json: PASS (423 measurements; schema + registry cross-check)
```

`tests/test_registry_profile.py` validates the example and both datasets (66 + 423 = 489), checks 20 negative mutations (duplicate id, wrong kernel name/id, unsupported shape, metadata/flags mismatch, wrong arithmetic, resource/occupancy/dynamic-LDS mismatches, tflops/tokens throughput mismatch, missing raw samples/variance, failed correctness, non-determinism, missing provenance, bad SHA-256, empty measurements, wrong schema version) plus raw-sample acceptance and stale-median rejection, copies raw samples through the C ABI, and compares every embedded `bloodplugs_PerformanceProfile` field and id with the JSON. Log: [`docs/registry-profile-test-output.txt`](registry-profile-test-output.txt). `tests/test_transformer_validation.py` independently rechecks the transformer report arithmetic and summary statistics (`docs/transformer-validation-test-output.txt`).

Python API for tests/tools:

```python
import json
from pathlib import Path
import sys
sys.path.insert(0, "tools")
import validate_profile as VP
doc = json.loads(Path("docs/performance-profile.example.json").read_text(encoding="utf-8"))
errors, warnings = VP.validate_document(doc)
```

---

## 6. Lifecycle rules

- **Adding a measurement:** append a record with a new unique `profile_id`; include raw `samples_ms` for new runs, kernel build SHA-256, warm-up policy, timing method, resources and provenance. Run the validator.
- **Re-measuring the same shape/layout:** add a new `profile_id` (for example with a date/session suffix) or replace the record only when the new measurement is meant to supersede it; never rewrite raw numbers to average two sessions.
- **Kernel rebuild:** update `kernel_build.bytes`/`sha256` only with fresh measurements from that build; old profiles remain tied to the old build and should not silently inherit new timings.
- **Schema changes:** incompatible changes bump `schema_version` and add a new schema file; additive optional fields still require validator/test updates and a `schema_version` review.
- **No dispatch policy here:** measured preference thresholds (for example M=8 → chunk256 candidate) belong in the planner, informed by profiles and capability, and require separate production integration approval.
- **Source of truth and embedded view:** `profiles/*.json` remains the source of truth; `src/profile_store.blood` is a generated view for the planner and C ABI. Regenerate and `--check` it whenever the JSON changes; never edit the generated file by hand. Capabilities stay in `src/registry.blood` and are never derived from profiles.
