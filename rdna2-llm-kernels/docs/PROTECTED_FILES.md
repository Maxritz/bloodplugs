# Protected Files, Kernels and Regression Fixtures

Phase 0 of the standalone RDNA2 LLM Kernel Pack must not modify any protected file in the existing repository. The list below is frozen for the duration of the standalone library project; changes require explicit separate approval and, for W4A16, remain blocked by the research freeze.

| Protected item | Path | SHA-256 / baseline | Rule |
|---|---|---|---|
| Production INT4 c8 kernel source | `kernels/gemm.hip` | `36101cc4a04285911639b01c45522c9f4416b3660a7bc78b8bbc35497747bc51` (64,640 B) | Preserve c8 implementation and all existing kernel arithmetic; extraction must not alter production c8 code/output |
| Production embedded blob | `src/kernel_blob.blood` | `480ddeadd5c9b9c5618d70d94f542ae3d57b053ee3e9e3333da6f8bba47d4cc3` (894,859 B) | Do not edit or regenerate as part of pack extraction |
| Existing BloodPlugs C ABI / dispatch | `src/lib.blood` | `183ab162e7376b78c518f4241778934349ef6cdbe681b4ceb45e8d35c9a3b283` | Reference only; do not change exports, validation, dispatch or selectors |
| HIP bridge | `src/hip_bridge.c`, `src/bridge.blood` | `7775f411…`, `18643afc…` | Preserve; dynamic-loading behavior may be referenced, not modified |
| W4A16 G32 kernel + embedded module | `kernels/w4a16.hip`, `src/w4a16_blob.blood` | `2b36f5c6…`, `0bc6ceeb…` | Preserve exact format/rounding/modes/layouts; no quant-quality changes |
| Experimental AWQ module | `kernels/w4a16_awq.hip`, `src/w4a16_awq_blob.blood` | `2969e718…`, `8d21f83f…` | Excluded from default pack; keep opt-in/default off |
| Registry/profile/planner data | `src/registry.blood`, `src/profiles.blood`, `src/profile_store.blood`, `src/planner.blood` | `e788df1f…`, `217cc3a5…`, `d61053b1…`, `2077c256…` | Port concepts into new C++ library; do not change existing files/defaults |
| Frozen W4A16 research manifest | `docs/w4a16-v3-frozen-candidate.json` | `c1c2728036e8e2fc03a9472650c8090f26a6312cc6c6c74665938214b464bee0` (27,700 B) | Preserve; research frozen; tag `w4a16-research-frozen-v3` |
| W4A16 frozen layers/archive | `build/w4a16_v3_frozen/combined-kl-g32/` (16 files, 609,320,896 B, digest `f9e9ae946d3001a7…`) and `.w4awq` (608,745,072 B, SHA-256 `b6ce8861…`) | local build artifacts pinned in manifest | Do not recalibrate/requantise/alter |
| D1 diagnostic/regression corpus | `data/error-propagation/d1-tinystories-v2-valid.*` | manifest `aed7a751…`; tokens `14679611…` | Diagnostic/regression only; inspected, not blind confirmation |
| D2 sealed confirmation corpus | `data/error-propagation/d2-dolly-15k.manifest.json`, `.tokens.json` | manifest `c3c11ce783928dd49aed75b52eed3185d353ac6d25b519236e7d63c12cc8fb96`; tokens `3d4e5cbd793768528b6d65746eb29346662a71c439088912bf13268be96dffba` | **SEALED and unevaluated**; do not use for calibration, threshold selection, exploratory tuning or routine experimentation; open only after a future candidate/protocol freeze |
| Existing regression tests/fixtures | `tests/test_dll.py`, `tests/i4_canonical_bench.py`, `tests/test_w4a16_dll.py`, `tests/test_w4a16_awq_dll.py`, `tests/w4a16_transformer_bench.py`, `tests/test_quality_report.py`, `tests/test_quant*.py`, `tests/test_w4a16_v*_report*.py`, `tests/test_w4a16_error_*.py`, `docs/i4-canonical-bench-output.txt` | existing repository files | Do not modify; use as regression oracle/baseline; existing c8 performance must not degrade |

## Protected boundaries for the new project

- New code lives only under `rdna2-llm-kernels/` (plus optional documentation updates at repository level). No existing kernel, Blood source, test, manifest or data file is edited by the extraction.
- The standalone CMake build must succeed with no Blood compiler/runtime available; the optional `adapters/blood_reference` package is separate and not required by the standalone build.
- The new pack's Phase 0 public API does not expose internal BloodPlugs/HIP kernel IDs and no operator/format is advertised as implemented until its gate passes (`implemented_operator_mask == 0`, `supported_format_mask == 0`, all registry records `PLANNED`, `compiled == 0`, `reachable == 0`).
- Existing production c8 regression suite and benchmark remain the acceptance oracle for Phase 1 INT4 extraction.
