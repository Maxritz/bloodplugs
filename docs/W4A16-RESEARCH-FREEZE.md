# W4A16 Research Freeze — Frozen v3 Research Baseline

**Status:** W4A16 research is **frozen** for the current programme (not abandoned). Production promotion remains blocked. No further W4A16 v6 parameter sweeps or O/Down-only recalibration will be started under this programme. Work now shifts to the existing production INT4 c8 path.

**Decision date:** 2026-12-28 (post-v5 error-propagation diagnostic review).

## Preserved research baseline

| Item | Recorded identity / hash | Status |
|---|---|---|
| Frozen research reference | v3 `combined-kl-g32`; manifest `docs/w4a16-v3-frozen-candidate.json` | Retained, do not modify |
| v3 manifest SHA-256 | `c1c2728036e8e2fc03a9472650c8090f26a6312cc6c6c74665938214b464bee0` | Pinned |
| v3 frozen layers | 16 layer files, 609,320,896 B; combined digest `f9e9ae946d3001a7c638c88c2e99a6a0ebd5794124d87ff9684a0887f723d213` | Retained (local artifact under `build/w4a16_v3_frozen/`; regenerable from manifest) |
| v3 `.w4awq` archive | 608,745,072 B; SHA-256 `b6ce88614566e4c8556b997bbcd508fab265a77b8ccf0f21c0e326ba40a567c2` | Retained |
| v5 experiment results | E0–E4; E2 best screening candidate, failed held-out gates; `docs/W4A16-QUANT-OPT-V5.md` SHA-256 `290ee8d7138bf61352eb9892a0ef5f989f96b4a9248ba3768973ef8f7bf36fef`; report `docs/w4a16-v5-experiment-report.json` SHA-256 `1f03b1b8e99884cbe2b5cd839c706f07fc09c08669c271a39f291f824eb1c342` | Retained as experimental evidence only |
| Error-propagation diagnostic | `docs/W4A16-ERROR-PROPAGATION-INVESTIGATION.md` SHA-256 `aa8293a0a90065cfa6107a855099787579dced7fdff9189fec6bd24593df3a39`; report `docs/w4a16-error-propagation-report.json` SHA-256 `e922990b1e67f141c25ddd2086a0d9c4c10497b6e8b33188e535ae95a522bee4`; CSV SHA-256 `54d50ffbb4b333640a141700f3e3b6dfd5e77ba2867c6ad0a996f34298532566` | Retained as stopping evidence and D1 regression/diagnostic record |
| Workstream D audit | `docs/w4a16-v1-v5-evidence-matrix.md`, `docs/w4a16-hypothesis-feasibility.md` | Retained |
| Instrumentation/evaluator | `tests/w4a16_quality_native.py` diagnostic capture hook (default `None`); `tests/w4a16_error_capture.py`, `w4a16_error_report.py`, `w4a16_error_diagnostic.py`, `w4a16_error_corpora.py` | Retained |
| D1 diagnostic corpus | TinyStoriesV2-GPT4-valid slice; manifest SHA-256 `aed7a7518ffc62e77d9062b456992e0a6068296164ec2009d064802837ba1b4d`; tokenised input SHA-256 `14679611a8ce625121a50a0c07bc6998471ad431e6e6c35395fe9ed2c21f8ac4` | Diagnostic/regression corpus only; inspected, **not blind confirmation** |
| D2 sealed confirmation corpus | Databricks Dolly 15k slice; manifest SHA-256 `c3c11ce783928dd49aed75b52eed3185d353ac6d25b519236e7d63c12cc8fb96`; tokenised input SHA-256 `3d4e5cbd793768528b6d65746eb29346662a71c439088912bf13268be96dffba` | **SEALED**; unevaluated; do not use for calibration, threshold selection, exploratory tuning or routine experimentation |

## Explicit no-promotion decision

- No W4A16 candidate (including frozen v3 reference and v5 E2) is promoted to production.
- Quality gates remain unchanged; lenient is not automatic production approval.
- Production INT4 c8 blob, production W4A16 blob and production W4A16 selector, planner defaults and format remain unchanged.
- Do not start W4A16 v6 with another AWQ variation, clipping-threshold search, selective outlier residuals using the current expensive implementation, larger calibration sweep for D1 numbers, or promotion based on the diagnostic.
- D1 is now a diagnostic/regression corpus, not blind confirmation material; D2 remains sealed for a future genuinely different hypothesis after a candidate and evaluation protocol are frozen.

## Reopen conditions (W4A16 research frozen, not abandoned)

W4A16 research may be reopened only when a **materially different algorithmic hypothesis** (not another parameter sweep) has:
1. a specific, testable mechanism and expected measurable benefit;
2. an explicit storage/runtime cost budget consistent with the no-bloat rule and scope exclusions;
3. a pre-frozen evaluation protocol; and
4. one controlled evaluation against D2 only after candidate freeze (D2 must not be used to select or tune the hypothesis).

See [`docs/W4A16-FUTURE-QUANTISATION-RESEARCH.md`](W4A16-FUTURE-QUANTISATION-RESEARCH.md) for research-only directions and [`docs/W4A16-ERROR-PROPAGATION-INVESTIGATION.md`](W4A16-ERROR-PROPAGATION-INVESTIGATION.md) for the stopping evidence.

**Git tag:** `w4a16-research-frozen-v3` marks this frozen research baseline.
