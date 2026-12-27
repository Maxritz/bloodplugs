"""Schema, metric aggregation and report/CSV generator for W4A16 error propagation.

Workstream C: one machine-readable report schema accepting captures from both
model paths, exact metric definitions, layer/projection/residual/logit
aggregation, token-frequency buckets, and missing/duplicate/misalignment checks.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

import w4a16_error_capture as CAP

REPORT_FORMAT = "bloodplugs.w4a16-error-propagation-report"
SCHEMA_VERSION = 1
SCHEMA_ID = "https://github.com/Maxritz/bloodplugs/docs/w4a16-error-propagation.schema.json"
KL_DIRECTION = "KL(Q8_ref || W4A16)"
TEMPERATURE = 1.0
RMS_REL_EPS = CAP.RMS_REL_EPS
FREQUENCY_BOUNDARIES = {"unseen": "count == 0", "rare": "1 <= count <= 4",
                        "mid": "5 <= count <= 49", "common": "count >= 50"}

METRIC_DEFINITIONS = {
    "rms_error": "RMS of the element-wise difference between corresponding Q8 reference and W4A16 tensors: sqrt(mean((w4 - q8)^2)) over all elements of the captured tensor for a window.",
    "relative_rms_error": f"RMS difference divided by the Q8 reference RMS: rms_error / max(sqrt(mean(q8^2)), eps), with documented eps = {RMS_REL_EPS} for near-zero reference values.",
    "cosine_similarity": "Cosine similarity between corresponding flattened Q8 reference and W4A16 vectors: global over the whole captured tensor (cosine_global) and per teacher-forced token across the feature dimension (mean/min/std of per-token cosine).",
    "projection_error": "Absolute (rms_error) and relative (relative_rms_error) RMS error for each projection output separately (qkv, o, gate, up, down); individual projection values retained, never collapsed without retaining the per-projection/per-layer values.",
    "kl": f"Final-logit {KL_DIRECTION} at temperature {TEMPERATURE}, full vocabulary 128,256, numerically stable log-softmax, over teacher-forced prediction rows 0..2046 of each 2048-token window (row r predicts token ids[r+1]). Direction is reference Q8 first, W4A16 candidate second.",
    "top1_agreement": "Fraction of teacher-forced prediction rows where argmax token IDs of Q8 reference and W4A16 logits match.",
    "first_disagreement": "Earliest teacher-forced prediction-row position (0-indexed within the window, corresponding to predicting token position row+1) where Q8 and W4A16 argmax token IDs differ. Sequences with no disagreement in the measured window are reported separately (position null, no_disagreement true).",
    "token_frequency": "Target token id (the teacher-forced token being predicted, ids[row+1]) classified using a declared frequency source independent of candidate outputs; buckets: unseen count==0, rare 1..4, mid 5..49, common >=50.",
    "aggregation": "Per-window/per-layer/per-point capture metrics are computed from full captured tensors; cross-window aggregates report mean, median, min, max over windows plus total tokens/elements. Per-token final-logit records are retained in the results CSV and referenced by SHA-256.",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _stats(vals: Iterable[float]) -> dict:
    a = np.asarray(list(vals), dtype=np.float64)
    if a.size == 0:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {"mean": float(np.mean(a)), "median": float(np.median(a)),
            "min": float(np.min(a)), "max": float(np.max(a))}


METRIC_FIELDS = ("rms_abs", "rms_rel", "reference_rms", "candidate_rms", "cosine_global",
                 "per_token_cosine_mean", "per_token_cosine_min", "per_token_cosine_std",
                 "max_abs_err")


def summarize_point_rows(rows: list[dict]) -> dict:
    """Aggregate per-window metric rows for one (layer, point) or (projection)."""
    if not rows:
        raise CAP.CaptureError("cannot summarize empty metric rows")
    out = {"windows": len(rows), "tokens_total": int(sum(r.get("tokens", 0) for r in rows)),
           "numel_total": int(sum(r.get("numel", 0) for r in rows)),
           "mean": {}, "median": {}, "min": {}, "max": {}, "per_window": []}
    for k in METRIC_FIELDS:
        out["mean"][k] = float(np.mean([r[k] for r in rows]))
        out["median"][k] = float(np.median([r[k] for r in rows]))
        out["min"][k] = float(np.min([r[k] for r in rows]))
        out["max"][k] = float(np.max([r[k] for r in rows]))
    for r in sorted(rows, key=lambda x: x["window"]):
        out["per_window"].append({"window": int(r["window"]), "tokens": int(r["tokens"]),
                                  "width": int(r["width"]),
                                  **{k: float(r[k]) for k in METRIC_FIELDS},
                                  "reference_sha256": r.get("reference_sha256"),
                                  "candidate_sha256": r.get("candidate_sha256")})
    return out


def build_layer_and_projection_metrics(point_rows: list[dict], *, windows: int, layers: int = CAP.LAYERS) -> tuple[dict, dict]:
    """Group per-(window, layer, point) metric rows into layer and projection tables."""
    indexed = {}
    for r in point_rows:
        key = (int(r["window"]), int(r["layer"]), r["point"])
        if key in indexed:
            raise CAP.CaptureError(f"duplicate metric row {key}")
        indexed[key] = r
    expected = {(w, l, p) for w in range(windows) for l in range(layers) for p in CAP.CAPTURE_POINTS}
    missing = sorted(expected - set(indexed))
    if missing:
        raise CAP.CaptureError(f"missing metric rows: {len(missing)} first={missing[:3]}")
    extra = sorted(set(indexed) - expected)
    if extra:
        raise CAP.CaptureError(f"unexpected metric rows: {extra[:3]}")
    hidden = []
    residual = []
    for l in range(layers):
        inp = [indexed[(w, l, "layer_input")] for w in range(windows)]
        outp = [indexed[(w, l, "layer_output")] for w in range(windows)]
        hidden.append({"layer": l, "input": summarize_point_rows(inp), "output": summarize_point_rows(outp)})
        residual.append({
            "layer": l,
            "attn_residual_before_add": summarize_point_rows([indexed[(w, l, "attn_residual_before_add")] for w in range(windows)]),
            "attn_residual_after_add": summarize_point_rows([indexed[(w, l, "attn_residual_after_add")] for w in range(windows)]),
            "ffn_residual_before_add": summarize_point_rows([indexed[(w, l, "ffn_residual_before_add")] for w in range(windows)]),
            "ffn_residual_after_add": summarize_point_rows([indexed[(w, l, "ffn_residual_after_add")] for w in range(windows)]),
        })
    proj_metrics = {"per_projection": {}, "per_layer_point": point_rows}
    for point, proj in CAP.PROJECTION_POINT_TO_PROJECTION.items():
        all_rows = [indexed[(w, l, point)] for l in range(layers) for w in range(windows)]
        per_layer = {}
        for l in range(layers):
            per_layer[str(l)] = summarize_point_rows([indexed[(w, l, point)] for w in range(windows)])
        proj_metrics["per_projection"][proj] = {
            "point": point,
            "aggregate": summarize_point_rows(all_rows),
            "per_layer": per_layer,
        }
    layer_metrics = {"hidden_state": hidden, "residual_stream": residual}
    return layer_metrics, proj_metrics


def validate_token_rows(token_rows: list[dict], *, windows: int, rows_per_window: int) -> None:
    """Check exact (window, position) coverage and finite metrics."""
    seen = set()
    for r in token_rows:
        key = (int(r["window"]), int(r["position"]))
        if key in seen:
            raise CAP.CaptureError(f"duplicate token record {key}")
        seen.add(key)
        if not (0 <= key[0] < windows) or not (0 <= key[1] < rows_per_window):
            raise CAP.CaptureError(f"token record out of range: {key}")
        for k in ("kl_q8_ref_w4", "nll_q8_ref", "nll_w4"):
            if not math.isfinite(float(r[k])):
                raise CAP.CaptureError(f"non-finite token metric {k} at {key}")
    expected = {(w, pos) for w in range(windows) for pos in range(rows_per_window)}
    missing = expected - seen
    if missing:
        raise CAP.CaptureError(f"missing token records: {len(missing)} first={sorted(missing)[:3]}")
    extra = seen - expected
    if extra:
        raise CAP.CaptureError(f"unexpected token records: {sorted(extra)[:3]}")


def frequency_bucket_for_count(count: int) -> str:
    if count <= 0:
        return "unseen"
    if count <= 4:
        return "rare"
    if count <= 49:
        return "mid"
    return "common"


def frequency_counts_from_ids(freq_ids: Iterable[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for t in freq_ids:
        ti = int(t)
        counts[ti] = counts.get(ti, 0) + 1
    return counts


def build_frequency_report(token_rows: list[dict], freq_source_ids: list[int], source_path: str,
                           source_sha256: str, *, source_description: str) -> dict:
    counts = frequency_counts_from_ids(freq_source_ids)
    buckets = ("unseen", "rare", "mid", "common")
    acc = {b: {"rows": 0, "kl": [], "nll_q8": [], "nll_w4": [], "top1": [], "freq": []} for b in buckets}
    for r in token_rows:
        c = counts.get(int(r["target_id"]), 0)
        b = frequency_bucket_for_count(c)
        rec = acc[b]
        rec["rows"] += 1
        rec["kl"].append(float(r["kl_q8_ref_w4"]))
        rec["nll_q8"].append(float(r["nll_q8_ref"]))
        rec["nll_w4"].append(float(r["nll_w4"]))
        rec["top1"].append(float(r["top1_agree"]))
        rec["freq"].append(c)
        r["target_frequency_count"] = int(c)
        r["frequency_bucket"] = b
    total = len(token_rows)
    out_buckets = {}
    for b in buckets:
        rec = acc[b]
        n = rec["rows"]
        out_buckets[b] = {
            "rows": n, "fraction": (n / total) if total else 0.0,
            "mean_kl_q8_ref_w4": float(np.mean(rec["kl"])) if n else None,
            "mean_nll_q8_ref": float(np.mean(rec["nll_q8"])) if n else None,
            "mean_nll_w4": float(np.mean(rec["nll_w4"])) if n else None,
            "top1_agreement": float(np.mean(rec["top1"])) if n else None,
            "mean_target_frequency": float(np.mean(rec["freq"])) if n else None,
        }
    return {
        "source": {"path": source_path, "sha256": source_sha256, "description": source_description,
                   "candidate_output_independent": True, "token_count": len(freq_source_ids)},
        "bucket_boundaries": dict(FREQUENCY_BOUNDARIES),
        "aggregation_target": "teacher-forced target token id ids[row+1] for each predicted row",
        "buckets": out_buckets,
        "unclassified_reason": None,
    }


def first_disagreement_report(token_rows: list[dict], *, windows: int) -> dict:
    by_window: dict[int, list[dict]] = {}
    for r in token_rows:
        by_window.setdefault(int(r["window"]), []).append(r)
    per_seq = []
    prefixes = []
    for w in range(windows):
        rows = sorted(by_window.get(w, []), key=lambda x: int(x["position"]))
        if not rows:
            raise CAP.CaptureError(f"missing token rows for window {w}")
        positions = [int(r["position"]) for r in rows]
        if positions != list(range(len(rows))):
            raise CAP.CaptureError(f"misaligned token positions in window {w}")
        first = None
        for r in rows:
            if not int(r["top1_agree"]):
                first = int(r["position"])
                break
        prefix = len(rows) if first is None else first
        prefixes.append(prefix)
        per_seq.append({
            "window": w, "rows": len(rows), "first_disagreement_position": first,
            "no_disagreement": first is None, "matching_prefix_rows": prefix,
            "top1_agreement": float(np.mean([int(r["top1_agree"]) for r in rows])),
        })
    no_dis = sum(1 for s in per_seq if s["no_disagreement"])
    return {
        "definition": METRIC_DEFINITIONS["first_disagreement"],
        "per_sequence": per_seq,
        "sequences_total": windows,
        "sequences_no_disagreement": no_dis,
        "sequences_with_disagreement": windows - no_dis,
        "fraction_sequences_no_disagreement": no_dis / windows if windows else 0.0,
        "mean_matching_prefix_rows": float(np.mean(prefixes)) if prefixes else 0.0,
        "rows_total": len(token_rows),
    }


CSV_COLUMNS = [
    "record_type", "window", "layer", "point", "projection", "tokens", "width", "numel",
    "reference_rms", "candidate_rms", "rms_abs", "rms_rel", "cosine_global",
    "per_token_cosine_mean", "per_token_cosine_min", "per_token_cosine_std", "max_abs_err",
    "reference_sha256", "candidate_sha256",
    "position", "target_id", "target_frequency_count", "frequency_bucket",
    "kl_q8_ref_w4", "temperature", "nll_q8_ref", "nll_w4", "top1_agree",
    "q8_top1_id", "w4_top1_id",
]


def write_results_csv(path: Path, point_rows: list[dict], token_rows: list[dict]) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in sorted(point_rows, key=lambda x: (int(x["window"]), int(x["layer"]), x["point"])):
            row = {c: "" for c in CSV_COLUMNS}
            row.update({
                "record_type": "layer_point", "window": int(r["window"]), "layer": int(r["layer"]),
                "point": r["point"], "projection": r.get("projection") or "",
                "tokens": int(r["tokens"]), "width": int(r["width"]), "numel": int(r["numel"]),
                "reference_sha256": r.get("reference_sha256", ""), "candidate_sha256": r.get("candidate_sha256", ""),
            })
            for k in METRIC_FIELDS:
                row[k] = repr(float(r[k]))
            w.writerow(row)
        for r in sorted(token_rows, key=lambda x: (int(x["window"]), int(x["position"]))):
            row = {c: "" for c in CSV_COLUMNS}
            row.update({
                "record_type": "token_logit", "window": int(r["window"]), "position": int(r["position"]),
                "target_id": int(r["target_id"]), "target_frequency_count": int(r.get("target_frequency_count", 0)),
                "frequency_bucket": r.get("frequency_bucket", ""),
                "kl_q8_ref_w4": repr(float(r["kl_q8_ref_w4"])), "temperature": repr(float(TEMPERATURE)),
                "nll_q8_ref": repr(float(r["nll_q8_ref"])), "nll_w4": repr(float(r["nll_w4"])),
                "top1_agree": int(r["top1_agree"]),
                "q8_top1_id": int(r["q8_top1_id"]), "w4_top1_id": int(r["w4_top1_id"]),
            })
            w.writerow(row)
    return {"path": str(path), "sha256": sha256_file(path), "bytes": int(path.stat().st_size),
            "layer_point_rows": len(point_rows), "token_logit_rows": len(token_rows),
            "columns": list(CSV_COLUMNS)}


def final_logit_summary(token_rows: list[dict], *, windows: int, rows_per_window: int) -> dict:
    validate_token_rows(token_rows, windows=windows, rows_per_window=rows_per_window)
    kl = np.asarray([float(r["kl_q8_ref_w4"]) for r in token_rows], dtype=np.float64)
    nq = np.asarray([float(r["nll_q8_ref"]) for r in token_rows], dtype=np.float64)
    nw = np.asarray([float(r["nll_w4"]) for r in token_rows], dtype=np.float64)
    top1 = np.asarray([int(r["top1_agree"]) for r in token_rows], dtype=np.float64)
    per_window = []
    for w in range(windows):
        rows = [r for r in token_rows if int(r["window"]) == w]
        per_window.append({
            "window": w, "rows": len(rows),
            "kl_mean": float(np.mean([r["kl_q8_ref_w4"] for r in rows])),
            "nll_q8_mean": float(np.mean([r["nll_q8_ref"] for r in rows])),
            "nll_w4_mean": float(np.mean([r["nll_w4"] for r in rows])),
            "top1_agreement": float(np.mean([int(r["top1_agree"]) for r in rows])),
        })
    nll_q = float(nq.mean()); nll_w = float(nw.mean())
    ppl_q = math.exp(nll_q); ppl_w = math.exp(nll_w)
    return {
        "kl_direction": KL_DIRECTION,
        "temperature": TEMPERATURE,
        "rows": len(token_rows), "windows": windows,
        "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
        "kl_p95": float(np.percentile(kl, 95)), "kl_max": float(kl.max()), "kl_min": float(kl.min()),
        "nll_q8_mean": nll_q, "nll_w4a16_mean": nll_w, "delta_nll": nll_w - nll_q,
        "q8_ppl": ppl_q, "w4a16_ppl": ppl_w, "ppl_delta_pct": (ppl_w / ppl_q - 1.0) * 100.0,
        "top1_agreement": float(top1.mean()),
        "per_window": per_window,
        "first_disagreement": first_disagreement_report(token_rows, windows=windows),
    }


def validate_report(report: Mapping[str, Any], schema: Mapping[str, Any] | None = None) -> list[str]:
    """Validate report against required schema fields (returns error list)."""
    errors: list[str] = []
    if schema is not None:
        try:
            import jsonschema  # type: ignore
            v = jsonschema.Draft7Validator(schema)
            errors.extend(f"schema: {e.message}" for e in v.iter_errors(report))
            return errors
        except ImportError:
            pass
    required_top = [
        "format", "schema_version", "phase", "created_utc", "run_status", "models", "datasets",
        "evaluator", "parity", "capture_manifest", "layer_metrics", "projection_metrics",
        "final_logits", "token_frequency", "gpu_environment", "observations", "interpretations",
        "unresolved_questions", "conclusion", "production_unchanged", "provenance",
    ]
    for k in required_top:
        if k not in report:
            errors.append(f"missing top-level key {k}")
    if report.get("format") != REPORT_FORMAT:
        errors.append("wrong report format")
    if report.get("schema_version") != SCHEMA_VERSION:
        errors.append("wrong schema_version")
    if not isinstance(report.get("observations"), list) or not isinstance(report.get("interpretations"), list):
        errors.append("observations/interpretations must be lists")
    return errors


def validate_run_status(status: Mapping[str, Any]) -> None:
    if int(status.get("missing_records", 0)) != 0 and not status.get("missing_record_ids"):
        raise CAP.CaptureError("missing_records nonzero requires explicit missing_record_ids")
    if not isinstance(status.get("deviations_from_plan"), list):
        raise CAP.CaptureError("deviations_from_plan must be a list")


def build_synthetic_example_report() -> dict:
    """Build a complete synthetic example report (NOT a live model run)."""
    rng = np.random.default_rng(7)
    windows, rows_per_window, tokens = 2, 3, 4
    ref_rec = CAP.CaptureRecorder("q8_ref", raw_budget_bytes=0, include_sha256=True)
    cand_rec = CAP.CaptureRecorder("w4a16_v3", raw_budget_bytes=0, include_sha256=True)
    point_rows = []
    for w in range(windows):
        for l in range(CAP.LAYERS):
            for p in CAP.CAPTURE_POINTS:
                width = CAP.EXPECTED_WIDTH[p]
                if CAP.EXPECTED_DTYPE[p] == "float16":
                    ref = (rng.standard_normal((tokens, width)) * 0.1).astype(np.float16)
                    cand = (ref.astype(np.float32) + rng.standard_normal((tokens, width)).astype(np.float32) * 0.01).astype(np.float16)
                else:
                    ref = (rng.standard_normal((tokens, width)) * 0.1).astype(np.float32)
                    cand = (ref + rng.standard_normal((tokens, width)).astype(np.float32) * 0.01).astype(np.float32)
                a = ref_rec.record(w, l, p, ref)
                b = cand_rec.record(w, l, p, cand)
                m = CAP.tensor_error_metrics(ref, cand)
                point_rows.append({
                    "window": w, "layer": l, "point": p,
                    "projection": CAP.PROJECTION_POINT_TO_PROJECTION.get(p),
                    "tokens": tokens, "width": width, "numel": tokens * width, **m,
                    "reference_sha256": a["sha256"], "candidate_sha256": b["sha256"],
                })
    layer_metrics, proj_metrics = build_layer_and_projection_metrics(point_rows, windows=windows)
    # Deterministic synthetic token rows: window 0 first disagreement at row 2; window 1 none.
    top1_pattern = {0: [1, 1, 0], 1: [1, 1, 1]}
    target_ids = {0: [0, 2, 10], 1: [100, 3, 7]}
    token_rows = []
    for w in range(windows):
        for pos in range(rows_per_window):
            token_rows.append({
                "window": w, "position": pos, "target_id": target_ids[w][pos],
                "kl_q8_ref_w4": 0.02 + 0.01 * pos + 0.005 * w,
                "temperature": TEMPERATURE,
                "nll_q8_ref": 2.0 + 0.1 * pos, "nll_w4": 2.05 + 0.1 * pos + 0.01 * w,
                "top1_agree": top1_pattern[w][pos],
                "q8_top1_id": 10 + pos, "w4_top1_id": 10 + pos if top1_pattern[w][pos] else 99,
            })
    final_logits = final_logit_summary(token_rows, windows=windows, rows_per_window=rows_per_window)
    # frequency source: counts make buckets unseen=0, rare=2 (id 2), mid=10 rows in source? build explicit
    freq_ids = [2, 2] + [3] * 3 + [10] * 12 + [100] * 50 + [7] * 5
    freq_report = build_frequency_report(token_rows, freq_ids, "synthetic://freq", "0" * 64,
                                         source_description="synthetic fixture frequency source (not live)")
    cov_ref = ref_rec.coverage(range(windows))
    cov_cand = cand_rec.coverage(range(windows))
    parity = {
        "instrumented_vs_uninstrumented": {
            "q8_ref": CAP.parity_result(np.ones((2, 3), dtype=np.float32), np.ones((2, 3), dtype=np.float32)),
            "w4a16_v3": CAP.parity_result(np.ones((2, 3), dtype=np.float32), np.ones((2, 3), dtype=np.float32)),
        }
    }
    report = {
        "format": REPORT_FORMAT, "schema_version": SCHEMA_VERSION,
        "schema_file": "docs/w4a16-error-propagation.schema.json",
        "phase": "SYNTHETIC FIXTURE EXAMPLE (not a live model run)",
        "created_utc": "2026-01-01T00:00:00Z",
        "synthetic_example": True,
        "run_status": {
            "diagnostic_complete": False, "d1_outside_v1_v5_history": True,
            "d2_sealed_unevaluated": True, "input_alignment_verified": False,
            "parity_passed_both_paths": True, "missing_records": 0, "missing_record_ids": [],
            "deviations_from_plan": ["synthetic fixture example; not a live model run"],
            "target_gpu_minutes": 30, "actual_gpu_seconds": 0.0, "actual_wall_seconds": 0.0,
        },
        "models": {
            "reference": {"role": "reference", "name": "synthetic reference", "path": "synthetic://ref",
                          "sha256": "0" * 64, "weight_quant": "Q8_0"},
            "candidate": {"role": "candidate", "name": "synthetic candidate", "candidate": "combined-kl-g32",
                          "manifest": "synthetic://manifest", "manifest_sha256": "1" * 64,
                          "artifact_directory": "synthetic://artifact",
                          "combined_layer_digest_sha256": "2" * 64},
        },
        "datasets": {
            "D1": {"role": "diagnostic_corpus", "manifest_path": "synthetic://d1", "manifest_sha256": "3" * 64,
                   "input_file": "synthetic://d1.tokens", "input_file_sha256": "4" * 64,
                   "tokenizer": "synthetic tokenizer", "token_count": windows * tokens,
                   "window_scheme": "synthetic windows", "sequence_construction": "synthetic"},
            "D2": {"role": "sealed_confirmation_corpus", "manifest_path": "synthetic://d2",
                   "manifest_sha256": "5" * 64, "sealed": True, "evaluated": False},
        },
        "evaluator": {
            "config": {"context": tokens, "windows": windows, "tokens_per_window": tokens,
                       "predicted_tokens": windows * rows_per_window, "layers": list(range(CAP.LAYERS)),
                       "capture_points": list(CAP.CAPTURE_POINTS)},
            "metric_definitions": dict(METRIC_DEFINITIONS), "kl_direction": KL_DIRECTION,
            "rms_rel_eps": RMS_REL_EPS, "token_mask": "synthetic rows",
        },
        "parity": parity,
        "capture_manifest": {
            "schema_version": CAP.CAPTURE_SCHEMA_VERSION,
            "variants": {"q8_ref": cov_ref, "w4a16_v3": cov_cand},
            "raw_fixture": {"q8_ref": None, "w4a16_v3": None, "note": "synthetic fixture; no raw tensor files"},
            "records": {"q8_ref": [ref_rec.records[k] for k in sorted(ref_rec.records)],
                        "w4a16_v3": [cand_rec.records[k] for k in sorted(cand_rec.records)]},
        },
        "layer_metrics": layer_metrics,
        "projection_metrics": proj_metrics,
        "final_logits": final_logits,
        "token_frequency": freq_report,
        "gpu_environment": {
            "gpu_identity": "synthetic", "driver_version": "synthetic",
            "runtime_versions": {"synthetic": True}, "gpu_time_s": 0.0, "wall_time_s": 0.0,
            "memory_use": {"note": "synthetic"},
        },
        "observations": ["synthetic fixture observation"],
        "interpretations": ["synthetic fixture interpretation; not a model conclusion"],
        "unresolved_questions": ["synthetic fixture question"],
        "conclusion": {
            "decision_outcome": "freeze_w4a16_research",
            "rationale": "Synthetic fixture example only; not a live diagnostic result.",
            "d2_status": "sealed_unevaluated", "production_unchanged": True,
        },
        "production_unchanged": {"kernels": True, "blobs": True, "selector": True, "format": True,
                                 "planner_defaults": True, "quantisation_parameters": True},
        "provenance": {"script": "synthetic", "evaluator_commit": "synthetic", "git_commit": "synthetic"},
    }
    return report
