"""Diagnostic-only forward-pass capture for W4A16 error-propagation investigation.

Workstream A: capture points, bounded recorder, capture-pair validation and
instrumentation parity helpers.  No changes to inference defaults, weights,
quantisation parameters or production paths.  Instrumentation is enabled only
when NativeModel.forward(..., capture_hook=...) is passed explicitly.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

CAPTURE_SCHEMA_VERSION = 1
HIDDEN_WIDTH = 2048
QKV_WIDTH = 3072
FFN_WIDTH = 8192
LAYERS = 16
RMS_REL_EPS = 1e-8
COSINE_EPS = 1e-30
PARITY_TOLERANCE = 1e-6

# Six hidden/residual capture points and five projection-output capture points.
HIDDEN_POINTS = (
    "layer_input",
    "attn_residual_before_add",
    "attn_residual_after_add",
    "ffn_residual_before_add",
    "ffn_residual_after_add",
    "layer_output",
)
PROJECTION_POINT_TO_PROJECTION = {
    "qkv_output": "qkv",
    "o_output": "o",
    "gate_output": "gate",
    "up_output": "up",
    "down_output": "down",
}
PROJECTION_POINTS = tuple(PROJECTION_POINT_TO_PROJECTION.keys())
CAPTURE_POINTS = HIDDEN_POINTS + PROJECTION_POINTS
EXPECTED_WIDTH = {
    "layer_input": HIDDEN_WIDTH,
    "attn_residual_before_add": HIDDEN_WIDTH,
    "attn_residual_after_add": HIDDEN_WIDTH,
    "ffn_residual_before_add": HIDDEN_WIDTH,
    "ffn_residual_after_add": HIDDEN_WIDTH,
    "layer_output": HIDDEN_WIDTH,
    "qkv_output": QKV_WIDTH,
    "o_output": HIDDEN_WIDTH,
    "gate_output": FFN_WIDTH,
    "up_output": FFN_WIDTH,
    "down_output": HIDDEN_WIDTH,
}
EXPECTED_DTYPE = {
    **{p: "float16" for p in HIDDEN_POINTS},
    **{p: "float32" for p in PROJECTION_POINTS},
}
VARIANTS = ("q8_ref", "w4a16_v3")


class CaptureError(ValueError):
    """Missing, duplicated, malformed or misaligned capture data."""


def dtype_name(dtype: Any) -> str:
    d = np.dtype(dtype)
    if d == np.float16:
        return "float16"
    if d == np.float32:
        return "float32"
    if d == np.float64:
        return "float64"
    return str(d)


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def capture_id(variant: str, window: int, layer: int, point: str) -> str:
    return f"{variant}:w{int(window):02d}:l{int(layer):02d}:{point}"


def validate_point_meta(layer: int, point: str, shape: tuple[int, ...], dtype: str) -> None:
    if point not in CAPTURE_POINTS:
        raise CaptureError(f"unknown capture point {point!r}")
    if not isinstance(layer, int) or isinstance(layer, bool) or not (0 <= layer < LAYERS):
        raise CaptureError(f"layer out of range: {layer!r}")
    if len(shape) != 2:
        raise CaptureError(f"capture tensor must be 2-D [tokens, width], got shape {shape}")
    tokens, width = int(shape[0]), int(shape[1])
    if tokens <= 0 or width != EXPECTED_WIDTH[point]:
        raise CaptureError(f"capture shape mismatch for {point}: got {shape}, expected [T, {EXPECTED_WIDTH[point]}]")
    if dtype != EXPECTED_DTYPE[point]:
        raise CaptureError(f"capture dtype mismatch for {point}: got {dtype}, expected {EXPECTED_DTYPE[point]}")


def make_record(variant: str, window: int, layer: int, point: str, arr: np.ndarray,
                *, include_sha256: bool = True) -> dict:
    if variant not in VARIANTS:
        raise CaptureError(f"unknown variant {variant!r}")
    if not isinstance(window, int) or isinstance(window, bool) or window < 0:
        raise CaptureError(f"window out of range: {window!r}")
    a = np.asarray(arr)
    dn = dtype_name(a.dtype)
    validate_point_meta(layer, point, tuple(a.shape), dn)
    rec = {
        "capture_id": capture_id(variant, window, layer, point),
        "variant": variant,
        "window": int(window),
        "layer": int(layer),
        "point": point,
        "shape": [int(a.shape[0]), int(a.shape[1])],
        "dtype": dn,
        "numel": int(a.size),
        "byte_size": int(a.nbytes),
        "tokens": int(a.shape[0]),
        "width": int(a.shape[1]),
        "kind": "projection" if point in PROJECTION_POINT_TO_PROJECTION else "hidden_residual",
        "projection": PROJECTION_POINT_TO_PROJECTION.get(point),
    }
    if include_sha256:
        rec["sha256"] = array_sha256(a)
    return rec


class CaptureRecorder:
    """Records capture metadata for one variant and optionally a bounded raw slice.

    Raw retention is bounded by raw_budget_bytes; when the budget is exhausted
    later tensors are recorded with metadata/hash only and raw_skipped='budget'.
    """

    def __init__(self, variant: str, *, raw_budget_bytes: int = 0, raw_window: int = 0,
                 raw_token_limit: int = 0, raw_layers: Iterable[int] | None = None,
                 include_sha256: bool = True):
        if variant not in VARIANTS:
            raise CaptureError(f"unknown variant {variant!r}")
        self.variant = variant
        self.raw_budget_bytes = int(raw_budget_bytes)
        self.raw_window = int(raw_window)
        self.raw_token_limit = int(raw_token_limit)
        self.raw_layers = None if raw_layers is None else {int(x) for x in raw_layers}
        self.include_sha256 = bool(include_sha256)
        self.records: dict[tuple[int, int, str], dict] = {}
        self.raw_arrays: dict[str, np.ndarray] = {}
        self.raw_used_bytes = 0
        self.duplicate_ids: list[str] = []
        self.raw_skipped: dict[str, str] = {}

    def record(self, window: int, layer: int, point: str, arr: np.ndarray) -> dict:
        rec = make_record(self.variant, window, layer, point, arr, include_sha256=self.include_sha256)
        key = (int(window), int(layer), point)
        if key in self.records:
            self.duplicate_ids.append(rec["capture_id"])
            raise CaptureError(f"duplicate capture record {rec['capture_id']}")
        a = np.asarray(arr)
        if (self.raw_budget_bytes > 0 and self.raw_token_limit > 0 and
                int(window) == self.raw_window and
                (self.raw_layers is None or int(layer) in self.raw_layers)):
            n = min(int(a.shape[0]), self.raw_token_limit)
            sl = np.ascontiguousarray(a[:n])
            budget_left = self.raw_budget_bytes - self.raw_used_bytes
            if sl.nbytes <= budget_left:
                self.raw_arrays[rec["capture_id"]] = sl.copy()
                self.raw_used_bytes += int(sl.nbytes)
                rec["raw_slice"] = {"tokens": n, "byte_size": int(sl.nbytes), "key": rec["capture_id"]}
            else:
                self.raw_skipped[rec["capture_id"]] = "budget"
                rec["raw_skipped"] = "budget"
        else:
            if self.raw_budget_bytes > 0:
                rec["raw_skipped"] = "outside_bounded_selector"
        self.records[key] = rec
        return rec

    def coverage(self, expected_windows: Iterable[int], expected_layers: Iterable[int] = range(LAYERS),
                 expected_points: Iterable[str] = CAPTURE_POINTS) -> dict:
        exp = {(int(w), int(l), p) for w in expected_windows for l in expected_layers for p in expected_points}
        got = set(self.records)
        missing = sorted(exp - got)
        extra = sorted(got - exp)
        return {
            "variant": self.variant,
            "expected_records": len(exp),
            "recorded_records": len(got),
            "missing_count": len(missing),
            "missing": [capture_id(self.variant, w, l, p) for (w, l, p) in missing],
            "extra_count": len(extra),
            "extra": [capture_id(self.variant, w, l, p) for (w, l, p) in extra],
            "duplicate_count": len(self.duplicate_ids),
            "duplicate_ids": list(self.duplicate_ids),
            "layers_covered": sorted({k[1] for k in got}),
            "points_covered": sorted({k[2] for k in got}),
            "projection_points_covered": sorted({k[2] for k in got if k[2] in PROJECTION_POINT_TO_PROJECTION}),
            "hidden_points_covered": sorted({k[2] for k in got if k[2] in HIDDEN_POINTS}),
            "raw_records": len(self.raw_arrays),
            "raw_used_bytes": int(self.raw_used_bytes),
            "raw_budget_bytes": int(self.raw_budget_bytes),
            "raw_skipped": dict(self.raw_skipped),
        }

    def save_raw_fixture(self, path: Path, *, slice_tokens: int | None = None) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.raw_arrays:
            raise CaptureError("no raw arrays retained for fixture")
        safe = {k.replace(":", "__"): v for k, v in self.raw_arrays.items()}
        np.savez_compressed(path, **safe)
        n_tok = int(slice_tokens) if slice_tokens is not None else max(int(a.shape[0]) for a in self.raw_arrays.values())
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "byte_size": int(path.stat().st_size),
            "record_count": len(self.raw_arrays),
            "slice_tokens": n_tok,
            "capture_ids": sorted(self.raw_arrays.keys()),
            "npz_key_encoding": "capture_id with ':' replaced by '__'",
            "format": "npz compressed; each array is the first slice_tokens rows of the named capture_id",
        }

    def manifest(self, expected_windows: Iterable[int]) -> dict:
        return {
            "schema_version": CAPTURE_SCHEMA_VERSION,
            "variant": self.variant,
            "records": [self.records[k] for k in sorted(self.records)],
            "coverage": self.coverage(expected_windows),
        }


def validate_capture_pair(ref_records: Mapping[tuple[int, int, str], dict],
                          cand_records: Mapping[tuple[int, int, str], dict],
                          expected_windows: Iterable[int],
                          expected_layers: Iterable[int] = range(LAYERS),
                          expected_points: Iterable[str] = CAPTURE_POINTS,
                          expected_tokens: int | None = None) -> list[tuple[int, int, str]]:
    """Validate completeness/alignment of two capture maps; return sorted keys.

    Raises CaptureError with explicit missing/duplicate/misaligned details rather
    than silently omitting records.
    """
    windows = [int(w) for w in expected_windows]
    layers = [int(l) for l in expected_layers]
    points = list(expected_points)
    expected = {(w, l, p) for w in windows for l in layers for p in points}
    for name, recs in (("ref", ref_records), ("cand", cand_records)):
        keys = list(recs.keys())
        if len(keys) != len(set(keys)):
            raise CaptureError(f"{name} has duplicate capture keys")
    ref_keys, cand_keys = set(ref_records), set(cand_records)
    ref_missing = sorted(expected - ref_keys)
    cand_missing = sorted(expected - cand_keys)
    if ref_missing or cand_missing:
        raise CaptureError(f"missing capture records: ref={len(ref_missing)} cand={len(cand_missing)} "
                           f"first={ref_missing[:2] or cand_missing[:2]}")
    ref_extra = sorted(ref_keys - expected)
    cand_extra = sorted(cand_keys - expected)
    if ref_extra or cand_extra:
        raise CaptureError(f"unexpected capture records: ref={ref_extra[:2]} cand={cand_extra[:2]}")
    for key in sorted(expected):
        a, b = ref_records[key], cand_records[key]
        if a.get("layer") != b.get("layer") or a.get("point") != b.get("point"):
            raise CaptureError(f"misaligned layer/point metadata at {key}")
        if a.get("shape") != b.get("shape"):
            raise CaptureError(f"misaligned shape at {key}: ref={a.get('shape')} cand={b.get('shape')}")
        if a.get("dtype") != b.get("dtype"):
            raise CaptureError(f"misaligned dtype at {key}: ref={a.get('dtype')} cand={b.get('dtype')}")
        if a.get("window") != key[0] or b.get("window") != key[0]:
            raise CaptureError(f"misaligned window metadata at {key}")
        if expected_tokens is not None and (a["shape"][0] != expected_tokens or b["shape"][0] != expected_tokens):
            raise CaptureError(f"misaligned token count at {key}: expected {expected_tokens}, "
                               f"ref={a['shape'][0]} cand={b['shape'][0]}")
    return sorted(expected)


def tensor_error_metrics(ref: np.ndarray, cand: np.ndarray, *, eps: float = RMS_REL_EPS) -> dict:
    """RMS/cosine metrics for corresponding reference (Q8) and candidate (W4) tensors."""
    r = np.asarray(ref)
    c = np.asarray(cand)
    if r.shape != c.shape:
        raise CaptureError(f"tensor shape mismatch: ref={r.shape} cand={c.shape}")
    if r.ndim != 2 or r.size == 0:
        raise CaptureError(f"expected non-empty 2-D tensors, got {r.shape}")
    rf = r.astype(np.float64, copy=False)
    cf = c.astype(np.float64, copy=False)
    if not (np.all(np.isfinite(rf)) and np.all(np.isfinite(cf))):
        raise CaptureError("non-finite values in capture tensor")
    diff = cf - rf
    rms_abs = float(np.sqrt(np.mean(diff * diff)))
    ref_rms = float(np.sqrt(np.mean(rf * rf)))
    cand_rms = float(np.sqrt(np.mean(cf * cf)))
    rms_rel = float(rms_abs / max(ref_rms, float(eps)))
    dot = float(np.einsum("ij,ij->", rf, cf))
    denom = float(np.sqrt(np.einsum("ij,ij->", rf, rf)) * np.sqrt(np.einsum("ij,ij->", cf, cf)))
    cosine_global = float(dot / (denom + COSINE_EPS))
    # Per-token cosine across the feature dimension (flattened per-token vectors).
    r_norm = np.sqrt(np.einsum("ij,ij->i", rf, rf))
    c_norm = np.sqrt(np.einsum("ij,ij->i", cf, cf))
    row_dot = np.einsum("ij,ij->i", rf, cf)
    per_tok = row_dot / (r_norm * c_norm + COSINE_EPS)
    return {
        "tokens": int(r.shape[0]),
        "width": int(r.shape[1]),
        "numel": int(r.size),
        "reference_rms": ref_rms,
        "candidate_rms": cand_rms,
        "rms_abs": rms_abs,
        "rms_rel": rms_rel,
        "rms_rel_eps": float(eps),
        "cosine_global": cosine_global,
        "per_token_cosine_mean": float(np.mean(per_tok)),
        "per_token_cosine_min": float(np.min(per_tok)),
        "per_token_cosine_std": float(np.std(per_tok)),
        "max_abs_err": float(np.max(np.abs(diff))),
    }


def categorical_kl(q_logits: np.ndarray, w_logits: np.ndarray, *, mask: np.ndarray | None = None) -> np.ndarray:
    """KL(P_q || P_w) per row with optional boolean row mask; stable softmax.

    Direction is explicit: reference q first, candidate w second.  Rows with
    mask False are excluded before returning (empty mask -> empty array).
    """
    q = np.asarray(q_logits, dtype=np.float64)
    w = np.asarray(w_logits, dtype=np.float64)
    if q.shape != w.shape or q.ndim != 2:
        raise CaptureError(f"logit arrays must have equal 2-D shape, got {q.shape} vs {w.shape}")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(w))):
        raise CaptureError("non-finite logits")
    def logsm(x):
        m = np.max(x, axis=1, keepdims=True)
        return x - m - np.log(np.sum(np.exp(x - m), axis=1, keepdims=True))
    lq = logsm(q)
    lw = logsm(w)
    kl = np.sum(np.exp(lq) * (lq - lw), axis=1)
    kl = np.maximum(kl, 0.0)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != (q.shape[0],):
            raise CaptureError(f"mask shape mismatch: {m.shape} vs {q.shape[0]}")
        kl = kl[m]
    return kl


def parity_result(uninstrumented: np.ndarray, instrumented: np.ndarray, *,
                  tolerance: float = PARITY_TOLERANCE) -> dict:
    a = np.asarray(uninstrumented, dtype=np.float64)
    b = np.asarray(instrumented, dtype=np.float64)
    if a.shape != b.shape:
        raise CaptureError(f"parity shape mismatch: {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise CaptureError("non-finite parity tensors")
    d = np.abs(a - b)
    max_abs = float(np.max(d)) if a.size else 0.0
    exact = bool(np.array_equal(a, b))
    return {
        "shape": list(a.shape),
        "numel": int(a.size),
        "max_abs_diff": max_abs,
        "bit_exact": exact,
        "tolerance": float(tolerance),
        "allclose": bool(max_abs <= tolerance),
        "passed": bool(max_abs <= tolerance),
    }
