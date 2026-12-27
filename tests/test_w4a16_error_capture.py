"""Unit/negative tests for diagnostic capture, metric primitives and parity.

Pure Python (no GPU required) for Workstream A/C capture infrastructure and the
small synthetic capture fixture with expected layer/projection coverage.
Run: python tests\\test_w4a16_error_capture.py
"""
from __future__ import annotations

import inspect
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_error_capture as CAP


def expect_capture_error(fn, needle=None):
    try:
        fn()
    except CAP.CaptureError as e:
        if needle is not None and needle not in str(e):
            raise AssertionError(f"expected CaptureError containing {needle!r}, got {str(e)!r}")
        return True
    raise AssertionError("expected CaptureError was not raised")


def main() -> int:
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    # 1. capture-point schema and expected layer/projection coverage
    check("capture points cover 6 hidden/residual points and all 5 projection outputs for 16 layers",
          len(CAP.HIDDEN_POINTS) == 6 and set(CAP.PROJECTION_POINT_TO_PROJECTION.values()) == {"qkv", "o", "gate", "up", "down"} and
          len(CAP.CAPTURE_POINTS) == 11 and CAP.LAYERS == 16 and
          CAP.EXPECTED_WIDTH["qkv_output"] == 3072 and CAP.EXPECTED_WIDTH["gate_output"] == 8192 and
          CAP.EXPECTED_DTYPE["layer_input"] == "float16" and CAP.EXPECTED_DTYPE["qkv_output"] == "float32")

    # 1b. diagnostic-only evaluator flag: default None and all capture points instrumented
    import w4a16_quality_native as QN
    sig = inspect.signature(QN.NativeModel.forward)
    fsrc = inspect.getsource(QN.NativeModel.forward)
    found_points = set(re.findall(r'capture_hook\(l, "([a-z_]+)"', fsrc))
    check("NativeModel.forward capture_hook defaults to None and instruments all 11 capture points",
          "capture_hook" in sig.parameters and sig.parameters["capture_hook"].default is None and
          found_points == set(CAP.CAPTURE_POINTS), f"found={sorted(found_points)}")

    # 2. small synthetic capture fixture + bounded raw retention
    rng = np.random.default_rng(3)
    T = 3
    ref_rec = CAP.CaptureRecorder("q8_ref", raw_budget_bytes=400_000, raw_window=0, raw_token_limit=2,
                                  raw_layers=[0, 1], include_sha256=True)
    cand_rec = CAP.CaptureRecorder("w4a16_v3", raw_budget_bytes=400_000, raw_window=0, raw_token_limit=2,
                                   raw_layers=[0, 1], include_sha256=True)
    for l in range(CAP.LAYERS):
        for p in CAP.CAPTURE_POINTS:
            w = CAP.EXPECTED_WIDTH[p]
            dt = np.float16 if CAP.EXPECTED_DTYPE[p] == "float16" else np.float32
            ref = rng.standard_normal((T, w)).astype(dt)
            cand = (ref.astype(np.float32) + rng.standard_normal((T, w)).astype(np.float32) * 0.01).astype(dt)
            ref_rec.record(0, l, p, ref)
            cand_rec.record(0, l, p, cand)
    cr = ref_rec.coverage([0])
    cc = cand_rec.coverage([0])
    fixture_ok = (
        cr["expected_records"] == 176 and cr["recorded_records"] == 176 and cr["missing_count"] == 0 and
        cr["duplicate_count"] == 0 and cr["layers_covered"] == list(range(16)) and
        set(cr["projection_points_covered"]) == set(CAP.PROJECTION_POINTS) and
        set(cr["hidden_points_covered"]) == set(CAP.HIDDEN_POINTS) and
        cr["raw_records"] > 0 and cr["raw_used_bytes"] <= cr["raw_budget_bytes"] == 400_000 and
        all(v.shape[0] <= 2 for v in ref_rec.raw_arrays.values()) and
        cc["recorded_records"] == 176 and cc["missing_count"] == 0
    )
    check("synthetic capture fixture: all 16 layers x 11 points, projection coverage, bounded raw bytes", fixture_ok)
    with tempfile.TemporaryDirectory() as td:
        fx = ref_rec.save_raw_fixture(Path(td) / "fixture.npz", slice_tokens=2)
        with np.load(Path(td) / "fixture.npz") as z:
            zfiles = list(z.files)
            zshapes = [z[k].shape for k in zfiles]
        fx_ok = (fx["record_count"] == len(zfiles) and fx["slice_tokens"] == 2 and fx["byte_size"] > 0 and
                 fx["sha256"] == __import__("hashlib").sha256((Path(td) / "fixture.npz").read_bytes()).hexdigest() and
                 all(len(k.split("__")) == 4 for k in zfiles) and
                 all(s[0] <= 2 for s in zshapes))
    check("bounded raw capture fixture writes compressed npz with traceable metadata/hashes", fx_ok)
    # budget exhaustion marks skipped rather than exceeding budget
    small = CAP.CaptureRecorder("q8_ref", raw_budget_bytes=9000, raw_window=0, raw_token_limit=2,
                                raw_layers=[0], include_sha256=False)
    arr0 = rng.standard_normal((T, 2048)).astype(np.float16)
    r0 = small.record(0, 0, "layer_input", arr0)
    r1 = small.record(0, 0, "attn_residual_before_add", arr0)
    check("bounded capture refuses raw bytes beyond budget and records raw_skipped",
          r0.get("raw_slice") is not None and r1.get("raw_skipped") == "budget" and
          small.raw_used_bytes <= small.raw_budget_bytes)

    # 3. capture pair validation: joining, missing, duplicated, misaligned
    keys = CAP.validate_capture_pair(ref_rec.records, cand_rec.records, [0], expected_tokens=T)
    keys_ok = len(keys) == 176 and keys[0][0] == 0 and keys[-1][2] in CAP.CAPTURE_POINTS
    missing = dict(ref_rec.records); missing.pop((0, 5, "o_output"))
    dup = dict(ref_rec.records); dup[(0, 0, "layer_input")] = dict(ref_rec.records[(0, 0, "layer_input")])
    # Simulate duplicate keys: keys cannot duplicate in dict; test duplicate-id recorder instead.
    dup_rec = CAP.CaptureRecorder("q8_ref", raw_budget_bytes=0)
    dup_rec.record(0, 0, "layer_input", arr0)
    dup_ok = expect_capture_error(lambda: dup_rec.record(0, 0, "layer_input", arr0), "duplicate")
    bad_shape = dict(cand_rec.records); bad_shape[(0, 0, "layer_input")] = dict(bad_shape[(0, 0, "layer_input")], shape=[T, 1024])
    bad_meta = dict(cand_rec.records); bad_meta[(0, 0, "qkv_output")] = dict(bad_meta[(0, 0, "qkv_output")], window=1)
    errs = [
        expect_capture_error(lambda: CAP.validate_capture_pair(missing, cand_rec.records, [0]), "missing"),
        dup_ok,
        expect_capture_error(lambda: CAP.validate_capture_pair(ref_rec.records, bad_shape, [0]), "misaligned shape"),
        expect_capture_error(lambda: CAP.validate_capture_pair(ref_rec.records, bad_meta, [0]), "misaligned window"),
        expect_capture_error(lambda: CAP.validate_capture_pair(ref_rec.records, cand_rec.records, [0], expected_tokens=4), "misaligned token count"),
    ]
    check("capture joining by layer/point/window and explicit missing/duplicate/misaligned errors", keys_ok and all(errs))

    # 4. tensor error metric definitions + numerical stability
    a = np.ones((2, 4), dtype=np.float32)
    m0 = CAP.tensor_error_metrics(a, a)
    m1 = CAP.tensor_error_metrics(a, 2.0 * a)
    z = np.zeros((1, 4), dtype=np.float32)
    mz = CAP.tensor_error_metrics(z, np.full((1, 4), 1e-6, dtype=np.float32))
    metric_ok = (
        m0["rms_abs"] == 0.0 and m0["rms_rel"] == 0.0 and abs(m0["cosine_global"] - 1.0) < 1e-12 and
        m0["per_token_cosine_mean"] == 1.0 and
        abs(m1["rms_abs"] - 1.0) < 1e-12 and abs(m1["rms_rel"] - 1.0) < 1e-12 and
        abs(mz["rms_abs"] - 1e-6) < 1e-12 and abs(mz["rms_rel"] - 1e-6 / CAP.RMS_REL_EPS) < 1e-6 and
        np.isfinite(mz["rms_rel"]) and m0["rms_rel_eps"] == CAP.RMS_REL_EPS
    )
    expect_capture_error(lambda: CAP.tensor_error_metrics(a, a[:, :2]), "shape mismatch")
    expect_capture_error(lambda: CAP.tensor_error_metrics(np.array([[np.nan]]), np.array([[0.0]])), "non-finite")
    check("RMS absolute/relative (documented eps), global and per-token cosine definitions and guards", metric_ok)

    # 5. KL direction and masking
    q = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5]]))
    w = np.log(np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1], [0.1, 0.1, 0.8]]))
    kl_qw = CAP.categorical_kl(q, w)
    kl_wq = CAP.categorical_kl(w, q)
    manual_qw = float(np.sum(np.exp(q[0]) * (np.log(np.exp(q[0])) - np.log(np.exp(w[0])))))
    masked = CAP.categorical_kl(q, w, mask=np.array([True, False, True]))
    kl_ok = (len(kl_qw) == 3 and abs(kl_qw[0] - manual_qw) < 1e-12 and
             not np.allclose(kl_qw, kl_wq) and len(masked) == 2 and np.allclose(masked, kl_qw[[0, 2]]) and
             np.all(kl_qw >= 0))
    expect_capture_error(lambda: CAP.categorical_kl(q, w, mask=np.array([True, False])), "mask shape")
    expect_capture_error(lambda: CAP.categorical_kl(np.array([[np.inf, 0.0]]), np.array([[0.0, 0.0]])), "non-finite")
    check("KL(Q8_ref || W4A16) direction is explicit, stable, nonnegative and row-mask aware", kl_ok)

    # 6. instrumentation parity result fields
    p0 = CAP.parity_result(a, a)
    p1 = CAP.parity_result(a, a + 1e-7)
    p2 = CAP.parity_result(a, a + 1e-2)
    parity_ok = (
        p0["bit_exact"] and p0["passed"] and p0["max_abs_diff"] == 0.0 and
        (not p1["bit_exact"]) and p1["passed"] and p1["tolerance"] == CAP.PARITY_TOLERANCE and
        (not p2["passed"]) and p2["max_abs_diff"] > CAP.PARITY_TOLERANCE and
        set(p0) >= {"shape", "numel", "max_abs_diff", "bit_exact", "tolerance", "allclose", "passed"}
    )
    expect_capture_error(lambda: CAP.parity_result(a, a[:1]), "parity shape")
    check("instrumentation parity result records max_abs_diff, bit_exact, tolerance and pass/fail", parity_ok)

    print(f"W4A16 ERROR CAPTURE: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
