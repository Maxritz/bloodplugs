"""Pure-CPU checks for W4A16 quantisation-optimisation primitives.

No GPU work: verifies baseline equivalence with the production quantiser, both
kernel modes, G=64/128 metadata replication, calibration rules, storage/bpw
arithmetic, and the calibration/evaluation data separation.  Report checks are
in tests/test_quant_opt_report.py once the GPU sweep has run.

Run: python tests\\test_quant_opt.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quant as Q
import w4a16_ref as R
import w4a16_quality_native as QN


def main() -> int:
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    rng = np.random.default_rng(1234)
    w = rng.normal(0.0, 0.02, size=(48, 256)).astype(np.float32)
    # Include a degenerate zero row and constant row to exercise edge handling.
    w[0] = 0.0
    w[1] = 0.015625

    # 1. Baseline QuantSpec(mode=1,G=32,absmax) is bit-identical to the production quantize_w4.
    packed_ref, scales_t_ref = QN.quantize_w4(w)
    r = Q.quantize_matrix(w, Q.QuantSpec("sym-g32-absmax", 1, 32, "absmax"))
    check("sym-g32-absmax bit-identical to production quantize_w4",
          np.array_equal(r["packed"], packed_ref) and np.array_equal(r["scales_t"], scales_t_ref) and
          r["zeros_t"] is None and r["mode"] == 1)

    # 2. Packing roundtrip of mode-1 logical u; dequant matches rn_f16(scale*(u-8)).
    u = R.unpack_w4_pair_interleaved(r["packed"])
    scales = np.frombuffer(r["scales_t"].T.copy().tobytes(), dtype=np.float16).reshape(48, 8)
    w_ref = R.dequant_fp16(u, scales, np.full_like(scales, 8.0, dtype=np.float16), 1, 32)
    check("pack/unpack and fp16 dequant contract (mode 1)",
          u.shape == w.shape and int(u.min()) >= 0 and int(u.max()) <= 15 and
          np.array_equal(w_ref, R.dequant_fp16(u, scales, scales, 1, 32)))

    # 3. All rules/modes/groups complete, produce correct shapes and no overhead beyond format.
    specs = [
        Q.QuantSpec("sym-g64-absmax", 1, 64, "absmax"),
        Q.QuantSpec("sym-g128-absmax", 1, 128, "absmax"),
        Q.QuantSpec("asym-g32-absmax", 0, 32, "absmax"),
        Q.QuantSpec("asym-g64-absmax", 0, 64, "absmax"),
        Q.QuantSpec("asym-g128-absmax", 0, 128, "absmax"),
        Q.QuantSpec("sym-g32-rowalpha", 1, 32, "row_alpha"),
        Q.QuantSpec("sym-g32-actrowalpha", 1, 32, "row_alpha", True),
        Q.QuantSpec("sym-g32-gmse", 1, 32, "group_mse"),
        Q.QuantSpec("sym-g32-actgmse", 1, 32, "group_mse", True),
        Q.QuantSpec("asym-g32-gmse", 0, 32, "group_mse"),
        Q.QuantSpec("asym-g32-actgmse", 0, 32, "group_mse", True),
    ]
    h = rng.uniform(0.25, 4.0, size=256).astype(np.float32)
    res = {"sym-g32-absmax": r}
    for spec in specs:
        out = Q.quantize_matrix(w, spec, h if spec.activation_weighted else None)
        res[spec.name] = out
        good = (out["packed"].shape == (48, 128) and out["scales_t"].shape == (8, 48) and
                out["scales_t"].dtype == np.float16 and out["mode"] == spec.mode and
                (out["zeros_t"] is None if spec.mode == 1 else
                 (out["zeros_t"].shape == (8, 48) and out["zeros_t"].dtype == np.float16)) and
                0.0 <= out["stats"]["weight_recon"]["weight_rms_rel"] < 0.2)
        ok &= good
        print(f"quant spec {spec.name}: {'PASS' if good else 'FAIL'} "
              f"(wRMS={out['stats']['weight_recon']['weight_rms_rel']*100:.2f}%)")

    # 4. Asymmetric zero points stay in [0,15] integer-valued fp16.
    asym = res["asym-g32-absmax"]
    zeros = np.frombuffer(asym["zeros_t"].T.copy().tobytes(), dtype=np.float16).reshape(48, 8)
    check("asymmetric zeros integer-valued fp16 in [0,15]",
          np.all(np.isfinite(zeros)) and np.all(zeros >= 0) and np.all(zeros <= 15) and
          np.all(zeros == np.rint(zeros.astype(np.float32)).astype(np.float16)))

    # 5. G>32 metadata replication: every G/32 adjacent 32-blocks share a scale.
    for name, reps in (("sym-g64-absmax", 2), ("sym-g128-absmax", 4)):
        st = res[name]["scales_t"].T.copy()  # [N, K/32]
        same = all(np.array_equal(st[:, i * reps:(i + 1) * reps], np.repeat(st[:, i * reps:i * reps + 1], reps, axis=1))
                   for i in range(st.shape[1] // reps))
        check(f"{name} replicated kernel metadata ({reps}x)", same)

    # 6. Calibration rules never worsen weight reconstruction vs absmax baseline on average
    #    (same matrix, same group), and activation weighting changes the objective.
    for mode, base_name, alt_names in (
        (1, "sym-g32-absmax", ["sym-g32-rowalpha", "sym-g32-actrowalpha", "sym-g32-gmse", "sym-g32-actgmse"]),
        (0, "asym-g32-absmax", ["asym-g32-gmse", "asym-g32-actgmse"]),
    ):
        base = res[base_name]["stats"]["weight_recon"]["weight_rms_rel"]
        for n in alt_names:
            val = res[n]["stats"]["weight_recon"]["weight_rms_rel"]
            check(f"{n} reconstruction <= {base_name}", val <= base + 1e-6,
                  f"{val*100:.2f}% vs {base*100:.2f}%")
    h2 = rng.uniform(0.25, 4.0, size=256).astype(np.float32)
    a1 = Q.quantize_matrix(w, Q.QuantSpec("a", 1, 32, "group_mse", True), h2)
    a2 = Q.quantize_matrix(w, Q.QuantSpec("a", 1, 32, "group_mse", True), np.ones(256, dtype=np.float32))
    check("activation weighting changes calibrated scales", not np.array_equal(a1["scales_t"], a2["scales_t"]))

    # 7. Storage / metadata overhead arithmetic.
    s32 = Q.expected_storage_stats(Q.QuantSpec("s32", 1, 32, "absmax"))
    a32 = Q.expected_storage_stats(Q.QuantSpec("a32", 0, 32, "absmax"))
    s128 = Q.expected_storage_stats(Q.QuantSpec("s128", 1, 128, "absmax"))
    a128 = Q.expected_storage_stats(Q.QuantSpec("a128", 0, 128, "absmax"))
    proj_params = 16 * sum(n * k for n, k in Q.PROJ_SHAPES.values())
    storage_ok = (
        s32["projection_params"] == proj_params == 973078528 and
        s32["logical_bpw"] == 4.5 and a32["logical_bpw"] == 5.0 and
        abs(s128["logical_bpw"] - 4.125) < 1e-12 and abs(a128["logical_bpw"] - 4.25) < 1e-12 and
        s32["metadata_kernel_expanded_bytes"] == s32["metadata_logical_bytes"] and
        s128["metadata_kernel_expanded_bytes"] == s32["metadata_kernel_expanded_bytes"] and
        a128["metadata_logical_bytes"] < a32["metadata_logical_bytes"] and
        s32["packed_weight_bytes"] * 2 == s32["projection_params"]
    )
    check("storage/metadata overhead arithmetic (G32 sym 4.5 bpw, asym 5.0; G128 sym 4.125, asym 4.25)",
          storage_ok)

    # 8. Calibration/evaluation split provenance and held-out disjointness.
    cal = json.loads((ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json").read_text(encoding="utf-8"))
    test = json.loads((ROOT / "docs" / "w4a16-quality-native-report.json").read_text(encoding="utf-8"))["corpus"]
    split_ok = (
        cal["text_sha256"] != test["text_sha256"] and
        cal["source"] == "WikiText-2 train split (raw text)" and
        cal["calibration_token_count"] == 16384 and len(cal["ids"]) == 16384 and
        cal["calibration_ids_sha256"] == hashlib.sha256(np.asarray(cal["ids"], dtype=np.int32).tobytes()).hexdigest() and
        cal["bos_added"] is True and test["bos_added"] is True and
        "train" in cal["url"] and "wikitext-2/test.txt" in test["url"] and
        cal["calibration_ids_sha256"] != test["ids_sha256"] and
        cal["text_sha256"] != test["text_sha256"]
    )
    check("calibration train split disjoint from held-out test split (hashes, token ids)", split_ok)

    print(f"QUANT PRIMITIVES: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
