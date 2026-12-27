"""Pure-CPU checks for W4A16 Quality Optimisation v2 primitives.

Run: python tests\\test_quant_v2.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quant as Q
import w4a16_quant_v2 as V2
import w4a16_ref as R


def deq_m0(result):
    u = R.unpack_w4_pair_interleaved(result["packed"])
    scales = np.ascontiguousarray(result["scales_t"].T, dtype=np.float16)
    zeros = np.ascontiguousarray(result["zeros_t"].T, dtype=np.float16)
    return R.dequant_fp16(u, scales, zeros, 0, group=32)


def main() -> int:
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= bool(cond)
        print(f"{name}: {'PASS' if cond else 'FAIL'}{(' - ' + detail) if detail else ''}")

    rng = np.random.default_rng(7)
    # 1. Tail token weights: length, mean 1, tail fraction, deterministic threshold.
    nll = [rng.exponential(1.5, 2047).astype(np.float32) for _ in range(8)]
    omega, meta = V2.tail_token_weights(nll, 2048)
    tails = int(np.sum(omega > 1.0))
    check("tail token weights: mean 1, ~10% top-NLL tokens weighted 3x",
          omega.size == 16384 and abs(float(omega.mean()) - 1.0) < 1e-5 and
          abs(meta["tail_token_fraction"] - 0.10) < 0.01 and
          0.095 <= tails / 16384 <= 0.105 and meta["tail_weight"] == 3.0,
          f"tail_frac={meta['tail_token_fraction']:.4f}")

    # 2. Weighted second moments vs direct computation.
    xs = [rng.normal(0, 1, (16, 64)).astype(np.float16) for _ in range(2)]
    om = rng.uniform(0.5, 2.0, 32).astype(np.float32); om /= om.mean()
    h = V2.second_moments(xs, om)
    X = np.concatenate([a.astype(np.float64) for a in xs], 0)
    href = (X * X * om.astype(np.float64)[:, None]).sum(0) / om.sum()
    href = href / href.mean()
    check("weighted calibration second moment matches direct formula",
          np.allclose(h, href, rtol=1e-5, atol=1e-6))

    # 3. Hessian pair equals separate unweighted/weighted inverses.
    xw = [rng.normal(0, 1, (32, 48)).astype(np.float16) for _ in range(2)]
    omw = rng.uniform(0.5, 2.0, 64).astype(np.float32); omw /= omw.mean()
    hu, ht, info = V2.compute_hessian_inv_pair(xw, omw)
    hu2, _ = V2.compute_hessian_inv(xw, None)
    ht2, _ = V2.compute_hessian_inv(xw, omw)
    check("Hessian pair matches separate inverses; damp finite",
          np.allclose(hu, hu2, atol=1e-4) and np.allclose(ht, ht2, atol=1e-4) and
          info["unweighted"]["damp"] > 0 and info["tail_weighted"]["damp"] > 0)

    # 4. Blocked GPTQ correctness: identity-ish diagonal Hinv == plain asym absmax quant;
    #    full SPD Hinv reduces Hessian-weighted error vs plain quant.
    N, K, G = 32, 128, 32
    W = rng.normal(0, 0.02, (N, K)).astype(np.float32)
    Hdiag = np.diag(np.full(K, 2.0, dtype=np.float32))
    rg = V2.gptq_blocked_asym(W, Hdiag, fit="absmax", block=64)
    # plain quant per group: reproduce scales/zeros and q
    wg = W.reshape(N, K // G, G)
    mn = wg.min(2); mx = wg.max(2); span = mx - mn
    s = np.maximum(span / 15.0, 1e-6).astype(np.float16)
    s32 = s.astype(np.float32)
    z = np.clip(np.rint(-mn / s32), 0, 15).astype(np.float16)
    z32 = z.astype(np.float32)
    q = np.clip(np.rint(wg / s32[:, :, None] + z32[:, :, None]), 0, 15).astype(np.uint8).reshape(N, K)
    plain = R.pack_for_kernel(q, 0)
    check("blocked GPTQ with diagonal Hinv reproduces plain asymmetric group quantisation",
          np.array_equal(rg["packed"], plain))

    X = rng.normal(0, 1, (256, K)).astype(np.float32)
    H = X.T @ X / 256.0
    H += 0.01 * np.mean(np.diag(H)) * np.eye(K, dtype=np.float32)
    Hinv = np.linalg.inv(H).astype(np.float32)
    r_gptq = V2.gptq_blocked_asym(W, Hinv, fit="absmax", block=64)
    r_plain = V2.gptq_blocked_asym(W, np.diag(np.diag(Hinv)), fit="absmax", block=64)
    de_g = deq_m0(r_gptq).astype(np.float32)
    de_p = deq_m0(r_plain).astype(np.float32)
    def hess_err(D):
        E = W.astype(np.float64) - D.astype(np.float64)
        return float(np.einsum("nk,kl,nl->", E, H.astype(np.float64), E))
    eg, ep = hess_err(de_g), hess_err(de_p)
    check("GPTQ error compensation reduces Hessian-weighted error vs uncompensated",
          eg < ep, f"{eg:.6g} < {ep:.6g}")

    # 5. Tail-weighted group fit never worse than absmax in weighted objective for a matrix.
    h_j = rng.uniform(0.5, 2.0, K).astype(np.float32)
    r_tail = V2.gptq_blocked_asym(W, Hdiag, fit="tailmse", h_j=h_j, block=64)
    de_t = deq_m0(r_tail).astype(np.float32)
    obj_t = float(np.sum(h_j[None, :] * (W - de_t) ** 2))
    obj_p = float(np.sum(h_j[None, :] * (W - de_p) ** 2))
    check("tail-MSE group fit <= absmax group fit under tail-weighted group objective",
          obj_t <= obj_p + 1e-6, f"{obj_t:.6g} vs {obj_p:.6g}")

    # 6. AWQ search: scales positive, geometric mean ~1, bounds, best alpha in grid and
    #    effective reconstruction matches runtime scaling.
    Wq = rng.normal(0, 0.02, (64, 256)).astype(np.float32)
    hq = rng.uniform(0.5, 2.0, 256).astype(np.float32)
    s_awq, ainfo = V2.search_awq_scales(Wq, hq)
    s_awq2, _ = V2.search_awq_scales(Wq, hq, alphas=(0.2, 0.3, 0.4))
    grid = ainfo["grid"]
    best_grid = min(grid, key=lambda g: g["objective"])
    check("AWQ scale search: positive scales, gmean ~1, bounds, best alpha in grid, grid tested",
          s_awq.shape == (256,) and np.all(s_awq > 0) and
          abs(math.log(ainfo["scale_gmean"])) < 0.2 and
          0.1 - 1e-5 <= s_awq.min() and s_awq.max() <= 10.0 + 1e-5 and
          len(grid) == 11 and ainfo["alpha"] == best_grid["alpha"] and
          ainfo["objective"] <= min(g["objective"] for g in grid) + 1e-12 and
          np.isfinite(ainfo["objective"]))

    # 7. AWQ v1 actgmse path + effective stats helper matches direct dequant/s.
    w_s = Wq * s_awq[None, :]
    inv_s = (1.0 / s_awq).astype(np.float32)
    h_awq = hq * (inv_s * inv_s)
    rv = Q.quantize_matrix(w_s, Q.QuantSpec("awq", 0, 32, "group_mse", True), h_awq)
    rv = V2.effective_stats_from_v1(rv, Wq, inv_s, {"tag": "test"})
    direct = deq_m0(rv).astype(np.float32) * inv_s[None, :]
    rel = float(np.linalg.norm(Wq - direct) / np.linalg.norm(Wq))
    check("AWQ quantise+effective stats helper consistent with direct dequant*inv_scale",
          abs(rel - rv["stats"]["weight_recon"]["weight_rms_rel"]) < 1e-6 and
          rv["stats"]["calibration"]["tag"] == "test",
          f"rel={rel:.9f} stat={rv['stats']['weight_recon']['weight_rms_rel']:.9f} "
          f"tag={rv['stats']['calibration'].get('tag')}")

    # 8. GPTQ with AWQ inv_scale reports effective error and keeps runtime format shape.
    rga = V2.gptq_blocked_asym(w_s, np.eye(256, dtype=np.float32), original_w=Wq,
                               inv_scale=inv_s, fit="absmax")
    eff = deq_m0(rga).astype(np.float32) * inv_s[None, :]
    rel2 = float(np.linalg.norm(Wq - eff) / np.linalg.norm(Wq))
    check("GPTQ+AWQ result keeps mode-0 metadata shapes and effective-weight stats",
          rga["mode"] == 0 and rga["packed"].shape == (64, 128) and
          rga["scales_t"].shape == (8, 64) and rga["zeros_t"].shape == (8, 64) and
          abs(rel2 - rga["stats"]["weight_recon"]["weight_rms_rel"]) < 1e-6,
          f"rel2={rel2:.9f} stat={rga['stats']['weight_recon']['weight_rms_rel']:.9f}")

    # 9. AWQ per-channel metadata overhead arithmetic matches report claim.
    params = 16 * sum(n * k for n, k in Q.PROJ_SHAPES.values())
    extra = 16 * (4 * 2048 + 8192) * 2
    check("AWQ activation-scale metadata overhead: 524,288 B +0.0043 bpw",
          extra == 524288 and abs(extra * 8.0 / params - 0.0043095) < 1e-5)

    print(f"QUANT V2 PRIMITIVES: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
