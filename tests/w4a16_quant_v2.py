"""W4A16 Quality Optimisation v2: GPTQ-style reconstruction, AWQ-style rescaling,
and tail/KL-aware calibration primitives (evaluator-only, pure NumPy/CPU).

Runtime format stays the existing asymmetric mode-0 G=32 representation:
4-bit pair-interleaved nibbles + transposed fp16 scales + transposed fp16 integer
zeros.  AWQ additionally uses a per-input-channel fp16 activation scale stored
outside the weight blob and applied on the evaluator activation path; no
full-precision weight copies are kept in the runtime format.

Calibration data: WikiText-2 train split slice (8 x 2048 windows).  Held-out
quality is measured separately on WikiText-2 test.  Nothing in this module
reads test data or modifies production kernels/selector/blobs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import w4a16_ref as R
import w4a16_quant as Q

try:
    import scipy.linalg as _sla
except Exception:  # optional acceleration; pure NumPy fallback keeps tests portable
    _sla = None

MODE = 0
GROUP = 32
GPTQ_BLOCK = 128
GPTQ_DAMP_PCT = 0.01
TAIL_FRAC = 0.10
TAIL_WEIGHT = 3.0
AWQ_ALPHAS = tuple(float(x) for x in np.round(np.arange(0.0, 1.0001, 0.1), 2))
AWQ_LOG_CLIP = math.log(10.0) - 1e-6

ASYM_ALPHAS = Q.ASYM_ALPHAS
ASYM_Z_OFFSETS = Q.ASYM_Z_OFFSETS


# --------------------------------------------------------------------------- #
# Calibration statistics: tail token weights and weighted second moments
# --------------------------------------------------------------------------- #
def tail_token_weights(nll_rows: list[np.ndarray], context: int,
                       tail_frac: float = TAIL_FRAC,
                       tail_weight: float = TAIL_WEIGHT) -> tuple[np.ndarray, dict[str, Any]]:
    """Weights for calibration activation positions from Q8_0 calibration NLL.

    For each window, position t>=1 uses the Q8_0 NLL of token t (surprisal of
    that token in context); position 0 uses weight 1.0.  The highest-NLL
    ``tail_frac`` fraction of tokens gets ``tail_weight``; all others 1.0.
    Weights are normalized to mean 1 over all positions.
    """
    if not nll_rows:
        raise ValueError("empty nll_rows")
    vals = []
    for arr in nll_rows:
        a = np.asarray(arr, dtype=np.float64).reshape(-1)
        if a.size != context - 1:
            raise ValueError(f"expected {context-1} NLL rows, got {a.size}")
        vals.append(a)
    all_nll = np.concatenate(vals)
    thr = float(np.percentile(all_nll, 100.0 * (1.0 - tail_frac)))
    omega_parts = []
    n_tail = 0
    for a in vals:
        w = np.ones((context,), dtype=np.float32)
        tail = a >= thr
        w[1:] = np.where(tail, float(tail_weight), 1.0)
        n_tail += int(np.sum(tail))
        omega_parts.append(w)
    omega = np.concatenate(omega_parts).astype(np.float32)
    mean_before = float(omega.mean())
    omega /= mean_before
    meta = {
        "tail_fraction_target": float(tail_frac),
        "tail_weight": float(tail_weight),
        "tail_weight_normalized_after_mean": float(omega.mean()),
        "nll_threshold": thr,
        "tail_tokens": int(n_tail),
        "total_scored_tokens": int(all_nll.size),
        "tail_token_fraction": float(n_tail / all_nll.size),
        "nll_min": float(all_nll.min()),
        "nll_median": float(np.median(all_nll)),
        "nll_p90": thr,
        "nll_max": float(all_nll.max()),
        "mean_weight_before_normalize": mean_before,
    }
    return omega, meta


def second_moments(x_windows: list[np.ndarray], omega: np.ndarray | None = None,
                   context: int | None = None) -> np.ndarray:
    """Per-input-channel mean second moment over calibration windows (fp32, mean 1 normalized optional)."""
    if not x_windows:
        raise ValueError("empty x_windows")
    k = x_windows[0].shape[1]
    h = np.zeros(k, dtype=np.float64)
    total = 0.0
    off = 0
    for arr in x_windows:
        t = arr.shape[0]
        x = arr.astype(np.float32)
        if omega is None:
            h += np.einsum("ij,ij->j", x, x, dtype=np.float64)
            total += t
        else:
            w = omega[off:off + t].astype(np.float64)
            h += np.einsum("ij,ij,i->j", x, x, w, dtype=np.float64)
            total += float(w.sum())
        off += t
    h /= total
    if omega is not None:
        h = h / float(h.mean())
    return h.astype(np.float32)


# --------------------------------------------------------------------------- #
# Hessian and AWQ scale search
# --------------------------------------------------------------------------- #
def _inv_spd_f32(h: np.ndarray) -> np.ndarray:
    """Invert a symmetric positive-definite fp32 matrix (Cholesky when SciPy is available)."""
    if _sla is not None:
        try:
            c = _sla.cho_factor(h, lower=True, overwrite_a=True, check_finite=False)
            inv = _sla.cho_solve(c, np.eye(h.shape[0], dtype=np.float32), check_finite=False)
            return inv.astype(np.float32, copy=False)
        except Exception:
            pass
    return np.linalg.inv(h).astype(np.float32, copy=False)


def compute_hessian_inv(x_windows: list[np.ndarray], omega: np.ndarray | None = None,
                        inv_scale: np.ndarray | None = None,
                        damp_pct: float = GPTQ_DAMP_PCT) -> tuple[np.ndarray, dict[str, Any]]:
    """Return inverse of damped Hessian H = X^T diag(w) X / sum(w) (float32)."""
    k = x_windows[0].shape[1]
    t_total = sum(a.shape[0] for a in x_windows)
    xf = np.empty((t_total, k), dtype=np.float32)
    off = 0
    for arr in x_windows:
        t = arr.shape[0]
        xf[off:off + t] = arr
        off += t
    if inv_scale is not None:
        xf *= np.asarray(inv_scale, dtype=np.float32)[None, :]
    if omega is None:
        norm_w = float(t_total)
    else:
        w = np.asarray(omega, dtype=np.float32)
        if w.size != t_total:
            raise ValueError(f"omega length {w.size} != tokens {t_total}")
        xf *= np.sqrt(w)[:, None]
        norm_w = float(w.astype(np.float64).sum())
    h = xf.T @ xf
    h /= norm_w
    del xf
    diag_mean = float(np.mean(np.diag(h)))
    damp = float(damp_pct * diag_mean)
    if not math.isfinite(damp) or damp <= 0.0:
        damp = 1e-6
    h[np.diag_indices(k)] += damp
    hinv = _inv_spd_f32(h)
    hinv = 0.5 * (hinv + hinv.T)
    info = {"k": int(k), "tokens": int(t_total), "weighted": omega is not None,
            "damp": damp, "damp_pct": float(damp_pct), "diag_mean": diag_mean}
    return np.ascontiguousarray(hinv), info


def compute_hessian_inv_pair(x_windows: list[np.ndarray], omega: np.ndarray,
                             damp_pct: float = GPTQ_DAMP_PCT):
    """Compute unweighted and token-weighted (tail) damped Hessian inverses in one pass."""
    k = x_windows[0].shape[1]
    t_total = sum(a.shape[0] for a in x_windows)
    xf = np.empty((t_total, k), dtype=np.float32)
    off = 0
    for arr in x_windows:
        t = arr.shape[0]
        xf[off:off + t] = arr
        off += t
    w = np.asarray(omega, dtype=np.float32)
    if w.size != t_total:
        raise ValueError(f"omega length {w.size} != tokens {t_total}")
    hu = xf.T @ xf
    hu /= float(t_total)
    diag_u = float(np.mean(np.diag(hu)))
    damp_u = float(damp_pct * diag_u) if diag_u > 0 else 1e-6
    hu[np.diag_indices(k)] += damp_u
    inv_u = _inv_spd_f32(hu)
    inv_u = 0.5 * (inv_u + inv_u.T)
    del hu
    xf *= np.sqrt(w)[:, None]
    wt = xf.T @ xf
    wt /= float(w.astype(np.float64).sum())
    del xf
    diag_t = float(np.mean(np.diag(wt)))
    damp_t = float(damp_pct * diag_t) if diag_t > 0 else 1e-6
    wt[np.diag_indices(k)] += damp_t
    inv_t = _inv_spd_f32(wt)
    inv_t = 0.5 * (inv_t + inv_t.T)
    del wt
    info = {
        "k": int(k), "tokens": int(t_total), "damp_pct": float(damp_pct),
        "unweighted": {"damp": damp_u, "diag_mean": diag_u},
        "tail_weighted": {"damp": damp_t, "diag_mean": diag_t},
    }
    return np.ascontiguousarray(inv_u), np.ascontiguousarray(inv_t), info


def _fast_asym_absmax_quantize(w: np.ndarray, group: int = GROUP):
    """Fast mode-0 absmax quantisation (fp16 metadata) for AWQ search proxies."""
    n, k = w.shape
    ng = k // group
    wg = w.reshape(n, ng, group)
    mn = np.min(wg, axis=2)
    mx = np.max(wg, axis=2)
    span = mx - mn
    s0 = np.maximum(span / 15.0, 1e-6).astype(np.float32)
    s16 = s0.astype(np.float16)
    s32 = s16.astype(np.float32)
    z = np.clip(np.rint(-mn / s32), 0.0, 15.0).astype(np.float32)
    # constant groups: z=8, magnitude-preserving scale
    mask = span < 1e-7
    if np.any(mask):
        v = np.mean(wg, axis=2)
        sc = np.maximum(np.where(v >= 0.0, np.abs(v) / 7.0, np.abs(v) / 8.0), 1e-6).astype(np.float16)
        s16 = s16.copy(); s32 = s32.copy(); z = z.copy()
        s16[mask] = sc[mask]
        s32[mask] = sc[mask].astype(np.float32)
        z[mask] = 8.0
    q = np.rint(wg / s32[:, :, None] + z[:, :, None])
    np.clip(q, 0.0, 15.0, out=q)
    deq = ((q - z[:, :, None]) * s32[:, :, None]).astype(np.float16).astype(np.float32)
    return deq.reshape(n, k), s16, z.astype(np.float16)


def search_awq_scales(w32: np.ndarray, h_j: np.ndarray,
                      alphas: tuple[float, ...] = AWQ_ALPHAS) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibration-only AWQ per-input-channel scale search.

    Candidate s_j = a_j^alpha / w_j^(1-alpha), normalized to geometric mean 1
    and clipped to [0.1,10].  Objective is the diagonal-activation output error
    proxy sum_{n,j} h_j (W_nj - dequant(W*s)_nj / s_j)^2 / N on calibration
    statistics; h_j is the calibration input second moment.  Returns s (float32)
    and search metadata; runtime applies inv_scale = 1/s to activations.
    """
    w = np.ascontiguousarray(w32, dtype=np.float32)
    n, k = w.shape
    h = np.asarray(h_j, dtype=np.float64).reshape(-1)
    if h.size != k:
        raise ValueError(f"h_j size {h.size} != K {k}")
    a = np.sqrt(np.maximum(h, 1e-30))
    wj = np.sqrt(np.mean(w.astype(np.float64) ** 2, axis=0))
    wj = np.maximum(wj, 1e-12)
    log_a = np.log(a)
    log_w = np.log(wj)
    grid = []
    best_obj = float("inf")
    best_alpha = 0.0
    best_s = np.ones((k,), dtype=np.float32)
    for alpha in alphas:
        log_s = alpha * log_a - (1.0 - alpha) * log_w
        log_s -= float(np.mean(log_s))
        log_s = np.clip(log_s, -AWQ_LOG_CLIP, AWQ_LOG_CLIP)
        s = np.exp(log_s).astype(np.float32)
        w_scaled = w * s[None, :]
        deq, _s16, _z16 = _fast_asym_absmax_quantize(w_scaled)
        eff = deq * (1.0 / s)[None, :]
        diff = w - eff
        obj = float(np.sum(h[None, :] * diff.astype(np.float64) ** 2) / n)
        grid.append({"alpha": float(alpha), "objective": obj,
                     "scale_min": float(s.min()), "scale_max": float(s.max())})
        if obj < best_obj:
            best_obj = obj
            best_alpha = float(alpha)
            best_s = s
    info = {
        "alpha": best_alpha,
        "objective": best_obj,
        "grid": grid,
        "scale_min": float(best_s.min()),
        "scale_max": float(best_s.max()),
        "scale_gmean": float(np.exp(np.mean(np.log(best_s.astype(np.float64))))),
        "activation_rms_min": float(a.min()),
        "activation_rms_max": float(a.max()),
        "weight_col_rms_min": float(wj.min()),
        "weight_col_rms_max": float(wj.max()),
    }
    return np.ascontiguousarray(best_s), info


# --------------------------------------------------------------------------- #
# Per-group asymmetric scale/zero fitting (used by GPTQ reconstruction)
# --------------------------------------------------------------------------- #
def _fit_group_absmax(wg: np.ndarray, group: int = GROUP) -> tuple[np.ndarray, np.ndarray]:
    mn = np.min(wg, axis=1)
    mx = np.max(wg, axis=1)
    span = mx - mn
    s = np.maximum(span / 15.0, 1e-6).astype(np.float32)
    s16 = s.astype(np.float16)
    s32 = s16.astype(np.float32)
    z = np.clip(np.rint(-mn / s32), 0.0, 15.0).astype(np.float16)
    mask = span < 1e-7
    if np.any(mask):
        v = np.mean(wg, axis=1)
        sc = np.maximum(np.where(v >= 0.0, np.abs(v) / 7.0, np.abs(v) / 8.0), 1e-6).astype(np.float16)
        s16 = s16.copy(); s32 = s32.copy(); z = z.copy()
        s16[mask] = sc[mask]
        s32[mask] = sc[mask].astype(np.float32)
        z[mask] = np.float16(8.0)
    return s32, z.astype(np.float32)


def _asym_eval_candidates(wg: np.ndarray, s32: np.ndarray, z32: np.ndarray,
                          h_g: np.ndarray | None):
    q = np.rint(wg / s32[:, None] + z32[:, None])
    np.clip(q, 0.0, 15.0, out=q)
    # kernel-exact dequant is rn_f16(scale*(q-z)); emulate value in float32
    deq = ((q - z32[:, None]) * s32[:, None]).astype(np.float16).astype(np.float32)
    err = wg - deq
    e2 = err * err
    if h_g is not None:
        e2 = e2 * h_g[None, :]
    return q, np.sum(e2, axis=1, dtype=np.float32)


def _fit_group_tailmse(wg: np.ndarray, h_g: np.ndarray, group: int = GROUP) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage asymmetric per-group scale/zero search minimising weighted MSE."""
    mn = np.min(wg, axis=1)
    mx = np.max(wg, axis=1)
    span = mx - mn
    s0 = np.maximum(span / 15.0, 1e-6).astype(np.float32)
    best = np.full(wg.shape[0], np.inf, dtype=np.float32)
    best_s = None
    best_z = None
    for alpha in ASYM_ALPHAS:
        s_cand = (s0 * alpha).astype(np.float16).astype(np.float32)
        z_cand = np.clip(np.rint(-mn / s_cand), 0.0, 15.0).astype(np.float16).astype(np.float32)
        _q, mse = _asym_eval_candidates(wg, s_cand, z_cand, h_g)
        m = mse < best
        if np.any(m):
            if best_s is None:
                best_s = s_cand.copy(); best_z = z_cand.copy()
            else:
                best_s[m] = s_cand[m]; best_z[m] = z_cand[m]
            best[m] = mse[m]
    if best_s is None:
        best_s = s0.astype(np.float16).astype(np.float32)
        best_z = np.clip(np.rint(-mn / best_s), 0.0, 15.0).astype(np.float16).astype(np.float32)
    # refine z by +-1 at selected scale
    z_base = best_z
    best2 = np.full(wg.shape[0], np.inf, dtype=np.float32)
    final_z = z_base.copy()
    for dz in ASYM_Z_OFFSETS:
        z_cand = np.clip(z_base + float(dz), 0.0, 15.0).astype(np.float16).astype(np.float32)
        _q, mse = _asym_eval_candidates(wg, best_s, z_cand, h_g)
        m = mse < best2
        if np.any(m):
            best2[m] = mse[m]
            final_z[m] = z_cand[m]
    # constant-group fallback
    mask = span < 1e-7
    if np.any(mask):
        v = np.mean(wg, axis=1)
        sc = np.maximum(np.where(v >= 0.0, np.abs(v) / 7.0, np.abs(v) / 8.0), 1e-6).astype(np.float16)
        best_s = best_s.copy(); final_z = final_z.copy()
        best_s[mask] = sc[mask].astype(np.float32)
        final_z[mask] = 8.0
    return best_s, final_z


# --------------------------------------------------------------------------- #
# Blocked GPTQ with asymmetric G=32 group quantisation
# --------------------------------------------------------------------------- #
def gptq_blocked_asym(w_scaled: np.ndarray, hinv: np.ndarray, *,
                      original_w: np.ndarray | None = None,
                      inv_scale: np.ndarray | None = None,
                      fit: str = "absmax",
                      h_j: np.ndarray | None = None,
                      group: int = GROUP,
                      block: int = GPTQ_BLOCK,
                      meta_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """GPTQ-style error-compensated quantisation to asymmetric G=32 format.

    w_scaled [N,K] is the weight matrix in the runtime representation's input
    coordinate system (identity for plain GPTQ; W*diag(s) for AWQ).  hinv is the
    inverse damped Hessian of the matching calibration inputs (X or X/s).
    original_w is the unscaled reference weight for reconstruction statistics.
    """
    w0 = np.ascontiguousarray(w_scaled, dtype=np.float32)
    n, k = w0.shape
    if k % group != 0:
        raise ValueError("K not divisible by group")
    if block % group != 0:
        raise ValueError("block must be a multiple of group")
    if original_w is None:
        original_w = w0
    if fit not in ("absmax", "tailmse"):
        raise ValueError(f"unknown fit {fit}")
    if fit == "tailmse":
        if h_j is None:
            raise ValueError("tailmse fit needs h_j")
        hv = np.asarray(h_j, dtype=np.float32).reshape(-1)
        if hv.size != k:
            raise ValueError("h_j length mismatch")
        hv = hv / float(hv.mean())
        h_groups = hv.reshape(k // group, group)
    else:
        h_groups = None
    w = np.array(w0, dtype=np.float32, copy=True, order="C")
    q_all = np.empty((n, k), dtype=np.uint8)
    s_all = np.empty((n, k // group), dtype=np.float16)
    z_all = np.empty((n, k // group), dtype=np.float16)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        bn = i2 - i1
        w1 = np.ascontiguousarray(w[:, i1:i2])
        hinv1 = np.ascontiguousarray(hinv[i1:i2, i1:i2])
        q1 = np.empty((n, bn), dtype=np.uint8)
        err1 = np.empty((n, bn), dtype=np.float32)
        for jj in range(bn):
            j = i1 + jj
            if j % group == 0:
                gi = j // group
                wg = np.ascontiguousarray(w1[:, jj:jj + group])
                if fit == "absmax":
                    sc32, zz32 = _fit_group_absmax(wg, group)
                else:
                    sc32, zz32 = _fit_group_tailmse(wg, h_groups[gi], group)
                s_all[:, gi] = sc32.astype(np.float16)
                z_all[:, gi] = zz32.astype(np.float16)
                sc32 = s_all[:, gi].astype(np.float32)
                zz32 = z_all[:, gi].astype(np.float32)
            col = w1[:, jj].copy()
            qf = np.rint(col / sc32 + zz32)
            np.clip(qf, 0.0, 15.0, out=qf)
            deq = ((qf - zz32) * sc32).astype(np.float16).astype(np.float32)
            q1[:, jj] = qf.astype(np.uint8)
            err = (col - deq) / hinv1[jj, jj]
            err1[:, jj] = err
            if jj + 1 < bn:
                w1[:, jj + 1:] -= err[:, None] * hinv1[jj, jj + 1:][None, :]
        q_all[:, i1:i2] = q1
        if i2 < k:
            hslice = np.ascontiguousarray(hinv[i1:i2, i2:])
            w[:, i2:] -= err1 @ hslice
    packed = R.pack_for_kernel(q_all, MODE)
    scales_t = Q.replicate_kernel_meta(s_all, group)
    zeros_t = Q.replicate_kernel_meta(z_all, group)
    # Effective weight reconstruction vs original (unscaled) W.
    w_deq = R.dequant_fp16(q_all, s_all, z_all, MODE, group=group)
    if inv_scale is not None:
        inv = np.asarray(inv_scale, dtype=np.float32).reshape(-1)
        w_eff = w_deq.astype(np.float32) * inv[None, :]
    else:
        w_eff = w_deq.astype(np.float32)
    diff = w_eff - np.asarray(original_w, dtype=np.float32)
    norm_w = float(np.sqrt(np.einsum("ij,ij->", original_w, original_w, dtype=np.float64)))
    norm_d = float(np.sqrt(np.einsum("ij,ij->", diff, diff, dtype=np.float64)))
    cal = {"gptq_block": int(block), "gptq_group": int(group), "gptq_fit": fit,
           "gptq_damp_pct": float(GPTQ_DAMP_PCT)}
    if fit == "tailmse":
        cal["tail_mse_activation_weighted"] = True
    if meta_extra:
        cal.update(meta_extra)
    stats = {
        "shape": [int(n), int(k)],
        "weight_recon": {
            "weight_rms_rel": float(norm_d / (norm_w + 1e-30)),
            "weight_max_abs_err": float(np.max(np.abs(diff))) if diff.size else 0.0,
            "weight_rms": float(np.sqrt(np.mean(np.asarray(original_w, dtype=np.float64) ** 2))),
            "weight_norm_sq": float(norm_w * norm_w),
            "weight_err_norm_sq": float(norm_d * norm_d),
        },
        "calibration": cal,
        "logical_scales_bytes": int(s_all.nbytes),
        "logical_zeros_bytes": int(z_all.nbytes),
        "kernel_scales_bytes": int(scales_t.nbytes),
        "kernel_zeros_bytes": int(zeros_t.nbytes),
    }
    return {
        "packed": np.ascontiguousarray(packed),
        "scales_t": np.ascontiguousarray(scales_t),
        "zeros_t": np.ascontiguousarray(zeros_t),
        "mode": MODE,
        "group": group,
        "inv_scale": None if inv_scale is None else np.ascontiguousarray(inv_scale, dtype=np.float32),
        "stats": stats,
    }


def effective_stats_from_v1(result: dict[str, Any], original_w: np.ndarray,
                            inv_scale: np.ndarray | None = None,
                            extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add effective-weight reconstruction stats to a v1 quantize_matrix result."""
    orig = np.asarray(original_w, dtype=np.float32)
    n, k = orig.shape
    u = R.unpack_w4_pair_interleaved(result["packed"])
    scales = np.ascontiguousarray(result["scales_t"].T, dtype=np.float16)
    # scales_t is [K/32, N] replicated; for G=32 logical scales = transpose.
    zeros = np.ascontiguousarray(result["zeros_t"].T, dtype=np.float16) if result.get("zeros_t") is not None else None
    w_deq = R.dequant_fp16(u, scales, zeros, MODE, group=GROUP)
    if inv_scale is not None:
        inv = np.asarray(inv_scale, dtype=np.float32).reshape(-1)
        w_eff = w_deq.astype(np.float32) * inv[None, :]
    else:
        w_eff = w_deq.astype(np.float32)
    diff = w_eff - orig
    norm_w = float(np.sqrt(np.einsum("ij,ij->", orig, orig, dtype=np.float64)))
    norm_d = float(np.sqrt(np.einsum("ij,ij->", diff, diff, dtype=np.float64)))
    stats = dict(result.get("stats") or {})
    stats["weight_recon"] = {
        "weight_rms_rel": float(norm_d / (norm_w + 1e-30)),
        "weight_max_abs_err": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "weight_rms": float(np.sqrt(np.mean(orig.astype(np.float64) ** 2))),
        "weight_norm_sq": float(norm_w * norm_w),
        "weight_err_norm_sq": float(norm_d * norm_d),
    }
    if extra:
        stats["calibration"] = {**(stats.get("calibration") or {}), **extra}
    result = dict(result)
    result["stats"] = stats
    return result
