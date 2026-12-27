"""Calibration and quantisation experiments for W4A16 quality optimisation v1.

Pure NumPy/CPU math; no GPU, no torch.  The production kernel contract is kept
fixed: 4-bit pair-interleaved packing, logical group size G in {32,64,128}
represented on the current G=32 kernel by replicating each group's fp16 scale
(and fp16 integer zero point for asymmetric mode) across G/32 K-blocks.

Modes (kernel contract):
  1 = symmetric offset-binary: u in [0,15], fixed zero z=8, q=u-8 in [-8,7],
      dequant = rn_f16(scale_f16 * q); zero metadata not stored.
  0 = asymmetric unsigned affine: u in [0,15], integer zero z in [0,15] stored
      as fp16, dequant = rn_f16(scale_f16 * (u-z)).

Calibration rules:
  * absmax: symmetric scale = amax/7; asymmetric scale=(max-min)/15 with
    zero=round(-min/scale).
  * row_alpha: one clipping/scale multiplier alpha per output channel (row),
    chosen by minimising MSE over all groups in that row.  The multiplier is
    folded into the per-group fp16 scale; no extra runtime metadata.
  * group_mse: one alpha per group, chosen by minimising MSE (optionally
    activation-weighted using calibration activation second moments).
Activation weighting multiplies each input-channel weight error by the
calibration activation second moment h_j (diagonal Hessian approximation),
normalised to mean 1.  Calibration activations come only from WikiText-2 train;
held-out quality is always measured on WikiText-2 test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import w4a16_ref as R

# Candidate clipping multipliers, relative to the absmax span scale.
SYM_ALPHAS = (0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
ASYM_ALPHAS = (0.85, 0.90, 0.95, 1.00, 1.05)
ASYM_Z_OFFSETS = (-1, 0, 1)

# Llama-3.2-1B layers x projections (16 identical layers).
PROJ_SHAPES = {
    "qkv": (3072, 2048),
    "o": (2048, 2048),
    "gate": (8192, 2048),
    "up": (8192, 2048),
    "down": (2048, 8192),
}
LAYERS = 16


@dataclass(frozen=True)
class QuantSpec:
    name: str
    mode: int                 # 0 asymmetric, 1 symmetric
    group: int                # logical G: 32, 64 or 128 (K-group; metadata block stays 32)
    rule: str                 # absmax | row_alpha | group_mse
    activation_weighted: bool = False

    def validate(self) -> None:
        if self.mode not in (0, 1):
            raise ValueError(f"mode must be 0 or 1, got {self.mode}")
        if self.group not in (32, 64, 128):
            raise ValueError(f"group must be 32/64/128, got {self.group}")
        if self.rule not in ("absmax", "row_alpha", "group_mse"):
            raise ValueError(f"unknown rule {self.rule}")
        if self.activation_weighted and self.rule == "absmax":
            raise ValueError("absmax rule has no calibration objective")


def _prep_importance(act_importance: np.ndarray | None, k: int, ng: int, g: int) -> np.ndarray | None:
    if act_importance is None:
        return None
    h = np.asarray(act_importance, dtype=np.float32).reshape(-1)
    if h.size != k:
        raise ValueError(f"activation importance length {h.size} != K {k}")
    if not np.all(np.isfinite(h)) or float(h.mean()) <= 0.0:
        raise ValueError("invalid activation importance")
    h = h / float(h.mean())
    return np.ascontiguousarray(h.reshape(ng, g))


def _sym_finish(w_g: np.ndarray, scales16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, ng, g = w_g.shape
    s32 = scales16.astype(np.float32)
    q = np.rint(w_g / s32[:, :, None])
    np.clip(q, -8.0, 7.0, out=q)
    u = (q.astype(np.int16) + 8).astype(np.uint8).reshape(n, ng * g)
    return u, scales16


def _quantize_symmetric(w_g: np.ndarray, spec: QuantSpec, h_g: np.ndarray | None) -> dict[str, Any]:
    n, ng, g = w_g.shape
    amax = np.max(np.abs(w_g), axis=2)
    base = np.maximum(amax / 7.0, 1e-6).astype(np.float32)
    meta: dict[str, Any] = {}
    if spec.rule == "absmax":
        scales16 = base.astype(np.float16)
    elif spec.rule == "row_alpha":
        best = np.full((n,), np.inf, dtype=np.float32)
        best_i = np.zeros((n,), dtype=np.uint8)
        for ai, alpha in enumerate(SYM_ALPHAS):
            s32 = (base * alpha).astype(np.float16).astype(np.float32)
            q = np.clip(np.rint(w_g / s32[:, :, None]), -8.0, 7.0)
            err = w_g - q * s32[:, :, None]
            e2 = err * err
            if h_g is not None:
                e2 = e2 * h_g[None, :, :]
            row_mse = np.sum(e2, axis=(1, 2), dtype=np.float32)
            m = row_mse < best
            best[m] = row_mse[m]
            best_i[m] = ai
        alphas = np.asarray(SYM_ALPHAS, dtype=np.float32)[best_i]
        scales16 = (base * alphas[:, None]).astype(np.float16)
        meta = {"alpha_row_mean": float(alphas.mean()), "alpha_row_min": float(alphas.min()),
                "alpha_row_max": float(alphas.max())}
    elif spec.rule == "group_mse":
        best = np.full((n, ng), np.inf, dtype=np.float32)
        best_i = np.zeros((n, ng), dtype=np.uint8)
        for ai, alpha in enumerate(SYM_ALPHAS):
            s32 = (base * alpha).astype(np.float16).astype(np.float32)
            q = np.clip(np.rint(w_g / s32[:, :, None]), -8.0, 7.0)
            err = w_g - q * s32[:, :, None]
            e2 = err * err
            if h_g is not None:
                e2 = e2 * h_g[None, :, :]
            mse = np.sum(e2, axis=2, dtype=np.float32)
            m = mse < best
            best[m] = mse[m]
            best_i[m] = ai
        alphas = np.asarray(SYM_ALPHAS, dtype=np.float32)[best_i]
        scales16 = (base * alphas).astype(np.float16)
        meta = {"alpha_group_mean": float(alphas.mean()), "alpha_group_min": float(alphas.min()),
                "alpha_group_max": float(alphas.max())}
    else:
        raise ValueError(spec.rule)
    u, scales16 = _sym_finish(w_g, scales16)
    return {"u": u, "scales": scales16, "zeros": None, "meta": meta}


def _asym_q_deq(w_g: np.ndarray, s32: np.ndarray, z32: np.ndarray):
    q = np.rint(w_g / s32[:, :, None] + z32[:, :, None])
    np.clip(q, 0.0, 15.0, out=q)
    deq = (q - z32[:, :, None]) * s32[:, :, None]
    return q, deq


def _asym_constant_patch(w_g: np.ndarray, scales16: np.ndarray, zeros16: np.ndarray,
                         span: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Degenerate (constant) groups: represent v exactly with z=8 and scale |v|/7 or /8."""
    mask = span < 1e-7
    if not np.any(mask):
        return scales16, zeros16
    n, ng, g = w_g.shape
    v = np.mean(w_g, axis=2)
    s = np.where(v >= 0.0, np.abs(v) / 7.0, np.abs(v) / 8.0)
    s = np.maximum(s, 1e-6).astype(np.float16)
    scales16 = scales16.copy()
    zeros16 = zeros16.copy()
    scales16[mask] = s[mask]
    zeros16[mask] = 8.0
    return scales16, zeros16


def _asym_finish(w_g: np.ndarray, scales16: np.ndarray, zeros16: np.ndarray,
                 span: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, ng, g = w_g.shape
    scales16, zeros16 = _asym_constant_patch(w_g, scales16, zeros16, span)
    s32 = scales16.astype(np.float32)
    z32 = zeros16.astype(np.float32)
    q, _ = _asym_q_deq(w_g, s32, z32)
    u = q.astype(np.uint8).reshape(n, ng * g)
    return u, scales16, zeros16


def _quantize_asymmetric(w_g: np.ndarray, spec: QuantSpec, h_g: np.ndarray | None) -> dict[str, Any]:
    n, ng, g = w_g.shape
    minv = np.min(w_g, axis=2)
    maxv = np.max(w_g, axis=2)
    span = maxv - minv
    s0 = np.maximum(span / 15.0, 1e-6).astype(np.float32)
    z0 = np.clip(np.rint(-minv / s0), 0.0, 15.0).astype(np.float32)
    meta: dict[str, Any] = {}
    if spec.rule == "absmax":
        scales16 = s0.astype(np.float16)
        zeros16 = z0.astype(np.float16)
    elif spec.rule == "row_alpha":
        best = np.full((n,), np.inf, dtype=np.float32)
        best_i = np.zeros((n,), dtype=np.uint8)
        for ai, alpha in enumerate(ASYM_ALPHAS):
            s32 = (s0 * alpha).astype(np.float16).astype(np.float32)
            z32 = np.clip(np.rint(-minv / s32), 0.0, 15.0).astype(np.float32)
            q, deq = _asym_q_deq(w_g, s32, z32)
            err = w_g - deq
            e2 = err * err
            if h_g is not None:
                e2 = e2 * h_g[None, :, :]
            row_mse = np.sum(e2, axis=(1, 2), dtype=np.float32)
            m = row_mse < best
            best[m] = row_mse[m]
            best_i[m] = ai
        alphas = np.asarray(ASYM_ALPHAS, dtype=np.float32)[best_i]
        scales16 = (s0 * alphas[:, None]).astype(np.float16)
        z32 = np.clip(np.rint(-minv / scales16.astype(np.float32)), 0.0, 15.0).astype(np.float32)
        zeros16 = z32.astype(np.float16)
        meta = {"alpha_row_mean": float(alphas.mean()), "alpha_row_min": float(alphas.min()),
                "alpha_row_max": float(alphas.max())}
    elif spec.rule == "group_mse":
        # Two-stage search to bound calibration cost: choose the scale multiplier
        # with zero-point at the standard affine position, then refine z by +-1.
        best = np.full((n, ng), np.inf, dtype=np.float32)
        best_ai = np.zeros((n, ng), dtype=np.uint8)
        for ai, alpha in enumerate(ASYM_ALPHAS):
            s32 = (s0 * alpha).astype(np.float16).astype(np.float32)
            z32 = np.clip(np.rint(-minv / s32), 0.0, 15.0).astype(np.float32)
            q, deq = _asym_q_deq(w_g, s32, z32)
            err = w_g - deq
            e2 = err * err
            if h_g is not None:
                e2 = e2 * h_g[None, :, :]
            mse = np.sum(e2, axis=2, dtype=np.float32)
            m = mse < best
            best[m] = mse[m]
            best_ai[m] = ai
        alphas = np.asarray(ASYM_ALPHAS, dtype=np.float32)[best_ai]
        scales16 = (s0 * alphas).astype(np.float16)
        s32 = scales16.astype(np.float32)
        z_base = np.clip(np.rint(-minv / s32), 0.0, 15.0).astype(np.float32)
        best2 = np.full((n, ng), np.inf, dtype=np.float32)
        best_dz = np.zeros((n, ng), dtype=np.int8)
        for dz in ASYM_Z_OFFSETS:
            z32 = np.clip(z_base + float(dz), 0.0, 15.0).astype(np.float32)
            q, deq = _asym_q_deq(w_g, s32, z32)
            err = w_g - deq
            e2 = err * err
            if h_g is not None:
                e2 = e2 * h_g[None, :, :]
            mse = np.sum(e2, axis=2, dtype=np.float32)
            m = mse < best2
            best2[m] = mse[m]
            best_dz[m] = dz
        z32 = np.clip(z_base + best_dz.astype(np.float32), 0.0, 15.0).astype(np.float32)
        zeros16 = z32.astype(np.float16)
        meta = {"alpha_group_mean": float(alphas.mean()), "alpha_group_min": float(alphas.min()),
                "alpha_group_max": float(alphas.max()),
                "z_offset_mean": float(best_dz.astype(np.float32).mean()),
                "z_offset_nonzero_pct": float(np.mean(best_dz != 0) * 100.0)}
    else:
        raise ValueError(spec.rule)
    u, scales16, zeros16 = _asym_finish(w_g, scales16, zeros16, span)
    return {"u": u, "scales": scales16, "zeros": zeros16, "meta": meta}


def replicate_kernel_meta(meta: np.ndarray, group: int) -> np.ndarray:
    """[N, K/G] fp16 -> transposed [K/32, N] kernel metadata with G/32 replication."""
    arr = np.asarray(meta, dtype=np.float16)
    if arr.ndim != 2:
        raise ValueError("meta must be 2-D [N, K/G]")
    reps = group // 32
    if reps > 1:
        arr = np.repeat(arr, reps, axis=1)
    return R.transposed_meta(arr)


def quantize_matrix(w32: np.ndarray, spec: QuantSpec,
                    act_importance: np.ndarray | None = None) -> dict[str, Any]:
    """Quantise one weight matrix [N,K] and return kernel buffers + reconstruction stats."""
    spec.validate()
    w = np.ascontiguousarray(w32, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("w32 must be [N,K]")
    n, k = w.shape
    if k % spec.group != 0:
        raise ValueError(f"K={k} not divisible by group={spec.group}")
    ng = k // spec.group
    w_g = w.reshape(n, ng, spec.group)
    h_g = _prep_importance(act_importance, k, ng, spec.group) if spec.activation_weighted else None
    if h_g is None and spec.activation_weighted:
        raise ValueError("activation_weighted spec requires act_importance")
    out = _quantize_symmetric(w_g, spec, h_g) if spec.mode == 1 else _quantize_asymmetric(w_g, spec, h_g)
    u = out["u"]
    scales16 = out["scales"]
    zeros16 = out["zeros"]
    mode = spec.mode
    packed = R.pack_for_kernel(u, mode)
    scales_t = replicate_kernel_meta(scales16, spec.group)
    zeros_t = replicate_kernel_meta(zeros16, spec.group) if mode == 0 else None
    # Kernel-exact dequantised weight rn_f16(scale_f16 * (u_ob - z)).
    z_ref = zeros16 if mode == 0 else np.full_like(scales16, 8.0, dtype=np.float16)
    w_hat = R.dequant_fp16(u, scales16, z_ref, mode, group=spec.group)
    diff = w_hat.astype(np.float32) - w
    norm_w = float(np.sqrt(np.einsum("ij,ij->", w, w, dtype=np.float64)))
    norm_d = float(np.sqrt(np.einsum("ij,ij->", diff, diff, dtype=np.float64)))
    recon = {
        "weight_rms_rel": float(norm_d / (norm_w + 1e-30)),
        "weight_max_abs_err": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "weight_rms": float(np.sqrt(np.mean(w.astype(np.float64) ** 2))),
        "weight_norm_sq": float(norm_w * norm_w),
        "weight_err_norm_sq": float(norm_d * norm_d),
    }
    stats = {
        "shape": [int(n), int(k)],
        "weight_recon": recon,
        "calibration": out["meta"],
        "logical_scales_bytes": int(scales16.nbytes),
        "logical_zeros_bytes": int(zeros16.nbytes) if zeros16 is not None else 0,
        "kernel_scales_bytes": int(scales_t.nbytes),
        "kernel_zeros_bytes": int(zeros_t.nbytes) if zeros_t is not None else 0,
    }
    return {
        "packed": np.ascontiguousarray(packed),
        "scales_t": np.ascontiguousarray(scales_t),
        "zeros_t": np.ascontiguousarray(zeros_t) if zeros_t is not None else None,
        "mode": mode,
        "group": spec.group,
        "stats": stats,
    }


def expected_storage_stats(spec: QuantSpec) -> dict[str, Any]:
    """Format storage overhead for all 16 layers' 5 projection weights (no activations)."""
    spec.validate()
    params = 0
    packed = scales_logical = zeros_logical = kernel_scales = kernel_zeros = 0
    per_proj = {}
    for pname, (n, k) in PROJ_SHAPES.items():
        p = LAYERS * n * k
        params += p
        packed += p // 2
        sl = LAYERS * n * (k // spec.group) * 2
        zl = sl if spec.mode == 0 else 0
        ks = LAYERS * n * (k // 32) * 2
        kz = ks if spec.mode == 0 else 0
        scales_logical += sl
        zeros_logical += zl
        kernel_scales += ks
        kernel_zeros += kz
        per_proj[pname] = {
            "params": p, "packed_bytes": p // 2,
            "scales_logical_bytes": sl, "zeros_logical_bytes": zl,
            "metadata_logical_bytes": sl + zl,
            "metadata_kernel_expanded_bytes": (ks + kz),
            "logical_bpw": (p / 2 + sl + zl) * 8.0 / p,
        }
    meta_logical = scales_logical + zeros_logical
    meta_kernel = kernel_scales + kernel_zeros
    total_logical = packed + meta_logical
    total_kernel = packed + meta_kernel
    return {
        "projection_params": params,
        "packed_weight_bytes": packed,
        "scales_logical_bytes": scales_logical,
        "zeros_logical_bytes": zeros_logical,
        "metadata_logical_bytes": meta_logical,
        "total_logical_bytes": total_logical,
        "logical_bpw": total_logical * 8.0 / params,
        "scales_kernel_expanded_bytes": kernel_scales,
        "zeros_kernel_expanded_bytes": kernel_zeros,
        "metadata_kernel_expanded_bytes": meta_kernel,
        "total_kernel_expanded_bytes": total_kernel,
        "kernel_expanded_bpw": total_kernel * 8.0 / params,
        "per_projection": per_proj,
    }
