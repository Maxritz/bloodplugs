"""Production INT4 c8 end-to-end evaluator model path (benchmark harness).

This is an evaluation harness, not production code. It uses the unchanged
production INT4 engine through bloodplugs_dev_gemm_i4 (production dispatch:
c8/8x8/8x4/GEMV/control selected by the existing library) and evaluator-only
quantise/dequantise helper kernels in kernels/int4_eval_ops.hip.

Protocol v1 (symmetric signed INT4, per-output-row weights + per-token dynamic activations):
  sw[n] = max_k |W[n,k]| / 7;   qw[n,k] = clip(rint(W[n,k]/sw[n]), -7, 7)
  sx[t] = max_k |X[t,k]| / 7;   qx[t,k] = clip(rint(X[t,k]/sx[t]), -7, 7)
  packed signed two's-complement nibbles: low nibble = even k, high = odd k
  C_i32 = qx @ qw^T   (production INT4 engine, exact INT4 x INT4 -> INT32)
  Y_f32[t,n] = C_i32[t,n] * sx[t] * sw[n]
Projections (QKV/O/Gate/Up/Down) and the LM head use this INT4 path; attention
QK/PV, norms, RoPE, softmax, residual and activations remain the evaluator's
FP16/FP32 operations identical to the Q8 reference path. Token embedding lookup
remains the Q8_0-dequantised reference table; the tied LM head is separately
quantised to packed INT4 + scales.
"""
from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import w4a16_gemv_probe as GP
import w4a16_quality_native as QN

INT4_OPS_HSACO = ROOT / "build" / "int4_eval_ops_gfx1031.hsaco"
PROTOCOL_NAME = "production-int4-c8-end-to-end-benchmark-v1"
PROTOCOL_VERSION = 1
P = ctypes.c_void_p
U64, I32 = ctypes.c_uint64, ctypes.c_int32
U8 = ctypes.c_uint8
lib = QN.lib
lib.bloodplugs_dev_gemm_i4.argtypes = [U64] * 6
lib.bloodplugs_dev_gemm_i4.restype = I32


def selected_i4_path(m: int, n: int, k: int, *, ptr_aligned: bool = True) -> str:
    """Mirror the unchanged production launch_i4 policy for reporting dispatch."""
    if m == 0 or n == 0 or k == 0:
        return "empty"
    if m <= 8 and (k % 8) == 0:
        gemv_mt = 1 if m <= 1 else 2 if m <= 2 else 4 if m <= 4 else 8
        kd = k // 8
        if gemv_mt * kd * 4 <= 65536:
            return "gemv_i4"
    if m >= 128 and n >= 128 and ((m + 127) // 128) * ((n + 127) // 128) >= 32 and k >= 128 and (k % 128) == 0 and ptr_aligned:
        return "c8"
    if m >= 2048 and n >= 2048:
        return "8x8"
    if m < 64 or n < 64:
        return "control"
    return "8x4"


def pack_signed_i4(q: np.ndarray) -> np.ndarray:
    """Pack signed nibbles [-8,7] low nibble=even k, high=odd k (production contract)."""
    q = np.asarray(q, dtype=np.int16)
    if q.ndim != 2 or (q.shape[1] % 2) != 0:
        raise ValueError("q must be [N, even K]")
    if q.min(initial=0) < -8 or q.max(initial=0) > 7:
        raise ValueError("signed int4 values must be in [-8, 7]")
    u = (q & 0xF).astype(np.uint8)
    return np.ascontiguousarray(u[:, 0::2] | (u[:, 1::2] << 4))


def unpack_signed_i4(packed: np.ndarray, k: int) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint8)
    n = p.shape[0]
    out = np.empty((n, k), dtype=np.int8)
    lo = (p & 0x0F).astype(np.int8)
    hi = ((p >> 4) & 0x0F).astype(np.int8)
    out[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
    out[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
    return out


def quantize_rows_symmetric(w: np.ndarray, *, max_q: int = 7):
    """Per-row symmetric signed INT4 quantisation: returns (packed uint8 [N,K/2], scales float32 [N], q int8 [N,K])."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or (w.shape[1] % 2) != 0:
        raise ValueError("weight tensor must be [N, even K]")
    amax = np.max(np.abs(w), axis=1)
    scales = np.where(amax > 0.0, amax / float(max_q), 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scales[:, None]), -max_q, max_q).astype(np.int8)
    packed = pack_signed_i4(q)
    return packed, scales, q


def dequant_rows_symmetric(packed: np.ndarray, scales: np.ndarray, k: int) -> np.ndarray:
    q = unpack_signed_i4(packed, k).astype(np.float32)
    return q * np.asarray(scales, dtype=np.float32)[:, None]


class Int4C8NativeModel(QN.NativeModel):
    """Q8-ref + production INT4 c8 path evaluator model."""

    def __init__(self, model_path: str, log: QN.Log, max_t: int = QN.CTX):
        super().__init__(model_path, log, max_t=max_t, load_default_w4=False)
        t0 = time.time()
        self.i4_mod = H.Mod(str(INT4_OPS_HSACO))
        self.i4_fn_quant = self.i4_mod.fn("eval_i4_quantize_rows_kernel")
        self.i4_fn_dequant = self.i4_mod.fn("eval_i4_dequant_rows_kernel")
        T = max_t
        self.i4_a_packed = QN.dalloc(T * (QN.FFN // 2))
        self.i4_sx = QN.dalloc(T * 4)
        self.i4_c_i32 = QN.dalloc(T * QN.FFN * 4)
        self.i4_logits_i32 = QN.dalloc(T * QN.VOCAB * 4)
        self.i4_w = []
        self.i4_bytes = {"projection_packed": 0, "projection_scales": 0,
                         "lm_head_packed": 0, "lm_head_scales": 0}
        for l in range(QN.LAYERS):
            # Build the full weight list from GGUF Q8-dequantised FP32 values (test-only loading).
            mats = self.load_layer_mats(l)
            layer_w = {}
            for name in ("qkv", "o", "gate", "up", "down"):
                w = mats[name]
                packed, scales, _ = quantize_rows_symmetric(w)
                pw = QN.dalloc(packed.nbytes); QN.dwrite(pw, packed)
                ps = QN.dalloc(scales.nbytes); QN.dwrite(ps, scales)
                layer_w[name] = (pw, ps, int(w.shape[0]), int(w.shape[1]))
                self.i4_bytes["projection_packed"] += int(packed.nbytes)
                self.i4_bytes["projection_scales"] += int(scales.nbytes)
            self.i4_w.append(layer_w)
            del mats
            log.line(f"quantized INT4 c8 weights layer {l+1}/{QN.LAYERS} (per-row symmetric)")
        emb = self.deq("token_embd.weight")
        hp, hs, _ = quantize_rows_symmetric(emb)
        hw = QN.dalloc(hp.nbytes); QN.dwrite(hw, hp)
        hsc = QN.dalloc(hs.nbytes); QN.dwrite(hsc, hs)
        self.i4_lm_head = (hw, hsc, int(emb.shape[0]), int(emb.shape[1]))
        self.i4_bytes["lm_head_packed"] = int(hp.nbytes)
        self.i4_bytes["lm_head_scales"] = int(hs.nbytes)
        del emb
        self.i4_bytes["total"] = (self.i4_bytes["projection_packed"] + self.i4_bytes["projection_scales"] +
                                  self.i4_bytes["lm_head_packed"] + self.i4_bytes["lm_head_scales"])
        log.line(f"INT4 c8 weights ready in {time.time()-t0:.1f}s: projections "
                 f"{self.i4_bytes['projection_packed']+self.i4_bytes['projection_scales']} B packed+scales, "
                 f"LM head {self.i4_bytes['lm_head_packed']+self.i4_bytes['lm_head_scales']} B, "
                 f"total {self.i4_bytes['total']} B")

    def _launch(self, fn, gx: int, block: int, vals: list):
        GP.launch_args(fn, int(max(1, min(gx, 65535))), int(block), 0, vals)

    def _i4_quantize_input(self, a_ptr: int, T: int, K: int):
        self._launch(self.i4_fn_quant, T, 256,
                     [GP.ptr_arg(a_ptr), GP.ptr_arg(self.i4_a_packed), GP.ptr_arg(self.i4_sx),
                      ctypes.c_uint64(T), ctypes.c_uint64(K)])

    def _i4_dequant_output(self, c_i32_ptr: int, sw_ptr: int, out_ptr: int, T: int, N: int):
        gx = (T * N + 255) // 256
        self._launch(self.i4_fn_dequant, gx, 256,
                     [GP.ptr_arg(c_i32_ptr), GP.ptr_arg(self.i4_sx), GP.ptr_arg(sw_ptr),
                      GP.ptr_arg(out_ptr), ctypes.c_uint64(T), ctypes.c_uint64(N)])

    def proj(self, variant: str, layer: int, name: str, a_ptr: int, c_ptr: int, T: int, N: int, K: int,
             pre_scaled: bool = False):
        if variant != "i4":
            return super().proj(variant, layer, name, a_ptr, c_ptr, T, N, K, pre_scaled=pre_scaled)
        assert not pre_scaled
        wp, ws, wn, wk = self.i4_w[layer][name]
        assert wn == N and wk == K
        self._i4_quantize_input(a_ptr, T, K)
        rc = int(lib.bloodplugs_dev_gemm_i4(self.i4_a_packed, wp, self.i4_c_i32, T, N, K))
        if rc != 0:
            raise RuntimeError(f"production INT4 GEMM failed layer={layer} proj={name} shape={T}x{N}x{K} rc={rc}")
        self._i4_dequant_output(self.i4_c_i32, ws, c_ptr, T, N)

    def lm_head(self, variant: str, h_ptr: int, logits_dst: int, T: int, N: int, K: int):
        if variant != "i4":
            return super().lm_head(variant, h_ptr, logits_dst, T, N, K)
        wp, ws, wn, wk = self.i4_lm_head
        assert wn == N and wk == K
        self._i4_quantize_input(h_ptr, T, K)
        rc = int(lib.bloodplugs_dev_gemm_i4(self.i4_a_packed, wp, self.i4_logits_i32, T, N, K))
        if rc != 0:
            raise RuntimeError(f"production INT4 LM-head GEMM failed shape={T}x{N}x{K} rc={rc}")
        self._i4_dequant_output(self.i4_logits_i32, ws, logits_dst, T, N)

    def forward(self, variant: str, ids_list: list[int], logits_dst: int, **kwargs):
        if variant == "w4":
            variant = "i4"
        return super().forward(variant, ids_list, logits_dst, **kwargs)

    def i4_dispatch_summary(self, m: int, n: int, k: int) -> str:
        return selected_i4_path(m, n, k, ptr_aligned=True)
