"""W4A16 reference packer and numerical references (docs/W4A16-SPEC.md).

Canonical kernel weight layout (pair-interleaved, 8 K elements per dword):
  bits  0.. 3 = k0   bits 16..19 = k1
  bits  4.. 7 = k2   bits 20..23 = k3
  bits  8..11 = k4   bits 24..27 = k5
  bits 12..15 = k6   bits 28..31 = k7
i.e. bytes: [k0|k2<<4, k4|k6<<4, k1|k3<<4, k5|k7<<4].

Metadata layout expected by the kernel is transposed [G, N] fp16 where
G = K / 32: scales_t[g, n], zeros_t[g, n].

Modes:
  0 = unsigned nibble u in [0,15], zero point z in [0,15]
  1 = symmetric offset-binary, fixed z = 8 (zeros ignored)
  2 = signed two's-complement nibbles q in [-8,7] (stored as q & 0xF),
      converted in-kernel by XOR 0x88888888 to u_ob = q + 8; metadata zero
      point is offset-binary z_ob = z_signed + 8 (symmetric signed: z_ob = 8).
"""
from __future__ import annotations

import numpy as np

W4_GROUP = 32


def pack_w4_pair_interleaved(u: np.ndarray) -> np.ndarray:
    """Pack nibbles u[n, k] (values in [0,15]) into canonical row-major bytes."""
    u = np.asarray(u)
    if u.ndim != 2 or u.shape[1] % 8 != 0:
        raise ValueError("u must be [N, K] with K % 8 == 0")
    n, k = u.shape
    u8 = (u.astype(np.int32) & 0xF).astype(np.uint8).reshape(n, k // 8, 8)
    b = np.empty((n, k // 8, 4), dtype=np.uint8)
    b[..., 0] = u8[..., 0] | (u8[..., 2] << 4)
    b[..., 1] = u8[..., 4] | (u8[..., 6] << 4)
    b[..., 2] = u8[..., 1] | (u8[..., 3] << 4)
    b[..., 3] = u8[..., 5] | (u8[..., 7] << 4)
    return np.ascontiguousarray(b.reshape(n, k // 2))


def unpack_w4_pair_interleaved(packed: np.ndarray) -> np.ndarray:
    """Inverse of pack_w4_pair_interleaved -> unsigned nibbles [N, K]."""
    packed = np.asarray(packed, dtype=np.uint8)
    n, kb = packed.shape
    if kb % 4 != 0:
        raise ValueError("packed row bytes must be a multiple of 4")
    b = packed.reshape(n, kb // 4, 4)
    u = np.empty((n, kb // 4, 8), dtype=np.uint8)
    u[..., 0] = b[..., 0] & 0xF
    u[..., 2] = (b[..., 0] >> 4) & 0xF
    u[..., 4] = b[..., 1] & 0xF
    u[..., 6] = (b[..., 1] >> 4) & 0xF
    u[..., 1] = b[..., 2] & 0xF
    u[..., 3] = (b[..., 2] >> 4) & 0xF
    u[..., 5] = b[..., 3] & 0xF
    u[..., 7] = (b[..., 3] >> 4) & 0xF
    return np.ascontiguousarray(u.reshape(n, kb * 2))


def transposed_meta(meta: np.ndarray) -> np.ndarray:
    """Transpose metadata [N, K/G] -> kernel layout [K/G, N] contiguous fp16."""
    arr = np.asarray(meta, dtype=np.float16)
    if arr.ndim != 2:
        raise ValueError("meta must be 2-D [N, K/G]")
    return np.ascontiguousarray(arr.T)


def make_meta(n: int, k: int, group: int = W4_GROUP, asymmetric: bool = True,
              rng: np.random.Generator | None = None):
    """Random positive fp16 scales [N, K/G] and integer zero points [N, K/G]."""
    if k % group != 0:
        raise ValueError("K must be divisible by group")
    ng = k // group
    rng = rng if rng is not None else np.random.default_rng(1)
    scales = (rng.uniform(0.005, 0.05, size=(n, ng))).astype(np.float16)
    if asymmetric:
        zeros = rng.integers(0, 16, size=(n, ng)).astype(np.float16)
    else:
        zeros = np.full((n, ng), 8, dtype=np.float16)
    return np.ascontiguousarray(scales), np.ascontiguousarray(zeros)


def dequant_fp16(u: np.ndarray, scales: np.ndarray, zeros: np.ndarray,
                 mode: int, group: int = W4_GROUP) -> np.ndarray:
    """Reference dequantised weights rn_f16(scale*(u_ob - z)).

    u is the logical per-order nibble array (mode 0/1: unsigned u in [0,15];
    mode 2: signed q in [-8,7]). scales zeros are [N, K/G] fp16; for mode 2
    zeros holds offset-binary z_ob.
    """
    u = np.asarray(u)
    n, k = u.shape
    ng = k // group
    sc = np.asarray(scales, dtype=np.float16).reshape(n, ng, 1)
    zz = np.asarray(zeros, dtype=np.float16).reshape(n, ng, 1)
    if mode == 0:
        u_ob = u.astype(np.float64)
        z = zz.astype(np.float64)
    elif mode == 1:
        u_ob = u.astype(np.float64)
        z = 8.0
    elif mode == 2:
        u_ob = u.astype(np.float64) + 8.0
        z = zz.astype(np.float64)
    else:
        raise ValueError("unknown mode")
    diff = (u_ob.reshape(n, ng, group) - z)
    w = (sc.astype(np.float64) * diff).astype(np.float16)
    return np.ascontiguousarray(w.reshape(n, k))


def dequant_fp32(u: np.ndarray, scales: np.ndarray, zeros: np.ndarray,
                 mode: int, group: int = W4_GROUP) -> np.ndarray:
    """FP32-dequant reference (no intermediate fp16 weight rounding)."""
    u = np.asarray(u)
    n, k = u.shape
    ng = k // group
    sc = np.asarray(scales, dtype=np.float16).astype(np.float64).reshape(n, ng, 1)
    zz = np.asarray(zeros, dtype=np.float16).astype(np.float64).reshape(n, ng, 1)
    if mode == 0:
        diff = u.astype(np.float64).reshape(n, ng, group) - zz
    elif mode == 1:
        diff = u.astype(np.float64).reshape(n, ng, group) - 8.0
    elif mode == 2:
        diff = (u.astype(np.float64) + 8.0).reshape(n, ng, group) - zz
    else:
        raise ValueError("unknown mode")
    return np.ascontiguousarray((sc * diff).reshape(n, k))


def pack_for_kernel(u_or_q: np.ndarray, mode: int) -> np.ndarray:
    """Pack mode-appropriate logical values into kernel canonical bytes."""
    if mode in (0, 1):
        return pack_w4_pair_interleaved(u_or_q)
    if mode == 2:
        return pack_w4_pair_interleaved(np.asarray(u_or_q).astype(np.int32) & 0xF)
    raise ValueError("unknown mode")


def _self_test():
    rng = np.random.default_rng(7)
    for shape in [(2, 32), (5, 128), (1, 256)]:
        u = rng.integers(0, 16, size=shape)
        # K%8 only needed for pack; K=32/128/256 all fine
        p = pack_w4_pair_interleaved(u)
        assert np.array_equal(unpack_w4_pair_interleaved(p), u)
    # Hand-computed dword: k = [0,1,2,3,4,5,6,7], nibbles 0..7
    u = np.arange(8, dtype=np.uint8)[None, :]
    p = pack_w4_pair_interleaved(u)
    assert list(p[0]) == [0x20, 0x64, 0x31, 0x75], list(p[0])
    # Signed TC boundary values -8..7
    q = np.arange(-8, 8, dtype=np.int8)[None, :]
    assert np.array_equal(q & 0xF, (q.astype(np.int32) & 0xF).astype(np.uint8))
    # Dequant exactness with power-of-two scale
    scales = np.full((1, 1), 0.5, dtype=np.float16)
    zeros = np.full((1, 1), 8.0, dtype=np.float16)
    u = rng.integers(0, 16, size=(1, 32))
    w = dequant_fp16(u, scales, zeros, 0)
    ref = (0.5 * (u.astype(np.float64) - 8.0)).astype(np.float16)
    assert np.array_equal(w, ref)
    print("w4a16_ref self-test: OK")


if __name__ == "__main__":
    _self_test()
