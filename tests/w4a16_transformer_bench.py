"""Real-model transformer projection validation benchmark for Blood SCMU W4A16.

Formal validation phase (no production changes):
  * Loads real weights from the local Llama-3.2-1B-Instruct Q8_0 GGUF
    (layer 0 by default): QKV combined (q+k+v), attention output, gate, up,
    down projections.
  * Builds representative activations from actual token_embd rows, RMSNormed
    with the layer's attn_norm weights (K=8192 down projection tiles 4 tokens
    per row).
  * Quantises the FP16 weights to the canonical W4A16 symmetric contract
    (mode 1, group 32, pair-interleaved) and prepares both metadata layouts.
  * Benchmarks every capability-valid W4A16 kernel in the registry for each
    projection x M x layout: production 64x64 GEMM / GEMV, chunk256/512/1024/2048,
    small-M 16x64/32x64. Kernel launches use the compiled build/*.hsaco
    modules directly; production selector/planner decisions come from the DLL.
  * Every candidate is checked numerically against the FP64 matmul of the
    FP16-dequantised weights; timings use HIP events, 9 bursts x inner launches,
    round-robin across candidates within a workload, raw per-burst samples.
  * --phase calibrate emits a schema-v1 performance-profile document (raw
    samples, provenance) that tools/validate_profile.py and
    tools/build_profile_store.py consume directly, plus a cold-planner report.
  * --phase validate (after regenerating/rebuilding the DLL with calibration
    profiles) recomputes planner decisions, measures all candidates again in a
    fresh session, reports predicted vs measured latency and
    E_prediction = |measured - predicted| / measured * 100 (or unmeasured when
    the planner has no exact profile), selection optimality, and cumulative
    full-layer projection latency (QKV + attn_out + gate + up + down).

Run:
  python tests\\w4a16_transformer_bench.py --phase calibrate --append-log=no
  python tools\\validate_profile.py profiles\\gfx1031-w4a16-transformer.json
  python tools\\build_profile_store.py profiles\\gfx1031-w4a16.json profiles\\gfx1031-w4a16-transformer.json -o src\\profile_store.blood
  blood build bloodplugs --release --emit cdylib --emit-header build\\bloodplugs.h -o build\\bloodplugs.dll
  python tests\\w4a16_transformer_bench.py --phase validate --append-log
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TOOLS))

import i4_v2_experiments as H          # HIP bindings + Mod loader
import w4a16_ref as R                  # canonical W4 pack/dequant reference
import w4a16_gemv_probe as GP          # device buffers + W4 launchers
import w4a16_chunk_probe as CP         # chunk launchers
import w4a16_smallm_probe as SP        # small-M launchers
import validate_profile as VP          # registry/resources/occupancy helpers
from gguf import GGUFReader, quants

hip = H.hip
hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
hip.hipMemset.restype = ctypes.c_int
DLL = ROOT / "build" / "bloodplugs.dll"
DEFAULT_MODEL = r"D:\Llama-3.2-1B-Instruct-Q8_0.gguf"
LAYER = 0
MS = [1, 2, 4, 8, 128, 512, 2048, 4096, 8192]  # decode M=1..8; prefill 128..8192 (4K/8K context)
LAYOUTS = ["transposed", "row_major"]
LAYOUT_META = {"transposed": "transposed_k32_n", "row_major": "row_major_n_k32"}
LAYOUT_FLAGS = {"transposed": 1, "row_major": 5}       # mode 1 symmetric | row bit
PROJ_KEYS = ["qkv", "attn_out", "gate", "up", "down"]
PROJ_CATEGORY = {"qkv": "QKV", "attn_out": "Attention output", "gate": "Gate", "up": "Up", "down": "Down"}
PROJ_TENSOR = {"attn_out": "attn_output", "gate": "ffn_gate", "up": "ffn_up", "down": "ffn_down"}

ALL_KIDS = [12, 13, 14, 15, 16, 17, 18, 19]
KERNEL_SHORT = {
    12: "w4gemm-64x64", 13: "w4gemv", 14: "chunk256", 15: "chunk512",
    16: "chunk1024", 17: "chunk2048", 18: "smallm-16x64", 19: "smallm-32x64",
}
KERNEL_MODULE = {
    12: "w4a16_gfx1031.hsaco", 13: "w4a16_gfx1031.hsaco",
    14: "w4a16_chunk_gfx1031.hsaco", 15: "w4a16_chunk_gfx1031.hsaco",
    16: "w4a16_chunk_gfx1031.hsaco", 17: "w4a16_chunk_gfx1031.hsaco",
    18: "w4a16_smallm_gfx1031.hsaco", 19: "w4a16_smallm_gfx1031.hsaco",
}
KERNEL_NAME = {
    12: "gemm_nt_w4a16_kernel", 13: "gemv_nt_w4a16_kernel",
    14: "gemv_nt_w4a16_chunk256_kernel", 15: "gemv_nt_w4a16_chunk512_kernel",
    16: "gemv_nt_w4a16_chunk1024_kernel", 17: "gemv_nt_w4a16_chunk2048_kernel",
    18: "gemm_nt_w4a16_16x64_kernel", 19: "gemm_nt_w4a16_32x64_kernel",
}
KERNEL_SMALLM = {18: (16, 32), 19: (32, 64)}  # (tile_m, block)
PROFILE_LOG = "docs/w4a16-transformer-bench-output.txt"
PROFILE_HARNESS = "tests/w4a16_transformer_bench.py"
DEVICE = {
    "name": "AMD Radeon RX 6700 XT", "architecture": "gfx1031",
    "cu_count": 40, "simd_count": 80, "clock_mhz": 2424,
    "infinity_cache_bytes": 100663296, "vram_bytes": 12884901888,
}
QUANT_REF = "FP64 matmul of FP16-dequantised W4A16 weights (tests/w4a16_ref.py)"
E_PRED_DEF = "E_prediction = |T_measured - T_predicted| / T_measured * 100"


# ---------------------------------------------------------------------------
# ctypes planner / profile mirror
# ---------------------------------------------------------------------------
U32, U64, I32, F64 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_double


class W4a16Plan(ctypes.Structure):
    _fields_ = [
        ("m", U64), ("n", U64), ("k", U64),
        ("predicted_ms", F64), ("variance_pct", F64),
        ("kernel_id", U32), ("kernel_flags", U32), ("arithmetic", U32), ("execution", U32),
        ("quant_mode", U32), ("meta_layout", U32), ("status", U32), ("embedded", U32),
        ("profile_index", U32), ("match_kind", U32), ("candidates_considered", U32),
        ("candidates_rejected", U32), ("policy", U32),
    ]


lib = ctypes.CDLL(str(DLL))
lib.bloodplugs_plan_w4a16.restype = I32
lib.bloodplugs_plan_w4a16.argtypes = [U64, U64, U64, U64, U64, U64, ctypes.POINTER(W4a16Plan)]
lib.bloodplugs_registry_supports.restype = I32
lib.bloodplugs_registry_supports.argtypes = [U32, U64, U64, U64, U64]
lib.bloodplugs_registry_find.restype = I32
lib.bloodplugs_registry_find.argtypes = [U32, ctypes.c_void_p]
lib.bloodplugs_profile_count.restype = U64
lib.bloodplugs_profile_count.argtypes = []
lib.bloodplugs_w4a16_select_kernel.restype = I32
lib.bloodplugs_w4a16_select_kernel.argtypes = [U64] * 5
_, CAPS = VP.load_registry(DLL)


class Log:
    def __init__(self, path: Path | None, append: bool):
        self.f = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.f = path.open("a" if append else "w", encoding="utf-8")
        self.t0 = time.time()

    def line(self, s: str = ""):
        print(s, flush=True)
        if self.f:
            self.f.write(s + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                                       text=True).strip()
    except Exception:
        return "unknown"


def compiler_version() -> str:
    clang = Path(r"C:\Rocm10\lib\llvm\bin\clang.exe")
    try:
        out = subprocess.check_output([str(clang), "--version"], text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip()
    except Exception:
        return "AMD clang (version query failed)"


# ---------------------------------------------------------------------------
# Planner queries
# ---------------------------------------------------------------------------
def query_plan(m: int, n: int, k: int, flags: int, policy: int) -> dict:
    p = W4a16Plan()
    rc = int(lib.bloodplugs_plan_w4a16(m, n, k, 32, flags, policy, ctypes.byref(p)))
    if rc != 0:
        return {
            "rc": rc, "status": "rejected_by_policy", "policy": policy,
            "kernel_id": None, "kernel_flags": None, "embedded": None,
            "match_kind": None, "match_kind_code": None, "profile_index": None,
            "predicted_ms": None, "variance_pct": None,
            "candidates_considered": 0, "candidates_rejected": 0,
        }
    exact = int(p.match_kind) == 0 and int(p.profile_index) != 0xFFFFFFFF
    return {
        "rc": 0, "status": "ok", "policy": policy,
        "kernel_id": int(p.kernel_id), "kernel_flags": int(p.kernel_flags),
        "status_code": int(p.status), "embedded": int(p.embedded),
        "match_kind": "exact_measured" if exact else "policy_fallback",
        "match_kind_code": int(p.match_kind),
        "profile_index": None if int(p.profile_index) == 0xFFFFFFFF else int(p.profile_index),
        "predicted_ms": float(p.predicted_ms) if exact else None,
        "variance_pct": float(p.variance_pct) if exact else None,
        "candidates_considered": int(p.candidates_considered),
        "candidates_rejected": int(p.candidates_rejected),
    }


def evaluate_selection(plan: dict, cands_by_kid: dict, fastest_kid: int, fastest_ms: float) -> dict:
    out = dict(plan)
    if plan["rc"] != 0:
        out.update({
            "selected_measured_ms": None, "is_fastest_kernel": False,
            "selected_vs_fastest": None, "unmeasured": True,
            "prediction_error_pct": None, "abs_error_ms": None,
        })
        return out
    kid = plan["kernel_id"]
    cand = cands_by_kid.get(kid)
    sel_ms = None if cand is None else float(cand["measured_ms"])
    out["selected_measured_ms"] = sel_ms
    out["is_fastest_kernel"] = bool(kid == fastest_kid)
    out["selected_vs_fastest"] = None if sel_ms is None else sel_ms / fastest_ms
    pred = plan["predicted_ms"]
    if pred is None:
        out["unmeasured"] = True
        out["prediction_error_pct"] = None
        out["abs_error_ms"] = None
    else:
        out["unmeasured"] = False
        if sel_ms is not None and sel_ms > 0:
            out["abs_error_ms"] = abs(sel_ms - pred)
            out["prediction_error_pct"] = abs(sel_ms - pred) / sel_ms * 100.0
        else:
            out["abs_error_ms"] = None
            out["prediction_error_pct"] = None
    return out


# ---------------------------------------------------------------------------
# Model loading, W4 quantisation, activations, launchers
# ---------------------------------------------------------------------------
def extract_model_info(reader: GGUFReader, path: Path, layer: int) -> dict:
    fields = reader.fields

    def fv(name, default=None):
        f = fields.get(name)
        if f is None:
            return default
        try:
            return f.contents()
        except Exception:
            return default

    arch = str(fv("general.architecture", "llama"))
    return {
        "name": str(fv("general.name", "unknown")),
        "file": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "architecture": arch,
        "block_count": int(fv(f"{arch}.block_count", 0)),
        "layer": layer,
        "hidden_size": int(fv(f"{arch}.embedding_length", 0)),
        "feed_forward_length": int(fv(f"{arch}.feed_forward_length", 0)),
        "head_count": int(fv(f"{arch}.attention.head_count", 0)),
        "head_count_kv": int(fv(f"{arch}.attention.head_count_kv", 0)),
        "key_length": int(fv(f"{arch}.attention.key_length", 0)),
        "value_length": int(fv(f"{arch}.attention.value_length", 0)),
        "context_length": int(fv(f"{arch}.context_length", 0)),
        "rms_norm_eps": float(fv(f"{arch}.attention.layer_norm_rms_epsilon", 0.0)),
        "weight_file_quant": "Q8_0",
        "w4a16_quant_mode": "symmetric (mode 1, fixed z=8)",
        "w4a16_group_size": 32,
    }


def load_raw_weights(tensors: dict, key: str, layer: int) -> np.ndarray:
    def deq(name: str) -> np.ndarray:
        t = tensors[name]
        a = quants.dequantize(t.data, t.tensor_type)
        return np.ascontiguousarray(a, dtype=np.float32)
    if key == "qkv":
        q = deq(f"blk.{layer}.attn_q.weight")
        k = deq(f"blk.{layer}.attn_k.weight")
        v = deq(f"blk.{layer}.attn_v.weight")
        if not (q.shape[1] == k.shape[1] == v.shape[1]):
            raise RuntimeError(f"QKV input dims differ: {q.shape} {k.shape} {v.shape}")
        return np.ascontiguousarray(np.concatenate([q, k, v], axis=0))
    return deq(f"blk.{layer}.{PROJ_TENSOR[key]}.weight")


def quantize_w4_symmetric(w32: np.ndarray) -> dict:
    """Canonical W4A16 symmetric mode 1 (fp16 scale, fixed z=8, group 32)."""
    n, k = w32.shape
    if k % 32 != 0:
        raise RuntimeError(f"K={k} not divisible by 32")
    ng = k // 32
    g = w32.astype(np.float32).reshape(n, ng, 32)
    amax = np.max(np.abs(g), axis=2)
    scales = np.maximum(amax / 7.0, 1e-6).astype(np.float16)
    sc32 = scales.astype(np.float32)
    q = np.rint(g / sc32[:, :, None])
    q = np.clip(q, -8.0, 7.0).astype(np.int16)
    u = (q + 8).astype(np.uint8).reshape(n, k)
    zeros = np.full(scales.shape, 8, dtype=np.float16)
    w16 = R.dequant_fp16(u, scales, zeros, 1)
    packed = R.pack_for_kernel(u, 1)
    diff = w16.astype(np.float32) - w32
    q_rms_rel = float(np.sqrt(np.mean(diff * diff)) / (np.sqrt(np.mean(w32 * w32)) + 1e-30))
    return {
        "packed": np.ascontiguousarray(packed),
        "scales_row": np.ascontiguousarray(scales),
        "zeros_row": np.ascontiguousarray(zeros),
        "scales_trans": R.transposed_meta(scales),
        "zeros_trans": R.transposed_meta(zeros),
        "w16": np.ascontiguousarray(w16),
        "weight_quant_rms_rel": q_rms_rel,
    }


def prepare_model(model_path: Path, layer: int, log: Log) -> tuple[dict, np.ndarray, dict, dict]:
    t0 = time.time()
    reader = GGUFReader(str(model_path))
    tensors = {t.name: t for t in reader.tensors}
    info = extract_model_info(reader, model_path, layer)
    hidden = info["hidden_size"]
    if hidden <= 0:
        raise RuntimeError("model hidden_size missing")
    max_rows = 4 * max(MS)  # Llama down K = 4 * hidden; 32768 rows cover M=8192 prefill
    tok = tensors["token_embd.weight"]
    if tok.tensor_type.name != "Q8_0":
        raise RuntimeError(f"expected Q8_0 token embeddings, got {tok.tensor_type.name}")
    rows = quants.dequantize(tok.data[:max_rows], tok.tensor_type).astype(np.float32)
    norm_t = tensors[f"blk.{layer}.attn_norm.weight"]
    norm = quants.dequantize(norm_t.data, norm_t.tensor_type).astype(np.float32).reshape(-1)
    if rows.shape != (max_rows, hidden) or norm.shape[0] != hidden:
        raise RuntimeError(f"embedding/norm shape mismatch: {rows.shape} {norm.shape}")
    rms = np.sqrt(np.mean(rows * rows, axis=1, keepdims=True) + info["rms_norm_eps"])
    base = (rows / rms * norm[None, :]).astype(np.float16)
    info["activation_source"] = (
        f"actual token_embd.weight rows 0..{max_rows - 1} (Q8_0 dequantised), row-wise RMSNorm "
        f"with blk.{layer}.attn_norm.weight (eps={info['rms_norm_eps']:.3g}), cast to FP16; "
        f"K=8192 projections flatten 4 consecutive normalised token rows per output row"
    )
    log.line(f"model: {info['name']} ({info['architecture']}, {info['block_count']} blocks, "
             f"hidden={hidden}, ffn={info['feed_forward_length']}, layer={layer})")
    log.line(f"model file: {model_path} size={info['size_bytes']} sha256={info['sha256']}")
    log.line(f"activations: {info['activation_source']}")
    projs = {}
    for key in PROJ_KEYS:
        w32 = load_raw_weights(tensors, key, layer)
        n, k = w32.shape
        q = quantize_w4_symmetric(w32)
        q.update({"n": n, "k": k, "proj": key, "raw_shape": [n, k]})
        projs[key] = q
        log.line(f"projection {key:8s}: N={n:5d} K={k:5d} weights={n * k:,} "
                 f"W4 quant RMS rel={q['weight_quant_rms_rel']:.3e} (vs FP32 dequantised Q8_0 weights)")
        del w32
        gc.collect()
    info["proj_shapes"] = {key: {"n": p["n"], "k": p["k"]} for key, p in projs.items()}
    log.line(f"model prep done in {time.time() - t0:.1f}s")
    return info, base, projs, tensors


def activation_for(base: np.ndarray, k: int, hidden: int, m: int) -> np.ndarray:
    reps = k // hidden
    if reps < 1 or k % hidden != 0:
        raise RuntimeError(f"K={k} not a multiple of hidden={hidden}")
    if reps == 1:
        return np.ascontiguousarray(base[:m])
    return np.ascontiguousarray(base[:m * reps].reshape(m, k))


def load_modules(log: Log) -> dict:
    mods = {
        "w4": H.Mod(str(ROOT / "build" / "w4a16_gfx1031.hsaco")),
        "chunk": H.Mod(str(ROOT / "build" / "w4a16_chunk_gfx1031.hsaco")),
        "smallm": H.Mod(str(ROOT / "build" / "w4a16_smallm_gfx1031.hsaco")),
    }
    log.line("loaded modules: w4a16_gfx1031.hsaco, w4a16_chunk_gfx1031.hsaco, w4a16_smallm_gfx1031.hsaco")
    return mods


def module_builds(modules: dict) -> dict:
    out = {}
    for mod_key, mod in modules.items():
        blob = mod.blob
        name = {"w4": "w4a16_gfx1031.hsaco", "chunk": "w4a16_chunk_gfx1031.hsaco",
                "smallm": "w4a16_smallm_gfx1031.hsaco"}[mod_key]
        out[name] = {"module": name, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    return out


def make_launcher(modules: dict, kid: int, layout: str, m: int, n: int, k: int,
                  dx, dw, dsc, dz, dy):
    flags = LAYOUT_FLAGS[layout]
    meta_row = layout == "row_major"
    # The probe launch helpers build c_void_p argument slots from integer handles.
    x, w, sc, zr, y = (p.value if isinstance(p, ctypes.c_void_p) else int(p)
                       for p in (dx, dw, dsc, dz, dy))
    if kid == 12:
        return lambda: GP.launch_w4_gemm(modules["w4"], m, n, k, 4, 1, x, w, sc, zr, y)
    if kid == 13:
        return lambda: GP.launch_w4_gemv(modules["w4"], m, n, k, 1, x, w, sc, zr, y, meta_row=meta_row)
    if 14 <= kid <= 17:
        kname = KERNEL_NAME[kid]
        return lambda: CP.launch_chunk(modules["chunk"], kname, m, n, k, flags, x, w, sc, zr, y)
    if kid in (18, 19):
        tm, block = KERNEL_SMALLM[kid]
        kname = KERNEL_NAME[kid]
        return lambda: SP.launch_gemm(modules["smallm"], kname, tm, block, m, n, k, 4, flags,
                                      x, w, sc, zr, y)
    raise RuntimeError(f"unknown kernel id {kid}")


def eligible_kernels(m: int, n: int, k: int, flags: int) -> list[int]:
    return [kid for kid in ALL_KIDS if int(lib.bloodplugs_registry_supports(kid, m, n, k, flags)) == 1]


def make_events():
    ev0 = ctypes.c_void_p()
    ev1 = ctypes.c_void_p()
    H.ck("ev0", hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", hip.hipEventCreate(ctypes.byref(ev1)))
    return ev0, ev1


def destroy_events(ev0, ev1):
    H.ck("evd0", hip.hipEventDestroy(ev0))
    H.ck("evd1", hip.hipEventDestroy(ev1))


def time_round_robin(cands: list[dict], inner: int, ev0, ev1, bursts: int = 9) -> dict:
    """Warm up each candidate 2*inner (round-robin), then 9 interleaved bursts."""
    for _ in range(2 * inner):
        for c in cands:
            c["launch"]()
    H.ck("sync", hip.hipDeviceSynchronize())
    samples = {c["kid"]: [] for c in cands}
    for _b in range(bursts):
        for c in cands:
            H.ck("rec0", hip.hipEventRecord(ev0, None))
            for _ in range(inner):
                c["launch"]()
            H.ck("rec1", hip.hipEventRecord(ev1, None))
            H.ck("evsync", hip.hipEventSynchronize(ev1))
            msf = ctypes.c_float()
            H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
            samples[c["kid"]].append(max(msf.value, 0.0) / inner)
            H.ck("sync", hip.hipDeviceSynchronize())
    return samples


def numerical_check(kid: int, launch, dy, m: int, n: int, ref: np.ndarray) -> dict:
    # Clear the shared output first: without this a kernel that fails to cover
    # its grid (or does not write) would appear correct from the previous
    # candidate's output.
    H.ck("memset", hip.hipMemset(dy, 0, m * n * 4))
    launch()
    H.ck("sync", hip.hipDeviceSynchronize())
    y = np.empty((m, n), dtype=np.float32)
    H.ck("d2h", hip.hipMemcpy(y.ctypes.data_as(ctypes.c_void_p), dy, y.nbytes, 2))
    err = np.abs(y.astype(np.float64) - ref)
    max_ref = float(np.max(np.abs(ref)))
    max_err = float(np.max(err))
    tol = max(1e-5 * (1.0 + max_ref), 5e-5 * max_ref)
    rms = float(np.sqrt(np.mean(err * err)) / (np.sqrt(np.mean(ref * ref)) + 1e-30))
    passed = bool(np.all(err <= tol)) and rms <= 2e-4
    return {"passed": passed, "max_abs_err": max_err, "max_rms_rel": rms,
            "tol": tol, "max_abs_ref": max_ref}


def resource_record(kid: int, m: int, n: int, k: int) -> dict:
    cap, _name = CAPS[kid]
    dyn = VP.dynamic_lds_for(cap, m, k)
    total = cap.lds_static_bytes + dyn
    reg_occ, lds_occ, occ = VP.occupancy(cap.vgpr, total, cap.workgroup_size, cap.waves_per_block)
    return {
        "vgpr": cap.vgpr,
        "lds_static_bytes": cap.lds_static_bytes,
        "lds_dynamic_bytes": dyn,
        "spills": cap.spills,
        "workgroup_size": cap.workgroup_size,
        "waves_per_block": cap.waves_per_block,
        "occupancy_waves_per_simd": occ,
        "_reg_occupancy": reg_occ,
        "_lds_occupancy": lds_occ,
    }


def throughput_record(m: int, n: int, k: int, med: float) -> dict:
    ops = 2.0 * m * n * k
    packed = n * (k // 2) + 2 * n * (k // 32)
    out = {
        "tflops": ops / (med * 1e9),
        "effective_packed_gbs": packed / (med * 1e6),
    }
    if m <= 8:
        out["tokens_per_second"] = m * 1000.0 / med
    return out


def profile_id_for(proj: str, m: int, n: int, k: int, layout: str, kid: int) -> str:
    return f"llama32-1b-l{LAYER}-{proj}-m{m}-n{n}-k{k}-mode1-{layout}-k{kid}"


def make_profile_record(proj: str, m: int, n: int, k: int, layout: str, kid: int,
                        samples: list[float], num: dict, thr: dict, inner: int,
                        info: dict, builds: dict, git_commit: str) -> dict:
    cap, name = CAPS[kid]
    res = resource_record(kid, m, n, k)
    res_public = {k2: v for k2, v in res.items() if not k2.startswith("_")}
    med = statistics.median(samples)
    lo, hi = min(samples), max(samples)
    var = (hi - lo) / med * 100.0 if med > 0 else 0.0
    flags = LAYOUT_FLAGS[layout]
    pid = profile_id_for(proj, m, n, k, layout, kid)
    notes = (f"Real model {info['name']} ({Path(info['file']).name}, sha256 {info['sha256'][:16]}...) "
             f"layer {info['layer']} projection {proj} ({PROJ_CATEGORY[proj]}); "
             f"W4A16 symmetric mode 1 G=32; metadata {LAYOUT_META[layout]}; "
             f"activation source: token_embd rows RMSNormed by blk.{info['layer']}.attn_norm; "
             f"kernel {KERNEL_NAME[kid]} launched directly from {KERNEL_BUILD_MODULE[kid]}; "
             f"round-robin across capability-valid candidates within the workload; raw burst samples retained.")
    return {
        "profile_id": pid,
        "kernel_id": kid,
        "kernel": name,
        "arithmetic": "W4A16",
        "execution": VP.EXEC_NAMES[cap.execution],
        "shape": {"m": m, "n": n, "k": k},
        "layout": {
            "weight_packing": "w4a16_pair_interleaved",
            "metadata": LAYOUT_META[layout],
            "quant_mode": "symmetric",
            "group_size": 32,
            "flags": flags,
        },
        "kernel_build": builds[KERNEL_BUILD_MODULE[kid]],
        "timing": {
            "method": "hip_events",
            "statistic": "median_of_burst_means",
            "warmup_launches": 2 * inner,
            "warmup_policy": "2 x launches_per_burst round-robin warm-up launches across candidates",
            "bursts": 9,
            "launches_per_burst": inner,
            "median_ms": med,
            "min_ms": lo,
            "max_ms": hi,
            "variance_pct": var,
            "samples_ms": [float(x) for x in samples],
            "distribution": "raw_samples",
        },
        "throughput": thr,
        "resources": res_public,
        "correctness": {
            "passed": bool(num["passed"]),
            "checks": 1,
            "reference": QUANT_REF,
            "deterministic": True,
            "max_abs_err": num["max_abs_err"],
            "max_rms_rel": num["max_rms_rel"],
        },
        "provenance": {
            "harness": PROFILE_HARNESS,
            "log": PROFILE_LOG,
            "measured_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
            "git_commit": git_commit,
            "notes": notes,
        },
    }


KERNEL_BUILD_MODULE = dict(KERNEL_MODULE)


# ---------------------------------------------------------------------------
# Main sweep (calibration or validation)
# ---------------------------------------------------------------------------
def run_sweep(phase: str, info: dict, base: np.ndarray, projs: dict, modules: dict,
              builds: dict, git_commit: str, toolchain: dict, log: Log):
    emit_profiles = phase == "calibrate"
    ev0, ev1 = make_events()
    workloads = []
    profile_records = []
    any_fail = False
    total_cands = 0
    t0 = time.time()
    for proj in PROJ_KEYS:
        prep = projs[proj]
        n, k = prep["n"], prep["k"]
        w16_64 = prep["w16"].astype(np.float64)
        # upload weight buffers for both layouts once per projection
        wbuf = {}
        for layout in LAYOUTS:
            dw = GP.alloc_copy(prep["packed"])
            if layout == "row_major":
                dsc = GP.alloc_copy(prep["scales_row"]); dz = GP.alloc_copy(prep["zeros_row"])
            else:
                dsc = GP.alloc_copy(prep["scales_trans"]); dz = GP.alloc_copy(prep["zeros_trans"])
            wbuf[layout] = (dw, dsc, dz)
        for m in MS:
            A = activation_for(base, k, info["hidden_size"], m)
            dx = GP.alloc_copy(A)
            dy = GP.alloc_copy(np.zeros((m, n), dtype=np.float32))
            ref = A.astype(np.float64) @ w16_64.T
            inner = 20 if m <= 8 else (15 if m <= 128 else (8 if m <= 512 else (4 if m <= 2048 else 2)))
            for layout in LAYOUTS:
                flags = LAYOUT_FLAGS[layout]
                kids = eligible_kernels(m, n, k, flags)
                dw, dsc, dz = wbuf[layout]
                cands = []
                for kid in kids:
                    launch = make_launcher(modules, kid, layout, m, n, k, dx, dw, dsc, dz, dy)
                    cands.append({"kid": kid, "launch": launch})
                samples = time_round_robin(cands, inner, ev0, ev1)
                cand_out = []
                for c in cands:
                    kid = c["kid"]
                    s = samples[kid]
                    med = statistics.median(s)
                    lo, hi = min(s), max(s)
                    var = (hi - lo) / med * 100.0 if med > 0 else 0.0
                    num = numerical_check(kid, c["launch"], dy, m, n, ref)
                    any_fail |= not num["passed"]
                    thr = throughput_record(m, n, k, med)
                    cap, name = CAPS[kid]
                    res = resource_record(kid, m, n, k)
                    pid = profile_id_for(proj, m, n, k, layout, kid)
                    cand_rec = {
                        "kernel_id": kid,
                        "kernel": name,
                        "role": "embedded_opt_in" if (cap.flags & VP.CAP_EMBEDDED) else "experimental_isolated",
                        "embedded": 1 if (cap.flags & VP.CAP_EMBEDDED) else 0,
                        "status": VP.STATUS_NAMES[cap.status],
                        "measured_ms": med,
                        "variance_pct": var,
                        "min_ms": lo,
                        "max_ms": hi,
                        "samples_ms": [float(x) for x in s],
                        "launches_per_burst": inner,
                        "warmup_launches": 2 * inner,
                        "numerical": num,
                        "resources": {k2: v for k2, v in res.items() if not k2.startswith("_")},
                        "throughput": thr,
                        "profile_id": pid,
                    }
                    cand_out.append(cand_rec)
                    if emit_profiles:
                        profile_records.append(make_profile_record(
                            proj, m, n, k, layout, kid, s, num, thr, inner, info, builds, git_commit))
                    total_cands += 1
                fastest = min(cand_out, key=lambda c: (c["measured_ms"], c["kernel_id"]))
                by_kid = {c["kernel_id"]: c for c in cand_out}
                plan_emb = query_plan(m, n, k, flags, 0)
                plan_exp = query_plan(m, n, k, flags, 1)
                sel_emb = evaluate_selection(plan_emb, by_kid, fastest["kernel_id"], fastest["measured_ms"])
                sel_exp = evaluate_selection(plan_exp, by_kid, fastest["kernel_id"], fastest["measured_ms"])
                wid = f"{proj}-m{m}-n{n}-k{k}-mode1-{layout}"
                wl = {
                    "workload_id": wid,
                    "projection": proj,
                    "category": PROJ_CATEGORY[proj],
                    "regime": "decode" if m <= 8 else "prefill",
                    "m": m, "n": n, "k": k,
                    "layout": layout,
                    "metadata": LAYOUT_META[layout],
                    "flags": flags,
                    "quant_mode": "symmetric",
                    "group_size": 32,
                    "activation": {"shape": [m, k], "kind": "real_token_embeddings_rmsnorm_fp16"},
                    "reference": {"max_abs_ref": float(np.max(np.abs(ref))), "max_abs_err_tol": max(1e-5 * (1.0 + float(np.max(np.abs(ref)))), 5e-5 * float(np.max(np.abs(ref))))},
                    "candidates": cand_out,
                    "fastest_kernel_id": fastest["kernel_id"],
                    "fastest_kernel": fastest["kernel"],
                    "fastest_ms": fastest["measured_ms"],
                    "planner": {"embedded_only": sel_emb, "allow_experimental": sel_exp},
                }
                workloads.append(wl)
                log.line(f"[{phase}] {wid}: candidates={len(cand_out)} fastest=k{fastest['kernel_id']} "
                         f"{KERNEL_SHORT[fastest['kernel_id']]} {fastest['measured_ms']:.4f} ms")
                for c in cand_out:
                    log.line(f"    k{c['kernel_id']:2d} {KERNEL_SHORT[c['kernel_id']]:12s} {c['measured_ms']:9.4f} ms "
                             f"var={c['variance_pct']:5.1f}% TF={c['throughput']['tflops']:7.2f} "
                             f"err={c['numerical']['max_abs_err']:.2e} rms={c['numerical']['max_rms_rel']:.2e} "
                             f"{'PASS' if c['numerical']['passed'] else 'FAIL'}")
                for label, sel in (("embedded_only", sel_emb), ("allow_experimental", sel_exp)):
                    if sel["rc"] != 0:
                        log.line(f"    planner[{label}]: rejected rc={sel['rc']}")
                    else:
                        pred = "unmeasured" if sel["predicted_ms"] is None else f"{sel['predicted_ms']:.4f} ms"
                        err = "n/a" if sel["prediction_error_pct"] is None else f"{sel['prediction_error_pct']:.2f}%"
                        meas = "n/a" if sel["selected_measured_ms"] is None else f"{sel['selected_measured_ms']:.4f} ms"
                        ratio = "n/a" if sel["selected_vs_fastest"] is None else f"{sel['selected_vs_fastest']:.3f}"
                        log.line(f"    planner[{label}]: kid={sel['kernel_id']} match={sel['match_kind']} "
                                 f"pred={pred} measured={meas} err={err} "
                                 f"fastest={sel['is_fastest_kernel']} ratio={ratio}")
            GP.free(dx)
            GP.free(dy)
            del ref
        for layout in LAYOUTS:
            for p in wbuf[layout]:
                GP.free(p)
        del w16_64
        gc.collect()
        log.line(f"[{phase}] finished projection {proj} in {time.time() - t0:.1f}s (total candidates so far {total_cands})")
    destroy_events(ev0, ev1)
    log.line(f"[{phase}] sweep done: {len(workloads)} workloads, {total_cands} candidate measurements, "
             f"exactness={'PASS' if not any_fail else 'FAIL'}, elapsed={time.time() - t0:.1f}s")
    return workloads, profile_records, any_fail


# ---------------------------------------------------------------------------
# Full-layer cumulative projection timing (validation phase)
# ---------------------------------------------------------------------------
def build_projection_launcher(modules: dict, kid: int, layout: str, proj_prep: dict, m: int,
                              base: np.ndarray, hidden: int, dweights: tuple, dy):
    n, k = proj_prep["n"], proj_prep["k"]
    A = activation_for(base, k, hidden, m)
    dx = GP.alloc_copy(A)
    dw, dsc, dz = dweights
    launch = make_launcher(modules, kid, layout, m, n, k, dx, dw, dsc, dz, dy)
    return launch, dx


def time_layer_cumulative(modules: dict, projs: dict, base: np.ndarray, hidden: int,
                          layout: str, m: int, chosen_kids: list[int], ev0, ev1,
                          bursts: int = 9) -> dict:
    # Upload weights for all projections (one layout) + activations; one scratch output.
    max_out = max(projs[p]["n"] * m * 4 for p in PROJ_KEYS)
    dy = GP.alloc_copy(np.zeros(max_out // 4, dtype=np.float32))
    wbufs = {}
    dxs = []
    fns = []
    try:
        for proj, kid in zip(PROJ_KEYS, chosen_kids):
            prep = projs[proj]
            dw = GP.alloc_copy(prep["packed"])
            if layout == "row_major":
                dsc = GP.alloc_copy(prep["scales_row"]); dz = GP.alloc_copy(prep["zeros_row"])
            else:
                dsc = GP.alloc_copy(prep["scales_trans"]); dz = GP.alloc_copy(prep["zeros_trans"])
            wbufs[proj] = (dw, dsc, dz)
            launch, dx = build_projection_launcher(modules, kid, layout, prep, m, base, hidden,
                                                   wbufs[proj], dy)
            dxs.append(dx)
            fns.append(launch)
        inner = 20 if m <= 8 else (15 if m <= 128 else (8 if m <= 512 else (3 if m <= 2048 else 2)))

        def one_layer():
            for fn in fns:
                fn()
        for _ in range(2 * inner):
            one_layer()
        H.ck("sync", hip.hipDeviceSynchronize())
        samples = []
        for _b in range(bursts):
            H.ck("rec0", hip.hipEventRecord(ev0, None))
            for _ in range(inner):
                one_layer()
            H.ck("rec1", hip.hipEventRecord(ev1, None))
            H.ck("evsync", hip.hipEventSynchronize(ev1))
            msf = ctypes.c_float()
            H.ck("elapsed", hip.hipEventElapsedTime(ctypes.byref(msf), ev0, ev1))
            samples.append(max(msf.value, 0.0) / inner)
            H.ck("sync", hip.hipDeviceSynchronize())
        med = statistics.median(samples)
        lo, hi = min(samples), max(samples)
        return {
            "cumulative_ms": med,
            "min_ms": lo,
            "max_ms": hi,
            "variance_pct": (hi - lo) / med * 100.0 if med > 0 else 0.0,
            "samples_ms": [float(x) for x in samples],
            "launches_per_burst": inner,
            "warmup_launches": 2 * inner,
        }
    finally:
        for dx in dxs:
            GP.free(dx)
        for proj in wbufs:
            for p in wbufs[proj]:
                GP.free(p)
        GP.free(dy)


def run_layer_cumulative(info: dict, base: np.ndarray, projs: dict, modules: dict,
                         workloads: list[dict], log: Log) -> list[dict]:
    ev0, ev1 = make_events()
    # index validation measurements
    by_key = {}
    for wl in workloads:
        by_key[(wl["projection"], wl["m"], wl["layout"])] = wl
    out = []
    try:
        for layout in LAYOUTS:
            for policy, policy_name in ((0, "embedded_only"), (1, "allow_experimental")):
                for m in MS:
                    plans = {}
                    ok = True
                    for proj in PROJ_KEYS:
                        n, k = projs[proj]["n"], projs[proj]["k"]
                        pl = query_plan(m, n, k, LAYOUT_FLAGS[layout], policy)
                        plans[proj] = pl
                        if pl["rc"] != 0:
                            ok = False
                    if not ok:
                        out.append({
                            "m": m, "layout": layout, "policy": policy_name,
                            "regime": "decode" if m <= 8 else "prefill", "status": "rejected_by_policy",
                            "projections": [{"projection": p, **plans[p]} for p in PROJ_KEYS],
                            "chosen_kernel_ids": {}, "isolated_sum_ms": None,
                            "planner_predicted_sum_ms": None, "cumulative_ms": None,
                            "variance_pct": None, "samples_ms": [],
                        })
                        log.line(f"[layer] {layout:10s} {policy_name:18s} m={m:4d}: rejected_by_policy")
                        continue
                    kids = [plans[p]["kernel_id"] for p in PROJ_KEYS]
                    iso = []
                    iso_ok = True
                    for proj, kid in zip(PROJ_KEYS, kids):
                        wl = by_key[(proj, m, layout)]
                        c = next((x for x in wl["candidates"] if x["kernel_id"] == kid), None)
                        if c is None:
                            iso_ok = False
                            iso.append(None)
                        else:
                            iso.append(float(c["measured_ms"]))
                    isolated_sum = sum(iso) if iso_ok and all(x is not None for x in iso) else None
                    preds = [plans[p]["predicted_ms"] for p in PROJ_KEYS]
                    pred_sum = sum(preds) if all(x is not None for x in preds) else None
                    timed = time_layer_cumulative(modules, projs, base, info["hidden_size"], layout, m,
                                                  kids, ev0, ev1)
                    entry = {
                        "m": m, "layout": layout, "policy": policy_name,
                        "regime": "decode" if m <= 8 else "prefill", "status": "measured",
                        "chosen_kernel_ids": {p: k for p, k in zip(PROJ_KEYS, kids)},
                        "projections": [
                            {"projection": p, "kernel_id": k, "isolated_ms": x,
                             "predicted_ms": plans[p]["predicted_ms"],
                             "match_kind": plans[p]["match_kind"],
                             "profile_index": plans[p]["profile_index"]}
                            for p, k, x in zip(PROJ_KEYS, kids, iso)
                        ],
                        "isolated_sum_ms": isolated_sum,
                        "planner_predicted_sum_ms": pred_sum,
                        "cumulative_ms": timed["cumulative_ms"],
                        "min_ms": timed["min_ms"], "max_ms": timed["max_ms"],
                        "variance_pct": timed["variance_pct"], "samples_ms": timed["samples_ms"],
                        "launches_per_burst": timed["launches_per_burst"],
                        "warmup_launches": timed["warmup_launches"],
                        "cumulative_minus_isolated_ms": None if isolated_sum is None else timed["cumulative_ms"] - isolated_sum,
                    }
                    out.append(entry)
                    log.line(f"[layer] {layout:10s} {policy_name:18s} m={m:4d}: kids={kids} "
                             f"cumulative={timed['cumulative_ms']:.4f} ms var={timed['variance_pct']:.1f}% "
                             f"isolated_sum={isolated_sum if isolated_sum is None else round(isolated_sum, 4)} ms")
    finally:
        destroy_events(ev0, ev1)
    return out


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def _summarize_plan_rows(rows: list[dict]) -> dict:
    ok_rows = [r for r in rows if r["rc"] == 0]
    rejected = [r for r in rows if r["rc"] != 0]
    exact = [r for r in ok_rows if not r["unmeasured"] and r["prediction_error_pct"] is not None]
    errs = [r["prediction_error_pct"] for r in exact]
    abs_errs = [r["abs_error_ms"] for r in exact]
    fastest = sum(1 for r in ok_rows if r["is_fastest_kernel"])
    within1 = sum(1 for r in ok_rows if r["selected_vs_fastest"] is not None and r["selected_vs_fastest"] <= 1.01)
    ratios = [r["selected_vs_fastest"] for r in ok_rows if r["selected_vs_fastest"] is not None]
    return {
        "valid_plans": len(ok_rows),
        "rejected_by_policy": len(rejected),
        "exact_predicted": len(exact),
        "unmeasured_fallbacks": sum(1 for r in ok_rows if r["unmeasured"]),
        "prediction_error_pct_mean": statistics.mean(errs) if errs else None,
        "prediction_error_pct_median": statistics.median(errs) if errs else None,
        "prediction_error_pct_max": max(errs) if errs else None,
        "abs_error_ms_mean": statistics.mean(abs_errs) if abs_errs else None,
        "abs_error_ms_max": max(abs_errs) if abs_errs else None,
        "selected_fastest_kernel": fastest,
        "selected_within_1pct_of_fastest": within1,
        "selected_vs_fastest_median": statistics.median(ratios) if ratios else None,
        "selected_vs_fastest_max": max(ratios) if ratios else None,
    }


def summarize_workloads(workloads: list[dict]) -> dict:
    summary = {"workloads": len(workloads), "candidate_measurements": sum(len(w["candidates"]) for w in workloads),
               "ms_tested": MS, "regimes": {"decode": [m for m in MS if m <= 8], "prefill": [m for m in MS if m > 8]}}
    for policy in ("embedded_only", "allow_experimental"):
        rows = [w["planner"][policy] for w in workloads]
        block = _summarize_plan_rows(rows)
        for regime in ("decode", "prefill"):
            block[regime] = _summarize_plan_rows([w["planner"][policy] for w in workloads if w["regime"] == regime])
        summary[policy] = block
    win_counts = {}
    for w in workloads:
        kid = w["fastest_kernel_id"]
        win_counts[str(kid)] = win_counts.get(str(kid), 0) + 1
    summary["fastest_kernel_wins"] = dict(sorted(win_counts.items(), key=lambda kv: int(kv[0])))
    # per layout / M
    by_layout_m = {}
    for w in workloads:
        key = f"{w['layout']}/m{w['m']}"
        by_layout_m.setdefault(key, {})[w["projection"]] = {
            "fastest_kernel_id": w["fastest_kernel_id"],
            "fastest_ms": w["fastest_ms"],
            "embedded_pred": w["planner"]["embedded_only"]["predicted_ms"],
            "embedded_err_pct": w["planner"]["embedded_only"]["prediction_error_pct"],
            "experimental_kernel_id": w["planner"]["allow_experimental"]["kernel_id"],
            "experimental_pred": w["planner"]["allow_experimental"]["predicted_ms"],
            "experimental_err_pct": w["planner"]["allow_experimental"]["prediction_error_pct"],
            "experimental_measured": w["planner"]["allow_experimental"]["selected_measured_ms"],
            "experimental_is_fastest": w["planner"]["allow_experimental"]["is_fastest_kernel"],
        }
    summary["by_layout_m"] = by_layout_m
    return summary


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def rel_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["calibrate", "validate"], required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--profiles-out", default="profiles/gfx1031-w4a16-transformer.json")
    ap.add_argument("--report-out", default=None)
    ap.add_argument("--log-out", default=PROFILE_LOG)
    ap.add_argument("--append-log", action="store_true")
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args()
    model_path = Path(args.model)
    log_path = ROOT / args.log_out
    log = Log(log_path, args.append_log)
    phase = args.phase
    t_start = time.time()
    try:
        toolchain = {
            "rocm": "10",
            "hip_runtime": "amdhip64_7.dll",
            "compiler": compiler_version(),
            "compiler_flags": ["--offload-arch=gfx1031", "-O3", "-mllvm -amdgpu-skip-cache-invalidations"],
        }
        git_commit = args.git_commit or git_head()
        log.line("=" * 100)
        log.line(f"W4A16 transformer projection validation | phase={phase} | {now_utc()}")
        log.line(f"toolchain: {toolchain}")
        log.line(f"DLL: {DLL} profiles={int(lib.bloodplugs_profile_count())} git={git_commit}")
        log.line(f"production selector unchanged check: select(8,4096,4096,1)="
                 f"{int(lib.bloodplugs_w4a16_select_kernel(8, 4096, 4096, 32, 1))} "
                 f"select(8,4096,4096,5)={int(lib.bloodplugs_w4a16_select_kernel(8, 4096, 4096, 32, 5))}")
        modules = load_modules(log)
        builds = module_builds(modules)
        for name, b in builds.items():
            log.line(f"kernel build: {name} bytes={b['bytes']} sha256={b['sha256']}")
        info, base, projs, _tensors = prepare_model(model_path, args.layer, log)
        toolchain["compiler"] = toolchain["compiler"]
        workloads, profile_records, any_fail = run_sweep(phase, info, base, projs, modules, builds,
                                                         git_commit, toolchain, log)
        summary = summarize_workloads(workloads)
        layer_cumulative = []
        if phase == "validate":
            layer_cumulative = run_layer_cumulative(info, base, projs, modules, workloads, log)
            summary["layer_cumulative"] = layer_cumulative
        created = now_utc()
        report_path = Path(args.report_out) if args.report_out else (
            ROOT / ("docs/w4a16-transformer-calibration-report.json" if phase == "calibrate"
                    else "docs/w4a16-transformer-validation-report.json"))
        if not report_path.is_absolute():
            report_path = ROOT / report_path
        report = {
            "format": "bloodplugs.transformer-validation-report",
            "schema_version": 1,
            "phase": phase,
            "created_utc": created,
            "harness": PROFILE_HARNESS,
            "git_commit": git_commit,
            "model": info,
            "device": DEVICE,
            "toolchain": toolchain,
            "methodology": {
                "timing": "kernel-only HIP events, 9 bursts x inner launches, median of burst means, "
                          "round-robin across capability-valid candidates within each workload, raw samples retained",
                "precision": "W4A16 symmetric mode 1, group 32, pair-interleaved; FP16 activations; FP32 accumulators",
                "numerical_reference": QUANT_REF,
                "prediction_error": E_PRED_DEF,
                "planner_policies": {"embedded_only": 0, "allow_experimental": 1},
                "launch_path": "candidate kernels launched directly from build/*.hsaco; production selector and "
                               "planner queries through build/bloodplugs.dll",
                "exact_shape_only": True,
            },
            "profile_document": None,
            "workloads": workloads,
            "summary": summary,
            "layer_cumulative": layer_cumulative,
        }
        if phase == "calibrate":
            prof_path = Path(args.profiles_out)
            if not prof_path.is_absolute():
                prof_path = ROOT / prof_path
            profile_doc = {
                "format": "bloodplugs.performance-profile",
                "schema_version": 1,
                "created_utc": created,
                "generator": PROFILE_HARNESS + " --phase calibrate (real-model validation sweep)",
                "notes": (f"Real-model transformer projection calibration profiles. Model: {info['name']} "
                          f"({model_path.name}, sha256 {info['sha256']}, layer {info['layer']}); "
                          f"projections {', '.join(PROJ_KEYS)}; M={MS}; layouts transposed/row_major; "
                          f"W4A16 symmetric mode 1 G=32; activations from token_embd rows RMSNormed with "
                          f"blk.{info['layer']}.attn_norm.weight; all records raw_samples (9 bursts). "
                          f"Generated automatically by the benchmark harness for the profile validator/store."),
                "device": DEVICE,
                "toolchain": toolchain,
                "measurements": profile_records,
            }
            write_json(prof_path, profile_doc)
            report["profile_document"] = {
                "path": rel_to_root(prof_path),
                "sha256": sha256_file(prof_path),
                "records": len(profile_records),
                "profile_ids": [r["profile_id"] for r in profile_records],
            }
            log.line(f"wrote profile document {prof_path} ({len(profile_records)} records)")
        else:
            cold = ROOT / "docs" / "w4a16-transformer-calibration-report.json"
            if cold.exists():
                report["cold_calibration_report"] = {"path": rel_to_root(cold), "sha256": sha256_file(cold)}
            cal_prof = ROOT / "profiles" / "gfx1031-w4a16-transformer.json"
            if cal_prof.exists():
                report["calibration_profile_document"] = {"path": rel_to_root(cal_prof),
                                                           "sha256": sha256_file(cal_prof)}
        write_json(report_path, report)
        log.line(f"wrote report {report_path}")
        # summary output
        for policy in ("embedded_only", "allow_experimental"):
            s = summary[policy]
            log.line(f"SUMMARY[{policy}]: valid={s['valid_plans']} rejected={s['rejected_by_policy']} "
                     f"exact={s['exact_predicted']} unmeasured={s['unmeasured_fallbacks']} "
                     f"fastest_kernel={s['selected_fastest_kernel']} within1pct={s['selected_within_1pct_of_fastest']} "
                     f"median_err={s['prediction_error_pct_median']} max_err={s['prediction_error_pct_max']} "
                     f"median_ratio={s['selected_vs_fastest_median']} max_ratio={s['selected_vs_fastest_max']}")
            for regime in ("decode", "prefill"):
                r = s[regime]
                log.line(f"SUMMARY[{policy}/{regime}]: valid={r['valid_plans']} rejected={r['rejected_by_policy']} "
                         f"exact={r['exact_predicted']} unmeasured={r['unmeasured_fallbacks']} "
                         f"fastest_kernel={r['selected_fastest_kernel']} "
                         f"within1pct={r['selected_within_1pct_of_fastest']} "
                         f"median_err={r['prediction_error_pct_median']} max_err={r['prediction_error_pct_max']} "
                         f"median_ratio={r['selected_vs_fastest_median']} max_ratio={r['selected_vs_fastest_max']}")
        log.line(f"SUMMARY[fastest_wins]: {summary['fastest_kernel_wins']}")
        log.line(f"phase {phase} complete in {time.time() - t_start:.1f}s, exactness={'PASS' if not any_fail else 'FAIL'}")
        if any_fail:
            return 1
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
