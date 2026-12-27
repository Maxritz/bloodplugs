"""Validate a Blood SCMU performance-profile document.

Checks:
  1. JSON Schema (docs/performance-profile.schema.json, Draft 2020-12).
  2. Capability cross-check against build/bloodplugs.dll's static registry
     (kernel id/name, arithmetic/execution, layout/quant flags, shape contract).
  3. Resource consistency (VGPR/spills/workgroup/static LDS match the registry;
     dynamic LDS and occupancy match the shape/registry formula).
  4. Timing distribution consistency when raw samples are present, and
     throughput arithmetic from median latency.
  5. Kernel build provenance when the referenced build/<module> exists.

Usage:
  python tools/validate_profile.py docs/performance-profile.example.json
Exit status 0 = valid, 1 = invalid.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = ROOT / "docs" / "performance-profile.schema.json"
DLL_PATH = ROOT / "build" / "bloodplugs.dll"

# --- registry mirror (must match src/registry.blood / build/bloodplugs.h) ---
U32 = ctypes.c_uint32
U64 = ctypes.c_uint64
I32 = ctypes.c_int32


class KernelCapability(ctypes.Structure):
    _fields_ = [
        ("kernel_id", U32), ("status", U32), ("arithmetic", U32), ("execution", U32),
        ("layouts", U32), ("quant_modes", U32), ("acc_type", U32), ("k_align", U32),
        ("group_size", U32), ("tile_m", U32), ("tile_n", U32), ("tile_k", U32),
        ("workgroup_size", U32), ("waves_per_block", U32), ("vgpr", U32),
        ("lds_static_bytes", U32), ("lds_dynamic_max_bytes", U32), ("spills", U32),
        ("reg_occupancy", U32), ("lds_occupancy", U32), ("occupancy_waves_per_simd", U32),
        ("align_a", U32), ("align_b", U32), ("align_c", U32), ("align_meta", U32),
        ("architectures", U32), ("flags", U32),
        ("min_m", U64), ("max_m", U64), ("min_n", U64), ("max_n", U64),
        ("min_k", U64), ("max_k", U64),
    ]


assert ctypes.sizeof(KernelCapability) == 160, ctypes.sizeof(KernelCapability)

STATUS_NAMES = {0: "production", 1: "opt_in", 2: "experimental"}
ARITH_BY_NAME = {"I4I4": 0, "I8I8": 1, "I16I16": 2, "F16F16": 3, "W4A16": 4}
ARITH_NAMES = {v: k for k, v in ARITH_BY_NAME.items()}
EXEC_BY_NAME = {"GEMM": 0, "GEMV": 1, "BATCHED_GEMV": 2, "SMALL_M_GEMM": 3}
EXEC_NAMES = {v: k for k, v in EXEC_BY_NAME.items()}
QUANT_BY_NAME = {"unsigned": 0, "symmetric": 1, "signed_twos_complement": 2}
LAYOUT_NT = 1
LAYOUT_META_TRANS = 2
LAYOUT_META_ROW = 4
ARCH_BIT = {"gfx1031": 1}
CAP_RAGGED_MN = 4
CAP_EMBEDDED = 8
CAP_FEATURE_FLAG = 16
CAP_DISPATCHED = 32

REGISTRY_LOADED = None


def load_registry(dll_path: Path = DLL_PATH):
    global REGISTRY_LOADED
    if REGISTRY_LOADED is not None:
        return REGISTRY_LOADED
    lib = ctypes.CDLL(str(dll_path))
    lib.bloodplugs_registry_count.restype = U64
    lib.bloodplugs_registry_count.argtypes = []
    lib.bloodplugs_registry_find.restype = I32
    lib.bloodplugs_registry_find.argtypes = [U32, ctypes.POINTER(KernelCapability)]
    lib.bloodplugs_registry_get.restype = I32
    lib.bloodplugs_registry_get.argtypes = [U64, ctypes.POINTER(KernelCapability)]
    lib.bloodplugs_registry_name.restype = U64
    lib.bloodplugs_registry_name.argtypes = [U32, ctypes.c_void_p, ctypes.c_size_t]
    lib.bloodplugs_registry_supports.restype = I32
    lib.bloodplugs_registry_supports.argtypes = [U32, U64, U64, U64, U64]
    caps = {}
    for idx in range(int(lib.bloodplugs_registry_count())):
        cap = KernelCapability()
        rc = lib.bloodplugs_registry_get(idx, ctypes.byref(cap))
        assert rc == 0, rc
        buf = ctypes.create_string_buffer(128)
        n = int(lib.bloodplugs_registry_name(cap.kernel_id, buf, 128))
        caps[cap.kernel_id] = (cap, buf.raw[:n].decode("ascii"))
    REGISTRY_LOADED = (lib, caps)
    return REGISTRY_LOADED


def gemv_mt(m: int) -> int:
    return 1 if m <= 1 else 2 if m <= 2 else 4 if m <= 4 else 8


def dynamic_lds_for(cap: KernelCapability, m: int, k: int) -> int:
    if 5 <= cap.kernel_id <= 8:
        if cap.arithmetic in (3, 2):  # F16F16, I16I16
            kd = (k + 1) // 2
        elif cap.arithmetic == 1:     # I8I8
            kd = (k + 3) // 4
        else:
            kd = k // 8
        return gemv_mt(m) * kd * 4
    if cap.kernel_id == 13:
        kd = k // 2
        padded = ((kd + 511) // 512) * 512
        return gemv_mt(m) * padded * 4
    if 14 <= cap.kernel_id <= 17:
        return cap.tile_k * 16
    return 0


def occupancy(vgpr: int, lds_total: int, workgroup_size: int, waves_per_block: int):
    reg = min(16, 1024 // vgpr)
    blocks = (131072 // lds_total) if lds_total > 0 else 16
    lds = min(16, (blocks * waves_per_block) // 4)
    thr = min(16, ((2048 // workgroup_size) * waves_per_block) // 4)
    return reg, lds, min(reg, lds, thr)


def _close(a: float, b: float, rel: float = 0.01, abs_tol: float = 1e-9) -> bool:
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b), 1e-30))


def validate_capability(doc: dict, lib, caps: dict, repo_root: Path):
    errors: list[str] = []
    warnings: list[str] = []
    device = doc["device"]
    arch_bit = ARCH_BIT.get(device["architecture"])
    seen_ids: set[str] = set()
    for idx, ms in enumerate(doc["measurements"]):
        where = f"measurements[{idx}] ({ms.get('profile_id', '?')})"
        pid = ms["profile_id"]
        if pid in seen_ids:
            errors.append(f"{where}: duplicate profile_id")
        seen_ids.add(pid)
        kid = ms["kernel_id"]
        cap = caps.get(kid)
        if cap is None:
            errors.append(f"{where}: kernel_id {kid} is not in the registry")
            continue
        cap, name = cap
        if name != ms["kernel"]:
            errors.append(f"{where}: kernel name '{ms['kernel']}' != registry '{name}'")
        if arch_bit is None or (cap.architectures & arch_bit) == 0:
            errors.append(f"{where}: architecture {device['architecture']} not supported by capability")
        if ARITH_NAMES.get(cap.arithmetic) != ms["arithmetic"]:
            errors.append(f"{where}: arithmetic {ms['arithmetic']} != registry {ARITH_NAMES.get(cap.arithmetic)}")
        if EXEC_NAMES.get(cap.execution) != ms["execution"]:
            errors.append(f"{where}: execution {ms['execution']} != registry {EXEC_NAMES.get(cap.execution)}")
        shape = ms["shape"]
        m, n, k = shape["m"], shape["n"], shape["k"]
        layout = ms["layout"]
        flags = layout["flags"]
        if cap.arithmetic == ARITH_BY_NAME["W4A16"]:
            if layout["weight_packing"] != "w4a16_pair_interleaved":
                errors.append(f"{where}: W4A16 profile must use w4a16_pair_interleaved")
            meta = layout["metadata"]
            if meta not in ("transposed_k32_n", "row_major_n_k32"):
                errors.append(f"{where}: W4A16 metadata must be transposed_k32_n or row_major_n_k32")
            mode = QUANT_BY_NAME.get(layout["quant_mode"])
            if mode is None:
                errors.append(f"{where}: W4A16 quant_mode must be unsigned/symmetric/signed_twos_complement")
            else:
                if (flags & 3) != mode:
                    errors.append(f"{where}: flags mode {flags & 3} != quant_mode {mode}")
                if layout["group_size"] != 32 or cap.group_size != 32:
                    errors.append(f"{where}: W4A16 group_size must be 32")
                meta_row = meta == "row_major_n_k32"
                if bool(flags & 4) != meta_row:
                    errors.append(f"{where}: flags bit 2 ({bool(flags & 4)}) != metadata {meta}")
                bit = LAYOUT_META_ROW if meta_row else LAYOUT_META_TRANS
                if (cap.layouts & bit) == 0:
                    errors.append(f"{where}: kernel does not support metadata layout {meta}")
            if flags > 7:
                errors.append(f"{where}: W4A16 flags must be 0..7")
            if lib.bloodplugs_registry_supports(kid, m, n, k, flags) != 1:
                errors.append(f"{where}: registry says kernel {kid} cannot execute {m}x{n}x{k} flags={flags}")
        else:
            if ARITH_BY_NAME["I4I4"] == cap.arithmetic:
                if layout["weight_packing"] != "packed_signed_i4_low_first":
                    errors.append(f"{where}: I4I4 profile must use packed_signed_i4_low_first")
            elif layout["weight_packing"] != "plain_row_major":
                errors.append(f"{where}: non-quantised profile must use plain_row_major")
            if layout["metadata"] != "not_applicable":
                errors.append(f"{where}: non-W4A16 metadata must be not_applicable")
            if layout["quant_mode"] != "not_quantized" or layout["group_size"] != 0:
                errors.append(f"{where}: non-W4A16 quant_mode/group_size must be not_quantized/0")
            if flags != 0:
                errors.append(f"{where}: non-W4A16 flags must be 0")
            if lib.bloodplugs_registry_supports(kid, m, n, k, 0) != 1:
                errors.append(f"{where}: registry says kernel {kid} cannot execute {m}x{n}x{k}")

        # resources
        res = ms["resources"]
        for field, cap_field in (("vgpr", "vgpr"), ("lds_static_bytes", "lds_static_bytes"),
                                 ("spills", "spills"), ("workgroup_size", "workgroup_size")):
            if res[field] != getattr(cap, cap_field):
                errors.append(f"{where}: resources.{field}={res[field]} != registry {getattr(cap, cap_field)}")
        expected_dyn = dynamic_lds_for(cap, m, k)
        if expected_dyn > 65536:
            errors.append(f"{where}: shape needs {expected_dyn} B dynamic LDS (> 64 KiB)")
        if res["lds_dynamic_bytes"] != expected_dyn:
            errors.append(f"{where}: resources.lds_dynamic_bytes={res['lds_dynamic_bytes']} != expected {expected_dyn}")
        if "waves_per_block" in res and res["waves_per_block"] != cap.waves_per_block:
            errors.append(f"{where}: resources.waves_per_block={res['waves_per_block']} != registry {cap.waves_per_block}")
        total_lds = res["lds_static_bytes"] + res["lds_dynamic_bytes"]
        reg_occ, lds_occ, occ = occupancy(res["vgpr"], total_lds, res["workgroup_size"], cap.waves_per_block)
        for field, expected in (("reg_occupancy", reg_occ), ("lds_occupancy", lds_occ),
                                ("occupancy_waves_per_simd", occ)):
            if field in res and res[field] != expected:
                errors.append(f"{where}: resources.{field}={res[field]} != computed {expected}")

        # timing
        timing = ms["timing"]
        med = float(timing["median_ms"])
        samples = timing.get("samples_ms")
        if samples is not None:
            if timing["statistic"] == "median_of_burst_means" and len(samples) != timing["bursts"]:
                errors.append(f"{where}: samples_ms length {len(samples)} != bursts {timing['bursts']}")
            if timing["statistic"] == "median_of_individual_launches" and len(samples) != timing["bursts"] * timing["launches_per_burst"]:
                errors.append(f"{where}: samples_ms length must equal bursts*launches_per_burst")
            s_med = statistics.median(samples)
            if not _close(s_med, med):
                errors.append(f"{where}: median_ms {med} != median(samples_ms) {s_med:.6g}")
            for field, val in (("min_ms", min(samples)), ("max_ms", max(samples))):
                if field in timing and not _close(timing[field], val):
                    errors.append(f"{where}: {field}={timing[field]} != sample {val:.6g}")
            var = (max(samples) - min(samples)) / med * 100.0
            if "variance_pct" in timing and abs(timing["variance_pct"] - var) > 0.25:
                errors.append(f"{where}: variance_pct={timing['variance_pct']} != sample variance {var:.2f}")
        elif timing.get("distribution") == "raw_samples":
            errors.append(f"{where}: distribution=raw_samples requires samples_ms")
        if all(f in timing for f in ("min_ms", "max_ms")):
            if not (timing["min_ms"] <= med <= timing["max_ms"]):
                errors.append(f"{where}: median_ms outside [min_ms, max_ms]")

        # throughput arithmetic
        thr = ms["throughput"]
        ops = 2.0 * m * n * k
        if "tflops" in thr:
            exp = ops / (med * 1e9)
            if not _close(thr["tflops"], exp, rel=0.02):
                errors.append(f"{where}: tflops={thr['tflops']} != 2mnk/med={exp:.4f}")
        if "tops" in thr:
            exp = ops / (med * 1e9)
            if not _close(thr["tops"], exp, rel=0.02):
                errors.append(f"{where}: tops={thr['tops']} != 2mnk/med={exp:.4f}")
        if "effective_packed_gbs" in thr and cap.arithmetic == ARITH_BY_NAME["W4A16"]:
            packed = n * (k // 2) + 2 * n * (k // 32)
            exp = packed / (med * 1e6)
            if not _close(thr["effective_packed_gbs"], exp, rel=0.02):
                errors.append(f"{where}: effective_packed_gbs={thr['effective_packed_gbs']} != {exp:.2f}")
        if "tokens_per_second" in thr:
            exp = m * 1e3 / med
            if not _close(thr["tokens_per_second"], exp, rel=0.02):
                errors.append(f"{where}: tokens_per_second={thr['tokens_per_second']} != m*1000/med={exp:.1f}")

        # correctness and kernel build provenance
        cor = ms["correctness"]
        if cor["passed"] is not True:
            errors.append(f"{where}: correctness.passed must be true for a stored performance profile")
        if cor["deterministic"] is not True:
            errors.append(f"{where}: correctness.deterministic must be true for a stored performance profile")
        kb = ms["kernel_build"]
        mod_path = repo_root / "build" / kb["module"]
        if mod_path.exists():
            data = mod_path.read_bytes()
            if len(data) != kb["bytes"]:
                errors.append(f"{where}: kernel_build.bytes={kb['bytes']} != {len(data)} for {mod_path.name}")
            sha = hashlib.sha256(data).hexdigest()
            if sha != kb["sha256"]:
                errors.append(f"{where}: kernel_build.sha256 mismatch for {mod_path.name}")
        else:
            warnings.append(f"{where}: build/{kb['module']} absent; kernel_build hash not rechecked")
        prov = ms["provenance"]
        if not (repo_root / prov["log"]).exists():
            warnings.append(f"{where}: provenance log {prov['log']} not found under repo root")
    return errors, warnings


def validate_document(doc: dict, repo_root: Path = ROOT, dll_path: Path = DLL_PATH):
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    errors = []
    for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path)):
        loc = ".".join(str(p) for p in e.absolute_path) or "$"
        errors.append(f"schema {loc}: {e.message}")
    if errors:
        return errors, []
    lib, caps = load_registry(dll_path)
    return validate_capability(doc, lib, caps, repo_root)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: python tools/validate_profile.py <profile.json> [...]", file=sys.stderr)
        return 2
    rc = 0
    for path_str in argv[1:]:
        path = Path(path_str)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"{path}: FAIL cannot read JSON: {exc}")
            rc = 1
            continue
        errors, warnings = validate_document(doc, ROOT, DLL_PATH)
        for w in warnings:
            print(f"{path}: WARN {w}")
        if errors:
            rc = 1
            for e in errors:
                print(f"{path}: FAIL {e}")
        else:
            print(f"{path}: PASS ({len(doc['measurements'])} measurements; schema + registry cross-check)")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
