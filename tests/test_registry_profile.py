"""SCMU kernel capability registry + performance-profile format tests.

Registry: C ABI through build/bloodplugs.dll, pure metadata (no bloodplugs_init
and no GPU work). Checks entry order/names, statuses/flags, resource metadata
against the compiled .s files when present, occupancy formula, and the pure
capability predicate.

Profiles: JSON Schema validation of docs/performance-profile.example.json,
registry cross-checks, and negative cases proving the validator rejects wrong
names, unsupported shapes/layouts, resource mismatches, bad timing/throughput
and non-deterministic/failed correctness records.

Run: python tests/test_registry_profile.py
"""
from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import validate_profile as VP

DLL = ROOT / "build" / "bloodplugs.dll"
U32, U64, I32 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32

lib = ctypes.CDLL(str(DLL))
lib.bloodplugs_registry_count.restype = U64
lib.bloodplugs_registry_count.argtypes = []
lib.bloodplugs_registry_get.restype = I32
lib.bloodplugs_registry_get.argtypes = [U64, ctypes.POINTER(VP.KernelCapability)]
lib.bloodplugs_registry_find.restype = I32
lib.bloodplugs_registry_find.argtypes = [U32, ctypes.POINTER(VP.KernelCapability)]
lib.bloodplugs_registry_name.restype = U64
lib.bloodplugs_registry_name.argtypes = [U32, ctypes.c_void_p, ctypes.c_size_t]
lib.bloodplugs_registry_supports.restype = I32
lib.bloodplugs_registry_supports.argtypes = [U32, U64, U64, U64, U64]

EXPECTED_NAMES = [
    "gemm_nt_f16_kernel", "gemm_nt_i8_kernel", "gemm_nt_i4_kernel",
    "gemm_nt_i16_kernel", "gemm_nt_i4_coop1_kernel",
    "gemv_nt_f16_kernel", "gemv_nt_i8_kernel", "gemv_nt_i4_kernel", "gemv_nt_i16_kernel",
    "gemm_nt_i4_8x8_kernel", "gemm_nt_i4_8x4_kernel", "gemm_nt_i4_c8_kernel",
    "gemm_nt_w4a16_kernel", "gemv_nt_w4a16_kernel",
    "gemv_nt_w4a16_chunk256_kernel", "gemv_nt_w4a16_chunk512_kernel",
    "gemv_nt_w4a16_chunk1024_kernel", "gemv_nt_w4a16_chunk2048_kernel",
    "gemm_nt_w4a16_16x64_kernel", "gemm_nt_w4a16_32x64_kernel",
]
ASM_FOR_ID = lambda kid: (
    "gemm_gfx1031.s" if kid <= 11 else
    "w4a16_gfx1031.s" if kid <= 13 else
    "w4a16_chunk_gfx1031.s" if kid <= 17 else "w4a16_smallm_gfx1031.s"
)
FLAG_DET, FLAG_NOATOM, FLAG_RAGGED = 1, 2, 4
FLAG_EMBEDDED, FLAG_FEATURE, FLAG_DISPATCHED, FLAG_C16N4 = 8, 16, 32, 64


def get_cap(idx: int) -> VP.KernelCapability:
    cap = VP.KernelCapability()
    rc = lib.bloodplugs_registry_get(idx, ctypes.byref(cap))
    assert rc == 0, (idx, rc)
    return cap


def get_name(kid: int, cap: int = 128) -> tuple[str, int]:
    buf = ctypes.create_string_buffer(cap)
    n = int(lib.bloodplugs_registry_name(kid, buf, cap))
    return buf.raw[:n].decode("ascii"), n


def asm_resources(kid: int, name: str):
    path = ROOT / "build" / ASM_FOR_ID(kid)
    if not path.exists():
        return None
    s = path.read_text(encoding="utf-8", errors="replace")
    vg = re.search(r"\.set\s+\.L" + re.escape(name) + r"\.num_vgpr,\s*(\d+)", s)
    m = re.search(r"\.amdhsa_kernel\s+" + re.escape(name) + r"(.*?)(?=\.end_amdhsa_kernel)", s, re.S)
    lds = re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", m.group(1)) if m else None
    start = s.find(name + ":")
    end = s.find(".size\t" + name, start + 1)
    region = s[start:end if end > 0 else len(s)]
    spill = len(re.findall(r"scratch_(?:load|store)", region))
    return int(vg.group(1)) if vg else -1, int(lds.group(1)) if lds else -1, spill


def check_registry() -> bool:
    print("== registry C ABI (no bloodplugs_init) ==")
    ok = True
    count = int(lib.bloodplugs_registry_count())
    ok &= count == 20 == len(EXPECTED_NAMES)
    print(f"  count={count} expected=20: {count == 20}")
    seen_names = set()
    status_counts = {0: 0, 1: 0, 2: 0}
    for idx in range(count):
        cap = get_cap(idx)
        name, n = get_name(cap.kernel_id)
        same = (cap.kernel_id == idx and name == EXPECTED_NAMES[idx] and len(name) == n)
        ok &= same
        if not same:
            print(f"  FAIL idx={idx} id={cap.kernel_id} name={name!r} expected={EXPECTED_NAMES[idx]!r}")
        seen_names.add(name)
        status_counts[cap.status] = status_counts.get(cap.status, 0) + 1
        found = VP.KernelCapability()
        rc = lib.bloodplugs_registry_find(cap.kernel_id, ctypes.byref(found))
        ok &= rc == 0 and bytes(found) == bytes(cap)
    ok &= len(seen_names) == count
    print(f"  unique names={len(seen_names)} get/find round-trip: {ok}")
    print(f"  status counts production/opt_in/experimental = {status_counts[0]}/{status_counts[1]}/{status_counts[2]}")
    ok &= status_counts == {0: 11, 1: 2, 2: 7}

    # Truncated and empty name buffers.
    buf = ctypes.create_string_buffer(10)
    n = int(lib.bloodplugs_registry_name(11, buf, 10))
    ok &= n == 10 and buf.raw[:10] == b"gemm_nt_i4"
    ok &= int(lib.bloodplugs_registry_name(11, ctypes.create_string_buffer(1), 0)) == 0
    ok &= int(lib.bloodplugs_registry_name(999, ctypes.create_string_buffer(16), 16)) == 0
    # Out-of-range errors.
    c = VP.KernelCapability()
    rc_get = lib.bloodplugs_registry_get(20, ctypes.byref(c))
    rc_find = lib.bloodplugs_registry_find(999, ctypes.byref(c))
    ok &= rc_get == -1 and rc_find == -8
    print(f"  name truncation/unknown/out-of-range: get(20)={rc_get} find(999)={rc_find}")

    # Flag census.
    embedded = [get_cap(i).kernel_id for i in range(count) if get_cap(i).flags & FLAG_EMBEDDED]
    feature = [get_cap(i).kernel_id for i in range(count) if get_cap(i).flags & FLAG_FEATURE]
    dispatched = [get_cap(i).kernel_id for i in range(count) if get_cap(i).flags & FLAG_DISPATCHED]
    isolated = [get_cap(i).kernel_id for i in range(count) if not (get_cap(i).flags & FLAG_EMBEDDED)]
    ok &= embedded == list(range(14))
    ok &= feature == [12, 13]
    ok &= dispatched == [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    ok &= isolated == [14, 15, 16, 17, 18, 19]
    print(f"  embedded ids={embedded}")
    print(f"  feature-flag ids={feature}; dispatched={len(dispatched)}; isolated={isolated}")

    # Resources vs asm and occupancy formula.
    print("  id name                              stat  vgpr  lds  dyn   occ  asm-check")
    res_ok = True
    for idx in range(count):
        cap = get_cap(idx)
        name, _ = get_name(idx)
        if cap.vgpr <= 0 or cap.workgroup_size % 32 != 0:
            res_ok = False
        if cap.waves_per_block != cap.workgroup_size // 32:
            res_ok = False
        total = cap.lds_static_bytes + cap.lds_dynamic_max_bytes
        reg_occ, lds_occ, occ = VP.occupancy(cap.vgpr, total, cap.workgroup_size, cap.waves_per_block)
        if (cap.reg_occupancy, cap.lds_occupancy, cap.occupancy_waves_per_simd) != (reg_occ, lds_occ, occ):
            res_ok = False
            print(f"    FAIL occupancy id={idx}: stored=({cap.reg_occupancy},{cap.lds_occupancy},{cap.occupancy_waves_per_simd}) computed=({reg_occ},{lds_occ},{occ})")
        ar = asm_resources(idx, name)
        asm_note = "n/a"
        if ar is not None:
            av, al, asp = ar
            good = (av == cap.vgpr and al == cap.lds_static_bytes and asp == cap.spills)
            asm_note = "OK" if good else f"MISMATCH asm=({av},{al},{asp})"
            res_ok &= good
        print(f"  {idx:2d} {name:33s} {cap.status:4d} {cap.vgpr:5d} {cap.lds_static_bytes:5d} "
              f"{cap.lds_dynamic_max_bytes:5d} {cap.occupancy_waves_per_simd:4d}  {asm_note}")
    ok &= res_ok
    print(f"  resources/occupancy/asm: {'PASS' if res_ok else 'FAIL'}")

    # Spot checks of specific records.
    c8 = get_cap(11)
    w4g = get_cap(12)
    w4v = get_cap(13)
    s16, s32 = get_cap(18), get_cap(19)
    spot = (
        c8.tile_m == 128 and c8.tile_n == 128 and c8.tile_k == 128 and c8.k_align == 128 and
        c8.min_m == 128 and c8.min_n == 128 and c8.min_k == 128 and c8.occupancy_waves_per_simd == 6 and
        (c8.flags & FLAG_C16N4) != 0 and
        w4g.layouts == 3 and w4g.quant_modes == 7 and w4g.k_align == 32 and w4g.group_size == 32 and
        w4g.occupancy_waves_per_simd == 7 and w4v.layouts == 7 and w4v.max_m == 8 and
        w4v.lds_dynamic_max_bytes == 65536 and w4v.align_a == 16 and w4v.align_meta == 2 and
        s16.occupancy_waves_per_simd == 2 and s32.occupancy_waves_per_simd == 4 and
        s16.tile_m == 16 and s32.tile_m == 32 and s16.flags == FLAG_DET | FLAG_NOATOM | FLAG_RAGGED
    )
    ok &= spot
    print(f"  record spot checks: {'PASS' if spot else 'FAIL'}")

    # Capability predicate (pure contract, not dispatch preference).
    checks = [
        (11, 128, 128, 128, 0, 1), (11, 127, 128, 128, 0, 0),
        (11, 128, 128, 64, 0, 0), (11, 256, 256, 256, 0, 1),
        (11, 128, 128, 128, 1, 0),
        (12, 8, 4096, 4096, 1, 1), (12, 8, 4096, 4096, 5, 0),
        (12, 8, 4096, 48, 1, 0), (12, 0, 4096, 4096, 1, 0),
        (13, 1, 4096, 4096, 5, 1), (13, 1, 4096, 4096, 1, 1),
        (13, 8, 4096, 4096, 1, 1), (13, 9, 4096, 4096, 1, 0),
        (13, 4, 4096, 11008, 5, 0), (13, 1, 4096, 11008, 5, 1),
        (13, 1, 4096, 16, 1, 0),
        (5, 8, 4096, 4096, 0, 1), (5, 8, 4096, 8192, 0, 0),
        (7, 1, 64, 8, 0, 1), (7, 1, 64, 12, 0, 0),
        (14, 8, 4096, 4096, 5, 1), (14, 8, 4096, 4128, 1, 1),
        (14, 9, 4096, 4096, 1, 0), (14, 8, 4096, 48, 1, 0),
        (18, 8, 4096, 4096, 5, 1), (18, 8, 4096, 4096, 1, 1),
        (19, 8, 4096, 4096, 3, 0),
        (999, 1, 1, 1, 0, -8),
    ]
    pred_ok = True
    for (kid, m, n, k, fl, exp) in checks:
        got = int(lib.bloodplugs_registry_supports(kid, m, n, k, fl))
        if got != exp:
            pred_ok = False
            print(f"    FAIL supports({kid},{m},{n},{k},{fl})={got} expected {exp}")
    ok &= pred_ok
    print(f"  capability predicate ({len(checks)} cases): {'PASS' if pred_ok else 'FAIL'}")
    return ok


def check_profiles() -> bool:
    print("\n== performance-profile format ==")
    ok = True
    path = ROOT / "docs" / "performance-profile.example.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    errors, warnings = VP.validate_document(doc)
    print(f"  example profile: {'PASS' if not errors else 'FAIL'} ({len(doc['measurements'])} measurements, {len(warnings)} warnings)")
    for e in errors:
        print("   ", e)
    ok &= not errors and not warnings

    def expect_error(label: str, mutate):
        d = copy.deepcopy(doc)
        mutate(d)
        errs, _ = VP.validate_document(d)
        good = len(errs) > 0
        print(f"  reject {label}: {'PASS' if good else 'FAIL'}" + (f" [{errs[0]}]" if errs else ""))
        return good

    ok &= expect_error("duplicate profile_id", lambda d: d["measurements"][1].__setitem__("profile_id", d["measurements"][0]["profile_id"]))
    ok &= expect_error("wrong kernel name", lambda d: d["measurements"][0].__setitem__("kernel", "gemm_nt_w4a16_fake_kernel"))
    ok &= expect_error("unknown kernel_id", lambda d: d["measurements"][0].__setitem__("kernel_id", 99))
    ok &= expect_error("unsupported c8 shape", lambda d: (
        d["measurements"][0].__setitem__("kernel_id", 11),
        d["measurements"][0].__setitem__("kernel", "gemm_nt_i4_c8_kernel"),
        d["measurements"][0].__setitem__("arithmetic", "I4I4"),
        d["measurements"][0]["layout"].update(weight_packing="packed_signed_i4_low_first", metadata="not_applicable",
                                              quant_mode="not_quantized", group_size=0, flags=0),
        d["measurements"][0]["shape"].update(m=64, n=64, k=64),
    ))
    ok &= expect_error("metadata/flags mismatch", lambda d: d["measurements"][0]["layout"].update(metadata="row_major_n_k32"))
    ok &= expect_error("wrong arithmetic", lambda d: d["measurements"][0].__setitem__("arithmetic", "F16F16"))
    ok &= expect_error("vgpr mismatch", lambda d: d["measurements"][0]["resources"].__setitem__("vgpr", 999))
    ok &= expect_error("lds_dynamic mismatch", lambda d: d["measurements"][1]["resources"].__setitem__("lds_dynamic_bytes", 16384))
    ok &= expect_error("occupancy mismatch", lambda d: d["measurements"][0]["resources"].__setitem__("occupancy_waves_per_simd", 8))
    ok &= expect_error("throughput mismatch", lambda d: d["measurements"][0]["throughput"].__setitem__("tflops", 99.0))
    ok &= expect_error("raw_samples without samples_ms", lambda d: d["measurements"][0]["timing"].__setitem__("distribution", "raw_samples"))
    ok &= expect_error("summary_only without variance", lambda d: d["measurements"][0]["timing"].pop("variance_pct"))
    ok &= expect_error("correctness failed", lambda d: d["measurements"][0]["correctness"].__setitem__("passed", False))
    ok &= expect_error("non-deterministic", lambda d: d["measurements"][0]["correctness"].__setitem__("deterministic", False))
    ok &= expect_error("missing provenance field", lambda d: d["measurements"][0]["provenance"].pop("harness"))
    ok &= expect_error("bad kernel sha", lambda d: d["measurements"][0]["kernel_build"].__setitem__("sha256", "0" * 64))
    ok &= expect_error("empty measurements", lambda d: d.__setitem__("measurements", []))
    ok &= expect_error("wrong schema version", lambda d: d.__setitem__("schema_version", 2))

    # Raw-sample distribution accepted when statistics are consistent.
    def make_raw(d):
        t = d["measurements"][1]["timing"]
        t["distribution"] = "raw_samples"
        t["samples_ms"] = [0.0358] * 9
        t["min_ms"] = 0.0358
        t["max_ms"] = 0.0358
        t["variance_pct"] = 0.0
    d_raw = copy.deepcopy(doc)
    make_raw(d_raw)
    errs_raw, _ = VP.validate_document(d_raw)
    print(f"  raw_samples consistent: {'PASS' if not errs_raw else 'FAIL'} {errs_raw[:1]}")
    ok &= not errs_raw
    d_raw2 = copy.deepcopy(d_raw)
    d_raw2["measurements"][1]["timing"]["samples_ms"][0] = 0.05
    errs_raw2, _ = VP.validate_document(d_raw2)
    good = len(errs_raw2) > 0
    print(f"  reject raw_samples with stale median: {'PASS' if good else 'FAIL'}")
    ok &= good
    return ok


def main() -> int:
    ok_reg = check_registry()
    ok_prof = check_profiles()
    ok = ok_reg and ok_prof
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
