"""SCMU W4A16 shape/layout/mode-aware planner tests (pure metadata, no GPU init).

Exercises bloodplugs_plan_w4a16 in build/bloodplugs.dll:
  - embedded-only policy mirrors the existing production selector and fills
    predicted_ms only from exact matching profiles;
  - allow-experimental policy ranks exact measured profiles across embedded and
    validated isolated candidates (chunk256 at M=8 row-major, chunk1024 at M=8
    transposed, small-M 16x64/32x64, 64x64 control);
  - mode/layout/shape sensitivity, conservative fallback, invalid arguments;
  - every candidate the planner returns is capability-valid;
  - the production selector and dispatch are unchanged by planning.

Run: python tests/test_planner_dll.py
"""
from __future__ import annotations

import ctypes
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DLL = ROOT / "build" / "bloodplugs.dll"
U32, U64, I32, F64 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_double
EMB, ALLOW = 0, 1
MATCH_EXACT, MATCH_FALLBACK = 0, 1
NO_PROFILE = 0xFFFFFFFF
W4_PATH_GEMM, W4_PATH_GEMV = 12, 13


class W4a16Plan(ctypes.Structure):
    _fields_ = [
        ("m", U64), ("n", U64), ("k", U64),
        ("predicted_ms", F64), ("variance_pct", F64),
        ("kernel_id", U32), ("kernel_flags", U32), ("arithmetic", U32), ("execution", U32),
        ("quant_mode", U32), ("meta_layout", U32), ("status", U32), ("embedded", U32),
        ("profile_index", U32), ("match_kind", U32), ("candidates_considered", U32),
        ("candidates_rejected", U32), ("policy", U32),
    ]


class PerformanceProfile(ctypes.Structure):
    _fields_ = [
        ("m", U64), ("n", U64), ("k", U64),
        ("median_ms", F64), ("variance_pct", F64), ("min_ms", F64), ("max_ms", F64),
        ("tflops", F64), ("effective_packed_gbs", F64), ("tokens_per_second", F64),
        ("kernel_id", U32), ("arithmetic", U32), ("execution", U32),
        ("quant_mode", U32), ("meta_layout", U32), ("flags", U32),
        ("vgpr", U32), ("lds_static_bytes", U32), ("lds_dynamic_bytes", U32),
        ("spills", U32), ("workgroup_size", U32), ("waves_per_block", U32),
        ("occupancy_waves_per_simd", U32), ("correctness_checks", U32),
        ("sample_count", U32), ("distribution", U32), ("passed", U32), ("deterministic", U32),
    ]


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


lib = ctypes.CDLL(str(DLL))
lib.bloodplugs_plan_w4a16.restype = I32
lib.bloodplugs_plan_w4a16.argtypes = [U64, U64, U64, U64, U64, U64, ctypes.POINTER(W4a16Plan)]
lib.bloodplugs_registry_find.restype = I32
lib.bloodplugs_registry_find.argtypes = [U32, ctypes.POINTER(KernelCapability)]
lib.bloodplugs_registry_supports.restype = I32
lib.bloodplugs_registry_supports.argtypes = [U32, U64, U64, U64, U64]
lib.bloodplugs_profile_count.restype = U64
lib.bloodplugs_profile_get.restype = I32
lib.bloodplugs_profile_get.argtypes = [U64, ctypes.POINTER(PerformanceProfile)]
lib.bloodplugs_profile_id.restype = U64
lib.bloodplugs_profile_id.argtypes = [U64, ctypes.c_void_p, ctypes.c_size_t]
lib.bloodplugs_w4a16_select_kernel.restype = I32
lib.bloodplugs_w4a16_select_kernel.argtypes = [U64] * 5


def plan(m, n, k, flags, policy, group=32):
    p = W4a16Plan()
    rc = int(lib.bloodplugs_plan_w4a16(m, n, k, group, flags, policy, ctypes.byref(p)))
    return rc, p


def profile_by_index(i):
    pf = PerformanceProfile()
    assert lib.bloodplugs_profile_get(i, ctypes.byref(pf)) == 0
    buf = ctypes.create_string_buffer(160)
    ln = int(lib.bloodplugs_profile_id(i, buf, 160))
    return pf, buf.raw[:ln].decode("ascii")


def find_profile(pid):
    for i in range(int(lib.bloodplugs_profile_count())):
        pf, name = profile_by_index(i)
        if name == pid:
            return i, pf
    raise AssertionError(pid)


def main() -> int:
    ok = True
    print("== planner C ABI (no bloodplugs_init) ==")
    print(f"  sizeof(W4a16Plan)={ctypes.sizeof(W4a16Plan)} (expected 96)")
    ok &= ctypes.sizeof(W4a16Plan) == 96

    # 1. Embedded-only policy mirrors production selector.
    print("\n-- embedded-only policy --")
    sel_ok = True
    shapes = [
        (1, 4096, 4096, 5), (1, 4096, 4096, 1), (2, 4096, 4096, 5), (4, 4096, 4096, 5),
        (4, 4096, 4096, 1), (3, 4096, 4096, 5), (1, 11008, 4096, 5), (1, 4096, 11008, 5),
        (4, 4096, 11008, 5), (4, 4096, 11008, 1), (5, 4096, 4096, 1), (6, 4096, 4096, 1),
        (8, 4096, 4096, 1), (8, 4096, 4096, 5), (16, 4096, 4096, 1), (32, 4096, 4096, 1),
        (64, 4096, 4096, 1), (16, 4096, 4096, 2), (8, 4096, 11008, 1), (8, 11008, 4096, 1),
    ]
    for (m, n, k, fl) in shapes:
        sel = int(lib.bloodplugs_w4a16_select_kernel(m, n, k, 32, fl))
        rc, p = plan(m, n, k, fl, EMB)
        good = (rc == sel) if sel < 0 else (rc == 0 and p.kernel_id == sel and p.embedded == 1 and p.policy == EMB)
        if rc == 0:
            good &= p.kernel_flags == fl and p.m == m and p.n == n and p.k == k
            good &= p.match_kind in (MATCH_EXACT, MATCH_FALLBACK)
            if p.match_kind == MATCH_EXACT:
                pf, _pid = profile_by_index(p.profile_index)
                good &= pf.kernel_id == p.kernel_id and abs(pf.median_ms - p.predicted_ms) < 1e-12
            else:
                good &= p.predicted_ms == 0.0 and p.profile_index == NO_PROFILE
        sel_ok &= good
        print(f"  M={m:2d} N={n:5d} K={k:5d} flags={fl}: selector={sel:3d} plan rc={rc:3d} kid={p.kernel_id:2d} "
              f"match={'exact' if p.match_kind == 0 else 'fallback'} ms={p.predicted_ms:.4f} {'OK' if good else 'FAIL'}")
    ok &= sel_ok

    # 2. Known decisions with and without experimental candidates.
    print("\n-- policy decisions --")
    cases = [
        # m, n, k, flags, policy, exp_rc, exp_kid, exp_ms (0=fallback), exp_match, exp_embedded, exp_considered
        (8, 4096, 4096, 5, ALLOW, 0, 14, 0.0949, MATCH_EXACT, 0, 7),
        (8, 4096, 4096, 1, ALLOW, 0, 16, 0.1226, MATCH_EXACT, 0, 4),
        (8, 11008, 4096, 5, ALLOW, 0, 14, 0.1891, MATCH_EXACT, 0, 5),
        (8, 11008, 4096, 1, ALLOW, 0, 16, 0.2574, MATCH_EXACT, 0, 2),
        (8, 4096, 11008, 5, ALLOW, 0, 14, 0.2292, MATCH_EXACT, 0, 4),
        (8, 4096, 11008, 1, ALLOW, 0, 16, 0.2920, MATCH_EXACT, 0, 2),
        (16, 4096, 4096, 1, ALLOW, 0, 18, 0.1679, MATCH_EXACT, 0, 3),
        (32, 4096, 4096, 1, ALLOW, 0, 19, 0.1869, MATCH_EXACT, 0, 3),
        (64, 4096, 4096, 1, ALLOW, 0, 12, 0.2278, MATCH_EXACT, 1, 3),
        (64, 4096, 4096, 5, ALLOW, 0, 19, 0.3133, MATCH_EXACT, 0, 2),
        (16, 4096, 4096, 2, ALLOW, 0, 19, 0.1849, MATCH_EXACT, 0, 3),
        (32, 4096, 4096, 0, ALLOW, 0, 19, 0.2033, MATCH_EXACT, 0, 3),
        (1, 4096, 4096, 5, ALLOW, 0, 13, 0.0358, MATCH_EXACT, 1, 1),
        (1, 4096, 4096, 1, ALLOW, 0, 13, 0.0, MATCH_FALLBACK, 1, 0),
        (8, 512, 4096, 1, ALLOW, 0, 12, 0.0, MATCH_FALLBACK, 1, 0),
        (6, 4096, 4096, 1, ALLOW, 0, 12, 0.0, MATCH_FALLBACK, 1, 0),
        (8, 512, 4096, 5, ALLOW, -1, 0, 0.0, 0, 0, 0),
        (8, 4096, 4096, 5, EMB, -1, 0, 0.0, 0, 0, 0),
        (8, 4096, 4096, 1, EMB, 0, 12, 0.2212, MATCH_EXACT, 1, 1),
        (16, 4096, 4096, 1, EMB, 0, 12, 0.2205, MATCH_EXACT, 1, 1),
    ]
    dec_ok = True
    for (m, n, k, fl, pol, erc, ekid, ems, ematch, eemb, econs) in cases:
        rc, p = plan(m, n, k, fl, pol)
        good = rc == erc
        if rc == 0:
            good &= (p.kernel_id == ekid and p.embedded == eemb and p.match_kind == ematch and
                     p.candidates_considered == econs and abs(p.predicted_ms - ems) < 5e-5 and
                     p.candidates_rejected == 0 and p.arithmetic == 4)
            if ematch == MATCH_EXACT:
                good &= p.profile_index != NO_PROFILE and p.status in (1, 2) and p.predicted_ms > 0
            else:
                good &= p.profile_index == NO_PROFILE and p.predicted_ms == 0.0
        dec_ok &= good
        if rc == 0:
            print(f"  M={m:2d} N={n:5d} K={k:5d} flags={fl} policy={pol}: rc={rc:2d} kid={p.kernel_id:2d} "
                  f"emb={p.embedded} match={p.match_kind} ms={p.predicted_ms:.4f} considered={p.candidates_considered} "
                  f"{'OK' if good else 'FAIL expected rc=%d kid=%d ms=%.4f' % (erc, ekid, ems)}")
        else:
            print(f"  M={m:2d} N={n:5d} K={k:5d} flags={fl} policy={pol}: rc={rc:2d} "
                  f"{'OK' if good else 'FAIL expected rc=%d kid=%d ms=%.4f' % (erc, ekid, ems)}")
    ok &= dec_ok

    # 3. Invalid arguments.
    print("\n-- invalid arguments --")
    invalid = [
        ("M=0", lambda: plan(0, 4096, 4096, 1, ALLOW)),
        ("N=0", lambda: plan(1, 0, 4096, 1, ALLOW)),
        ("K=16", lambda: plan(1, 4096, 16, 1, ALLOW)),
        ("K=48", lambda: plan(1, 4096, 48, 1, ALLOW)),
        ("group=16", lambda: plan(1, 4096, 4096, 1, ALLOW, group=16)),
        ("flags=8", lambda: plan(1, 4096, 4096, 8, ALLOW)),
        ("mode=3", lambda: plan(1, 4096, 4096, 3, ALLOW)),
        ("policy=2", lambda: plan(1, 4096, 4096, 1, 2)),
    ]
    for (label, fn) in invalid:
        rc, p = fn()
        good = rc == -1
        dec_ok &= good
        print(f"  reject {label}: rc={rc} {'OK' if good else 'FAIL'}")
    ok &= dec_ok

    # 4. Every embedded profile record is eligible under ALLOW and the planner
    #    picks an exact profile at least as fast as that record; independent check.
    print("\n-- all embedded profiles vs planner --")
    records = []
    for name in ("gfx1031-w4a16.json", "gfx1031-w4a16-transformer.json"):
        doc = json.loads((ROOT / "profiles" / name).read_text(encoding="utf-8"))
        records.extend(doc["measurements"])
    print(f"  loaded {len(records)} profile records from 2 documents")
    groups = {}
    for ms in records:
        key = (ms["shape"]["m"], ms["shape"]["n"], ms["shape"]["k"], ms["layout"]["flags"])
        groups.setdefault(key, []).append(ms["timing"]["median_ms"])
    all_ok = True
    exact_hits = 0
    for (m, n, k, fl), medians in sorted(groups.items()):
        rc, p = plan(m, n, k, fl, ALLOW)
        best = min(medians)
        good = (rc == 0 and p.match_kind == MATCH_EXACT and p.embedded in (0, 1) and
                p.kernel_flags == fl and p.m == m and p.n == n and p.k == k and
                p.predicted_ms < best + 1e-12 and p.candidates_considered == len(medians))
        if not good:
            all_ok = False
            print(f"  FAIL {m}x{n}x{k} flags={fl}: rc={rc} kid={p.kernel_id} ms={p.predicted_ms} best={best} cons={p.candidates_considered} n={len(medians)}")
        exact_hits += 1
        # capability validity of the chosen kernel
        cap = KernelCapability()
        if lib.bloodplugs_registry_find(p.kernel_id, ctypes.byref(cap)) != 0:
            all_ok = False
        if lib.bloodplugs_registry_supports(p.kernel_id, m, n, k, fl) != 1:
            all_ok = False
        if fl & 4:
            if p.meta_layout != 2 or cap.layouts & 4 == 0:
                all_ok = False
        else:
            if p.meta_layout != 1 or cap.layouts & 2 == 0:
                all_ok = False
    print(f"  unique (shape,flags) groups={exact_hits}, all exact-fastest and capability-valid: {'PASS' if all_ok else 'FAIL'}")
    ok &= all_ok

    # 5. Production selector unchanged (planner is pure metadata).
    print("\n-- production selector unchanged --")
    sel_rows = [
        (8, 4096, 4096, 1, W4_PATH_GEMM), (8, 4096, 4096, 5, -1),
        (16, 4096, 4096, 1, W4_PATH_GEMM), (1, 4096, 4096, 5, W4_PATH_GEMV),
        (4, 4096, 11008, 5, -1),
    ]
    for (m, n, k, fl, exp) in sel_rows:
        got = int(lib.bloodplugs_w4a16_select_kernel(m, n, k, 32, fl))
        good = got == exp
        ok &= good
        print(f"  select({m},{n},{k},{fl}) = {got} (expected {exp}) {'OK' if good else 'FAIL'}")

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
