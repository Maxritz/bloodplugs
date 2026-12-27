"""Generate src/profile_store.blood from one or more performance-profile JSON documents.

Each JSON document is the source of truth and must pass tools/validate_profile.py
(JSON Schema + live DLL registry/resource/timing cross-checks). Profile ids must
be unique across all inputs. The generated Blood module exposes the combined
records to the planner and the C ABI

  bloodplugs_profile_count / profile_get / profile_id / profile_samples_copy

Usage:
  python tools/build_profile_store.py [profiles/gfx1031-w4a16.json profiles/gfx1031-w4a16-transformer.json] [-o src/profile_store.blood]
  python tools/build_profile_store.py --check [inputs...]

Run after building build/bloodplugs.dll (the validator cross-checks the registry).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import validate_profile as VP

DEFAULT_INPUTS = [ROOT / "profiles" / "gfx1031-w4a16.json",
                  ROOT / "profiles" / "gfx1031-w4a16-transformer.json"]
DEFAULT_OUTPUT = ROOT / "src" / "profile_store.blood"

META_LAYOUT = {"transposed_k32_n": 1, "row_major_n_k32": 2}
DIST = {"summary_only": 0, "raw_samples": 1}


def f64(x: float) -> str:
    s = repr(float(x))
    if "e" not in s and "E" not in s and "." not in s:
        s += ".0"
    return s


def bstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def record_values(ms: dict) -> dict:
    layout = ms["layout"]
    timing = ms["timing"]
    thr = ms["throughput"]
    res = ms["resources"]
    cor = ms["correctness"]
    samples = timing.get("samples_ms") or []
    quant = VP.QUANT_BY_NAME[layout["quant_mode"]] if ms["arithmetic"] == "W4A16" else 3
    return {
        "m": ms["shape"]["m"], "n": ms["shape"]["n"], "k": ms["shape"]["k"],
        "median_ms": timing["median_ms"],
        "variance_pct": timing.get("variance_pct", 0.0),
        "min_ms": timing.get("min_ms", 0.0),
        "max_ms": timing.get("max_ms", 0.0),
        "tflops": thr.get("tflops", 0.0),
        "effective_packed_gbs": thr.get("effective_packed_gbs", 0.0),
        "tokens_per_second": thr.get("tokens_per_second", 0.0),
        "kernel_id": ms["kernel_id"],
        "arithmetic": VP.ARITH_BY_NAME[ms["arithmetic"]],
        "execution": VP.EXEC_BY_NAME[ms["execution"]],
        "quant_mode": quant,
        "meta_layout": META_LAYOUT.get(layout["metadata"], 0),
        "flags": layout["flags"],
        "vgpr": res["vgpr"],
        "lds_static_bytes": res["lds_static_bytes"],
        "lds_dynamic_bytes": res["lds_dynamic_bytes"],
        "spills": res["spills"],
        "workgroup_size": res["workgroup_size"],
        "waves_per_block": res.get("waves_per_block", res["workgroup_size"] // 32),
        "occupancy_waves_per_simd": res["occupancy_waves_per_simd"],
        "correctness_checks": cor["checks"],
        "sample_count": len(samples),
        "distribution": DIST[timing["distribution"]],
        "passed": 1 if cor["passed"] else 0,
        "deterministic": 1 if cor["deterministic"] else 0,
        "pid": ms["profile_id"],
        "samples_ms": samples,
    }


def literal(v: dict) -> str:
    return (
        "PerformanceProfile { "
        f"m: {v['m']}, n: {v['n']}, k: {v['k']}, "
        f"median_ms: {f64(v['median_ms'])}, variance_pct: {f64(v['variance_pct'])}, "
        f"min_ms: {f64(v['min_ms'])}, max_ms: {f64(v['max_ms'])}, "
        f"tflops: {f64(v['tflops'])}, effective_packed_gbs: {f64(v['effective_packed_gbs'])}, "
        f"tokens_per_second: {f64(v['tokens_per_second'])}, "
        f"kernel_id: {v['kernel_id']}, arithmetic: {v['arithmetic']}, execution: {v['execution']}, "
        f"quant_mode: {v['quant_mode']}, meta_layout: {v['meta_layout']}, flags: {v['flags']}, "
        f"vgpr: {v['vgpr']}, lds_static_bytes: {v['lds_static_bytes']}, "
        f"lds_dynamic_bytes: {v['lds_dynamic_bytes']}, spills: {v['spills']}, "
        f"workgroup_size: {v['workgroup_size']}, waves_per_block: {v['waves_per_block']}, "
        f"occupancy_waves_per_simd: {v['occupancy_waves_per_simd']}, "
        f"correctness_checks: {v['correctness_checks']}, sample_count: {v['sample_count']}, "
        f"distribution: {v['distribution']}, passed: {v['passed']}, deterministic: {v['deterministic']} "
        "}"
    )


PROFILE_CHUNK = 32  # keep each if/else chain shallow (Blood resolve-depth limit)


def generate_combined(records: list[dict], source_lines: list[str]) -> str:
    """records: list of dicts with values/profile_id/samples_ms; source_lines: provenance header.

    Large if/else tables exceed the Blood compiler's resolve-depth limit, so the
    generated store dispatches by 32-profile chunks into shallow helper tables.
    """
    vals = [r["values"] for r in records]
    if not vals:
        raise ValueError("no profile records to generate")
    n = len(vals)
    chunks = [list(range(base, min(base + PROFILE_CHUNK, n))) for base in range(0, n, PROFILE_CHUNK)]
    out: list[str] = []
    out.append("/// Generated by tools/build_profile_store.py. Do not edit.")
    for line in source_lines:
        out.append(f"/// {line}")
    out.append("/// Embedded measured performance profiles (data, separate from capabilities).")
    out.append("namespace bloodplugs")
    out.append("")
    out.append("pub fn profile_store_count() -> u64 {")
    out.append(f"    {n}")
    out.append("}")
    out.append("")

    def emit_chunk_dispatch(prefix: str, args: str, final_else: str) -> None:
        """Emit a balanced if / else-if / else chain over chunks (no trailing independent if)."""
        nc = len(chunks)
        if nc == 1:
            out.append(f"    if index < {n}u64 {{ {prefix}_0({args}) }}")
            out.append(f"    else {{ {final_else} }}")
            return
        for ci in range(nc - 1):
            hi = (ci + 1) * PROFILE_CHUNK
            kw = "if" if ci == 0 else "else if"
            out.append(f"    {kw} index < {hi}u64 {{ {prefix}_{ci}({args}) }}")
        out.append(f"    else {{ {prefix}_{nc - 1}({args}) }}")

    def dispatch(name: str, ret: str, default: str) -> None:
        out.append(f"fn {name}(index: u64) -> {ret} {{")
        emit_chunk_dispatch(name, "index", default)
        out.append("}")
        out.append("")

    # profile_store_at + chunk helpers
    for ci, idxs in enumerate(chunks):
        out.append(f"fn profile_store_at_{ci}(index: u64) -> PerformanceProfile {{")
        for j, i in enumerate(idxs):
            kw = "if" if j == 0 else "else if"
            out.append(f"    {kw} index == {i}u64 {{")
            out.append(f"        {literal(vals[i])}")
            out.append("    }")
        out.append("    else {")
        out.append(f"        {literal(vals[idxs[-1]])}")
        out.append("    }")
        out.append("}")
        out.append("")
    dispatch("profile_store_at", "PerformanceProfile", literal(vals[-1]))
    out.append(f"fn profile_store_id(index: u64) -> str {{")
    emit_chunk_dispatch("profile_store_id", "index", '""')
    out.append("}")
    out.append("")
    for ci, idxs in enumerate(chunks):
        out.append(f"fn profile_store_id_{ci}(index: u64) -> str {{")
        for j, i in enumerate(idxs):
            kw = "if" if j == 0 else "else if"
            out.append(f"    {kw} index == {i}u64 {{ {bstr(records[i]['pid'])} }}")
        out.append('    else { "" }')
        out.append("}")
        out.append("")

    # sample count + sample chunks
    has_any_samples = any(r["samples_ms"] for r in records)
    out.append("fn profile_store_sample_count(index: u64) -> u64 {")
    if not has_any_samples:
        out.append("    let _ = index")
        out.append("    0")
    else:
        emit_chunk_dispatch("profile_store_sample_count", "index", "0")
    out.append("}")
    out.append("")
    out.append("fn profile_store_sample(index: u64, sample_index: u64) -> f64 {")
    if not has_any_samples:
        out.append("    let _ = index")
        out.append("    let _ = sample_index")
        out.append("    0.0")
    else:
        emit_chunk_dispatch("profile_store_sample", "index, sample_index", "0.0")
    out.append("}")
    out.append("")
    if has_any_samples:
        for ci, idxs in enumerate(chunks):
            out.append(f"fn profile_store_sample_count_{ci}(index: u64) -> u64 {{")
            has_here = any(records[i]["samples_ms"] for i in idxs)
            if not has_here:
                out.append("    let _ = index")
                out.append("    0")
            else:
                first = True
                for i in idxs:
                    if not records[i]["samples_ms"]:
                        continue
                    kw = "if" if first else "else if"
                    first = False
                    out.append(f"    {kw} index == {i}u64 {{ {len(records[i]['samples_ms'])}u64 }}")
                out.append("    else { 0 }")
            out.append("}")
            out.append("")
            out.append(f"fn profile_store_sample_{ci}(index: u64, sample_index: u64) -> f64 {{")
            has_here = any(records[i]["samples_ms"] for i in idxs)
            if not has_here:
                out.append("    let _ = index")
                out.append("    let _ = sample_index")
                out.append("    0.0")
            else:
                first = True
                for i in idxs:
                    smps = records[i]["samples_ms"]
                    if not smps:
                        continue
                    kw = "if" if first else "else if"
                    first = False
                    out.append(f"    {kw} index == {i}u64 {{")
                    for s, x in enumerate(smps):
                        skw = "if" if s == 0 else "else if"
                        out.append(f"        {skw} sample_index == {s}u64 {{ {f64(x)} }}")
                    out.append("        else { 0.0 }")
                    out.append("    }")
                out.append("    else { 0.0 }")
            out.append("}")
            out.append("")
    return "\n".join(out)


def _collect(docs: list[tuple[dict, str, str]]) -> tuple[list[dict], list[str]]:
    records: list[dict] = []
    seen: set[str] = set()
    source_lines = []
    for doc, rel, sha in docs:
        source_lines.append(f"Source: {rel} (sha256 {sha}; {len(doc['measurements'])} records)")
        for ms in doc["measurements"]:
            pid = ms["profile_id"]
            if pid in seen:
                raise ValueError(f"duplicate profile_id across inputs: {pid}")
            seen.add(pid)
            vals = record_values(ms)
            records.append({"values": vals, "pid": pid, "samples_ms": vals["samples_ms"]})
    return records, source_lines


def generate(doc: dict, source_rel: str, source_sha: str) -> str:
    """Backward-compatible single-document helper (used by unit checks)."""
    records, source_lines = _collect([(doc, source_rel, source_sha)])
    return generate_combined(records, source_lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="*", help="profile JSON documents (default: profiles/gfx1031-w4a16.json)")
    ap.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--check", action="store_true", help="verify generated file is current")
    args = ap.parse_args(argv[1:])
    paths = [Path(p) for p in args.inputs] if args.inputs else list(DEFAULT_INPUTS)
    out_path = Path(args.output)
    docs = []
    raw_by_path = {}
    for in_path in paths:
        raw = in_path.read_bytes()
        raw_by_path[in_path] = raw
        doc = json.loads(raw.decode("utf-8"))
        errors, warnings = VP.validate_document(doc, ROOT, VP.DLL_PATH)
        for w in warnings:
            print(f"WARN {w}", file=sys.stderr)
        if errors:
            for e in errors:
                print(f"FAIL {in_path}: {e}", file=sys.stderr)
            return 1
        try:
            rel = in_path.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            rel = in_path.name
        docs.append((doc, rel, hashlib.sha256(raw).hexdigest()))
    try:
        records, source_lines = _collect(docs)
        text = generate_combined(records, source_lines)
    except ValueError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    if args.check:
        if not out_path.exists():
            print(f"STALE: {out_path} is missing")
            return 1
        old = out_path.read_text(encoding="utf-8")
        if old != text:
            print(f"STALE: {out_path} does not match generator output for inputs")
            return 1
        print(f"OK: {out_path} is current ({len(records)} profiles from {len(docs)} document(s))")
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    n_samples = sum(1 for r in records if r["samples_ms"])
    print(f"wrote {out_path} ({len(records)} profiles from {len(docs)} document(s), {n_samples} with raw samples)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
