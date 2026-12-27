"""Export the frozen combined-kl-g32 candidate to the experimental .w4awq v1 format.

Reads docs/w4a16-v3-frozen-candidate.json + its per-layer artifact under
build/w4a16_v3_frozen/combined-kl-g32/, writes a validated .w4awq file (by
default build/w4a16_v3_frozen/combined-kl-g32.w4awq), reloads it through the
experimental loader to verify every payload SHA-256, and writes a small JSON
summary (default docs/w4a16-v3-awq-export.json).

Run: python tools\\export_w4a16_awq.py
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import w4awq_format as WF

PROJS = ("qkv", "o", "gate", "up", "down")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "docs" / "w4a16-v3-frozen-candidate.json"))
    ap.add_argument("--out", default=str(ROOT / "build" / "w4a16_v3_frozen" / "combined-kl-g32.w4awq"))
    ap.add_argument("--summary", default=str(ROOT / "docs" / "w4a16-v3-awq-export.json"))
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    art_dir = ROOT / manifest["artifact"]["directory"]
    tensors = []
    for entry in sorted(manifest["artifact"]["layers"], key=lambda x: x["layer"]):
        with (art_dir / entry["file"]).open("rb") as f:
            obj = pickle.load(f)
        l = int(entry["layer"])
        for proj in PROJS:
            q = obj["pre_l"][proj]
            if "stats" not in q or "shape" not in q["stats"]:
                raise RuntimeError(f"layer {l} {proj}: missing shape in stats")
            n = int(q["stats"]["shape"][0])
            k = len(q["inv_scale"])
            tensors.append({
                "name": f"blk.{l}.{proj}",
                "n": n, "k": k,
                "mode": int(q["mode"]),
                "packed": q["packed"],
                "scales_t": q["scales_t"],
                "zeros_t": q.get("zeros_t"),
                "inv_scale": q["inv_scale"],
            })
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    meta = WF.write_w4awq(out_path, tensors, model_sha256=manifest["model"]["sha256"],
                          candidate=manifest["candidate"],
                          extra={"calibration_ids_sha256": manifest["calibration"]["calibration_ids_sha256"],
                                 "frozen_manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()})
    loaded = WF.load_w4awq(out_path, verify_hashes=True)
    if len(loaded["tensors"]) != len(tensors):
        raise RuntimeError("roundtrip tensor count mismatch")
    total_packed = sum(t["packed"].nbytes for t in loaded["tensors"].values())
    total_meta = sum(t["scales_t"].nbytes + (t["zeros_t"].nbytes if t["zeros_t"] is not None else 0)
                     for t in loaded["tensors"].values())
    total_awq = sum(t["inv_scale"].nbytes for t in loaded["tensors"].values())
    summary = {
        "format": "bloodplugs.w4a16-awq-export",
        "schema_version": 1,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate": manifest["candidate"],
        "format_version": WF.VERSION,
        "archive": {
            "path": str(out_path.relative_to(ROOT)).replace("\\", "/"),
            "bytes": out_path.stat().st_size,
            "sha256": meta["file_sha256"],
            "n_tensors": meta["n_tensors"],
            "note": "binary archive lives under git-ignored build/ and is regenerated from the frozen manifest + calibration slice; summary JSON is committed",
        },
        "payload_bytes": {"packed_weights": total_packed, "quant_metadata_scales_zeros": total_meta,
                          "awq_inv_scales_fp16": total_awq},
        "loader_roundtrip_sha256_verified": True,
        "production_unchanged": {"int4_c8_blob": True, "w4a16_blob": True, "selector": True,
                                 "note": "separate experimental AWQ kernel module + C ABI; production symmetric mode preserved"},
    }
    sp = Path(args.summary)
    if not sp.is_absolute():
        sp = ROOT / sp
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {len(tensors)} tensors, sha256 {meta['file_sha256'][:16]}…)")
    print(f"wrote {sp}; packed={total_packed} meta={total_meta} awq={total_awq}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
