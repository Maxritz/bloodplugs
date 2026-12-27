"""Freeze the selected W4A16 v2 winner `combined-kl-g32` for v3 validation.

Recomputes the candidate strictly from the committed calibration slice
(WikiText-2 train, 16,384 tokens) and model; writes per-layer frozen quantised
buffers to build/w4a16_v3_frozen/combined-kl-g32/ and a committed manifest
docs/w4a16-v3-frozen-candidate.json with all parameters, AWQ alpha selections,
calibration provenance and artifact SHA-256 digests.

No held-out corpus is read here. Production kernel/selector/blobs are untouched.

Run: python tests\\w4a16_v3_freeze.py
"""
from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import w4a16_quant_v2 as V2
import w4a16_quality_native as QN

CANDIDATE = "combined-kl-g32"
CAL_FILE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
ARTIFACT_DIR = ROOT / "build" / "w4a16_v3_frozen" / CANDIDATE
MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
V2_REPORT = ROOT / "docs" / "w4a16-quant-opt-v2-report.json"
PROJS = ("qkv", "o", "gate", "up", "down")


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--force", action="store_true", help="recompute layers even if cached")
    args = ap.parse_args()
    log = QN.Log(ROOT / "docs" / "w4a16-v3-freeze-output.txt")
    t_start = time.time()
    try:
        log.line("W4A16 v3 freeze selected candidate combined-kl-g32 (calibration-only)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        model_path = Path(args.model)
        model_sha = sha_file(model_path)
        cal_json = json.loads(CAL_FILE.read_text(encoding="utf-8"))
        cal_ids = cal_json["ids"]
        cal_meta = {k: v for k, v in cal_json.items() if k != "ids"}
        ctx = QN.CTX
        n_cal_windows = len(cal_ids) // ctx
        assert n_cal_windows * ctx == len(cal_ids)
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        sig = f"v3-freeze-1:{CANDIDATE}:{model_sha}:{cal_meta['calibration_ids_sha256']}"

        # Check whether all layers are already frozen with matching signature.
        layer_paths = [ARTIFACT_DIR / f"layer_{l:02d}.pkl" for l in range(QN.LAYERS)]
        all_cached = all(p.exists() for p in layer_paths) and not args.force
        if all_cached:
            try:
                for l, p in enumerate(layer_paths):
                    with p.open("rb") as f:
                        obj = pickle.load(f)
                    assert obj.get("sig") == sig
                log.line("all 16 frozen layers found in artifact cache; reusing")
                cached_all = True
            except Exception:
                cached_all = False
        else:
            cached_all = False

        omega = None
        omega_meta = None
        awq_info_all: dict[tuple[int, str], dict] = {}
        layer_digests = []
        if not cached_all:
            model = QN.NativeModel(args.model, log, max_t=ctx)
            # calibration per-token NLL weights
            nll_rows = []
            t0 = time.time()
            for wi in range(n_cal_windows):
                w = cal_ids[wi * ctx:(wi + 1) * ctx]
                model.forward("q8", w, model.logits_q8)
                st = model.stats(w, model.logits_q8, model.logits_q8)
                nll_rows.append(st["nll_q"])
            omega, omega_meta = V2.tail_token_weights(nll_rows, ctx)
            log.line(f"calibration token weights: tail {omega_meta['tail_tokens']}/{omega_meta['total_scored_tokens']} "
                     f"({omega_meta['tail_token_fraction']*100:.2f}%, threshold {omega_meta['nll_threshold']:.4f}), weight {omega_meta['tail_weight']}")
            # collect calibration activations
            act_x = {}
            def hook(layer, name, ptr, T, N, K):
                rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
                act_x.setdefault((layer, name), []).append(QN.dread(ptr, (T, K), np.float16))
            t0 = time.time()
            for wi in range(n_cal_windows):
                w = cal_ids[wi * ctx:(wi + 1) * ctx]
                model.forward("q8", w, model.logits_q8, input_hook=hook)
            log.line(f"collected calibration activations in {time.time()-t0:.1f}s")
            h_stats = {}
            for key, xs in act_x.items():
                hu = V2.second_moments(xs)
                hu = hu / float(hu.mean())
                ht = V2.second_moments(xs, omega, ctx)
                h_stats[key] = (hu, ht)
            # free baseline GPU W4 buffers (not used here)
            model.free_w4()
            t_pre = time.time()
            for l in range(QN.LAYERS):
                tl = time.time()
                cpath = layer_paths[l]
                pref = None
                if cpath.exists() and not args.force:
                    try:
                        with cpath.open("rb") as f:
                            obj = pickle.load(f)
                        if obj.get("sig") == sig:
                            pref = obj
                    except Exception:
                        pref = None
                if pref is not None:
                    for name, awq_i in pref["awq_info"].items():
                        awq_info_all[(l, name)] = awq_i
                    for p in PROJS:
                        act_x[(l, p)] = []
                    layer_digests.append({"layer": l, "file": cpath.name, "sha256": sha_file(cpath), "bytes": cpath.stat().st_size})
                    log.line(f"layer {l+1}/16 loaded from cache")
                    continue
                mats = model.load_layer_mats(l)
                pre_l = {}
                awq_layer = {}
                for name in PROJS:
                    w = mats[name]
                    xs = act_x[(l, name)]
                    h_u, h_t = h_stats[(l, name)]
                    s_awq, awq_i = V2.search_awq_scales(w, h_u)
                    awq_layer[name] = awq_i
                    awq_info_all[(l, name)] = awq_i
                    inv_s = (1.0 / s_awq).astype(np.float32)
                    w_s = np.ascontiguousarray(w * s_awq[None, :], dtype=np.float32)
                    hinv_t, hinfo = V2.compute_hessian_inv(xs, omega)
                    hinv_ts = (s_awq[:, None] * hinv_t) * s_awq[None, :]
                    hinv_ts = np.ascontiguousarray(0.5 * (hinv_ts + hinv_ts.T), dtype=np.float32)
                    h_awq_t = (h_t * (inv_s * inv_s)).astype(np.float32)
                    q = V2.gptq_blocked_asym(w_s, hinv_ts, original_w=w, inv_scale=inv_s,
                                             fit="tailmse", h_j=h_awq_t,
                                             meta_extra={"strategy": 5, "hessian": "tail_weighted_scaled",
                                                         "awq_alpha": float(awq_i["alpha"]),
                                                         "hessian_damp": hinfo["tail_weighted"]["damp"] if "tail_weighted" in hinfo else hinfo["damp"]})
                    q["stats"]["calibration"]["frozen_candidate"] = CANDIDATE
                    pre_l[name] = q
                    act_x[(l, name)] = []
                    del hinv_t, hinv_ts
                del mats
                tmp = cpath.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    pickle.dump({"sig": sig, "layer": l, "pre_l": pre_l,
                                 "awq_info": awq_layer, "omega_meta": omega_meta}, f,
                                protocol=pickle.HIGHEST_PROTOCOL)
                tmp.replace(cpath)
                layer_digests.append({"layer": l, "file": cpath.name, "sha256": sha_file(cpath), "bytes": cpath.stat().st_size})
                log.line(f"froze layer {l+1}/16 in {time.time()-tl:.1f}s (elapsed {time.time()-t_pre:.1f}s)")
                gc.collect()
            act_x.clear()
            del model
            gc.collect()
        else:
            # recover omega_meta and awq_info from cached layer files
            for l, p in enumerate(layer_paths):
                with p.open("rb") as f:
                    obj = pickle.load(f)
                if l == 0:
                    omega_meta = obj.get("omega_meta")
                for name, ai in obj["awq_info"].items():
                    awq_info_all[(l, name)] = ai
                layer_digests.append({"layer": l, "file": p.name, "sha256": sha_file(p), "bytes": p.stat().st_size})
            log.line("reused complete frozen artifact cache")

        # Per-matrix AWQ parameters and hashes
        per_matrix = []
        combined = hashlib.sha256()
        for (l, name), ai in sorted(awq_info_all.items()):
            per_matrix.append({
                "layer": int(l), "projection": name, "alpha": float(ai["alpha"]),
                "objective": float(ai["objective"]),
                "scale_min": float(ai["scale_min"]), "scale_max": float(ai["scale_max"]),
                "scale_gmean": float(ai["scale_gmean"]),
            })
        for d in sorted(layer_digests, key=lambda x: x["layer"]):
            combined.update(d["sha256"].encode())
        total_bytes = sum(d["bytes"] for d in layer_digests)
        v2_metrics = None
        if V2_REPORT.exists():
            rr = json.loads(V2_REPORT.read_text(encoding="utf-8"))
            c = next((x for x in rr["configs"] if x["name"] == CANDIDATE), None)
            if c is not None:
                v2_metrics = {
                    "report": "docs/w4a16-quant-opt-v2-report.json",
                    "heldout_corpus": "data/wikitext-2/test.txt (first 32768 tokens)",
                    "q8_ppl": c["quality"]["perplexity_and_distribution"]["q8_ppl"],
                    "w4_ppl": c["quality"]["perplexity_and_distribution"]["w4_ppl"],
                    "ppl_delta_pct": c["quality"]["perplexity_and_distribution"]["ppl_delta_pct"],
                    "kl_mean": c["quality"]["perplexity_and_distribution"]["kl_mean"],
                    "top1_agreement": c["quality"]["perplexity_and_distribution"]["top1_agreement"],
                    "top5_set_equal": c["quality"]["perplexity_and_distribution"]["top5_set_equal"],
                    "hidden_final_rms_rel": c["layerwise"]["hidden_final_rms_rel"],
                }
        manifest = {
            "format": "bloodplugs.w4a16-frozen-candidate",
            "schema_version": 1,
            "candidate": CANDIDATE,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "frozen for v3 independent validation; do not tune against held-out corpora",
            "model": {"name": "Llama 3.2 1B Instruct", "file": str(model_path), "sha256": model_sha,
                      "file_size": model_path.stat().st_size, "weight_quant": "Q8_0"},
            "calibration": {**cal_meta,
                            "windows": n_cal_windows, "context": ctx,
                            "token_tail_weighting": omega_meta,
                            "split_role": "WikiText-2 train slice only; used for AWQ scales, Hessians, tail weights and GPTQ reconstruction"},
            "frozen_parameters": {
                "runtime_format": "asymmetric mode 0 G=32: canonical pair-interleaved 4-bit nibbles + transposed fp16 scales [K/32,N] + transposed fp16 integer zeros [K/32,N] + per-input-channel fp16 AWQ inverse activation scales (K per projection)",
                "mode": 0, "group_size": 32, "bit_width": 4,
                "awq": {"alpha_grid": list(V2.AWQ_ALPHAS), "formula": "s_j = a_j^alpha / w_j^(1-alpha), geometric-mean normalised, clipped [0.1,10]",
                        "objective": "calibration diagonal-activation output-error proxy; h_j unweighted calibration second moment",
                        "runtime_transform": "activation x_j multiplied by inv_scale_j=1/s_j; weights quantised as W*diag(s)"},
                "gptq": {"block": V2.GPTQ_BLOCK, "damp_pct": V2.GPTQ_DAMP_PCT,
                         "fit": "tailmse two-stage asymmetric group MSE", "alphas": list(V2.ASYM_ALPHAS),
                         "z_offsets": list(V2.ASYM_Z_OFFSETS),
                         "hessian": "tail-token-weighted calibration Hessian; scaled inverse = diag(s) Hinv diag(s)"},
                "tail_weights": {"tail_fraction": V2.TAIL_FRAC, "tail_weight": V2.TAIL_WEIGHT,
                                 "source": "calibration-split Q8_0 NLL top decile, normalized mean 1"},
            },
            "awq_per_matrix": per_matrix,
            "awq_alpha_histogram": {str(a): sum(1 for m in per_matrix if abs(m["alpha"] - a) < 1e-9)
                                    for a in V2.AWQ_ALPHAS},
            "artifact": {
                "directory": str(ARTIFACT_DIR.relative_to(ROOT)).replace("\\", "/"),
                "note": "binary artifact is generated deterministically from this manifest + committed calibration slice by tests/w4a16_v3_freeze.py; stored under git-ignored build/",
                "layers": sorted(layer_digests, key=lambda x: x["layer"]),
                "total_bytes": total_bytes,
                "combined_layer_digest_sha256": combined.hexdigest(),
            },
            "v2_reference_metrics": v2_metrics,
            "production_unchanged": {"kernel_engine": True, "selector": True, "int4_c8_blob": True, "w4a16_blob": True},
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; tests/w4a16_v3_freeze.py; tests/w4a16_quant_v2.py",
                           "git_commit": git_head()},
        }
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote manifest {MANIFEST}; artifact {total_bytes/1e6:.1f} MB, combined digest {combined.hexdigest()[:16]}")
        log.line(f"done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
