"""W4A16 v4 workstream A: domain-diverse calibration candidates.

Builds new combined-kl-g32 candidates with the same frozen v3 algorithm and
runtime format, but calibrating on mixed TRAINING data only (never any
evaluation corpus):
  * v4-div2-w2ptb     : 4 WikiText-2 train windows (8192 tok) + 4 PTB train windows (8192 tok)
  * v4-div3-w2ptb-lit : 3 WikiText-2 train windows (6144) + 3 PTB train windows (6144)
                        + 2 Gutenberg training books windows (4096 = Moby Dick + Sherlock Holmes)
Control remains the frozen v3 combined-kl-g32 candidate.

Writes per-layer artifacts under build/w4a16_v4/<candidate>/ and committed
manifests docs/w4a16-v4-<candidate>.json. Held-out corpora are never read here.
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

W2_CAL = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
PTB_TRAIN = ROOT / "data" / "calibration" / "v4" / "ptb-train.tokens.json"
LIT_TRAIN = ROOT / "data" / "calibration" / "v4" / "gutenberg-train.tokens.json"
PROJS = ("qkv", "o", "gate", "up", "down")
CTX = QN.CTX
CANDIDATES = {
    "v4-div2-w2ptb": {"w2_windows": 4, "ptb_windows": 4, "lit_windows": 0},
    "v4-div3-w2ptb-lit": {"w2_windows": 3, "ptb_windows": 3, "lit_windows": 2},
}


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_candidate_windows(name: str):
    spec = CANDIDATES[name]
    w2 = json.loads(W2_CAL.read_text(encoding="utf-8"))
    ptb = json.loads(PTB_TRAIN.read_text(encoding="utf-8"))
    lit = json.loads(LIT_TRAIN.read_text(encoding="utf-8"))
    windows, domains = [], []
    for source, data, nwin, dom in (
        ("wikitext2-train", w2, spec["w2_windows"], "wikitext2-train"),
        ("ptb-train", ptb, spec["ptb_windows"], "ptb-train"),
        ("gutenberg-train", lit, spec["lit_windows"], "gutenberg-train"),
    ):
        if nwin <= 0:
            continue
        ids = data["ids"]
        if len(ids) < nwin * CTX:
            raise RuntimeError(f"{source}: need {nwin*CTX} tokens, have {len(ids)}")
        for wi in range(nwin):
            windows.append(ids[wi * CTX:(wi + 1) * CTX])
            domains.append({"domain": dom, "source_index": wi, "source_path": data.get("path", source),
                            "token_offset": wi * CTX, "tokens": CTX})
    assert len(windows) == 8
    cal_meta = {
        "sources": {
            "wikitext2-train": {k: v for k, v in w2.items() if k != "ids"},
            "ptb-train": {k: v for k, v in ptb.items() if k != "ids"},
            "gutenberg-train": {k: v for k, v in lit.items() if k != "ids"},
        },
        "windows": len(windows), "context": CTX, "tokens": len(windows) * CTX,
        "composition": domains,
        "training_only": True,
        "note": "training splits/calibration books only; no evaluation corpus (WikiText-2 test/valid, PTB test, WikiText-103 test, Gutenberg Pride and Prejudice) is read",
    }
    return windows, domains, cal_meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default="all", choices=["all"] + list(CANDIDATES))
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    names = list(CANDIDATES) if args.candidate == "all" else [args.candidate]
    log = QN.Log(ROOT / "docs" / "w4a16-v4-calibrate-output.txt",
                 append=(ROOT / "docs" / "w4a16-v4-calibrate-output.txt").exists())
    t_all = time.time()
    try:
        model_path = Path(args.model)
        model_sha = sha_file(model_path)
        for cname in names:
            log.line(f"=== W4A16 v4 calibration candidate {cname} ===")
            log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
            windows, domains, cal_meta = load_candidate_windows(cname)
            art_dir = ROOT / "build" / "w4a16_v4" / cname
            art_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = ROOT / "docs" / f"w4a16-v4-{cname}.json"
            sig = f"v4-cal-1:{cname}:{model_sha}:{hashlib.sha256(json.dumps(windows).encode()).hexdigest()}"
            layer_paths = [art_dir / f"layer_{l:02d}.pkl" for l in range(QN.LAYERS)]
            all_cached = all(p.exists() for p in layer_paths) and not args.force
            if all_cached:
                try:
                    for p in layer_paths:
                        with p.open("rb") as f:
                            obj = pickle.load(f)
                        assert obj.get("sig") == sig
                except Exception:
                    all_cached = False
            log.line(f"calibration windows: " + ", ".join(f"{d['domain']}#{d['source_index']}" for d in domains) +
                     (f" (artifact cache complete)" if all_cached else ""))
            omega_meta = None
            awq_all = {}
            layer_digests = []
            if not all_cached:
                model = QN.NativeModel(args.model, log, max_t=CTX)
                # per-window Q8 NLL for tail token weights
                nll_rows = []
                t0 = time.time()
                for wi, w in enumerate(windows):
                    model.forward("q8", w, model.logits_q8)
                    st = model.stats(w, model.logits_q8, model.logits_q8)
                    nll_rows.append(st["nll_q"])
                omega, omega_meta = V2.tail_token_weights(nll_rows, CTX)
                # tail composition by domain
                tail_comp = {}
                off = 0
                for dom in domains:
                    wgt = omega[off:off + CTX]
                    dname = dom["domain"]
                    tail_comp.setdefault(dname, {"windows": 0, "tokens": 0, "tail_tokens_gt1": 0})
                    tail_comp[dname]["windows"] += 1
                    tail_comp[dname]["tokens"] += CTX
                    tail_comp[dname]["tail_tokens_gt1"] += int(np.sum(wgt > 1.0))
                    off += CTX
                omega_meta["tail_composition_by_domain"] = tail_comp
                log.line(f"calibration token weights: tail {omega_meta['tail_tokens']}/{omega_meta['total_scored_tokens']} "
                         f"({omega_meta['tail_token_fraction']*100:.2f}%, threshold {omega_meta['nll_threshold']:.4f}) "
                         f"domains={tail_comp} ({time.time()-t0:.1f}s)")
                # collect calibration activations
                act_x = {}
                def hook(layer, name, ptr, T, N, K):
                    rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
                    act_x.setdefault((layer, name), []).append(QN.dread(ptr, (T, K), np.float16))
                t0 = time.time()
                for wi, w in enumerate(windows):
                    model.forward("q8", w, model.logits_q8, input_hook=hook)
                log.line(f"collected calibration activations in {time.time()-t0:.1f}s")
                h_stats = {}
                for key, xs in act_x.items():
                    hu = V2.second_moments(xs); hu = hu / float(hu.mean())
                    ht = V2.second_moments(xs, omega, CTX)
                    h_stats[key] = (hu, ht)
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
                        for name, ai in pref["awq_info"].items():
                            awq_all[(l, name)] = ai
                        for p in PROJS:
                            act_x[(l, p)] = []
                        layer_digests.append({"layer": l, "file": cpath.name, "sha256": sha_file(cpath), "bytes": cpath.stat().st_size})
                        log.line(f"layer {l+1}/16 loaded from cache")
                        continue
                    mats = model.load_layer_mats(l)
                    pre_l, awq_layer = {}, {}
                    for name in PROJS:
                        w = mats[name]; xs = act_x[(l, name)]
                        h_u, h_t = h_stats[(l, name)]
                        s_awq, awq_i = V2.search_awq_scales(w, h_u)
                        awq_layer[name] = awq_i; awq_all[(l, name)] = awq_i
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
                                                             "hessian_damp": hinfo["damp"]})
                        q["stats"]["calibration"]["frozen_candidate"] = cname
                        pre_l[name] = q
                        act_x[(l, name)] = []
                        del hinv_t, hinv_ts
                    del mats
                    tmp = cpath.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        pickle.dump({"sig": sig, "layer": l, "pre_l": pre_l, "awq_info": awq_layer,
                                     "omega_meta": omega_meta}, f, protocol=pickle.HIGHEST_PROTOCOL)
                    tmp.replace(cpath)
                    layer_digests.append({"layer": l, "file": cpath.name, "sha256": sha_file(cpath), "bytes": cpath.stat().st_size})
                    log.line(f"froze layer {l+1}/16 in {time.time()-tl:.1f}s (elapsed {time.time()-t_pre:.1f}s)")
                    gc.collect()
                act_x.clear(); del model; gc.collect()
            else:
                for l, p in enumerate(layer_paths):
                    with p.open("rb") as f:
                        obj = pickle.load(f)
                    if l == 0:
                        omega_meta = obj.get("omega_meta")
                    for name, ai in obj["awq_info"].items():
                        awq_all[(l, name)] = ai
                    layer_digests.append({"layer": l, "file": p.name, "sha256": sha_file(p), "bytes": p.stat().st_size})
            per_matrix = [{
                "layer": int(l), "projection": p, "alpha": float(ai["alpha"]),
                "objective": float(ai["objective"]), "scale_min": float(ai["scale_min"]),
                "scale_max": float(ai["scale_max"]), "scale_gmean": float(ai["scale_gmean"]),
            } for (l, p), ai in sorted(awq_all.items())]
            combined = hashlib.sha256()
            for d in sorted(layer_digests, key=lambda x: x["layer"]):
                combined.update(d["sha256"].encode())
            manifest = {
                "format": "bloodplugs.w4a16-frozen-candidate",
                "schema_version": 1,
                "candidate": cname,
                "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "status": "v4 domain-diverse calibration candidate; frozen; evaluated on untouched v4 corpora only",
                "model": {"name": "Llama 3.2 1B Instruct", "file": str(model_path), "sha256": model_sha,
                          "file_size": model_path.stat().st_size, "weight_quant": "Q8_0"},
                "calibration": {**cal_meta, "token_tail_weighting": omega_meta,
                                "split_role": "training data only; mixed domain training windows"},
                "frozen_parameters": {
                    "runtime_format": "asymmetric mode 0 G=32: canonical pair-interleaved 4-bit nibbles + transposed fp16 scales/zeros + per-input-channel fp16 AWQ inverse scales",
                    "mode": 0, "group_size": 32, "bit_width": 4,
                    "awq": {"alpha_grid": list(V2.AWQ_ALPHAS), "formula": "s_j = a_j^alpha / w_j^(1-alpha), geometric-mean normalised, clipped [0.1,10]",
                            "objective": "calibration diagonal-activation output-error proxy"},
                    "gptq": {"block": V2.GPTQ_BLOCK, "damp_pct": V2.GPTQ_DAMP_PCT,
                             "fit": "tailmse two-stage asymmetric group MSE", "alphas": list(V2.ASYM_ALPHAS),
                             "z_offsets": list(V2.ASYM_Z_OFFSETS),
                             "hessian": "tail-token-weighted mixed-domain calibration Hessian; scaled inverse diag(s) Hinv diag(s)"},
                    "tail_weights": {"tail_fraction": V2.TAIL_FRAC, "tail_weight": V2.TAIL_WEIGHT,
                                     "source": "pooled calibration-split Q8_0 NLL top decile, normalized mean 1"},
                },
                "awq_per_matrix": per_matrix,
                "awq_alpha_histogram": {str(a): sum(1 for m in per_matrix if abs(m["alpha"] - a) < 1e-9)
                                        for a in V2.AWQ_ALPHAS},
                "artifact": {"directory": str(art_dir.relative_to(ROOT)).replace("\\", "/"),
                             "note": "binary artifact under git-ignored build/; regenerated deterministically by tests/w4a16_v4_calibrate.py",
                             "layers": sorted(layer_digests, key=lambda x: x["layer"]),
                             "total_bytes": sum(d["bytes"] for d in layer_digests),
                             "combined_layer_digest_sha256": combined.hexdigest()},
                "production_unchanged": {"kernel_engine": True, "selector": True, "int4_c8_blob": True, "w4a16_blob": True},
                "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                               "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; tests/w4a16_v4_calibrate.py; tests/w4a16_quant_v2.py",
                               "git_commit": git_head()},
            }
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            log.line(f"wrote manifest {manifest_path} ({manifest['artifact']['total_bytes']/1e6:.1f} MB, digest {combined.hexdigest()[:16]})")
            log.line(f"candidate {cname} done in {time.time()-t_all:.1f}s elapsed total")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
