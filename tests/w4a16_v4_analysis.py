"""W4A16 v4 workstream A: PTB domain-shift diagnostic analysis on the frozen
v3 `combined-kl-g32` candidate.

No tuning is performed here. The script analyses the already-evaluated PTB
test corpus (diagnostic only) together with calibration/WikiText-2 validation
activation statistics:
  * per-layer / per-projection PTB error (and vs WikiText-2 validation);
  * per-token KL/NLL/top-1 by decoded token class and calibration frequency;
  * worst-divergence tokens;
  * activation distribution shift PTB vs calibration (per-channel ratios,
    cosine, outlier channels, relation to AWQ inv_scale / alpha selections).

Run: python tests\\w4a16_v4_analysis.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import w4a16_quality_native as QN
import w4a16_quant_opt_v2 as V2R
import w4a16_v3_validate as V3

MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
REPORT = ROOT / "docs" / "w4a16-v4-analysis-report.json"
LOG = ROOT / "docs" / "w4a16-v4-analysis-output.txt"
PROJS = ("qkv", "o", "gate", "up", "down")
CAL_FILE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"


def build_byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_vocab():
    r = QN.GGUFReader(QN.DEFAULT_MODEL)
    toks = r.fields["tokenizer.ggml.tokens"].contents()
    dec = build_byte_decoder()
    out = []
    for s in toks:
        if isinstance(s, bytes):
            out.append(s.decode("utf-8", "replace")); continue
        out.append(s if False else s)
    return toks, dec


def decode_token(s: str, dec: dict) -> str:
    try:
        raw = bytes(dec.get(ch, ord(ch) & 0xFF) for ch in s)
        return raw.decode("utf-8", "replace")
    except Exception:
        return s


def classify_surface(text: str) -> str:
    if text.startswith("<|"):
        return "special"
    if not text:
        return "empty"
    if "\ufffd" in text:
        return "byte_fallback"
    st = text.strip()
    if st == "":
        return "whitespace"
    if any(ch.isalpha() for ch in st):
        if st[0].isdigit() and all(ch.isdigit() or ch in ".,%$-" for ch in st):
            return "number"
        if text[0].isspace():
            return "word_start"
        return "word_continuation"
    if all(not ch.isalnum() for ch in st):
        if any(ch.isdigit() for ch in st):
            return "number"
        return "punctuation"
    return "mixed"


def activation_stats(model: QN.NativeModel, ids: list[int], n_windows: int, ctx: int) -> dict:
    sums = {}
    def hook(layer, name, ptr, T, N, K):
        rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
        x = QN.dread(ptr, (T, K), np.float16).astype(np.float64)
        key = (layer, name)
        if key not in sums:
            sums[key] = np.zeros(K, dtype=np.float64)
        sums[key] += np.einsum("ij,ij->j", x, x)
    for wi in range(n_windows):
        w = ids[wi * ctx:(wi + 1) * ctx]
        model.forward("q8", w, model.logits_q8, input_hook=hook)
    total = n_windows * ctx
    return {k: v / total for k, v in sums.items()}


def summarize_corpus_quality(model: QN.NativeModel, ids: list[int], n_windows: int, ctx: int):
    rows = []
    for wi in range(n_windows):
        w = ids[wi * ctx:(wi + 1) * ctx]
        model.forward("q8", w, model.logits_q8)
        model.forward("w4", w, model.logits_w4)
        st = model.stats(w, model.logits_q8, model.logits_w4)
        em, ex, e1, e5 = model.logit_errors(model.logits_q8, model.logits_w4, ctx - 1)
        tq, tw = st["top_q"], st["top_w"]
        for i in range(ctx - 1):
            top1 = bool(tq[i, 0] == tw[i, 0])
            set_eq = bool(set(tq[i].tolist()) == set(tw[i].tolist()))
            rows.append({
                "window": wi, "pos": i + 1, "target_id": int(w[i + 1]),
                "nll_q": float(st["nll_q"][i]), "nll_w": float(st["nll_w"][i]),
                "kl": float(st["kl"][i]), "top1": top1, "top5_set": set_eq,
                "logit_mean_abs": float(em[i]), "logit_top5": float(e5[i]),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--context", type=int, default=QN.CTX)
    args = ap.parse_args()
    ctx = args.context
    log = QN.Log(LOG)
    t_start = time.time()
    try:
        log.line("W4A16 v4 workstream A: PTB domain-shift diagnostic on frozen v3 combined-kl-g32")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        art_dir = ROOT / manifest["artifact"]["directory"]
        layers = []
        inv_scales = {}
        for entry in sorted(manifest["artifact"]["layers"], key=lambda x: x["layer"]):
            with (art_dir / entry["file"]).open("rb") as f:
                obj = pickle.load(f)
            layers.append(obj["pre_l"])
            l = int(entry["layer"])
            for p in PROJS:
                inv_scales[(l, p)] = np.asarray(obj["pre_l"][p]["inv_scale"], dtype=np.float32)
        model = QN.NativeModel(args.model, log, max_t=ctx)
        model.set_w4_precomputed(layers)
        # corpora
        cal_json = json.loads(CAL_FILE.read_text(encoding="utf-8"))
        cal_ids = cal_json["ids"]
        cal_meta = {k: v for k, v in cal_json.items() if k != "ids"}
        valid_ids, valid_meta = V3.corpus_slice(args.model, V3.CORPORA["wikitext2-valid"], 32768, ctx)
        ptb_ids, ptb_meta = V3.corpus_slice(args.model, V3.CORPORA["ptb-test"], 32768, ctx)
        # 1) PTB per-token quality
        t0 = time.time()
        ptb_rows = summarize_corpus_quality(model, ptb_ids, 16, ctx)
        log.line(f"PTB per-token quality collected ({len(ptb_rows)} rows) in {time.time()-t0:.1f}s")
        # 2) activation distribution stats
        t0 = time.time()
        act_cal = activation_stats(model, cal_ids, 8, ctx)
        act_valid = activation_stats(model, valid_ids, 16, ctx)
        act_ptb = activation_stats(model, ptb_ids, 16, ctx)
        log.line(f"activation second moments collected (cal/valid/PTB) in {time.time()-t0:.1f}s")
        # 3) token classes / frequencies
        toks, dec = load_vocab()
        target_ids = [r["target_id"] for r in ptb_rows]
        cal_counts = Counter(cal_json["ids"])
        nq = np.array([r["nll_q"] for r in ptb_rows])
        nw = np.array([r["nll_w"] for r in ptb_rows])
        kl = np.array([r["kl"] for r in ptb_rows])
        tail_thr = float(np.percentile(nq, 90))
        tail = nq >= tail_thr
        classes = [classify_surface(decode_token(toks[tid], dec)) for tid in target_ids]
        freq_class = []
        for tid in target_ids:
            c = cal_counts.get(tid, 0)
            freq_class.append("unseen_in_cal" if c == 0 else ("rare_1_4" if c < 5 else ("mid_5_49" if c < 50 else "common_ge50")))
        def group_stats(keys):
            out = {}
            for k in sorted(set(keys)):
                mask = np.array([x == k for x in keys])
                if not np.any(mask):
                    continue
                out[k] = {
                    "rows": int(mask.sum()), "fraction": float(mask.mean()),
                    "tail_fraction": float(tail[mask].mean()),
                    "mean_kl": float(kl[mask].mean()), "median_kl": float(np.median(kl[mask])),
                    "mean_delta_nll": float((nw[mask] - nq[mask]).mean()),
                    "top1_agreement": float(np.mean([ptb_rows[i]["top1"] for i in range(len(ptb_rows)) if mask[i]])),
                    "top5_set_equal": float(np.mean([ptb_rows[i]["top5_set"] for i in range(len(ptb_rows)) if mask[i]])),
                    "mean_logit_top5": float(np.mean([ptb_rows[i]["logit_top5"] for i in range(len(ptb_rows)) if mask[i]])),
                }
            return out
        by_surface = group_stats(classes)
        by_freq = group_stats(freq_class)
        log.line("PTB token surface classes: " + ", ".join(f"{k}:{v['mean_kl']:.4f}/top1 {v['top1_agreement']*100:.1f}%/n={v['rows']}" for k, v in by_surface.items()))
        log.line("PTB calibration-frequency classes: " + ", ".join(f"{k}:{v['mean_kl']:.4f}/top1 {v['top1_agreement']*100:.1f}%/n={v['rows']}" for k, v in by_freq.items()))
        # worst rows by KL
        order = np.argsort(kl)[::-1][:20]
        worst_rows = []
        for i in order:
            r = ptb_rows[int(i)]
            text = decode_token(toks[r["target_id"]], dec)
            worst_rows.append({
                "row": int(i), "window": r["window"], "pos": r["pos"], "target_id": r["target_id"],
                "token_ascii": ascii(text), "surface_class": classes[int(i)], "freq_class": freq_class[int(i)],
                "kl": r["kl"], "nll_q": r["nll_q"], "nll_w": r["nll_w"], "top1": r["top1"], "tail": bool(tail[int(i)]),
            })
        # 4) activation distribution shift per projection/layer
        shift_by_proj = {}
        top_channels = []
        for p in PROJS:
            ratios = []
            cosines = []
            for l in range(QN.LAYERS):
                hc = act_cal[(l, p)]
                hp = act_ptb[(l, p)]
                hv = act_valid[(l, p)]
                # normalize mean 1 to compare shape
                hcn = hc / hc.mean(); hpn = hp / hp.mean(); hvn = hv / hv.mean()
                ratio = hpn / np.maximum(hcn, 1e-12)
                cos = float(np.dot(hp, hc) / (np.linalg.norm(hp) * np.linalg.norm(hc) + 1e-30))
                cosv = float(np.dot(hv, hc) / (np.linalg.norm(hv) * np.linalg.norm(hc) + 1e-30))
                ratios.append(ratio); cosines.append(cos)
                idx_top = np.argsort(ratio)[::-1][:3]
                for ch in idx_top:
                    top_channels.append({
                        "layer": l, "projection": p, "channel": int(ch),
                        "ptb_over_cal_norm_ratio": float(ratio[ch]),
                        "ptb_raw_over_cal_raw": float(hp[ch] / max(hc[ch], 1e-12)),
                        "ptb_mean_sq": float(hp[ch]), "cal_mean_sq": float(hc[ch]),
                        "valid_over_cal_norm_ratio": float(hvn[ch] / max(hcn[ch], 1e-12)),
                        "awq_inv_scale": float(inv_scales[(l, p)][ch]),
                        "awq_alpha": float(next(m["alpha"] for m in manifest["awq_per_matrix"]
                                                if m["layer"] == l and m["projection"] == p)),
                    })
            r_all = np.concatenate(ratios)
            shift_by_proj[p] = {
                "norm_ratio_median": float(np.median(r_all)),
                "norm_ratio_p95": float(np.percentile(r_all, 95)),
                "norm_ratio_max": float(r_all.max()),
                "frac_channels_gt_2": float(np.mean(r_all > 2.0)),
                "frac_channels_gt_4": float(np.mean(r_all > 4.0)),
                "cosine_ptb_cal_mean": float(np.mean(cosines)),
                "cosine_ptb_cal_min": float(np.min(cosines)),
                "ptb_mean_sq_ratio_over_cal_all": float(np.mean([act_ptb[(l, p)].mean() / act_cal[(l, p)].mean() for l in range(QN.LAYERS)])),
            }
        top_channels = sorted(top_channels, key=lambda x: x["ptb_over_cal_norm_ratio"], reverse=True)[:30]
        # 5) PTB vs WikiText-2 validation layer/projection errors from v3 report
        val_rep = json.loads((ROOT / "docs/w4a16-v3-independent-validation-report.json").read_text(encoding="utf-8"))
        ptb_lw = val_rep["corpora"]["ptb-test"]["quality"]["layerwise"]
        wt_lw = val_rep["corpora"]["wikitext2-valid"]["quality"]["layerwise"]
        proj_cmp = {}
        for p in PROJS:
            pe = [e for e in ptb_lw["projection_error_per_layer"] if e["projection"] == p]
            pv = [e for e in wt_lw["projection_error_per_layer"] if e["projection"] == p]
            proj_cmp[p] = {
                "ptb_rms_rel_mean": float(np.mean([e["rms_rel"] for e in pe])),
                "wt_valid_rms_rel_mean": float(np.mean([e["rms_rel"] for e in pv])),
                "delta_pp": float((np.mean([e["rms_rel"] for e in pe]) - np.mean([e["rms_rel"] for e in pv])) * 100.0),
                "ptb_worst_layer": int(max(pe, key=lambda e: e["rms_rel"])["layer"]),
                "ptb_worst_layer_rms": float(max(pe, key=lambda e: e["rms_rel"])["rms_rel"]),
                "ptb_rms_by_layer": [float(e["rms_rel"]) for e in sorted(pe, key=lambda e: e["layer"])],
            }
        hidden_cmp = {
            "ptb_by_layer": [float(h["rms_rel"]) for h in ptb_lw["hidden_state_error"]],
            "wt_valid_by_layer": [float(h["rms_rel"]) for h in wt_lw["hidden_state_error"]],
            "ptb_l15": float(ptb_lw["hidden_final_rms_rel"]),
            "wt_valid_l15": float(wt_lw["hidden_final_rms_rel"]),
            "ptb_worst_layer": int(max(ptb_lw["hidden_state_error"], key=lambda h: h["rms_rel"])["layer"]),
        }
        # AWQ alpha selections summary by projection
        alpha_by_proj = {}
        for p in PROJS:
            vals = [m["alpha"] for m in manifest["awq_per_matrix"] if m["projection"] == p]
            alpha_by_proj[p] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                                "max": float(np.max(vals)), "hist": {str(a): vals.count(a) for a in sorted(set(vals))}}
        report = {
            "format": "bloodplugs.w4a16-v4-analysis-report",
            "schema_version": 1,
            "phase": "W4A16 v4 workstream A: PTB domain-shift diagnostic (frozen v3 control, diagnostic only)",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "candidate": manifest["candidate"],
            "ptb_corpus": ptb_meta, "calibration": cal_meta, "wikitext2_valid_corpus": valid_meta,
            "ptb_per_token_summary": {
                "rows": len(ptb_rows), "mean_kl": float(kl.mean()), "median_kl": float(np.median(kl)),
                "mean_delta_nll": float((nw - nq).mean()), "top1_agreement": float(np.mean([r["top1"] for r in ptb_rows])),
                "tail_threshold_q8_nll": tail_thr, "tail_rows": int(tail.sum()),
                "tail_kl_mean": float(kl[tail].mean()),
                "tail_top1_agreement": float(np.mean([ptb_rows[i]["top1"] for i in range(len(ptb_rows)) if tail[i]])),
            },
            "token_surface_classes": by_surface,
            "token_calibration_frequency_classes": by_freq,
            "worst_ptb_rows_by_kl": worst_rows,
            "activation_shift_by_projection": shift_by_proj,
            "top_ptb_over_cal_channels": top_channels,
            "ptb_vs_wikitext2_valid_projection_error": proj_cmp,
            "ptb_vs_wikitext2_valid_hidden_error": hidden_cmp,
            "awq_alpha_selections_by_projection": alpha_by_proj,
            "diagnostic_only": True,
        }
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote {REPORT}")
        log.line("activation shift by projection (normalized PTB/cal channel ratio median/p95/max, frac>2, cosine mean):")
        for p, s in shift_by_proj.items():
            log.line(f"  {p:4s}: med={s['norm_ratio_median']:.3f} p95={s['norm_ratio_p95']:.2f} max={s['norm_ratio_max']:.1f} "
                     f"frac>2={s['frac_channels_gt_2']*100:.1f}% cosine={s['cosine_ptb_cal_mean']:.4f}")
        log.line("PTB vs WT-valid projection error delta (pp): " + ", ".join(f"{p}:{s['delta_pp']:+.2f}" for p, s in proj_cmp.items()))
        log.line(f"done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
