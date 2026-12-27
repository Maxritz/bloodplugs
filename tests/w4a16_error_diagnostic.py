"""W4A16 post-v5 error-propagation diagnostic: single controlled GPU run.

Compares the Q8_0 reference and frozen v3 `combined-kl-g32` on D1
(TinyStoriesV2-GPT4-valid, 8 x 2048-token windows, held out from v5 fitting and
outside the v1-v5 data history) with instrumented forward capture at every
layer input/output, residual before/after adds and all five projection outputs.

Static parity checks compare instrumented vs uninstrumented logits for both
paths. D2 (Dolly 15k, sealed) is inspected only as a manifest hash/status and
never passed through a model.

Run: python tests\\w4a16_error_diagnostic.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import w4a16_error_capture as CAP
import w4a16_error_report as REP
import w4a16_quality_native as QN

V3_MANIFEST = ROOT / "docs" / "w4a16-v3-frozen-candidate.json"
D1_MANIFEST = ROOT / "data" / "error-propagation" / "d1-tinystories-v2-valid.manifest.json"
D1_INPUT = ROOT / "data" / "error-propagation" / "d1-tinystories-v2-valid.tokens.json"
D2_MANIFEST = ROOT / "data" / "error-propagation" / "d2-dolly-15k.manifest.json"
FREQ_SOURCE = ROOT / "data" / "wikitext-2-train" / "calibration.llama32.tokens.json"
REPORT = ROOT / "docs" / "w4a16-error-propagation-report.json"
CSV = ROOT / "docs" / "w4a16-error-propagation-results.csv"
LOG = ROOT / "docs" / "w4a16-error-propagation-run.log"
RAW_DIR = ROOT / "build" / "w4a16_error_run"
RAW_FIXTURE_BUDGET = 16 * 1024 * 1024
RAW_FIXTURE_TOKENS = 4
PARITY_TOKENS = 64


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git_head() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def gpu_mem_info():
    try:
        fn = getattr(H.hip, "hipMemGetInfo")
        fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_int
        free = ctypes.c_size_t(); total = ctypes.c_size_t()
        if fn(ctypes.byref(free), ctypes.byref(total)) == 0:
            return float(free.value), float(total.value)
    except Exception:
        pass
    return None, None


def gpu_env() -> dict:
    info = {"gpu_identity": "AMD Radeon RX 6700 XT (gfx1031)", "driver_version": "unknown",
            "runtime_versions": {}, "host_platform": platform.platform(), "python": sys.version.split()[0]}
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_VideoController | Where-Object {$_.Name -like '*Radeon*'} | Select-Object -First 1).DriverVersion"],
                           capture_output=True, text=True, timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            info["driver_version"] = r.stdout.strip()
    except Exception:
        pass
    try:
        r = subprocess.run([r"C:\Rocm10\bin\hipconfig.bat", "--version"], capture_output=True, text=True, timeout=20)
        out = (r.stdout + r.stderr).strip().splitlines()
        info["runtime_versions"]["hipconfig"] = out[-1].strip() if out else "unknown"
    except Exception:
        info["runtime_versions"]["hipconfig"] = "unknown"
    info["runtime_versions"]["rocm_root"] = r"C:\Rocm10"
    info["runtime_versions"]["evaluator_dll"] = "build/bloodplugs.dll"
    info["runtime_versions"]["evaluator_dll_sha256"] = sha256_file(ROOT / "build" / "bloodplugs.dll")
    info["runtime_versions"]["eval_ops_hsaco_sha256"] = sha256_file(ROOT / "build" / "w4a16_eval_ops_gfx1031.hsaco")
    return info


def load_frozen_layers(log: QN.Log) -> tuple[list[dict], dict]:
    manifest_path = V3_MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    comb = hashlib.sha256()
    layers = []
    for entry in sorted(manifest["artifact"]["layers"], key=lambda x: x["layer"]):
        p = ROOT / manifest["artifact"]["directory"] / entry["file"]
        if not p.exists():
            raise RuntimeError(f"missing frozen v3 layer file {p}")
        h = sha256_file(p)
        if h != entry["sha256"] or p.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"frozen v3 layer hash/size mismatch {p}")
        comb.update(h.encode())
        with p.open("rb") as f:
            layers.append(pickle.load(f)["pre_l"])
    digest = comb.hexdigest()
    if digest != manifest["artifact"]["combined_layer_digest_sha256"]:
        raise RuntimeError("frozen v3 combined digest mismatch")
    log.line(f"frozen v3 combined-kl-g32 verified: {len(layers)} layers, digest {digest[:16]}...")
    return layers, {
        "manifest": "docs/w4a16-v3-frozen-candidate.json",
        "manifest_sha256": sha256_file(manifest_path),
        "artifact_directory": manifest["artifact"]["directory"],
        "combined_layer_digest_sha256": digest,
        "layer_files": len(layers),
        "candidate": manifest["candidate"],
        "mode": manifest["frozen_parameters"]["mode"],
        "group_size": manifest["frozen_parameters"]["group_size"],
        "bit_width": manifest["frozen_parameters"]["bit_width"],
    }


def verify_manifest_and_load_ids(manifest_path: Path, input_path: Path | None) -> tuple[dict, list[int] | None]:
    if not manifest_path.exists():
        raise RuntimeError(f"missing manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if input_path is not None:
        if sha256_file(input_path) != manifest["input_file_sha256"]:
            raise RuntimeError(f"input file hash mismatch {input_path}")
        data = json.loads(input_path.read_text(encoding="utf-8"))
        ids = [int(x) for x in data["ids"]]
        if len(ids) != manifest["token_count"]:
            raise RuntimeError("token count mismatch")
        h = hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()
        if h != manifest["slice_token_ids_sha256"]:
            raise RuntimeError("slice token ids hash mismatch")
        return manifest, ids
    return manifest, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--parity-tokens", type=int, default=PARITY_TOKENS)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--parity-only", action="store_true",
                    help="integration smoke: run parity capture checks for Q8 and W4 only, then exit")
    args = ap.parse_args()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = QN.Log(log_path)
    t_wall0 = time.time()
    raw_dir = Path(args.raw_dir); raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        log.line("W4A16 post-v5 error-propagation diagnostic (Q8_0 reference vs frozen v3 combined-kl-g32)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        log.line(f"evaluator git commit {git_head()}")
        model_path = Path(args.model)
        model_sha = sha256_file(model_path)
        log.line(f"model={model_path} sha256={model_sha}")

        # ---- D1/D2 provenance + model manifest verification (D2 never evaluated) ----
        d1_meta, d1_ids = verify_manifest_and_load_ids(D1_MANIFEST, D1_INPUT)
        d2_meta, _ = verify_manifest_and_load_ids(D2_MANIFEST, None)
        if d1_meta.get("corpus_id") != "D1" or d1_meta["role"] != "diagnostic_corpus":
            raise RuntimeError("D1 manifest invalid")
        if not (d2_meta.get("corpus_id") == "D2" and d2_meta.get("sealed") is True and d2_meta.get("evaluated") is False):
            raise RuntimeError("D2 must be sealed and unevaluated")
        log.line(f"D1 verified: {d1_meta['dataset_name']} split={d1_meta['split']} tokens={d1_meta['token_count']} "
                 f"windows={d1_meta['windows']} input_sha256={d1_meta['input_file_sha256'][:16]}...")
        log.line(f"D2 sealed: {d2_meta['dataset_name']} manifest_sha256={sha256_file(D2_MANIFEST)[:16]}... evaluated=False (not run)")
        frozen_layers, v3_meta = load_frozen_layers(log)
        ctx = int(d1_meta["context"]); windows = int(d1_meta["windows"]); rows_per_window = ctx - 1
        if len(d1_ids) != windows * ctx:
            raise RuntimeError("D1 token/window mismatch")

        # frequency source is declared pre-existing fixed calibration data, independent of candidate outputs
        freq_obj = json.loads(FREQ_SOURCE.read_text(encoding="utf-8"))
        freq_ids = [int(x) for x in freq_obj["ids"]]
        freq_sha = sha256_file(FREQ_SOURCE)
        log.line(f"frequency source: {FREQ_SOURCE.relative_to(ROOT)} tokens={len(freq_ids)} sha256={freq_sha[:16]}...")
        env = gpu_env()
        free0, total_gpu = gpu_mem_info()
        proc = psutil.Process()

        # ---- model + frozen v3 candidate upload ----
        t_model0 = time.time()
        model = QN.NativeModel(args.model, log, max_t=ctx, load_default_w4=False)
        model.set_w4_precomputed(frozen_layers)
        model_init_s = time.time() - t_model0
        free_after, _ = gpu_mem_info()
        rss_after_model = proc.memory_info().rss / 1e6
        log.line(f"model init + frozen v3 upload {model_init_s:.1f}s; GPU free/total "
                 f"{None if free_after is None else round(free_after/1e6,1)}/{None if total_gpu is None else round(total_gpu/1e6,1)} MB")

        # ---- parity: instrumented vs uninstrumented logits, Q8 then W4 ----
        t_par0 = time.time()
        parity_ids = d1_ids[:min(args.parity_tokens, len(d1_ids))]
        parity_out = {"instrumented_vs_uninstrumented": {}, "capture_coverage": {}}
        for variant, cap_variant, logits_ptr in (("q8", "q8_ref", model.logits_q8), ("w4", "w4a16_v3", model.logits_w4)):
            model.forward(variant, parity_ids, logits_ptr)
            uninstr = QN.dread(logits_ptr, (len(parity_ids), QN.VOCAB), np.float32).copy()
            rec = CAP.CaptureRecorder(cap_variant, raw_budget_bytes=0, include_sha256=False)
            def parity_hook(layer, point, ptr, shape, dtype_name, _rec=rec):
                rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
                arr = QN.dread(ptr, shape, np.float16 if dtype_name == "float16" else np.float32)
                _rec.record(0, layer, point, arr)
            model.forward(variant, parity_ids, logits_ptr, capture_hook=parity_hook)
            instr = QN.dread(logits_ptr, (len(parity_ids), QN.VOCAB), np.float32).copy()
            pr = CAP.parity_result(uninstr, instr)
            parity_out["instrumented_vs_uninstrumented"][cap_variant] = pr
            cov = rec.coverage([0])
            parity_out["capture_coverage"][cap_variant] = cov
            log.line(f"parity {cap_variant}: shape={pr['shape']} max_abs_diff={pr['max_abs_diff']:.8g} "
                     f"bit_exact={pr['bit_exact']} passed={pr['passed']} coverage={cov['recorded_records']}/{cov['expected_records']} "
                     f"missing={cov['missing_count']}")
            if not pr["passed"]:
                raise RuntimeError(f"instrumentation parity failed for {cap_variant}: {pr}")
            if cov["missing_count"] != 0 or cov["duplicate_count"] != 0:
                raise RuntimeError(f"parity capture coverage incomplete for {cap_variant}: {cov}")
            del uninstr, instr
        parity_s = time.time() - t_par0
        if args.parity_only:
            log.line(f"parity-only smoke complete in {parity_s:.1f}s; capture coverage verified; exiting before D1 diagnostic")
            return 0

        # ---- D1 diagnostic capture: Q8 reference then frozen W4, same inputs ----
        t_diag0 = time.time()
        ref_rec = CAP.CaptureRecorder("q8_ref", raw_budget_bytes=RAW_FIXTURE_BUDGET, raw_window=0,
                                      raw_token_limit=RAW_FIXTURE_TOKENS, raw_layers=None, include_sha256=True)
        w4_rec = CAP.CaptureRecorder("w4a16_v3", raw_budget_bytes=RAW_FIXTURE_BUDGET, raw_window=0,
                                     raw_token_limit=RAW_FIXTURE_TOKENS, raw_layers=None, include_sha256=True)
        point_rows: list[dict] = []
        token_rows: list[dict] = []
        per_window_timing = []
        per_window_log = []
        input_alignment = []
        for wi in range(windows):
            w_ids = [int(x) for x in d1_ids[wi * ctx:(wi + 1) * ctx]]
            tw0 = time.time()
            ref_store: dict[tuple[int, str], np.ndarray] = {}
            def ref_hook(layer, point, ptr, shape, dtype_name, _wi=wi):
                rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
                arr = QN.dread(ptr, shape, np.float16 if dtype_name == "float16" else np.float32)
                ref_rec.record(_wi, layer, point, arr)
                ref_store[(layer, point)] = arr
            t_q8 = time.time()
            model.forward("q8", w_ids, model.logits_q8, capture_hook=ref_hook)
            t_q8 = time.time() - t_q8
            # Input alignment: identical token IDs/window/teacher-forced context used for both paths.
            input_hash = hashlib.sha256(np.asarray(w_ids, dtype=np.int32).tobytes()).hexdigest()
            input_alignment.append({"window": wi, "token_ids_sha256": input_hash, "tokens": len(w_ids),
                                    "rows": rows_per_window, "same_ids_for_q8_and_w4": True})
            def w4_hook(layer, point, ptr, shape, dtype_name, _wi=wi):
                rc = int(QN.lib.bloodplugs_sync()); assert rc == 0
                arr = QN.dread(ptr, shape, np.float16 if dtype_name == "float16" else np.float32)
                rec = w4_rec.record(_wi, layer, point, arr)
                key = (layer, point)
                if key not in ref_store:
                    raise CAP.CaptureError(f"missing Q8 reference capture for window {_wi} layer {layer} {point}")
                ref_arr = ref_store[key]
                if tuple(arr.shape) != tuple(ref_arr.shape):
                    raise CAP.CaptureError(f"misaligned capture shape at window {_wi} layer {layer} {point}")
                m = CAP.tensor_error_metrics(ref_arr, arr)
                ref_meta = ref_rec.records[(_wi, layer, point)]
                point_rows.append({
                    "window": _wi, "layer": layer, "point": point,
                    "projection": CAP.PROJECTION_POINT_TO_PROJECTION.get(point),
                    "tokens": int(arr.shape[0]), "width": int(arr.shape[1]), "numel": int(arr.size),
                    **m, "reference_sha256": ref_meta["sha256"], "candidate_sha256": rec["sha256"],
                })
            t_w4 = time.time()
            model.forward("w4", w_ids, model.logits_w4, capture_hook=w4_hook)
            t_w4 = time.time() - t_w4
            # Check per-window completeness of Q8/W4 capture before consuming logits.
            sub_ref = {(wi, l, p): ref_rec.records[(wi, l, p)] for l in range(CAP.LAYERS) for p in CAP.CAPTURE_POINTS}
            sub_w4 = {(wi, l, p): w4_rec.records[(wi, l, p)] for l in range(CAP.LAYERS) for p in CAP.CAPTURE_POINTS}
            CAP.validate_capture_pair(sub_ref, sub_w4, [wi], expected_layers=range(CAP.LAYERS),
                                      expected_points=CAP.CAPTURE_POINTS, expected_tokens=ctx)
            st = model.stats(w_ids, model.logits_q8, model.logits_w4)
            nq, nw, kl = st["nll_q"], st["nll_w"], st["kl"]
            tq, tw = st["top_q"], st["top_w"]
            for row in range(rows_per_window):
                token_rows.append({
                    "window": wi, "position": row, "target_id": int(w_ids[row + 1]),
                    "kl_q8_ref_w4": float(kl[row]), "temperature": REP.TEMPERATURE,
                    "nll_q8_ref": float(nq[row]), "nll_w4": float(nw[row]),
                    "top1_agree": int(int(tq[row, 0]) == int(tw[row, 0])),
                    "q8_top1_id": int(tq[row, 0]), "w4_top1_id": int(tw[row, 0]),
                })
            wsec = time.time() - tw0
            per_window_timing.append({"window": wi, "q8_forward_capture_seconds": t_q8,
                                      "w4_forward_capture_seconds": t_w4, "total_seconds": wsec})
            per_window_log.append({"window": wi, "input_ids_sha256": input_hash,
                                   "kl_mean": float(kl.mean()), "top1_agreement": float(np.mean(tq[:, 0] == tw[:, 0])),
                                   "nll_q8": float(nq.mean()), "nll_w4": float(nw.mean())})
            log.line(f"window {wi+1}/{windows}: KL(Q8||W4)={kl.mean():.5f} top1={float(np.mean(tq[:,0]==tw[:,0]))*100:.2f}% "
                     f"nll_q8={nq.mean():.4f} nll_w4={nw.mean():.4f} q8={t_q8:.1f}s w4={t_w4:.1f}s total={wsec:.1f}s")
            del ref_store
        diag_s = time.time() - t_diag0
        gpu_work_s = parity_s + diag_s

        # ---- capture completeness/manifest + bounded raw fixtures ----
        expected_windows = list(range(windows))
        CAP.validate_capture_pair(ref_rec.records, w4_rec.records, expected_windows,
                                  expected_layers=range(CAP.LAYERS), expected_points=CAP.CAPTURE_POINTS,
                                  expected_tokens=ctx)
        cov_ref = ref_rec.coverage(expected_windows)
        cov_w4 = w4_rec.coverage(expected_windows)
        for cov in (cov_ref, cov_w4):
            if cov["missing_count"] or cov["duplicate_count"] or cov["extra_count"]:
                raise CAP.CaptureError(f"capture coverage failure: {cov}")
        raw_ref = ref_rec.save_raw_fixture(raw_dir / "raw_fixture_q8_ref.npz", slice_tokens=RAW_FIXTURE_TOKENS)
        raw_w4 = w4_rec.save_raw_fixture(raw_dir / "raw_fixture_w4a16_v3.npz", slice_tokens=RAW_FIXTURE_TOKENS)
        raw_ref["path"] = str(Path(raw_ref["path"]).relative_to(ROOT)).replace("\\", "/")
        raw_w4["path"] = str(Path(raw_w4["path"]).relative_to(ROOT)).replace("\\", "/")
        log.line(f"capture complete: ref={cov_ref['recorded_records']}/{cov_ref['expected_records']} "
                 f"w4={cov_w4['recorded_records']}/{cov_w4['expected_records']} missing=0 duplicates=0")
        log.line(f"bounded raw fixtures: q8={raw_ref['byte_size']}B w4={raw_w4['byte_size']}B tokens={RAW_FIXTURE_TOKENS}")

        # ---- aggregation, frequency buckets, CSV, report ----
        layer_metrics, projection_metrics = REP.build_layer_and_projection_metrics(point_rows, windows=windows, layers=CAP.LAYERS)
        final_logits = REP.final_logit_summary(token_rows, windows=windows, rows_per_window=rows_per_window)
        freq_report = REP.build_frequency_report(
            token_rows, freq_ids, str(FREQ_SOURCE.relative_to(ROOT)).replace("\\", "/"), freq_sha,
            source_description="declared fixed token-frequency source independent of candidate outputs: first 16,384 tokens of the WikiText-2 train split (v1-v5 calibration slice, already committed before this diagnostic); frequency buckets unseen=0, rare=1-4, mid=5-49, common>=50")
        csv_info = REP.write_results_csv(Path(args.csv), point_rows, token_rows)
        csv_info["path"] = str(Path(args.csv).relative_to(ROOT)).replace("\\", "/")
        final_logits["per_token_records_ref"] = {"path": csv_info["path"], "record_type": "token_logit",
                                                 "rows": csv_info["token_logit_rows"], "sha256": csv_info["sha256"]}

        mi = proc.memory_info()
        rss_peak_mb = getattr(mi, "peak_wset", mi.rss) / 1e6
        free_end, _ = gpu_mem_info()
        mem = {
            "gpu_total_mb": None if total_gpu is None else total_gpu / 1e6,
            "gpu_free_before_init_mb": None if free0 is None else free0 / 1e6,
            "gpu_free_after_model_and_frozen_upload_mb": None if free_after is None else free_after / 1e6,
            "gpu_free_after_diagnostic_mb": None if free_end is None else free_end / 1e6,
            "gpu_used_after_model_and_upload_mb": None if (free0 is None or free_after is None) else (free0 - free_after) / 1e6,
            "system_rss_after_model_mb": rss_after_model,
            "system_peak_working_set_mb": rss_peak_mb,
            "note": "GPU free-memory delta via hipMemGetInfo; system peak working set via psutil. Raw full-tensor capture is streamed into host comparison per window; bounded raw fixture is retained separately.",
        }
        env.update({
            "gpu_time_s": float(gpu_work_s),
            "wall_time_s": float(time.time() - t_wall0),
            "model_init_and_frozen_upload_s": float(model_init_s),
            "parity_s": float(parity_s),
            "diagnostic_capture_s": float(diag_s),
            "per_window_timing": per_window_timing,
            "memory_use": mem,
            "gpu_time_definition": "measured elapsed seconds of GPU-dependent diagnostic work (parity forward/capture passes + D1 Q8/W4 forward/capture passes + per-window logit stats, excluding model load/frozen upload/hash checks/reporting)",
        })
        d1_public = {
            "role": "diagnostic_corpus",
            "status": d1_meta["status"],
            "blind_confirmation": False,
            "manifest_path": str(D1_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "manifest_sha256": sha256_file(D1_MANIFEST),
            "input_file": d1_meta["input_file"],
            "input_file_sha256": d1_meta["input_file_sha256"],
            "slice_token_ids_sha256": d1_meta["slice_token_ids_sha256"],
            "dataset_name": d1_meta["dataset_name"], "version": d1_meta["version"],
            "source": d1_meta["source"], "split": d1_meta["split"], "url": d1_meta["url"],
            "license": d1_meta["license"], "raw_text_sha256": d1_meta["raw_text_sha256"],
            "raw_text_size": d1_meta["raw_text_size"], "derivation": d1_meta["derivation"],
            "sample_selection": d1_meta["sample_selection"], "tokenizer": d1_meta["tokenizer"],
            "token_count": d1_meta["token_count"], "context": d1_meta["context"],
            "windows": d1_meta["windows"], "window_scheme": d1_meta["window_scheme"],
            "sequence_construction": d1_meta["window_scheme"] + "; identical window token IDs and teacher-forced contexts for Q8 and W4A16",
            "predicted_tokens": d1_meta["predicted_tokens"], "bos_added": d1_meta["bos_added"],
            "prior_use_check": d1_meta["prior_use_check"], "inspection_note": d1_meta["inspection_note"],
        }
        d2_public = {
            "role": "sealed_confirmation_corpus",
            "status": d2_meta["status"],
            "sealed": True, "evaluated": False,
            "manifest_path": str(D2_MANIFEST.relative_to(ROOT)).replace("\\", "/"),
            "manifest_sha256": sha256_file(D2_MANIFEST),
            "input_file_sha256": d2_meta["input_file_sha256"],
            "slice_token_ids_sha256": d2_meta["slice_token_ids_sha256"],
            "dataset_name": d2_meta["dataset_name"], "source": d2_meta["source"], "split": d2_meta["split"],
            "license": d2_meta["license"], "token_count": d2_meta["token_count"],
            "windows": d2_meta["windows"], "context": d2_meta["context"],
            "window_scheme": d2_meta["window_scheme"],
            "note": "D2 tokenised input is sealed and was not passed through Q8 or W4A16; only manifest hash/status was read. It must only be opened after a future candidate and evaluation protocol are frozen.",
            "results_available": False,
        }
        report = {
            "format": REP.REPORT_FORMAT,
            "schema_version": REP.SCHEMA_VERSION,
            "schema_file": "docs/w4a16-error-propagation.schema.json",
            "phase": "W4A16 post-v5 error-propagation diagnostic (Q8_0 reference vs frozen v3 combined-kl-g32)",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run_status": {
                "diagnostic_complete": True,
                "d1_outside_v1_v5_history": True,
                "d2_sealed_unevaluated": True,
                "input_alignment_verified": all(x["same_ids_for_q8_and_w4"] for x in input_alignment),
                "parity_passed_both_paths": all(v["passed"] for v in parity_out["instrumented_vs_uninstrumented"].values()),
                "missing_records": 0,
                "missing_record_ids": [],
                "deviations_from_plan": [
                    "Full raw tensors are captured, hashed and reduced to per-window/per-layer metrics while streaming; only a bounded raw fixture (first 4 tokens of window 0, all layers/points, window 0) is persisted under build/w4a16_error_run/ to keep dumps bounded, while every capture record retains metadata + SHA-256 in capture_manifest.",
                    "Token-frequency source is the fixed pre-existing WikiText-2 train 16,384-token calibration slice (committed before this diagnostic, independent of candidate outputs); no new external frequency table was introduced.",
                    "GPU time is recorded as measured elapsed seconds of GPU-dependent diagnostic work (parity + D1 capture passes + per-window logit stats), excluding model load/upload; total wall time is recorded separately.",
                ],
                "target_gpu_minutes": 30,
                "actual_gpu_seconds": float(gpu_work_s),
                "actual_wall_seconds": float(time.time() - t_wall0),
            },
            "models": {
                "reference": {
                    "role": "reference", "name": "Llama 3.2 1B Instruct Q8_0",
                    "path": str(model_path), "sha256": model_sha, "weight_quant": "Q8_0",
                    "evaluator_path": "tests/w4a16_quality_native.py NativeModel Q8 reference (GGUF Q8_0 dequantised FP16 weights via dev_gemm_f16)",
                },
                "candidate": {
                    "role": "candidate", "name": "frozen v3 combined-kl-g32",
                    "candidate": v3_meta["candidate"], "manifest": v3_meta["manifest"],
                    "manifest_sha256": v3_meta["manifest_sha256"],
                    "artifact_directory": v3_meta["artifact_directory"],
                    "combined_layer_digest_sha256": v3_meta["combined_layer_digest_sha256"],
                    "layer_files": v3_meta["layer_files"], "mode": v3_meta["mode"],
                    "group_size": v3_meta["group_size"], "bit_width": v3_meta["bit_width"],
                    "evaluator_path": "tests/w4a16_quality_native.py NativeModel W4 path (frozen layer pickles uploaded via set_w4_precomputed; existing W4A16 device API + evaluator AWQ activation scale path)",
                },
            },
            "datasets": {"D1": d1_public, "D2": d2_public},
            "evaluator": {
                "config": {
                    "context": ctx, "windows": windows, "tokens_per_window": ctx,
                    "predicted_tokens": windows * rows_per_window,
                    "layers": list(range(CAP.LAYERS)),
                    "capture_points": list(CAP.CAPTURE_POINTS),
                    "hidden_points": list(CAP.HIDDEN_POINTS),
                    "projection_points": {k: v for k, v in CAP.PROJECTION_POINT_TO_PROJECTION.items()},
                    "variants": list(CAP.VARIANTS),
                    "q8_path": "Q8_0 dequantised FP16 projections + eval ops",
                    "w4a16_path": "frozen v3 combined-kl-g32 mode 0 G=32 with existing W4A16 device API and evaluator AWQ activation scaling",
                    "capture_enabled_only_when_hook_passed": True,
                },
                "metric_definitions": REP.METRIC_DEFINITIONS,
                "kl_direction": REP.KL_DIRECTION,
                "temperature": REP.TEMPERATURE,
                "rms_rel_eps": REP.RMS_REL_EPS,
                "token_mask": "teacher-forced prediction rows 0..2046 of each 2048-token window; row r predicts token ids[r+1]; 8 x 2047 = 16,376 scored rows; row -1 not scored",
                "input_alignment": input_alignment,
            },
            "parity": parity_out,
            "capture_manifest": {
                "schema_version": CAP.CAPTURE_SCHEMA_VERSION,
                "variants": {"q8_ref": cov_ref, "w4a16_v3": cov_w4},
                "raw_fixture": {"q8_ref": raw_ref, "w4a16_v3": raw_w4,
                                "note": "bounded raw fixture only; all full-tensor capture records are recorded with shape/dtype/layer/window/point/capture_id and SHA-256 in this manifest and are referenced by the per-window CSV rows"},
                "records": {"q8_ref": [ref_rec.records[k] for k in sorted(ref_rec.records)],
                            "w4a16_v3": [w4_rec.records[k] for k in sorted(w4_rec.records)]},
            },
            "layer_metrics": layer_metrics,
            "projection_metrics": projection_metrics,
            "final_logits": final_logits,
            "per_window_summary": per_window_log,
            "token_frequency": freq_report,
            "gpu_environment": env,
            "results_csv": csv_info,
            "observations": [],
            "interpretations": [],
            "unresolved_questions": [],
            "conclusion": {
                "decision_outcome": "pending_analysis",
                "rationale": "pending post-run analysis",
                "d2_status": "sealed_unevaluated",
                "production_unchanged": True,
            },
            "production_unchanged": {"kernels": True, "blobs": True, "selector": True, "format": True,
                                     "planner_defaults": True, "quantisation_parameters": True},
            "provenance": {
                "script": "tests/w4a16_error_diagnostic.py",
                "evaluator": "tests/w4a16_quality_native.py + tests/w4a16_error_capture.py + tests/w4a16_error_report.py",
                "evaluator_commit": git_head(),
                "git_commit": git_head(),
                "dataset_prep_script": "tests/w4a16_error_corpora.py",
                "tokenizer": d1_meta["tokenizer"],
                "gpu": "AMD Radeon RX 6700 XT (gfx1031)",
                "toolchain": "ROCm 10 / hipconfig 7.18.26491-24f2d5fc1e, AMD clang; bloodplugs.dll; kernels/w4a16_eval_ops.hip",
            },
        }
        # Raw staging report: post-run analysis (observations/interpretations/conclusion) is
        # injected before writing the final schema-validated docs report.
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote raw report {args.report}, CSV {args.csv}, total wall {time.time()-t_wall0:.1f}s, GPU work {gpu_work_s:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
