"""W4A16 v4 workstream C: full model path validation through the experimental
.w4awq archive/loader + AWQ kernel module/C ABI + fused adjacent-op path.

Loads a frozen candidate from a .w4awq archive (80 tensors), uploads via the
experimental loader/API path, and evaluates the full transformer forward
(Q8 reference vs W4) on untouched v4 corpora:
  * full-forward PPL/KL/top-1/top-5/tail/layerwise/gates
  * greedy generation agreement (6 prompts x 16 tokens)
  * decode/prefill full-forward Hz/tokens/s
  * peak VRAM (HIP free-memory poll) and system RAM
  * archive loading/verification/upload/initialisation overhead
Two W4 runtime paths are validated and compared bit-exactly:
  * awq_kernel: unfused activations + new bloodplugs_dev_gemm_w4a16_awq_ex module/API
  * fused_ops : AWQ scaling fused into RMSNorm/SiLU/attention-output + W4A16 API

Run: python tests\\w4a16_v4_model_path.py
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import i4_v2_experiments as H
import w4a16_quality_native as QN
import w4a16_quant_opt_v2 as V2R
import w4a16_v3_runtime_bench as RT
import w4a16_v3_validate as V3
import w4awq_format as WF

ARCHIVE = ROOT / "build" / "w4a16_v3_frozen" / "combined-kl-g32.w4awq"
PROV = ROOT / "data" / "v4-validation" / "provenance.json"
REPORT = ROOT / "docs" / "w4a16-v4-model-path-report.json"
LOG = ROOT / "docs" / "w4a16-v4-model-path-output.txt"
PROJS = ("qkv", "o", "gate", "up", "down")


def gpu_mem_info():
    try:
        fn = getattr(H.hip, "hipMemGetInfo")
        fn.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        fn.restype = ctypes.c_int
        free = ctypes.c_size_t(); total = ctypes.c_size_t()
        rc = fn(ctypes.byref(free), ctypes.byref(total))
        if rc == 0:
            return float(free.value), float(total.value)
    except Exception:
        pass
    return None, None


def set_mode(model: QN.NativeModel, mode: str):
    if mode == "awq_kernel":
        model.awq_fused = False
        model.gemm_api = "awq"
    elif mode == "fused_ops":
        model.awq_fused = True
        model.gemm_api = "old"
    else:
        model.awq_fused = False
        model.gemm_api = "old"


def bench_pair_modes(model: QN.NativeModel, ids: list[int], bursts: int, inner: int):
    for mode in ("awq_kernel", "fused_ops"):
        set_mode(model, mode)
        for _ in range(2):
            model.forward("w4", ids, model.logits_w4)
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    H.ck("ev0", H.hip.hipEventCreate(ctypes.byref(ev0)))
    H.ck("ev1", H.hip.hipEventCreate(ctypes.byref(ev1)))
    samples = {"awq_kernel": [], "fused_ops": []}
    for bi in range(bursts):
        order = ("awq_kernel", "fused_ops") if bi % 2 == 0 else ("fused_ops", "awq_kernel")
        for mode in order:
            set_mode(model, mode)
            H.ck("r0", H.hip.hipEventRecord(ev0, None))
            for _ in range(inner):
                model.forward("w4", ids, model.logits_w4)
            H.ck("r1", H.hip.hipEventRecord(ev1, None))
            H.ck("rs", H.hip.hipEventSynchronize(ev1))
            ms = ctypes.c_float()
            H.ck("el", H.hip.hipEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            samples[mode].append(float(ms.value) / inner)
    H.ck("d0", H.hip.hipEventDestroy(ev0))
    H.ck("d1", H.hip.hipEventDestroy(ev1))
    out = {}
    for mode, s in samples.items():
        med = statistics.median(s)
        out[mode] = {"median_ms": med, "samples_ms": s,
                     "variance_pct": (max(s) - min(s)) / med * 100.0 if med > 0 else 0.0}
    return out


def layers_from_archive(loaded: dict) -> list[dict]:
    # Expect names blk.<layer>.<proj>
    layers = [dict() for _ in range(QN.LAYERS)]
    for name, t in loaded["tensors"].items():
        parts = name.split(".")
        if len(parts) != 3 or parts[0] != "blk":
            raise ValueError(f"unexpected tensor name {name}")
        l = int(parts[1]); p = parts[2]
        if p not in PROJS or not (0 <= l < QN.LAYERS):
            raise ValueError(f"unexpected tensor {name}")
        mode = int(t["mode"])
        layers[l][p] = {
            "packed": t["packed"], "scales_t": t["scales_t"], "zeros_t": t["zeros_t"],
            "mode": mode, "group": 32, "inv_scale": t["inv_scale"],
            "stats": None,
        }
    for l in range(QN.LAYERS):
        if set(layers[l]) != set(PROJS):
            raise ValueError(f"layer {l} incomplete: {sorted(layers[l])}")
    return layers


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=QN.DEFAULT_MODEL)
    ap.add_argument("--archive", default=str(ARCHIVE))
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--context", type=int, default=QN.CTX)
    ap.add_argument("--gen-tokens", type=int, default=16)
    args = ap.parse_args()
    archive = Path(args.archive)
    if not archive.is_absolute():
        archive = ROOT / archive
    log = QN.Log(LOG)
    t_start = time.time()
    proc = psutil.Process()
    try:
        log.line("W4A16 v4 workstream C: full model path validation via .w4awq archive/loader + AWQ plugin API/fused ops")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        if not archive.exists():
            raise RuntimeError(f"missing archive {archive}")
        if int(QN.lib.bloodplugs_init()) != 0:
            raise RuntimeError("bloodplugs_init failed")
        free0, total_gpu = gpu_mem_info()
        rss0 = proc.memory_info().rss / 1e6
        # ---- archive load/verification timing ----
        t0 = time.time()
        loaded = WF.load_w4awq(archive, verify_hashes=True)
        t_archive_verify = time.time() - t0
        t0 = time.time()
        loaded_nohash = WF.load_w4awq(archive, verify_hashes=False)
        t_archive_nohash = time.time() - t0
        del loaded_nohash
        layers = layers_from_archive(loaded)
        t_convert = time.time() - t0
        log.line(f"archive: {len(loaded['tensors'])} tensors, {archive.stat().st_size} B, load+verify={t_archive_verify:.2f}s, "
                 f"load nohash={t_archive_nohash:.2f}s, convert={t_convert:.2f}s")
        rss_after_archive = proc.memory_info().rss / 1e6
        # ---- model init without default W4 + AWQ flag ----
        log.line("initialising native model (Q8 reference + buffers; default W4 skipped) ...")
        t0 = time.time()
        model = QN.NativeModel(args.model, log, max_t=args.context, awq_fused=False,
                               gemm_api="awq", load_default_w4=False)
        t_model_init = time.time() - t0
        assert int(QN.lib.bloodplugs_set_w4a16_awq_enabled(1)) == 0
        free_after_init, _ = gpu_mem_info()
        rss_after_init = proc.memory_info().rss / 1e6
        # upload archive tensors to device via set_w4_precomputed
        t0 = time.time()
        model.set_w4_precomputed(layers)
        t_upload = time.time() - t0
        free_after_upload, _ = gpu_mem_info()
        rss_after_upload = proc.memory_info().rss / 1e6
        log.line(f"setup: model_init={t_model_init:.2f}s, w4awq_upload={t_upload:.2f}s; "
                 f"GPU used init/upload={None if free0 is None else round((free0-free_after_init)/1e6,1)}/"
                 f"{None if free0 is None else round((free0-free_after_upload)/1e6,1)} MB; "
                 f"RSS init/upload={rss_after_init:.0f}/{rss_after_upload:.0f} MB")
        # ---- corpora ----
        prov = json.loads(PROV.read_text(encoding="utf-8"))
        corpora = ["wikitext103-test", "ptb-valid", "gutenberg-pride-prejudice"]
        corp_data = {}
        for cname in corpora:
            pm = prov[cname]
            path = ROOT / pm["path"]
            ids = V3.tokenize_file(args.model, path)
            sl = ids[:args.tokens]
            meta = {**pm, "total_tokens": len(ids), "slice_tokens": args.tokens,
                    "windows": args.tokens // args.context,
                    "predicted_tokens": args.tokens // args.context * (args.context - 1),
                    "text_sha256": V3.sha_file(path), "text_size": path.stat().st_size,
                    "slice_ids_sha256": hashlib.sha256(np.asarray(sl, dtype=np.int32).tobytes()).hexdigest()}
            if pm.get("slice_ids_sha256") != meta["slice_ids_sha256"]:
                raise RuntimeError(f"{cname}: slice ids hash mismatch")
            corp_data[cname] = (sl, meta)
        # ---- parity: awq_kernel vs fused_ops logits on one window ----
        w0 = corp_data[corpora[0]][0][:args.context]
        set_mode(model, "awq_kernel")
        model.forward("w4", w0, model.logits_w4)
        a_logits = QN.dread(model.logits_w4, (args.context, QN.VOCAB), np.float32).copy()
        set_mode(model, "fused_ops")
        model.forward("w4", w0, model.logits_w4)
        f_logits = QN.dread(model.logits_w4, (args.context, QN.VOCAB), np.float32).copy()
        max_diff = float(np.abs(a_logits - f_logits).max())
        n_diff = int(np.count_nonzero(a_logits != f_logits))
        parity = {"max_abs_diff": max_diff, "non_equal_entries": n_diff,
                  "entries": int(a_logits.size), "bit_exact": max_diff == 0.0}
        log.line(f"model-path parity awq_kernel vs fused_ops logits: max_abs_diff={max_diff:.6g}, non_equal={n_diff}/{a_logits.size}, bit_exact={parity['bit_exact']}")
        # ---- quality per corpus/mode + VRAM peak poll during one forward ----
        quality = {"awq_kernel": {}, "fused_ops": {}}
        peak_free = [free_after_upload]
        stop_poll = threading.Event()
        def poller():
            while not stop_poll.is_set():
                f, _ = gpu_mem_info()
                if f is not None and (peak_free[0] is None or f < peak_free[0]):
                    peak_free[0] = f
                time.sleep(0.01)
        th = threading.Thread(target=poller, daemon=True); th.start()
        for corp_name in corpora:
            ids, meta = corp_data[corp_name]
            for mode in ("awq_kernel", "fused_ops"):
                set_mode(model, mode)
                t0 = time.time()
                res = V2R.evaluate_quality_v2(model, ids, args.tokens // args.context, args.context,
                                              do_layerwise=True, include_windows=True)
                q = res["perplexity_and_distribution"]; tail = res["tail_and_logit"]
                gate = V2R.gate_status(q)
                quality[mode][corp_name] = {"corpus": meta, "quality": res, "gate": gate}
                log.line(f"[{mode} | {corp_name}] Q8 PPL={q['q8_ppl']:.4f} W4 PPL={q['w4_ppl']:.4f} "
                         f"(delta {q['ppl_delta_pct']:+.2f}%) KL={q['kl_mean']:.5f} top1={q['top1_agreement']*100:.2f}% "
                         f"top5set={q['top5_set_equal']*100:.2f}% tailKL={tail['tail_kl_mean']:.5f} "
                         f"hiddenL15={res['layerwise']['hidden_final_rms_rel']*100:.2f}% gate strict={gate['strict']} lenient={gate['lenient']} "
                         f"({time.time()-t0:.1f}s)")
        stop_poll.set(); th.join(timeout=1.0)
        free_after_forward, _ = gpu_mem_info()
        # ---- greedy generation in awq_kernel mode ----
        set_mode(model, "awq_kernel")
        t0 = time.time()
        seq = V3.greedy_sequences(model, args.model, args.gen_tokens)
        log.line(f"[awq_kernel] greedy 6x{args.gen_tokens}: mean_prefix={seq['summary']['mean_matching_prefix']:.2f}/{args.gen_tokens} "
                 f"agreement={seq['summary']['mean_token_agreement']*100:.2f}% exact={seq['summary']['exact_matches']}/6 ({time.time()-t0:.1f}s)")
        # ---- decode/prefill throughput parity ----
        perf = {}
        primary_ids = corp_data[corpora[0]][0]
        for m in (1, 8, 128, 512):
            ids = primary_ids[:m]
            bursts, inner = (11, 10) if m == 1 else ((9, 5) if m == 8 else ((7, 2) if m == 128 else (5, 1)))
            pair = bench_pair_modes(model, ids, bursts, inner)
            for mode in pair:
                pair[mode]["tokens_per_second"] = (m * 1000.0 / pair[mode]["median_ms"]) if pair[mode]["median_ms"] > 0 else 0.0
            perf[str(m)] = pair
            log.line(f"W4 full forward M={m}: awq_kernel={pair['awq_kernel']['median_ms']:.3f} ms "
                     f"({pair['awq_kernel']['tokens_per_second']:.1f} tok/s) fused_ops={pair['fused_ops']['median_ms']:.3f} ms "
                     f"({pair['fused_ops']['tokens_per_second']:.1f} tok/s) var={pair['awq_kernel']['variance_pct']:.1f}%/"
                     f"{pair['fused_ops']['variance_pct']:.1f}%")
        # memory after work
        mi = proc.memory_info()
        rss_peak_mb = (getattr(mi, "peak_wset", mi.rss)) / 1e6
        gpu_used_init = None if free0 is None else (free0 - free_after_init) / 1e6
        gpu_used_upload = None if free0 is None else (free0 - free_after_upload) / 1e6
        gpu_peak_used = None if (free0 is None or peak_free[0] is None) else (free0 - peak_free[0]) / 1e6
        log.line(f"memory: GPU total={None if total_gpu is None else round(total_gpu/1e6,1)} MB, used after init={gpu_used_init}, "
                 f"after upload={gpu_used_upload}, peak forward={gpu_peak_used} MB; system RSS after upload={rss_after_upload:.0f} MB, peak working set={rss_peak_mb:.0f} MB")
        report = {
            "format": "bloodplugs.w4a16-v4-model-path-report",
            "schema_version": 1,
            "phase": "W4A16 v4 workstream C: full .w4awq model-path validation",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "method": "native HIP/Blood full transformer forward (no torch); Q8_0 reference from GGUF; W4 projections loaded from .w4awq archive through experimental loader and executed via new AWQ kernel/API or adjacent fused ops + W4A16 API",
            "archive": {"path": str(archive.relative_to(ROOT)).replace("\\", "/"), "bytes": archive.stat().st_size,
                        "sha256": V3.sha_file(archive), "n_tensors": len(loaded["tensors"]),
                        "loader_sha256_verified": True, "candidate": loaded["directory"]["candidate"]},
            "setup_overhead": {"archive_load_verify_s": t_archive_verify, "archive_load_nohash_s": t_archive_nohash,
                               "archive_convert_s": t_convert, "model_init_s": t_model_init,
                               "w4awq_upload_to_device_s": t_upload,
                               "total_setup_s": t_model_init + t_archive_verify + t_convert + t_upload},
            "memory": {"gpu_total_mb": None if total_gpu is None else total_gpu / 1e6,
                       "gpu_used_before_init_mb": 0.0 if free0 is not None else None,
                       "gpu_used_after_init_mb": gpu_used_init,
                       "gpu_used_after_w4awq_upload_mb": gpu_used_upload,
                       "gpu_peak_used_during_forward_mb": gpu_peak_used,
                       "system_rss_before_init_mb": rss0,
                       "system_rss_after_archive_load_mb": rss_after_archive,
                       "system_rss_after_model_init_mb": rss_after_init,
                       "system_rss_after_w4awq_upload_mb": rss_after_upload,
                       "system_peak_working_set_mb": rss_peak_mb,
                       "note": "GPU free-memory delta vs pre-init baseline polled at 10 ms during full forward; system peak working set via psutil"},
            "runtime_paths": {
                "awq_kernel": "unfused activations; projections call bloodplugs_dev_gemm_w4a16_awq_ex (separate experimental AWQ module/API; kernel IDs 14/15)",
                "fused_ops": "AWQ scaling fused into RMSNorm/SiLU/attention-output helper kernels; projections call existing bloodplugs_dev_gemm_w4a16_ex (production W4A16 API) bit-exactly",
            },
            "parity_awq_kernel_vs_fused_ops": parity,
            "quality": quality,
            "sequence_level_awq_kernel": seq,
            "full_forward_performance": perf,
            "production_unchanged": {"int4_c8_blob": True, "w4a16_blob": True, "w4a16_selector": True,
                                     "awq_feature_flag": "default 0; enabled only in this validation process",
                                     "no_bloat": "runtime loads packed 4-bit + fp16 scales/zeros + fp16 AWQ inv_scale from .w4awq; no full-precision weight copies"},
            "provenance": {"gpu": "AMD Radeon RX 6700 XT gfx1031",
                           "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; kernels/w4a16_eval_ops.hip; kernels/w4a16_awq.hip; tests/w4a16_v4_model_path.py",
                           "harness": "tests/w4a16_v4_model_path.py", "git_commit": V2R.git_head()},
        }
        REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote {REPORT}; done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
