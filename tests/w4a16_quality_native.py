"""W4A16 model-quality evaluation (native HIP/Blood path, no PyTorch).

Compares:
  * Q8_0-dequantised FP16 reference (all 16 layers' projections use the
    original Q8_0 weights dequantised to FP16; embeddings/LM head/norms same)
  * W4A16 symmetric mode 1 G=32 projections (all 16 layers, qkv/o/gate/up/down
    quantised exactly with the canonical contract; embeddings/LM head/norms
    remain Q8_0-dequantised FP16)

Forward compute:
  * projections and LM head run through bloodplugs.dll device APIs
    (dev_gemm_f16 for the Q8 reference; dev_gemm_w4a16_ex transposed GEMM for W4A16)
  * RMSNorm / Llama3 RoPE / causal softmax / SiLU / residual / embedding /
    NLL / KL / top-5 run through kernels/w4a16_eval_ops.hip
  * Python (ctypes + numpy) only orchestrates and reports; no torch.

Metrics: held-out WikiText-2 test PPL/NLL, KL(Q8 || W4), top-1 / top-5
agreement, layer-wise hidden-state error and per-projection output error,
and greedy sequence-level agreement on fixed prompts.

Run: python tests\\w4a16_quality_native.py --tokens 32768 --gen-tokens 16
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import i4_v2_experiments as H
import w4a16_ref as R
import w4a16_gemv_probe as GP
from gguf import GGUFReader, quants

DEFAULT_MODEL = r"D:\Llama-3.2-1B-Instruct-Q8_0.gguf"
WIKITEXT = ROOT / "data" / "wikitext-2" / "test.txt"
WIKITEXT_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"
TOKENIZE_EXE = r"C:\Users\rr\Desktop\llamabins\rocm\llama-tokenize.exe"
LLAMA_PPL_EXE = r"C:\Users\rr\Desktop\llamabins\rocm\llama-perplexity.exe"
DLL = ROOT / "build" / "bloodplugs.dll"
OPS_HSACO = ROOT / "build" / "w4a16_eval_ops_gfx1031.hsaco"
DEFAULT_REPORT = ROOT / "docs" / "w4a16-quality-native-report.json"
DEFAULT_LOG = ROOT / "docs" / "w4a16-quality-native-output.txt"

HIDDEN = 2048
NH = 32
NKV = 8
HD = 64
FFN = 8192
VOCAB = 128256
LAYERS = 16
EPS = 1e-5
CTX = 2048

U32, U64, I32, F64 = ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int32, ctypes.c_double
P = ctypes.c_void_p
SZ = ctypes.c_size_t

lib = ctypes.CDLL(str(DLL))
lib.bloodplugs_init.restype = I32; lib.bloodplugs_init.argtypes = []
lib.bloodplugs_set_w4a16_enabled.restype = U64; lib.bloodplugs_set_w4a16_enabled.argtypes = [U64]
lib.bloodplugs_dev_alloc.restype = U64; lib.bloodplugs_dev_alloc.argtypes = [U64]
lib.bloodplugs_dev_free.restype = I32; lib.bloodplugs_dev_free.argtypes = [U64]
lib.bloodplugs_dev_write.restype = I32; lib.bloodplugs_dev_write.argtypes = [U64, P, SZ]
lib.bloodplugs_dev_read.restype = I32; lib.bloodplugs_dev_read.argtypes = [P, SZ, U64]
lib.bloodplugs_dev_gemm_f16.restype = I32; lib.bloodplugs_dev_gemm_f16.argtypes = [U64] * 6
lib.bloodplugs_dev_gemm_w4a16_ex.restype = I32; lib.bloodplugs_dev_gemm_w4a16_ex.argtypes = [U64] * 11
if hasattr(lib, "bloodplugs_dev_gemm_w4a16_awq_ex"):
    lib.bloodplugs_dev_gemm_w4a16_awq_ex.restype = I32
    lib.bloodplugs_dev_gemm_w4a16_awq_ex.argtypes = [U64] * 12
lib.bloodplugs_sync.restype = I32; lib.bloodplugs_sync.argtypes = []


class Log:
    def __init__(self, path: Path, append: bool = False):
        self.f = path.open("a" if append else "w", encoding="utf-8")
        self.t0 = time.time()

    def line(self, s=""):
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_text(ids_model: str, text: str) -> list[int]:
    r = subprocess.run([TOKENIZE_EXE, "-m", ids_model, "--ids"], input=text.encode("utf-8"),
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        # fallback: temp file path
        tmp = Path(os.environ.get("TEMP", ".")) / f"w4q_tok_{os.getpid()}.txt"
        tmp.write_text(text, encoding="utf-8")
        r = subprocess.run([TOKENIZE_EXE, "-m", ids_model, "-f", str(tmp), "--ids"],
                           capture_output=True, timeout=120)
        tmp.unlink(missing_ok=True)
    out = r.stdout.decode("utf-8", "replace")
    m = re.search(r"\[([^\]]*)\]", out)
    if not m:
        raise RuntimeError(f"llama-tokenize failed: {r.stderr.decode('utf-8','replace')[:300]}")
    return [int(x) for x in re.findall(r"-?\d+", m.group(1))]


def tokenize_wikitext(model_path: str, log: Log) -> tuple[list[int], dict]:
    cache = ROOT / "data" / "wikitext-2" / "test.llama32.tokens.json"
    text_sha = sha256_file(WIKITEXT)
    if cache.exists():
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("text_sha256") == text_sha:
            log.line(f"wikitext tokens: cached {len(c['ids'])} tokens, text sha256={text_sha}")
            return c["ids"], {k: v for k, v in c.items() if k != "ids"}
    r = subprocess.run([TOKENIZE_EXE, "-m", model_path, "-f", str(WIKITEXT), "--ids"],
                       capture_output=True, timeout=300)
    out = r.stdout.decode("utf-8", "replace")
    m = re.search(r"\[([^\]]*)\]", out)
    if not m:
        raise RuntimeError("llama-tokenize failed: " + r.stderr.decode("utf-8", "replace")[:300])
    ids = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    info = {"path": "data/wikitext-2/test.txt", "url": WIKITEXT_URL, "text_sha256": text_sha,
            "tokenizer": "Llama-3.2 tokenizer via llama.cpp llama-tokenize 1.2.0-dev build 13599",
            "bos_added": bool(ids and ids[0] == 128000), "token_count": len(ids),
            "ids_sha256": hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()}
    cache.write_text(json.dumps({"text_sha256": text_sha, **info, "ids": ids}), encoding="utf-8")
    log.line(f"wikitext tokens: {len(ids)} (BOS={info['bos_added']}), text sha256={text_sha}")
    return ids, info


def run_llama_cpp_perplexity(exe: Path, model_path: str, n_windows: int, context: int,
                             log: Log) -> dict | None:
    """Run llama.cpp's native Q8_0 perplexity on the same corpus for cross-check.

    llama.cpp's default v1 protocol uses non-overlapping n_ctx windows, replaces
    the first token of every window with BOS, and scores only the last
    (n_ctx - n_ctx/2 - 1) predictions per window (rows n_ctx/2 .. n_ctx-2).
    """
    if not exe.exists():
        log.line(f"llama.cpp Q8_0 cross-check skipped: {exe} not found")
        return None
    cmd = [str(exe), "-m", model_path, "-f", str(WIKITEXT), "-c", str(context),
           "-b", str(context), "-ub", str(context), "-ngl", "99",
           "--chunks", str(n_windows), "--no-warmup"]
    env = os.environ.copy()
    env["PATH"] = r"C:\Rocm10\bin;" + env.get("PATH", "")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, timeout=600, env=env)
    text = r.stdout.decode("utf-8", "replace") + "\n" + r.stderr.decode("utf-8", "replace")
    vals = [float(x) for x in re.findall(r"\[\d+\](\d+\.\d+),", text)]
    m = re.search(r"Final estimate: PPL = (\d+\.\d+)", text)
    if len(vals) < n_windows or not m:
        log.line(f"llama.cpp Q8_0 cross-check failed (exit {r.returncode}); tail: {text[-300:]}")
        return None
    log.line(f"llama.cpp native Q8_0 reference: {n_windows} chunks in {time.time()-t0:.1f}s, "
             f"cumulative PPL {vals[0]:.4f} .. {vals[-1]:.4f} (final {float(m.group(1)):.4f})")
    return {"cumulative_ppl": vals[:n_windows], "final_ppl": float(m.group(1)),
            "command": " ".join(cmd), "exe": str(exe)}


def harness_llama_protocol(model: "NativeModel", ids_all: list[int], n_windows: int,
                           context: int, log: Log) -> dict:
    """Reproduce llama.cpp's v1 scoring protocol with the native Q8_ref forward."""
    first = context // 2
    nll_sum = 0.0
    count = 0
    cums = []
    for wi in range(n_windows):
        w = list(ids_all[wi * context:(wi + 1) * context])
        w[0] = 128000  # llama.cpp v1 replaces each chunk's first token with BOS
        model.forward("q8", w, model.logits_q8)
        st = model.stats(w, model.logits_q8, model.logits_q8)
        nq = st["nll_q"][first:]  # rows first..context-2, 1023 predictions
        nll_sum += float(nq.sum()); count += len(nq)
        cums.append(math.exp(nll_sum / count))
    log.line(f"native Q8_ref under llama.cpp protocol: cumulative PPL {cums[0]:.4f} .. {cums[-1]:.4f} "
             f"({count} scored predictions)")
    return {"cumulative_ppl": cums, "final_ppl": cums[-1], "scored_predictions": count}


def dalloc(nbytes: int) -> int:
    p = int(lib.bloodplugs_dev_alloc(int(nbytes)))
    assert p != 0, f"dev_alloc({nbytes}) failed"
    return p


def dwrite(ptr: int, arr: np.ndarray):
    a = np.ascontiguousarray(arr)
    rc = int(lib.bloodplugs_dev_write(ptr, a.ctypes.data_as(P), a.nbytes))
    assert rc == 0, f"dev_write rc={rc}"


def dread(ptr: int, shape, dtype) -> np.ndarray:
    a = np.empty(int(np.prod(shape)), dtype=dtype)
    rc = int(lib.bloodplugs_dev_read(a.ctypes.data_as(P), a.nbytes, ptr))
    assert rc == 0, f"dev_read rc={rc}"
    return a.reshape(shape)


def quantize_w4(w32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical symmetric mode 1 G=32: packed pair-interleaved bytes + transposed fp16 scales."""
    n, k = w32.shape
    ng = k // 32
    g = w32.astype(np.float32).reshape(n, ng, 32)
    amax = np.max(np.abs(g), axis=2)
    scales = np.maximum(amax / 7.0, 1e-6).astype(np.float16)
    q = np.clip(np.rint(g / scales.astype(np.float32)[:, :, None]), -8.0, 7.0).astype(np.int16)
    u = (q + 8).astype(np.uint8).reshape(n, k)
    packed = R.pack_for_kernel(u, 1)
    return np.ascontiguousarray(packed), R.transposed_meta(scales)


class NativeModel:
    def __init__(self, model_path: str, log: Log, max_t: int = CTX, w4_quant=None,
                 awq_fused: bool = False, gemm_api: str = "old",
                 load_default_w4: bool = True):
        if int(lib.bloodplugs_init()) != 0:
            raise RuntimeError("bloodplugs_init failed")
        lib.bloodplugs_set_w4a16_enabled(1)
        if gemm_api not in ("old", "awq"):
            raise ValueError(f"unknown gemm_api {gemm_api}")
        self.log = log
        self.max_t = max_t
        self.awq_fused = awq_fused
        self.gemm_api = gemm_api
        self.load_default_w4 = load_default_w4
        self.mod = H.Mod(str(OPS_HSACO))
        self.hip = H.hip
        self.gguf = GGUFReader(model_path)
        self.tensors = {t.name: t for t in self.gguf.tensors}
        self.w4_quant = w4_quant
        self.zero_dummy = dalloc(64)
        dwrite(self.zero_dummy, np.zeros(16, dtype=np.float32))
        t0 = time.time()
        # token embeddings / tied LM head
        emb = self.deq("token_embd.weight")
        assert emb.shape == (VOCAB, HIDDEN), emb.shape
        self.embed = dalloc(emb.nbytes)
        dwrite(self.embed, emb.astype(np.float16))
        del emb
        self.log.line(f"uploaded token_embd fp16 ({VOCAB}x{HIDDEN}) in {time.time()-t0:.1f}s")
        # norms
        self.attn_norm = [self.upload_f32(f"blk.{l}.attn_norm.weight") for l in range(LAYERS)]
        self.ffn_norm = [self.upload_f32(f"blk.{l}.ffn_norm.weight") for l in range(LAYERS)]
        self.out_norm = self.upload_f32("output_norm.weight")
        rf = self.tensors["rope_freqs.weight"].data.view(np.float32).astype(np.float32)
        theta = 500000.0
        inv = theta ** (-np.arange(0, HD, 2, dtype=np.float64) / HD) / rf.astype(np.float64)
        self.inv_freq = dalloc(32 * 4)
        dwrite(self.inv_freq, inv.astype(np.float32))
        # projection weights: Q8-dequantised FP16 and W4A16 packed + transposed scales
        self.q8 = []
        self.w4 = []
        self.w4_stats = []
        self.w4_inv_scale = []
        self.w4_outlier = []
        for l in range(LAYERS):
            mats = self.load_layer_mats(l)
            q8l = {}
            for name, w in mats.items():
                p = dalloc(w.nbytes // 2)
                dwrite(p, w.astype(np.float16))
                q8l[name] = p
            self.q8.append(q8l)
            if load_default_w4:
                self.w4.append(self.build_w4_layer(l, mats))
                self.log.line(f"loaded layer {l+1}/{LAYERS} weights (Q8-ref fp16 + W4A16 packed/scales)")
            else:
                self.w4.append({})
                self.w4_stats.append({})
                self.w4_inv_scale.append({})
                self.w4_outlier.append({})
                self.log.line(f"loaded layer {l+1}/{LAYERS} Q8-ref weights (default W4 skipped)")
        # reusable activation buffers for max_t
        T = max_t
        self.ids = dalloc(T * 4)
        self.x = dalloc(T * HIDDEN * 2)
        self.h = dalloc(T * HIDDEN * 2)
        self.attn_out = dalloc(T * HIDDEN * 2)
        self.act = dalloc(T * FFN * 2)
        self.qh = dalloc(NH * T * HD * 2)
        self.kh = dalloc(NKV * T * HD * 2)
        self.vt = dalloc(NKV * HD * T * 2)
        self.qkv_f32 = dalloc(T * (NH + 2 * NKV) * HD * 4)
        self.o_f32 = dalloc(T * HIDDEN * 4)
        self.gate_f32 = dalloc(T * FFN * 4)
        self.up_f32 = dalloc(T * FFN * 4)
        self.down_f32 = dalloc(T * HIDDEN * 4)
        self.scratch_proj = dalloc(T * FFN * 4)
        self.scores = dalloc(T * T * 4)
        self.probs = dalloc(T * T * 2)
        self.head_out = dalloc(T * HD * 4)
        self.logits_q8 = dalloc(T * VOCAB * 4)
        self.logits_w4 = dalloc(T * VOCAB * 4)
        # stats buffers (max rows = T-1)
        self.nll_q = dalloc(T * 4)
        self.nll_w = dalloc(T * 4)
        self.kl = dalloc(T * 4)
        self.top_q = dalloc(T * 5 * 4)
        self.top_w = dalloc(T * 5 * 4)
        self.top_val = dalloc(T * 5 * 4)
        self.ids_next = dalloc(T * 4)
        # AWQ evaluator-only activation path scratch + logit-error stats buffers
        self.scale_buf = dalloc(T * FFN * 2)
        self.outlier_x_buf = dalloc(T * 128 * 2)
        self.err_mean = dalloc(T * 4)
        self.err_max = dalloc(T * 4)
        self.err_top1 = dalloc(T * 4)
        self.err_top5 = dalloc(T * 4)
        self.log.line(f"model + buffers ready in {time.time()-t0:.1f}s (logits buffers 2 x {T*VOCAB*4/1e9:.2f} GB)")

    def deq(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        a = quants.dequantize(t.data, t.tensor_type)
        return np.ascontiguousarray(a, dtype=np.float32)

    def load_layer_mats(self, l: int) -> dict[str, np.ndarray]:
        dq = self.deq(f"blk.{l}.attn_q.weight")
        dk = self.deq(f"blk.{l}.attn_k.weight")
        dv = self.deq(f"blk.{l}.attn_v.weight")
        do = self.deq(f"blk.{l}.attn_output.weight")
        dg = self.deq(f"blk.{l}.ffn_gate.weight")
        du = self.deq(f"blk.{l}.ffn_up.weight")
        dd = self.deq(f"blk.{l}.ffn_down.weight")
        assert dq.shape == (2048, 2048) and dk.shape == (512, 2048) and dv.shape == (512, 2048)
        assert do.shape == (2048, 2048) and dg.shape == (8192, 2048) and du.shape == (8192, 2048)
        assert dd.shape == (2048, 8192), dd.shape
        return {
            "qkv": np.concatenate([dq, dk, dv], axis=0),
            "o": do, "gate": dg, "up": du, "down": dd,
        }

    def _upload_w4(self, q: dict):
        packed = q["packed"]
        sc = q["scales_t"]
        zeros_t = q.get("zeros_t")
        mode = int(q.get("mode", 1 if zeros_t is None else 0))
        pw = dalloc(packed.nbytes); dwrite(pw, packed)
        ps = dalloc(sc.nbytes); dwrite(ps, sc)
        pz = 0
        if zeros_t is not None:
            pz = dalloc(zeros_t.nbytes); dwrite(pz, zeros_t)
        pi = 0
        inv = q.get("inv_scale")
        if inv is not None:
            arr = np.ascontiguousarray(inv, dtype=np.float16)
            pi = dalloc(arr.nbytes); dwrite(pi, arr)
        outl = None
        if q.get("outlier_idx") is not None:
            idx = np.ascontiguousarray(q["outlier_idx"], dtype=np.int32)
            res = np.ascontiguousarray(q["outlier_res"], dtype=np.float16)
            pid = dalloc(idx.nbytes); dwrite(pid, idx)
            prs = dalloc(res.nbytes); dwrite(prs, res)
            outl = (pid, prs, int(idx.size), int(res.shape[1]))
        return (pw, ps, pz, mode), pi, outl

    def build_w4_layer(self, l: int, mats: dict[str, np.ndarray]):
        w4l, stats, invs, outls = {}, {}, {}, {}
        for name, w in mats.items():
            if self.w4_quant is None:
                packed, sc = quantize_w4(w)
                q = {"packed": packed, "scales_t": sc, "zeros_t": None, "mode": 1, "stats": None}
            else:
                q = self.w4_quant(w, name, l)
            w4l[name], invs[name], outls[name] = self._upload_w4(q)
            stats[name] = q.get("stats")
        self.w4_stats.append(stats)
        self.w4_inv_scale.append(invs)
        self.w4_outlier.append(outls)
        return w4l

    def free_w4(self):
        for layer in self.w4:
            for pw, ps, pz, _mode in layer.values():
                assert int(lib.bloodplugs_dev_free(pw)) == 0
                assert int(lib.bloodplugs_dev_free(ps)) == 0
                if pz:
                    assert int(lib.bloodplugs_dev_free(pz)) == 0
        for layer in self.w4_inv_scale:
            for pi in layer.values():
                if pi:
                    assert int(lib.bloodplugs_dev_free(pi)) == 0
        for layer in getattr(self, "w4_outlier", []):
            for outl in layer.values():
                if outl is not None:
                    for ptr in (outl[0], outl[1]):
                        if ptr:
                            assert int(lib.bloodplugs_dev_free(ptr)) == 0
        self.w4 = []
        self.w4_stats = []
        self.w4_inv_scale = []
        self.w4_outlier = []

    def requantize_w4(self, w4_quant):
        """Replace all W4 projection buffers without reloading Q8 reference weights."""
        self.free_w4()
        self.w4_quant = w4_quant
        for l in range(LAYERS):
            mats = self.load_layer_mats(l)
            self.w4.append(self.build_w4_layer(l, mats))
        # build_w4_layer appended one stats dict per layer
        assert len(self.w4_stats) == LAYERS

    def set_w4_precomputed(self, layers_precomputed: list[dict[str, dict]]):
        """Upload pre-quantised per-layer W4 buffers (used by v2 sweep)."""
        self.free_w4()
        self.w4_quant = None
        for l in range(LAYERS):
            w4l, stats, invs, outls = {}, {}, {}, {}
            for name, q in layers_precomputed[l].items():
                w4l[name], invs[name], outls[name] = self._upload_w4(q)
                stats[name] = q.get("stats")
            self.w4.append(w4l)
            self.w4_stats.append(stats)
            self.w4_inv_scale.append(invs)
            self.w4_outlier.append(outls)
        assert len(self.w4) == LAYERS

    def upload_f32(self, name: str) -> int:
        t = self.tensors[name]
        a = quants.dequantize(t.data, t.tensor_type).astype(np.float32).reshape(-1)
        p = dalloc(a.nbytes)
        dwrite(p, a)
        return p

    def klaunch(self, name, gx, block, vals):
        GP.launch_args(self.mod.fn(name), int(gx), int(block), 0, vals)

    def _apply_outlier_correction(self, layer: int, name: str, a_ptr: int, c_ptr: int, T: int, N: int, K: int):
        outl = getattr(self, "w4_outlier", [{}] * LAYERS)[layer].get(name) if layer < len(getattr(self, "w4_outlier", [])) else None
        if outl is None:
            return
        pid, prs, B, _ = outl
        gx = min((T * B + 255) // 256, 65535)
        self.klaunch("eval_gather_cols_kernel", gx, 256,
                     [GP.ptr_arg(a_ptr), GP.ptr_arg(pid), GP.ptr_arg(self.outlier_x_buf),
                      ctypes.c_uint64(T), ctypes.c_uint64(K), ctypes.c_uint64(B)])
        rc = int(lib.bloodplugs_dev_gemm_f16(self.outlier_x_buf, prs, self.scratch_proj, T, N, B))
        assert rc == 0, f"outlier correction gemm rc={rc}"
        gx2 = min((T * N + 255) // 256, 65535)
        self.klaunch("eval_add_f32_kernel", gx2, 256,
                     [GP.ptr_arg(c_ptr), GP.ptr_arg(self.scratch_proj), ctypes.c_uint64(T * N)])

    def proj(self, variant: str, layer: int, name: str, a_ptr: int, c_ptr: int, T: int, N: int, K: int,
             pre_scaled: bool = False):
        if variant == "q8":
            rc = int(lib.bloodplugs_dev_gemm_f16(a_ptr, self.q8[layer][name], c_ptr, T, N, K))
        else:
            orig_a_ptr = a_ptr
            inv_ptr = self.w4_inv_scale[layer][name]
            wp, sp, pz, mode = self.w4[layer][name]
            zp = pz if mode == 0 else self.zero_dummy
            if self.gemm_api == "awq" and inv_ptr and not pre_scaled:
                rc = int(lib.bloodplugs_dev_gemm_w4a16_awq_ex(a_ptr, wp, sp, zp, inv_ptr, c_ptr,
                                                              T, N, K, 32, mode, 4))
            else:
                if inv_ptr and not pre_scaled:
                    gx = min((T * K + 255) // 256, 65535)
                    self.klaunch("eval_channel_scale_copy_kernel", gx, 256,
                                 [GP.ptr_arg(a_ptr), GP.ptr_arg(inv_ptr), GP.ptr_arg(self.scale_buf),
                                  ctypes.c_uint64(T), ctypes.c_uint64(K)])
                    a_ptr = self.scale_buf
                rc = int(lib.bloodplugs_dev_gemm_w4a16_ex(a_ptr, wp, sp, zp, c_ptr,
                                                         T, N, K, 32, mode, 4))
            if rc == 0:
                self._apply_outlier_correction(layer, name, orig_a_ptr, c_ptr, T, N, K)
        if rc != 0:
            raise RuntimeError(f"projection {variant} layer {layer} {name} failed rc={rc}")

    def forward(self, variant: str, ids_list: list[int], logits_dst: int,
                save_layers: bool = False, capture_proj: bool = False,
                input_hook=None, capture_hook=None) -> dict:
        """Run one forward pass.

        capture_hook is diagnostic-only (default None): when provided it is
        called as capture_hook(layer, point, device_ptr, shape, dtype_name)
        at every capture point and must not modify device state.  When None no
        extra work or synchronisation occurs on the normal inference path.
        """
        T = len(ids_list)
        assert T <= self.max_t
        ids_np = np.asarray(ids_list, dtype=np.int32)
        dwrite(self.ids, ids_np)
        saved = []
        proj_err = []
        self.klaunch("eval_embed_gather_kernel", T, 256,
                     [GP.ptr_arg(self.embed), GP.ptr_arg(self.ids), GP.ptr_arg(self.x),
                      ctypes.c_uint64(T), ctypes.c_uint64(HIDDEN)])
        fused = (variant == "w4") and bool(self.awq_fused)
        for l in range(LAYERS):
            if capture_hook is not None:
                capture_hook(l, "layer_input", self.x, (T, HIDDEN), "float16")
            # attention norm + QKV (AWQ scale fused into norm output for w4 fused path)
            qkv_scale = self.w4_inv_scale[l]["qkv"] if fused else 0
            if qkv_scale:
                self.klaunch("eval_rmsnorm_scale_kernel", T, 256,
                             [GP.ptr_arg(self.x), GP.ptr_arg(self.attn_norm[l]),
                              GP.ptr_arg(qkv_scale), GP.ptr_arg(self.h),
                              ctypes.c_uint64(T), ctypes.c_uint64(HIDDEN), ctypes.c_float(EPS)])
                qkv_pre = True
            else:
                self.klaunch("eval_rmsnorm_kernel", T, 256,
                             [GP.ptr_arg(self.x), GP.ptr_arg(self.attn_norm[l]), GP.ptr_arg(self.h),
                              ctypes.c_uint64(T), ctypes.c_uint64(HIDDEN), ctypes.c_float(EPS)])
                qkv_pre = False
            Nqkv = (NH + 2 * NKV) * HD
            if input_hook is not None and variant == "q8":
                input_hook(l, "qkv", self.h, T, Nqkv, HIDDEN)
            self.proj(variant, l, "qkv", self.h, self.qkv_f32, T, Nqkv, HIDDEN, pre_scaled=qkv_pre)
            if capture_hook is not None:
                capture_hook(l, "qkv_output", self.qkv_f32, (T, Nqkv), "float32")
            if capture_proj and variant == "q8":
                proj_err.append(self.capture_error(l, "qkv", self.h, self.qkv_f32, T, Nqkv, HIDDEN))
            self.klaunch("eval_rope_pack_qk_kernel", T, 32,
                         [GP.ptr_arg(self.qkv_f32), GP.ptr_arg(self.inv_freq), GP.ptr_arg(self.qh),
                          GP.ptr_arg(self.kh), ctypes.c_uint64(T), ctypes.c_uint64(NH),
                          ctypes.c_uint64(NKV), ctypes.c_uint64(HD)])
            nvt = T * NKV * HD
            self.klaunch("eval_v_transpose_kernel", min((nvt + 255) // 256, 65535), 256,
                         [GP.ptr_arg(self.qkv_f32), GP.ptr_arg(self.vt), ctypes.c_uint64(T),
                          ctypes.c_uint64(NH), ctypes.c_uint64(NKV), ctypes.c_uint64(HD)])
            o_scale = self.w4_inv_scale[l]["o"] if fused else 0
            o_pre = bool(o_scale)
            for h in range(NH):
                kv = h // 4
                qp = self.qh + h * T * HD * 2
                kp = self.kh + kv * T * HD * 2
                vp = self.vt + kv * HD * T * 2
                rc = int(lib.bloodplugs_dev_gemm_f16(qp, kp, self.scores, T, T, HD))
                assert rc == 0, f"attn qk rc={rc}"
                self.klaunch("eval_softmax_causal_kernel", T, 256,
                             [GP.ptr_arg(self.scores), GP.ptr_arg(self.probs),
                              ctypes.c_uint64(T), ctypes.c_float(0.125)])
                rc = int(lib.bloodplugs_dev_gemm_f16(self.probs, vp, self.head_out, T, HD, T))
                assert rc == 0, f"attn pv rc={rc}"
                if o_scale:
                    self.klaunch("eval_store_head_scale_kernel", min((T * HD + 255) // 256, 65535), 256,
                                 [GP.ptr_arg(self.head_out), GP.ptr_arg(o_scale), GP.ptr_arg(self.attn_out),
                                  ctypes.c_uint64(T), ctypes.c_uint64(h * HD),
                                  ctypes.c_uint64(HIDDEN), ctypes.c_uint64(HD)])
                else:
                    self.klaunch("eval_store_head_kernel", min((T * HD + 255) // 256, 65535), 256,
                                 [GP.ptr_arg(self.head_out), GP.ptr_arg(self.attn_out),
                                  ctypes.c_uint64(T), ctypes.c_uint64(h * HD),
                                  ctypes.c_uint64(HIDDEN), ctypes.c_uint64(HD)])
            # O projection + residual
            if input_hook is not None and variant == "q8":
                input_hook(l, "o", self.attn_out, T, HIDDEN, HIDDEN)
            self.proj(variant, l, "o", self.attn_out, self.o_f32, T, HIDDEN, HIDDEN, pre_scaled=o_pre)
            if capture_hook is not None:
                capture_hook(l, "o_output", self.o_f32, (T, HIDDEN), "float32")
            if capture_proj and variant == "q8":
                proj_err.append(self.capture_error(l, "o", self.attn_out, self.o_f32, T, HIDDEN, HIDDEN))
            if capture_hook is not None:
                capture_hook(l, "attn_residual_before_add", self.x, (T, HIDDEN), "float16")
            self.klaunch("eval_residual_add_kernel", min((T * HIDDEN + 255) // 256, 65535), 256,
                         [GP.ptr_arg(self.x), GP.ptr_arg(self.o_f32), ctypes.c_uint64(T * HIDDEN)])
            if capture_hook is not None:
                capture_hook(l, "attn_residual_after_add", self.x, (T, HIDDEN), "float16")
            # FFN norm + gate/up + SiLU (dual fused norm for gate/up, fused scale in SiLU for down)
            g_scale = self.w4_inv_scale[l]["gate"] if fused else 0
            u_scale = self.w4_inv_scale[l]["up"] if fused else 0
            if g_scale and u_scale:
                self.klaunch("eval_rmsnorm_dual_scale_kernel", T, 256,
                             [GP.ptr_arg(self.x), GP.ptr_arg(self.ffn_norm[l]),
                              GP.ptr_arg(g_scale), GP.ptr_arg(u_scale),
                              GP.ptr_arg(self.h), GP.ptr_arg(self.scale_buf),
                              ctypes.c_uint64(T), ctypes.c_uint64(HIDDEN), ctypes.c_float(EPS)])
                gate_in, up_in, gu_pre = self.h, self.scale_buf, True
            else:
                self.klaunch("eval_rmsnorm_kernel", T, 256,
                             [GP.ptr_arg(self.x), GP.ptr_arg(self.ffn_norm[l]), GP.ptr_arg(self.h),
                              ctypes.c_uint64(T), ctypes.c_uint64(HIDDEN), ctypes.c_float(EPS)])
                gate_in, up_in, gu_pre = self.h, self.h, False
            if input_hook is not None and variant == "q8":
                input_hook(l, "gate", self.h, T, FFN, HIDDEN)
            self.proj(variant, l, "gate", gate_in, self.gate_f32, T, FFN, HIDDEN, pre_scaled=gu_pre)
            if capture_hook is not None:
                capture_hook(l, "gate_output", self.gate_f32, (T, FFN), "float32")
            if capture_proj and variant == "q8":
                proj_err.append(self.capture_error(l, "gate", self.h, self.gate_f32, T, FFN, HIDDEN))
            if input_hook is not None and variant == "q8":
                input_hook(l, "up", self.h, T, FFN, HIDDEN)
            self.proj(variant, l, "up", up_in, self.up_f32, T, FFN, HIDDEN, pre_scaled=gu_pre)
            if capture_hook is not None:
                capture_hook(l, "up_output", self.up_f32, (T, FFN), "float32")
            if capture_proj and variant == "q8":
                proj_err.append(self.capture_error(l, "up", self.h, self.up_f32, T, FFN, HIDDEN))
            d_scale = self.w4_inv_scale[l]["down"] if fused else 0
            if d_scale:
                self.klaunch("eval_silu_mul_scale_kernel", min((T * FFN + 255) // 256, 65535), 256,
                             [GP.ptr_arg(self.gate_f32), GP.ptr_arg(self.up_f32), GP.ptr_arg(d_scale),
                              GP.ptr_arg(self.act), ctypes.c_uint64(T * FFN), ctypes.c_uint64(FFN - 1)])
                down_pre = True
            else:
                self.klaunch("eval_silu_mul_kernel", min((T * FFN + 255) // 256, 65535), 256,
                             [GP.ptr_arg(self.gate_f32), GP.ptr_arg(self.up_f32), GP.ptr_arg(self.act),
                              ctypes.c_uint64(T * FFN)])
                down_pre = False
            if input_hook is not None and variant == "q8":
                input_hook(l, "down", self.act, T, HIDDEN, FFN)
            self.proj(variant, l, "down", self.act, self.down_f32, T, HIDDEN, FFN, pre_scaled=down_pre)
            if capture_hook is not None:
                capture_hook(l, "down_output", self.down_f32, (T, HIDDEN), "float32")
            if capture_proj and variant == "q8":
                proj_err.append(self.capture_error(l, "down", self.act, self.down_f32, T, HIDDEN, FFN))
            if capture_hook is not None:
                capture_hook(l, "ffn_residual_before_add", self.x, (T, HIDDEN), "float16")
            self.klaunch("eval_residual_add_kernel", min((T * HIDDEN + 255) // 256, 65535), 256,
                         [GP.ptr_arg(self.x), GP.ptr_arg(self.down_f32), ctypes.c_uint64(T * HIDDEN)])
            if capture_hook is not None:
                capture_hook(l, "ffn_residual_after_add", self.x, (T, HIDDEN), "float16")
                capture_hook(l, "layer_output", self.x, (T, HIDDEN), "float16")
            if save_layers:
                rc = int(lib.bloodplugs_sync()); assert rc == 0
                saved.append(dread(self.x, (T, HIDDEN), np.float16).copy())
        self.klaunch("eval_rmsnorm_kernel", T, 256,
                     [GP.ptr_arg(self.x), GP.ptr_arg(self.out_norm), GP.ptr_arg(self.h),
                      ctypes.c_uint64(T), ctypes.c_uint64(HIDDEN), ctypes.c_float(EPS)])
        self.lm_head(variant, self.h, logits_dst, T, VOCAB, HIDDEN)
        rc = int(lib.bloodplugs_sync()); assert rc == 0
        return {"saved_layers": saved, "proj_errors": proj_err}

    def lm_head(self, variant: str, h_ptr: int, logits_dst: int, T: int, N: int, K: int):
        """Default LM head (Q8_0-dequantised FP16 tied embedding via f16 GEMM).

        Evaluator-only model variants may override this method; the default
        path is unchanged for existing Q8/W4A16 evaluations.
        """
        rc = int(lib.bloodplugs_dev_gemm_f16(h_ptr, self.embed, logits_dst, T, N, K))
        assert rc == 0, f"lm head rc={rc}"

    def capture_error(self, layer, name, a_ptr, c_q8_ptr, T, N, K):
        # compute W4 projection on the same input and compare outputs on host
        orig_a_ptr = a_ptr
        inv_ptr = self.w4_inv_scale[layer][name]
        if inv_ptr:
            gx = min((T * K + 255) // 256, 65535)
            self.klaunch("eval_channel_scale_copy_kernel", gx, 256,
                         [GP.ptr_arg(a_ptr), GP.ptr_arg(inv_ptr), GP.ptr_arg(self.scale_buf),
                          ctypes.c_uint64(T), ctypes.c_uint64(K)])
            a_ptr = self.scale_buf
        wp, sp, pz, mode = self.w4[layer][name]
        zp = pz if mode == 0 else self.zero_dummy
        rc = int(lib.bloodplugs_dev_gemm_w4a16_ex(a_ptr, wp, sp, zp, self.scratch_proj,
                                                 T, N, K, 32, mode, 4))
        assert rc == 0
        rc = int(lib.bloodplugs_sync()); assert rc == 0
        q = dread(c_q8_ptr, (T, N), np.float32)
        w = dread(self.scratch_proj, (T, N), np.float32)
        outl = self.w4_outlier[layer].get(name) if layer < len(self.w4_outlier) else None
        if outl is not None:
            pid, prs, B, _ = outl
            idx = dread(pid, (B,), np.int32).astype(np.int64)
            res = dread(prs, (N, B), np.float16).astype(np.float32)
            a_orig = dread(orig_a_ptr, (T, K), np.float16).astype(np.float32)
            w = w + (a_orig[:, idx] @ res.T).astype(np.float32)
        d = w.astype(np.float64) - q.astype(np.float64)
        qn = float(np.linalg.norm(q.astype(np.float64)))
        wn = float(np.linalg.norm(w.astype(np.float64)))
        rms_rel = float(np.linalg.norm(d) / (qn + 1e-30))
        cos = float(np.sum(q.astype(np.float64) * w.astype(np.float64)) / (qn * wn + 1e-30))
        return {"layer": layer, "projection": name, "rms_rel": rms_rel,
                "cosine": cos, "max_abs_err": float(np.max(np.abs(d))),
                "output_rms": float(np.sqrt(np.mean(q.astype(np.float64) ** 2)))}

    def stats(self, ids_list, q_logits_ptr, w_logits_ptr):
        T = len(ids_list)
        rows = T - 1
        dwrite(self.ids, np.asarray(ids_list, dtype=np.int32))
        self.klaunch("eval_logit_stats_kernel", rows, 256,
                     [GP.ptr_arg(q_logits_ptr), GP.ptr_arg(w_logits_ptr), GP.ptr_arg(self.ids),
                      ctypes.c_uint64(rows), ctypes.c_uint64(VOCAB),
                      GP.ptr_arg(self.nll_q), GP.ptr_arg(self.nll_w), GP.ptr_arg(self.kl)])
        self.klaunch("eval_top5_kernel", rows, 256,
                     [GP.ptr_arg(q_logits_ptr), ctypes.c_uint64(rows), ctypes.c_uint64(VOCAB),
                      GP.ptr_arg(self.top_q), GP.ptr_arg(self.top_val)])
        self.klaunch("eval_top5_kernel", rows, 256,
                     [GP.ptr_arg(w_logits_ptr), ctypes.c_uint64(rows), ctypes.c_uint64(VOCAB),
                      GP.ptr_arg(self.top_w), GP.ptr_arg(self.top_val)])
        rc = int(lib.bloodplugs_sync()); assert rc == 0
        nq = dread(self.nll_q, (rows,), np.float32).astype(np.float64)
        nw = dread(self.nll_w, (rows,), np.float32).astype(np.float64)
        kl = dread(self.kl, (rows,), np.float32).astype(np.float64)
        tq = dread(self.top_q, (rows, 5), np.int32)
        tw = dread(self.top_w, (rows, 5), np.int32)
        top1 = float(np.mean(tq[:, 0] == tw[:, 0]))
        sets = [len(set(tq[i].tolist()) & set(tw[i].tolist())) / 5.0 for i in range(rows)]
        set_eq = float(np.mean([set(tq[i].tolist()) == set(tw[i].tolist()) for i in range(rows)]))
        return {"nll_q": nq, "nll_w": nw, "kl": kl, "top1": top1,
                "top5_overlap": float(np.mean(sets)), "top5_set_equal": set_eq,
                "top_q": tq, "top_w": tw}

    def logit_errors(self, q_ptr: int, w_ptr: int, rows: int):
        """Per-row logit distortion stats vs Q8 reference (uses top_q top-5 ids)."""
        if rows <= 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty
        self.klaunch("eval_logit_error_kernel", rows, 256,
                     [GP.ptr_arg(q_ptr), GP.ptr_arg(w_ptr), GP.ptr_arg(self.top_q),
                      ctypes.c_uint64(rows), ctypes.c_uint64(VOCAB),
                      GP.ptr_arg(self.err_mean), GP.ptr_arg(self.err_max),
                      GP.ptr_arg(self.err_top1), GP.ptr_arg(self.err_top5)])
        rc = int(lib.bloodplugs_sync()); assert rc == 0
        return (dread(self.err_mean, (rows,), np.float32).astype(np.float64),
                dread(self.err_max, (rows,), np.float32).astype(np.float64),
                dread(self.err_top1, (rows,), np.float32).astype(np.float64),
                dread(self.err_top5, (rows,), np.float32).astype(np.float64))

    def argmax_last(self, T: int, logits_ptr: int) -> int:
        last = logits_ptr + (T - 1) * VOCAB * 4
        self.klaunch("eval_top5_kernel", 1, 256,
                     [GP.ptr_arg(last), ctypes.c_uint64(1), ctypes.c_uint64(VOCAB),
                      GP.ptr_arg(self.top_q), GP.ptr_arg(self.top_val)])
        rc = int(lib.bloodplugs_sync()); assert rc == 0
        return int(dread(self.top_q, (1, 5), np.int32)[0, 0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tokens", type=int, default=32768, help="WikiText token budget (multiple of context 2048)")
    ap.add_argument("--context", type=int, default=CTX)
    ap.add_argument("--gen-tokens", type=int, default=16)
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--llama-ppl-exe", default=LLAMA_PPL_EXE)
    ap.add_argument("--no-llama-crosscheck", action="store_true")
    args = ap.parse_args()
    assert args.context == CTX and args.tokens % args.context == 0
    log = Log(ROOT / args.log)
    t_start = time.time()
    try:
        log.line("W4A16 model-quality evaluation (native HIP/Blood path, no torch)")
        log.line(f"started {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")
        model_path = Path(args.model)
        log.line(f"model={model_path} sha256={sha256_file(model_path)}")
        ids_all, corpus = tokenize_wikitext(args.model, log)
        n_windows = args.tokens // args.context
        eval_tokens = n_windows * (args.context - 1)
        log.line(f"eval: {n_windows} windows x {args.context} context = {eval_tokens} predicted tokens "
                 f"(token budget {args.tokens}, corpus {len(ids_all)} tokens)")
        llama_ref = None
        if not args.no_llama_crosscheck:
            llama_ref = run_llama_cpp_perplexity(Path(args.llama_ppl_exe), args.model,
                                                  n_windows, args.context, log)
        model = NativeModel(args.model, log, max_t=args.context)

        # ---- Held-out perplexity + KL/top-k ----
        per_window = []
        all_nll_q, all_nll_w, all_kl = [], [], []
        sum_nq = sum_nw = 0.0
        top1s, ovs, seteqs = [], [], []
        t0 = time.time()
        for wi in range(n_windows):
            w_ids = ids_all[wi * args.context:(wi + 1) * args.context]
            model.forward("q8", w_ids, model.logits_q8)
            model.forward("w4", w_ids, model.logits_w4)
            st = model.stats(w_ids, model.logits_q8, model.logits_w4)
            nq, nw, kl = st["nll_q"], st["nll_w"], st["kl"]
            all_nll_q.append(nq); all_nll_w.append(nw); all_kl.append(kl)
            sum_nq += float(nq.sum()); sum_nw += float(nw.sum())
            top1s.append(st["top1"]); ovs.append(st["top5_overlap"]); seteqs.append(st["top5_set_equal"])
            per_window.append({"window": wi, "nll_q8": float(nq.mean()), "nll_w4": float(nw.mean()),
                               "kl_mean": float(kl.mean()), "top1": st["top1"],
                               "top5_overlap": st["top5_overlap"], "top5_set_equal": st["top5_set_equal"]})
            log.line(f"  window {wi+1}/{n_windows}: NLL q8={nq.mean():.4f} w4={nw.mean():.4f} "
                     f"KL={kl.mean():.5f} top1={st['top1']*100:.2f}% top5overlap={st['top5_overlap']*100:.2f}% "
                     f"top5set={st['top5_set_equal']*100:.2f}% elapsed={time.time()-t0:.1f}s")
        nll_q = sum_nq / eval_tokens
        nll_w = sum_nw / eval_tokens
        ppl_q = math.exp(nll_q); ppl_w = math.exp(nll_w)
        kl_all = np.concatenate(all_kl)
        ppl = {
            "evaluated_tokens": eval_tokens, "windows": n_windows, "context": args.context,
            "q8_nll": nll_q, "w4_nll": nll_w, "delta_nll": nll_w - nll_q,
            "q8_ppl": ppl_q, "w4_ppl": ppl_w, "ppl_ratio": ppl_w / ppl_q,
            "ppl_delta_pct": (ppl_w / ppl_q - 1.0) * 100.0,
            "kl_mean": float(kl_all.mean()), "kl_median": float(np.median(kl_all)),
            "kl_p95": float(np.percentile(kl_all, 95)), "kl_max": float(kl_all.max()),
            "top1_agreement": float(np.mean(top1s)), "top5_overlap_mean": float(np.mean(ovs)),
            "top5_set_equal": float(np.mean(seteqs)),
            "per_window": per_window,
        }
        log.line(f"HELD-OUT: Q8 PPL={ppl_q:.4f} (NLL {nll_q:.4f}); W4A16 PPL={ppl_w:.4f} (NLL {nll_w:.4f}); "
                 f"deltaNLL={nll_w-nll_q:+.4f}, PPL ratio={ppl_w/ppl_q:.4f} ({ppl['ppl_delta_pct']:+.2f}%)")
        log.line(f"KL mean={ppl['kl_mean']:.5f} median={ppl['kl_median']:.5f} p95={ppl['kl_p95']:.5f} max={ppl['kl_max']:.5f}; "
                 f"top1={ppl['top1_agreement']*100:.2f}% top5_overlap={ppl['top5_overlap_mean']*100:.2f}% "
                 f"top5_set={ppl['top5_set_equal']*100:.2f}%")

        # ---- Layer-wise error (window 0) ----
        log.line("layer-wise evaluation on window 0 ...")
        w0 = ids_all[:args.context]
        rq = model.forward("q8", w0, model.logits_q8, save_layers=True, capture_proj=True)
        rw = model.forward("w4", w0, model.logits_w4, save_layers=True)
        layer_hidden = []
        for l in range(LAYERS):
            a = rw["saved_layers"][l].astype(np.float64)
            b = rq["saved_layers"][l].astype(np.float64)
            d = a - b
            den = float(np.linalg.norm(b))
            layer_hidden.append({
                "layer": l,
                "rms_rel": float(np.linalg.norm(d) / (den + 1e-30)),
                "cosine": float(np.sum(a * b) / (np.linalg.norm(a) * den + 1e-30)),
                "hidden_rms_q8": float(np.sqrt(np.mean(b * b))),
                "hidden_rms_w4": float(np.sqrt(np.mean(a * a))),
            })
        # projection error grouped by projection (mean over layers), plus per-layer details
        proj_err = rq["proj_errors"]
        proj_summary = {}
        for p in ("qkv", "o", "gate", "up", "down"):
            rows = [e for e in proj_err if e["projection"] == p]
            proj_summary[p] = {
                "rms_rel_mean": float(np.mean([e["rms_rel"] for e in rows])),
                "rms_rel_max": float(np.max([e["rms_rel"] for e in rows])),
                "cosine_mean": float(np.mean([e["cosine"] for e in rows])),
                "cosine_min": float(np.min([e["cosine"] for e in rows])),
                "max_abs_err_max": float(np.max([e["max_abs_err"] for e in rows])),
            }
        layerwise = {"window": 0, "hidden_state_error": layer_hidden,
                     "projection_error_by_projection": proj_summary,
                     "projection_error_per_layer": proj_err}
        log.line("layer hidden-state error (W4A16 vs Q8_ref):")
        for e in layer_hidden:
            log.line(f"  L{e['layer']:02d}: rms_rel={e['rms_rel']*100:.3f}% cosine={e['cosine']:.6f}")
        log.line("per-projection output error (W4A16 on same input vs Q8_ref):")
        for p, s in proj_summary.items():
            log.line(f"  {p:4s}: mean rms_rel={s['rms_rel_mean']*100:.3f}% max={s['rms_rel_max']*100:.3f}% "
                     f"cos={s['cosine_mean']:.6f} min_cos={s['cosine_min']:.6f} max_abs={s['max_abs_err_max']:.4f}")

        # ---- Sequence-level greedy agreement ----
        prompts = [
            "The capital of France is",
            "Once upon a time, a small robot lived in a workshop and learned to paint. One day,",
            "Explain in simple terms why the sky is blue:",
            "Write a Python function that adds two numbers:\n\ndef add(a, b):\n",
        ]
        seq_results = []
        log.line(f"sequence-level greedy evaluation ({len(prompts)} prompts x {args.gen_tokens} tokens):")
        for pi, prompt in enumerate(prompts):
            pids = tokenize_text(args.model, prompt)
            gens = {}
            for variant in ("q8", "w4"):
                ids = list(pids)
                gen = []
                dst = model.logits_q8 if variant == "q8" else model.logits_w4
                for _ in range(args.gen_tokens):
                    model.forward(variant, ids, dst)
                    tok = model.argmax_last(len(ids), dst)
                    ids.append(tok); gen.append(tok)
                gens[variant] = gen
            gq, gw = gens["q8"], gens["w4"]
            first_div = next((i for i, (a, b) in enumerate(zip(gq, gw)) if a != b), None)
            prefix = args.gen_tokens if first_div is None else first_div
            agree = sum(1 for a, b in zip(gq, gw) if a == b) / args.gen_tokens
            seq_results.append({
                "prompt_id": pi, "prompt": prompt, "prompt_tokens": len(pids),
                "q8_ids": gq, "w4_ids": gw,
                "first_divergence": first_div, "matching_prefix": prefix,
                "exact_match": first_div is None, "token_agreement": agree,
            })
            log.line(f"  prompt {pi}: prefix={prefix}/{args.gen_tokens} agree={agree*100:.1f}% "
                     f"first_div={first_div} q8={gq[:8]}... w4={gw[:8]}...")
        seq_summary = {
            "prompts": len(prompts), "gen_tokens": args.gen_tokens,
            "mean_matching_prefix": float(np.mean([r["matching_prefix"] for r in seq_results])),
            "mean_token_agreement": float(np.mean([r["token_agreement"] for r in seq_results])),
            "exact_matches": sum(1 for r in seq_results if r["exact_match"]),
        }
        log.line(f"SEQUENCE: mean prefix={seq_summary['mean_matching_prefix']:.1f}/{args.gen_tokens}, "
                 f"mean agreement={seq_summary['mean_token_agreement']*100:.1f}%, exact={seq_summary['exact_matches']}/{len(prompts)}")

        # ---- External cross-check: llama.cpp native Q8_0 under its own v1 protocol ----
        crosscheck = None
        if llama_ref is not None:
            log.line("cross-checking Q8_ref forward against llama.cpp native Q8_0 ...")
            ours = harness_llama_protocol(model, ids_all, n_windows, args.context, log)
            ref = llama_ref["cumulative_ppl"]
            rel = [abs(a - b) / b * 100.0 for a, b in zip(ours["cumulative_ppl"], ref)]
            final_rel = abs(ours["final_ppl"] - llama_ref["final_ppl"]) / llama_ref["final_ppl"] * 100.0
            crosscheck = {
                "protocol": ("llama.cpp v1 perplexity protocol: per-window first token replaced with BOS; "
                             "only last 1023 predictions per 2048-token window scored"),
                "reference": "llama.cpp 1.2.0-dev build 13599 llama-perplexity, native Q8_0 kernels",
                "llama_cpp_command": llama_ref["command"],
                "llama_cpp_cumulative_ppl": ref,
                "harness_cumulative_ppl": ours["cumulative_ppl"],
                "cumulative_rel_diff_pct": rel,
                "max_cumulative_rel_diff_pct": max(rel),
                "final_harness_ppl": ours["final_ppl"],
                "final_llama_cpp_ppl": llama_ref["final_ppl"],
                "final_rel_diff_pct": final_rel,
                "passed": final_rel <= 0.5 and max(rel) <= 0.5,
            }
            log.line(f"CROSS-CHECK: final PPL harness={ours['final_ppl']:.4f} vs llama.cpp="
                     f"{llama_ref['final_ppl']:.4f} (max cumulative rel diff {max(rel):.3f}%); "
                     f"passed={crosscheck['passed']}")

        report = {
            "format": "bloodplugs.w4a16-model-quality-report",
            "schema_version": 1,
            "method": "native HIP/Blood (no torch)",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": {
                "name": "Llama 3.2 1B Instruct", "file": str(model_path),
                "sha256": sha256_file(model_path), "file_size": model_path.stat().st_size,
                "weight_quant": "Q8_0", "layers": LAYERS, "hidden": HIDDEN, "ffn": FFN,
                "heads": NH, "kv_heads": NKV, "head_dim": HD, "vocab": VOCAB,
            },
            "variants": {
                "q8_reference": "Q8_0 GGUF weights dequantised to FP16; all projections run via bloodplugs dev_gemm_f16",
                "w4a16": "symmetric mode 1 G=32 on all 16 layers' qkv/o/gate/up/down projections; canonical pair-interleaved packing + fp16 transposed scales; dequantised matmul via bloodplugs dev_gemm_w4a16_ex; embeddings/LM head/norms kept Q8_0-dequantised FP16",
            },
            "corpus": corpus,
            "evaluation": {"tokens_budget": args.tokens, "context": args.context,
                           "windows": n_windows, "predicted_tokens": eval_tokens,
                           "window_scheme": "non-overlapping 2048-token windows from the BOS-tokenized WikiText-2 test split; each window predicts positions 1..2047"},
            "perplexity_and_distribution": ppl,
            "layerwise": layerwise,
            "sequence_level": {"summary": seq_summary, "results": seq_results},
            "external_reference_check": crosscheck,
            "provenance": {
                "gpu": "AMD Radeon RX 6700 XT gfx1031",
                "toolchain": "ROCm 10, AMD clang 24.0.0git; bloodplugs.dll; kernels/w4a16_eval_ops.hip; llama.cpp llama-tokenize 1.2.0-dev build 13599",
                "harness": "tests/w4a16_quality_native.py",
                "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                                             capture_output=True, text=True).stdout.strip() or "unknown",
            },
        }
        rp = Path(args.report)
        if not rp.is_absolute(): rp = ROOT / rp
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        log.line(f"wrote report {rp}")
        log.line(f"done in {time.time()-t_start:.1f}s")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
