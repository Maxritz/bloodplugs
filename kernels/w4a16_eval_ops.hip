// Minimal HIP ops for the W4A16 model-quality evaluator (not production).
// Projections and LM head come from bloodplugs.dll device APIs; these kernels
// provide RMSNorm, Llama3 RoPE + head packing, causal softmax, SiLU-gate,
// residual add, embedding gather and logit statistics (NLL/KL/top-5).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

// One block (256 threads) per row.
extern "C" __global__ void eval_rmsnorm_kernel(const __half* x, const float* w, __half* y,
                                               uint64_t T, uint64_t H, float eps) {
    const uint64_t t = blockIdx.x;
    if (t >= T) return;
    const __half* xr = x + t * H;
    __half* yr = y + t * H;
    float s = 0.0f;
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __half2float(xr[i]);
        s += v * v;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)H + eps);
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) {
        yr[i] = __float2half(__half2float(xr[i]) * inv * w[i]);
    }
}

// One block (32 threads) per token. Lanelane h handles Q head h and K head h
// (K has 8 heads). qkv layout [T, (Hq + 2*Hkv)*D] FP32; outputs head-major
// FP16 qh [Hq, T, D], kh [Hkv, T, D]. RoPE is NeoX half-split.
extern "C" __global__ void eval_rope_pack_qk_kernel(const float* qkv, const float* inv_freq,
                                                    __half* qh, __half* kh,
                                                    uint64_t T, uint64_t Hq, uint64_t Hkv, uint64_t D) {
    const uint64_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t lane = threadIdx.x;
    const uint64_t stride = (Hq + 2 * Hkv) * D;
    const uint64_t half_d = D / 2;
    // GGUF/llama.cpp Llama uses RoPE type NORM: consecutive pairs (2i, 2i+1).
    for (uint64_t h = lane; h < Hq; h += 32) {
        const float* in = qkv + t * stride + h * D;
        __half* out = qh + (h * T + t) * D;
        for (uint64_t i = 0; i < half_d; ++i) {
            float s, c;
            sincosf((float)t * inv_freq[i], &s, &c);
            const uint64_t j = 2 * i;
            float a = in[j], b = in[j + 1];
            out[j] = __float2half(a * c - b * s);
            out[j + 1] = __float2half(b * c + a * s);
        }
    }
    for (uint64_t h = lane; h < Hkv; h += 32) {
        const float* in = qkv + t * stride + (Hq + h) * D;
        __half* out = kh + (h * T + t) * D;
        for (uint64_t i = 0; i < half_d; ++i) {
            float s, c;
            sincosf((float)t * inv_freq[i], &s, &c);
            const uint64_t j = 2 * i;
            float a = in[j], b = in[j + 1];
            out[j] = __float2half(a * c - b * s);
            out[j + 1] = __float2half(b * c + a * s);
        }
    }
}

// AWQ fusion helpers (evaluator-only; emulate the two fp16 roundings of the
// separate RMSNorm -> channel-scale path bit-for-bit).
extern "C" __global__ void eval_rmsnorm_scale_kernel(const __half* x, const float* w,
                                                     const __half* scale, __half* y,
                                                     uint64_t T, uint64_t H, float eps) {
    const uint64_t t = blockIdx.x;
    if (t >= T) return;
    const __half* xr = x + t * H;
    __half* yr = y + t * H;
    float s = 0.0f;
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __half2float(xr[i]);
        s += v * v;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)H + eps);
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) {
        float h = __half2float(__float2half(__half2float(xr[i]) * inv * w[i]));
        yr[i] = __float2half(h * __half2float(scale[i]));
    }
}

extern "C" __global__ void eval_rmsnorm_dual_scale_kernel(const __half* x, const float* w,
                                                          const __half* scale_a,
                                                          const __half* scale_b,
                                                          __half* ya, __half* yb,
                                                          uint64_t T, uint64_t H, float eps) {
    const uint64_t t = blockIdx.x;
    if (t >= T) return;
    const __half* xr = x + t * H;
    __half* yar = ya + t * H;
    __half* ybr = yb + t * H;
    float s = 0.0f;
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __half2float(xr[i]);
        s += v * v;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = s;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    float inv = rsqrtf(sh[0] / (float)H + eps);
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) {
        float h = __half2float(__float2half(__half2float(xr[i]) * inv * w[i]));
        yar[i] = __float2half(h * __half2float(scale_a[i]));
        ybr[i] = __float2half(h * __half2float(scale_b[i]));
    }
}

extern "C" __global__ void eval_store_head_scale_kernel(const float* head, const __half* scale,
                                                        __half* attn, uint64_t T,
                                                        uint64_t col, uint64_t H, uint64_t D) {
    const uint64_t n = T * D;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t t = idx / D;
        const uint64_t d = idx % D;
        float h = __half2float(__float2half(head[idx]));
        attn[t * H + col + d] = __float2half(h * __half2float(scale[col + d]));
    }
}

extern "C" __global__ void eval_silu_mul_scale_kernel(const float* gate, const float* up,
                                                      const __half* scale, __half* act,
                                                      uint64_t n, uint64_t k_mask) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        float h = __half2float(__float2half(s * up[i]));
        act[i] = __float2half(h * __half2float(scale[i & k_mask]));
    }
}

// qkv FP32 [T, (Hq+2Hkv)*D] -> vt FP16 [Hkv, D, T] (V transposed per KV head).
extern "C" __global__ void eval_v_transpose_kernel(const float* qkv, __half* vt,
                                                    uint64_t T, uint64_t Hq, uint64_t Hkv, uint64_t D) {
    const uint64_t n = T * Hkv * D;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t t = idx % T;
        const uint64_t rest = idx / T;
        const uint64_t d = rest % D;
        const uint64_t h = rest / D;
        const uint64_t stride = (Hq + 2 * Hkv) * D;
        vt[(h * D + d) * T + t] = __float2half(qkv[t * stride + (Hq + Hkv + h) * D + d]);
    }
}

// Causal softmax per row: scores FP32 [T,T] * scale -> probs FP16 [T,T].
extern "C" __global__ void eval_softmax_causal_kernel(const float* scores, __half* probs,
                                                       uint64_t T, float scale) {
    const uint64_t row = blockIdx.x;
    if (row >= T) return;
    const float* sr = scores + row * T;
    __half* pr = probs + row * T;
    __shared__ float sh[256];
    float mx = -INFINITY;
    for (uint64_t j = threadIdx.x; j <= row; j += blockDim.x) {
        float v = sr[j] * scale;
        if (v > mx) mx = v;
    }
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            float o = sh[threadIdx.x + off];
            if (o > sh[threadIdx.x]) sh[threadIdx.x] = o;
        }
        __syncthreads();
    }
    mx = sh[0];
    float sum = 0.0f;
    for (uint64_t j = threadIdx.x; j <= row; j += blockDim.x) {
        sum += expf(sr[j] * scale - mx);
    }
    __syncthreads();
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sh[0];
    for (uint64_t j = threadIdx.x; j < T; j += blockDim.x) {
        pr[j] = (j <= row) ? __float2half(expf(sr[j] * scale - mx) * inv) : __float2half(0.0f);
    }
}

// head FP32 [T,64] -> attn_out FP16 [T,H] columns [col, col+64).
extern "C" __global__ void eval_store_head_kernel(const float* head, __half* attn,
                                                   uint64_t T, uint64_t col, uint64_t H, uint64_t D) {
    const uint64_t n = T * D;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t t = idx / D;
        const uint64_t d = idx % D;
        attn[t * H + col + d] = __float2half(head[idx]);
    }
}

extern "C" __global__ void eval_silu_mul_kernel(const float* gate, const float* up, __half* act, uint64_t n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        act[i] = __float2half(s * up[i]);
    }
}

extern "C" __global__ void eval_residual_add_kernel(__half* x, const float* delta, uint64_t n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        x[i] = __float2half(__half2float(x[i]) + delta[i]);
    }
}

extern "C" __global__ void eval_embed_gather_kernel(const __half* table, const int32_t* ids,
                                                     __half* out, uint64_t T, uint64_t H) {
    const uint64_t t = blockIdx.x;
    if (t >= T) return;
    const __half* src = table + (uint64_t)ids[t] * H;
    __half* dst = out + t * H;
    for (uint64_t i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

// NLL/KL per prediction row. q, w FP32 [rows,V]; target ids[row+1] (ids[0] is
// BOS/start, row 0 predicts ids[1]). One block (256 threads) per row.
extern "C" __global__ void eval_logit_stats_kernel(const float* q, const float* w,
                                                    const int32_t* ids, uint64_t rows, uint64_t V,
                                                    float* nll_q, float* nll_w, float* kl) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const float* qr = q + row * V;
    const float* wr = w + row * V;
    __shared__ float sh0[256], sh1[256], sh2[256];
    float mq = -INFINITY, mw = -INFINITY;
    for (uint64_t v = threadIdx.x; v < V; v += blockDim.x) {
        float a = qr[v], b = wr[v];
        if (a > mq) mq = a;
        if (b > mw) mw = b;
    }
    sh0[threadIdx.x] = mq; sh1[threadIdx.x] = mw;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            if (sh0[threadIdx.x + off] > sh0[threadIdx.x]) sh0[threadIdx.x] = sh0[threadIdx.x + off];
            if (sh1[threadIdx.x + off] > sh1[threadIdx.x]) sh1[threadIdx.x] = sh1[threadIdx.x + off];
        }
        __syncthreads();
    }
    mq = sh0[0]; mw = sh1[0];
    float sq = 0.0f, sw = 0.0f, sd = 0.0f;
    for (uint64_t v = threadIdx.x; v < V; v += blockDim.x) {
        float a = qr[v], b = wr[v];
        float eq = expf(a - mq);
        sq += eq;
        sw += expf(b - mw);
        sd += eq * (a - b);
    }
    __syncthreads();
    sh0[threadIdx.x] = sq; sh1[threadIdx.x] = sw; sh2[threadIdx.x] = sd;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            sh0[threadIdx.x] += sh0[threadIdx.x + off];
            sh1[threadIdx.x] += sh1[threadIdx.x + off];
            sh2[threadIdx.x] += sh2[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int32_t tgt = ids[row + 1];
        const float lzq = logf(sh0[0]);
        const float lzw = logf(sh1[0]);
        const float logpq = qr[tgt] - mq - lzq;
        const float logpw = wr[tgt] - mw - lzw;
        nll_q[row] = -logpq;
        nll_w[row] = -logpw;
        float k = sh2[0] / sh0[0] - mq + mw - lzq + lzw;
        if (k < 0.0f && k > -1e-5f) k = 0.0f;
        kl[row] = k;
    }
}

// Top-5 token ids/values per logits row (one block of 256 per row; 5 scans).
extern "C" __global__ void eval_top5_kernel(const float* logits, uint64_t rows, uint64_t V,
                                            int32_t* top_ids, float* top_vals) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const float* base = logits + row * V;
    __shared__ float sval[256];
    __shared__ int32_t sidx[256];
    __shared__ int32_t chosen[5];
    if (threadIdx.x < 5) chosen[threadIdx.x] = -1;
    __syncthreads();
    for (int r = 0; r < 5; ++r) {
        float best = -INFINITY;
        int32_t bi = -1;
        for (uint64_t v = threadIdx.x; v < V; v += blockDim.x) {
            bool skip = false;
            for (int j = 0; j < r; ++j) if ((int32_t)v == chosen[j]) { skip = true; break; }
            if (skip) continue;
            float val = base[v];
            if (val > best || (val == best && (bi < 0 || (int32_t)v < bi))) { best = val; bi = (int32_t)v; }
        }
        sval[threadIdx.x] = best;
        sidx[threadIdx.x] = bi;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (threadIdx.x < off) {
                float ov = sval[threadIdx.x + off];
                int32_t oi = sidx[threadIdx.x + off];
                if (ov > sval[threadIdx.x] ||
                    (ov == sval[threadIdx.x] && (sidx[threadIdx.x] < 0 || (oi >= 0 && oi < sidx[threadIdx.x])))) {
                    sval[threadIdx.x] = ov;
                    sidx[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            chosen[r] = sidx[0];
            top_ids[row * 5 + r] = sidx[0];
            top_vals[row * 5 + r] = sval[0];
        }
        __syncthreads();
    }
}

// AWQ-style evaluator helper: dst[t,k] = rn_f16(src[t,k] * inv_scale[k]).
extern "C" __global__ void eval_channel_scale_copy_kernel(const __half* src,
                                                           const __half* inv_scale,
                                                           __half* dst,
                                                           uint64_t T, uint64_t K) {
    const uint64_t n = T * K;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t k = idx % K;
        dst[idx] = __float2half(__half2float(src[idx]) * __half2float(inv_scale[k]));
    }
}

// Per-row logit-distribution distortion statistics for W4A16 Quality v2.
// mean_abs/max_abs over all vocab; top1_abs/top5_abs over Q8 top-1/top-5 ids.
extern "C" __global__ void eval_logit_error_kernel(const float* q, const float* w,
                                                    const int32_t* top_q, uint64_t rows,
                                                    uint64_t V, float* mean_abs, float* max_abs,
                                                    float* top1_abs, float* top5_abs) {
    const uint64_t row = blockIdx.x;
    if (row >= rows) return;
    const float* qr = q + row * V;
    const float* wr = w + row * V;
    __shared__ float ssum[256];
    __shared__ float smax[256];
    float lsum = 0.0f, lmax = 0.0f;
    for (uint64_t v = threadIdx.x; v < V; v += blockDim.x) {
        const float d = fabsf(qr[v] - wr[v]);
        lsum += d;
        if (d > lmax) lmax = d;
    }
    ssum[threadIdx.x] = lsum;
    smax[threadIdx.x] = lmax;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            ssum[threadIdx.x] += ssum[threadIdx.x + off];
            if (smax[threadIdx.x + off] > smax[threadIdx.x])
                smax[threadIdx.x] = smax[threadIdx.x + off];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int32_t* tq = top_q + row * 5;
        mean_abs[row] = ssum[0] / (float)V;
        max_abs[row] = smax[0];
        float top1 = 0.0f, top5 = 0.0f;
        for (int j = 0; j < 5; ++j) {
            const int32_t id = tq[j];
            const float d = fabsf(qr[id] - wr[id]);
            if (j == 0) top1 = d;
            top5 += d;
        }
        top1_abs[row] = top1;
        top5_abs[row] = top5 / 5.0f;
    }
}

// W4A16 v5 outlier protection (evaluator-only): gather B input columns per row
// and add an fp16 GEMM residual correction into FP32 output.
extern "C" __global__ void eval_gather_cols_kernel(const __half* src, const int32_t* idx,
                                                    __half* dst, uint64_t M, uint64_t K,
                                                    uint64_t B) {
    const uint64_t n = M * B;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t m = i / B;
        const uint64_t b = i - m * B;
        dst[i] = src[m * K + (uint64_t)idx[b]];
    }
}

extern "C" __global__ void eval_add_f32_kernel(float* dst, const float* src, uint64_t n) {
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        dst[i] += src[i];
    }
}
