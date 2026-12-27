// Evaluator-only helper kernels for the Production INT4 c8 end-to-end model
// benchmark. NOT embedded in the production kernel blob; the production INT4
// GEMM/GEMV kernels (kernels/gemm.hip, src/kernel_blob.blood) are unchanged.
//
// Quantisation contract used by the benchmark (symmetric signed INT4):
//   weight W[N,K]: per-output-row scale sw[n] = max_k|W[n,k]| / 7,
//                  qw[n,k] = clamp(rint(W[n,k]/sw[n]), -7, 7)
//   activation X[T,K]: per-token scale sx[t] = max_k|X[t,k]| / 7,
//                  qx[t,k] = clamp(rint(X[t,k]/sx[t]), -7, 7)
//   packed signed two's-complement nibbles: low nibble = even k, high = odd k.
//   production GEMM: C_i32 = qx @ qw^T (exact signed INT4 -> INT32)
//   dequant: Y_f32[t,n] = C_i32[t,n] * sx[t] * sw[n]
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void eval_i4_quantize_rows_kernel(const __half* x, uint8_t* packed,
                                                         float* scales, uint64_t M, uint64_t K) {
    const uint64_t row = blockIdx.x;
    if (row >= M) return;
    const __half* xr = x + row * K;
    __shared__ float sh[256];
    float amax = 0.0f;
    for (uint64_t k = threadIdx.x; k < K; k += blockDim.x) {
        float v = fabsf(__half2float(xr[k]));
        if (v > amax) amax = v;
    }
    sh[threadIdx.x] = amax;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off && sh[threadIdx.x + off] > sh[threadIdx.x])
            sh[threadIdx.x] = sh[threadIdx.x + off];
        __syncthreads();
    }
    const float mx = sh[0];
    const float scale = mx > 0.0f ? mx / 7.0f : 1.0f;
    if (threadIdx.x == 0) scales[row] = scale;
    const uint64_t K2 = K / 2;
    uint8_t* dst = packed + row * K2;
    for (uint64_t i = threadIdx.x; i < K2; i += blockDim.x) {
        const uint64_t k = i * 2;
        int q0 = (int)rintf(__half2float(xr[k]) / scale);
        int q1 = (int)rintf(__half2float(xr[k + 1]) / scale);
        if (q0 < -7) q0 = -7;
        if (q0 > 7) q0 = 7;
        if (q1 < -7) q1 = -7;
        if (q1 > 7) q1 = 7;
        dst[i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

extern "C" __global__ void eval_i4_dequant_rows_kernel(const int32_t* c, const float* scale_x,
                                                        const float* scale_w, float* y,
                                                        uint64_t M, uint64_t N) {
    const uint64_t total = M * N;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        const uint64_t m = idx / N;
        const uint64_t n = idx - m * N;
        y[idx] = (float)c[idx] * scale_x[m] * scale_w[n];
    }
}
