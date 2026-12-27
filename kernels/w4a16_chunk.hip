// W4A16 M=8 chunked activation-staging experiment (isolated; NOT embedded).
//
// Replaces the full-K activation LDS staging of gemv_nt_w4a16_kernel with a
// single-buffered K-chunked loop:
//   stage one KCHUNK activation slice -> barrier -> process weights for that
//   slice into persistent FP32 accumulators -> barrier before overwriting LDS.
// Fixed MT=8 tokens (padded rows >= M are zero) and RB=4 rows per wave so the
// block covers 16 output rows (grid.x = ceil(N/16)); this keeps activation
// staging reuse equal to the existing grid=256 full-K kernel at N=4096 while
// shrinking dynamic LDS from 64 KiB (KCHUNK=4096) to:
//   KCHUNK 256 -> 4 KiB, 512 -> 8 KiB, 1024 -> 16 KiB, 2048 -> 32 KiB.
//
// Activation swizzle per chunk (D = KCHUNK/2 half2 dwords, S = D/32):
//   source dword j -> lane = j/S, local = j%S, q = local>>2, sub = local&3
//   dest = m*D + q*128 + lane*4 + sub. Each activation quad load is a
//   conflict-free ds_read_b128 at q*128 + lane*4.
// Weight mapping per lane (S bytes per lane = S/4 packed dwords = S/4 quads):
//   KCHUNK>=1024 (S>=16): GP = S/16 contiguous groups per lane; lane l group
//     gg = chunk_group_base + l*GP + gg, one uint4 (16 B) per group; quad
//     index = gg*4 + t for dword t=0..3.
//   KCHUNK=512 (S=8): 2 lanes/group, uint2 (8 B), scale/zero shared by 2 lanes.
//   KCHUNK=256 (S=4): 4 lanes/group, uint32 (4 B), scale/zero shared by 4 lanes.
// Three quantisation modes and both metadata layouts (flags bit 2 = row-major)
// are preserved; FP32 accumulation and dequant semantics are identical to the
// existing GEMV kernel. Preconditions: 1 <= M <= 8, K % 32 == 0, K >= 32.
// No atomics, no GDS/GWS.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define CH_MT 8
#define CH_RB 4
#define CH_THREADS 128
#define CH_WAVES 4

static __device__ __forceinline__ __half2 ch_as_h2(uint32_t v) {
    return *reinterpret_cast<__half2*>(&v);
}

static __device__ __forceinline__ uint32_t ch_pk_add(uint32_t a, uint32_t b) {
    __half2 r = __hadd2(ch_as_h2(a), ch_as_h2(b));
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t ch_pk_mul(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(ch_as_h2(a), ch_as_h2(b));
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t ch_splat16(uint16_t bits) {
    return static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
}

static __device__ __forceinline__ uint32_t ch_off_splat_from_zero_bits(uint16_t zbits) {
    __half zh = *reinterpret_cast<__half*>(&zbits);
    const float off = -(1024.0f + __half2float(zh));
    __half oh = __float2half(off);
    uint16_t ob = *reinterpret_cast<uint16_t*>(&oh);
    return ch_splat16(ob);
}

static __device__ __forceinline__ uint32_t ch_deq_pair(
        uint32_t t, uint32_t off_splat, uint32_t scale_splat) {
    uint32_t v = (t & 0x000F000Fu) | 0x64006400u;
    v = ch_pk_add(v, off_splat);
    v = ch_pk_mul(v, scale_splat);
    return v;
}

template <int MODE>
static __device__ __forceinline__ void ch_deq_dword(
        uint32_t x, uint32_t off_s, uint32_t sc_s, uint32_t dq[4]) {
    if (MODE == 2) x ^= 0x88888888u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t t = (p == 0) ? x : (x >> (4 * p));
        dq[p] = ch_deq_pair(t, off_s, sc_s);
    }
}

template <int D>
static __device__ __forceinline__ void ch_dot_quad(
        const uint32_t dq[4], const uint32_t* sx, int aoff, float* acc) {
    #pragma unroll
    for (int m = 0; m < CH_MT; ++m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(&sx[m * D + aoff]);
        acc[m] = __builtin_amdgcn_fdot2(ch_as_h2(dq[0]), ch_as_h2(xv.x), acc[m], false);
        acc[m] = __builtin_amdgcn_fdot2(ch_as_h2(dq[1]), ch_as_h2(xv.y), acc[m], false);
        acc[m] = __builtin_amdgcn_fdot2(ch_as_h2(dq[2]), ch_as_h2(xv.z), acc[m], false);
        acc[m] = __builtin_amdgcn_fdot2(ch_as_h2(dq[3]), ch_as_h2(xv.w), acc[m], false);
    }
}

template <int KCHUNK, int MODE>
static __device__ __forceinline__ void gemv_w4_chunk_body(
        const __half* __restrict__ X, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        float* __restrict__ Y, uint32_t* sx, int M, int N, int K, int meta_row) {
    constexpr int D = KCHUNK / 2;        // half2 activation dwords per token/chunk
    constexpr int S = KCHUNK / 64;       // activation dwords (and weight bytes) per lane
    constexpr int PDW = S / 4;           // packed weight dwords == activation quads per lane
    constexpr int GP = (S >= 16) ? (S / 16) : 1;
    constexpr int LPG = (S < 16) ? (16 / S) : 1;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_base = static_cast<int>(blockIdx.x) * (CH_WAVES * CH_RB);
    const int row0 = row_base + wave * CH_RB;
    const int total_groups = K / 32;
    const int chunk_groups = KCHUNK / 32;
    const int num_chunks = (K + KCHUNK - 1) / KCHUNK;

    float acc[CH_RB][CH_MT];
    #pragma unroll
    for (int rr = 0; rr < CH_RB; ++rr)
        #pragma unroll
        for (int m = 0; m < CH_MT; ++m) acc[rr][m] = 0.0f;

    for (int ci = 0; ci < num_chunks; ++ci) {
        const int chunk_k = ci * KCHUNK;
        const int cgroup_base = ci * chunk_groups;
        const int remaining_groups = total_groups - cgroup_base;
        const int valid_groups = remaining_groups < chunk_groups ? remaining_groups : chunk_groups;
        const int valid_dwords = valid_groups * 16;

        // ---- Stage this K chunk of all CH_MT activation rows into LDS ----
        const size_t chunk_byte = static_cast<size_t>(chunk_k) * 2;
        #pragma unroll
        for (int m = 0; m < CH_MT; ++m) {
            const uint8_t* xrow = reinterpret_cast<const uint8_t*>(X) +
                                  static_cast<size_t>(m) * K * 2 + chunk_byte;
            for (int j = tid; j < D; j += CH_THREADS) {
                if (j < valid_dwords) {
                    uint32_t v = 0u;
                    if (m < M) {
                        v = *reinterpret_cast<const uint32_t*>(xrow + static_cast<size_t>(j) * 4);
                    }
                    const int lane_j = j / S;
                    const int local = j - lane_j * S;
                    const int q = local >> 2;
                    const int sub = local & 3;
                    sx[m * D + (q << 7) + (lane_j << 2) + sub] = v;
                }
            }
        }
        __syncthreads();

        // ---- Process packed weight groups for this chunk into accumulators ----
        #pragma unroll
        for (int rr = 0; rr < CH_RB; ++rr) {
            const int row = row0 + rr;
            if (row < N) {
                const uint8_t* wrow = W + static_cast<size_t>(row) * (K / 2);
                if (S >= 16) {
                    #pragma unroll
                    for (int gg = 0; gg < GP; ++gg) {
                        const int g = cgroup_base + lane * GP + gg;
                        if (g < total_groups) {
                            const uint4 wv = *reinterpret_cast<const uint4*>(
                                wrow + chunk_k / 2 + lane * S + gg * 16);
                            const size_t midx = meta_row
                                ? static_cast<size_t>(row) * total_groups + g
                                : static_cast<size_t>(g) * N + row;
                            const uint32_t sc_s = ch_splat16(scales[midx]);
                            uint32_t off_s;
                            if (MODE == 1) {
                                off_s = 0xE408E408u;
                            } else {
                                off_s = ch_off_splat_from_zero_bits(zeros[midx]);
                            }
                            const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                uint32_t dq[4];
                                ch_deq_dword<MODE>(wd[t], off_s, sc_s, dq);
                                const int quad = gg * 4 + t;
                                ch_dot_quad<D>(dq, sx, (quad << 7) + (lane << 2), acc[rr]);
                            }
                        }
                    }
                } else {
                    const int g = cgroup_base + lane / LPG;
                    if (g < total_groups) {
                        uint32_t packed[2];
                        if (S == 4) {
                            packed[0] = *reinterpret_cast<const uint32_t*>(
                                wrow + chunk_k / 2 + lane * S);
                        } else {
                            const uint2 u = *reinterpret_cast<const uint2*>(
                                wrow + chunk_k / 2 + lane * S);
                            packed[0] = u.x;
                            packed[1] = u.y;
                        }
                        const size_t midx = meta_row
                            ? static_cast<size_t>(row) * total_groups + g
                            : static_cast<size_t>(g) * N + row;
                        const uint32_t sc_s = ch_splat16(scales[midx]);
                        uint32_t off_s;
                        if (MODE == 1) {
                            off_s = 0xE408E408u;
                        } else {
                            off_s = ch_off_splat_from_zero_bits(zeros[midx]);
                        }
                        #pragma unroll
                        for (int d = 0; d < PDW; ++d) {
                            uint32_t dq[4];
                            ch_deq_dword<MODE>(packed[d], off_s, sc_s, dq);
                            ch_dot_quad<D>(dq, sx, (d << 7) + (lane << 2), acc[rr]);
                        }
                    }
                }
            }
        }
        if (ci + 1 < num_chunks) __syncthreads();
    }

    // ---- Reduce across lanes and store FP32 outputs ----
    #pragma unroll
    for (int rr = 0; rr < CH_RB; ++rr) {
        const int row = row0 + rr;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < CH_MT; ++m) acc[rr][m] += __shfl_xor(acc[rr][m], off);
        }
        if (lane == 0 && row < N) {
            #pragma unroll
            for (int m = 0; m < CH_MT; ++m) {
                if (m < M) Y[static_cast<size_t>(m) * N + row] = acc[rr][m];
            }
        }
    }
}

#define W4_CHUNK_KERNEL(NAME, KC)                                                           \
extern "C" __global__ __launch_bounds__(128)                                                \
void NAME(const __half* __restrict__ X, const uint8_t* __restrict__ W,                      \
          const __half* __restrict__ scales, const __half* __restrict__ zeros,              \
          float* __restrict__ Y, uint64_t M64, uint64_t N64, uint64_t K64,                  \
          uint64_t flags64) {                                                               \
    extern __shared__ uint32_t sx[];                                                        \
    const int M = static_cast<int>(M64);                                                    \
    const int N = static_cast<int>(N64);                                                    \
    const int K = static_cast<int>(K64);                                                    \
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(scales);                         \
    const uint16_t* zr = reinterpret_cast<const uint16_t*>(zeros);                          \
    const int meta_row = static_cast<int>((flags64 >> 2) & 1u);                             \
    switch (static_cast<unsigned>(flags64) & 3u) {                                          \
        case 0u: gemv_w4_chunk_body<KC, 0>(X, W, sc, zr, Y, sx, M, N, K, meta_row); break;  \
        case 1u: gemv_w4_chunk_body<KC, 1>(X, W, sc, zr, Y, sx, M, N, K, meta_row); break;  \
        default: gemv_w4_chunk_body<KC, 2>(X, W, sc, zr, Y, sx, M, N, K, meta_row); break;  \
    }                                                                                       \
}

W4_CHUNK_KERNEL(gemv_nt_w4a16_chunk256_kernel, 256)
W4_CHUNK_KERNEL(gemv_nt_w4a16_chunk512_kernel, 512)
W4_CHUNK_KERNEL(gemv_nt_w4a16_chunk1024_kernel, 1024)
W4_CHUNK_KERNEL(gemv_nt_w4a16_chunk2048_kernel, 2048)
