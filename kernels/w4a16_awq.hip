// W4A16 experimental AWQ variant: C[M,N] f32 = (A_fp16[M,K] * inv_scale[K]) @ dequant(W_u4[N,K])^T
// Isolated evaluator/experimental module; compiled separately from the production
// W4A16 blob (src/w4a16_blob.blood) and production INT4 blob. Scaling is fused
// into activation staging (no separate activation-scale kernel); fp16 multiply
// rounding matches a separate fp16 activation-scale pass bit-for-bit.
// Original W4A16 baseline comment follows:
//   C[M,N] f32 = A_fp16[M,K] @ dequant(W_u4[N,K])^T
//
// Isolated experiment implementing docs/W4A16-SPEC.md Phase 1 (NOT embedded
// in the production blob):
//   W4A16_GEMM_64x64_G32: 64x64 tile, 128 threads (4 wave32, 2x2 waves of
//   32x32), lane tile 4x8 = 32 FP32 accumulators, BK=32 fp16 K elements
//   (16 k-pairs), LDS sA/sB [2][16][68] dwords (17,408 B), one s_barrier per
//   K stage, double buffered.
//
// Weight format (canonical pair-interleaved, G=32):
//   W rows: N rows, K/2 packed bytes per row. Each 32-bit dword holds 8
//   consecutive K nibbles u[k0..k7] at bit positions:
//     bits 0-3 = k0, 4-7 = k2, 8-11 = k4, 12-15 = k6,
//     bits 16-19 = k1, 20-23 = k3, 24-27 = k5, 28-31 = k7.
//   So after shifting a dword right by 4*p, ((t & 0x000F000F) | 0x64006400)
//   gives packed fp16 (1024 + k_{2p}, 1024 + k_{2p+1}), one 32-bit register
//   holding the adjacent K-pair consumed by v_dot2_f32_f16.
//   Signed two's-complement storage (mode 2) is converted to offset-binary by
//   XOR-ing each dword with 0x88888888 (q -> q + 8) before extraction.
//
// Scale/zero metadata layout (transposed, coalesced for the tile loader):
//   scales[g * N + n] and zeros[g * N + n], fp16, g = 0 .. K/32 - 1.
//   Dequant semantics: w_f16 = rn_f16(scale * (u - z)) with integer z in
//   [0,15] (exact fp16 integer subtraction; single RN fp16 multiply).
//   flags:
//     0 = unsigned nibble u, zero point z from zeros (transposed fp16)
//     1 = symmetric offset-binary, fixed z = 8, zeros not read (may be NULL)
//     2 = signed two's-complement nibbles, zeros holds offset-binary z =
//         zero_signed + 8 (symmetric signed uses z = 8)
//
// Preconditions (host enforced): K % 32 == 0, K >= 32, M/N >= 1,
// A row stride K*2 bytes 16-byte aligned (A pointer 16B aligned), W rows
// K/2 bytes 8-byte aligned, scales/zeros pointers aligned to 2 bytes.
// All loads and stores are guarded for ragged M/N; only K is assumed
// stage-aligned. No atomics, no GDS/GWS.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define W4_BM 64
#define W4_BN 64
#define W4_STRIDE 68
#define W4_BK 32
#define W4_KP (W4_BK / 2)   // 16 k-pairs

static __device__ __forceinline__ __half2 w4_as_h2(uint32_t v) {
    return *reinterpret_cast<__half2*>(&v);
}

static __device__ __forceinline__ uint32_t w4_pk_add(uint32_t a, uint32_t b) {
    __half2 r = __hadd2(w4_as_h2(a), w4_as_h2(b));
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t w4_pk_mul(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(w4_as_h2(a), w4_as_h2(b));
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t w4_splat16(uint16_t bits) {
    return static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
}

// FP16 bits of -(1024 + z) where z is an integer-valued finite fp16 in [0,15].
static __device__ __forceinline__ uint32_t w4_off_splat_from_zero_bits(uint16_t zbits) {
    __half zh = *reinterpret_cast<__half*>(&zbits);
    const float off = -(1024.0f + __half2float(zh));
    __half oh = __float2half(off);
    uint16_t ob = *reinterpret_cast<uint16_t*>(&oh);
    return w4_splat16(ob);
}

// One dequantised K-pair: t already shifted so mask picks (k_even, k_odd).
static __device__ __forceinline__ uint32_t w4_deq_pair(
        uint32_t t, uint32_t off_splat, uint32_t scale_splat) {
    uint32_t v = (t & 0x000F000Fu) | 0x64006400u;
    v = w4_pk_add(v, off_splat);
    v = w4_pk_mul(v, scale_splat);
    return v;
}

// Cache-aware tile swizzle (same as production gemm.hip).
static __device__ __forceinline__ void w4_tile_coords(
        uint32_t group_m, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * W4_BN;
        tile_m = static_cast<int>(blockIdx.y) * W4_BM;
        return;
    }
    if (gm > gridDim.y) gm = gridDim.y;
    uint32_t group_size = gm * gridDim.x;
    uint32_t group_id = pid / group_size;
    uint32_t first_m = group_id * gm;
    uint32_t group_m_actual = gridDim.y - first_m;
    if (group_m_actual > gm) group_m_actual = gm;
    uint32_t in_group = pid - group_id * group_size;
    uint32_t tm = first_m + (in_group % group_m_actual);
    uint32_t tn = in_group / group_m_actual;
    tile_m = static_cast<int>(tm) * W4_BM;
    tile_n = static_cast<int>(tn) * W4_BN;
}

// Stage loader:
//   A: 128 threads, 2 chunks each (8 dwords), identical mapping to the
//      production f16 kernel: chunk c -> row c>>2, kp0=(c&3)*4.
//   W: 128 threads, each handles half of one N row (2 packed dwords = 16
//      weights = 8 k-pairs); thread tid -> brow=tid>>1, bhalf=tid&1.
//   Scale/zero are read from transposed metadata [G, N] at group ks.
template <int MODE>
static __device__ __forceinline__ void load_stage_w4(
        const __half* __restrict__ A, const __half* __restrict__ inv_scale,
        const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        int M, int N, int K, int tile_m, int tile_n, int ks, int tid,
        uint32_t* ra, uint32_t* wp, uint32_t& scale_splat, uint32_t& off_splat) {
    const int k0 = ks * W4_BK;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int kk = k0 + kp0 * 2;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const __half* ar = A + static_cast<size_t>(tile_m + row) * K;
            va = *reinterpret_cast<const uint4*>(ar + kk);
            const uint4 vs = *reinterpret_cast<const uint4*>(inv_scale + kk);
            va.x = w4_pk_mul(va.x, vs.x);
            va.y = w4_pk_mul(va.y, vs.y);
            va.z = w4_pk_mul(va.z, vs.z);
            va.w = w4_pk_mul(va.w, vs.w);
        }
        ra[it * 4 + 0] = va.x;
        ra[it * 4 + 1] = va.y;
        ra[it * 4 + 2] = va.z;
        ra[it * 4 + 3] = va.w;
    }

    const int brow = tid >> 1;
    const int bhalf = tid & 1;
    uint32_t w0 = 0u, w1 = 0u;
    uint32_t sc_s = 0u, off_s = 0u;
    if (tile_n + brow < N) {
        const int gn = tile_n + brow;
        const uint8_t* wr = W + static_cast<size_t>(gn) * (K / 2) +
                            static_cast<size_t>(ks) * 16 + bhalf * 8;
        const uint2 wv = *reinterpret_cast<const uint2*>(wr);
        w0 = wv.x;
        w1 = wv.y;
        const uint16_t sb = scales[static_cast<size_t>(ks) * N + gn];
        sc_s = w4_splat16(sb);
        if (MODE == 1) {
            off_s = 0xE408E408u;  // fp16 -(1024 + 8) = -1032 in both halves
        } else {
            const uint16_t zb = zeros[static_cast<size_t>(ks) * N + gn];
            off_s = w4_off_splat_from_zero_bits(zb);
        }
    }
    wp[0] = w0;
    wp[1] = w1;
    scale_splat = sc_s;
    off_splat = off_s;
}

// Store staged A and dequantised B into LDS buffer `buf`.
//   A: identical to f16 store_lds_f16.
//   B: thread's 2 packed dwords -> 8 packed fp16 K-pair dwords:
//      dword q (global stage dword bhalf*2+q) covers kp base
//      bhalf*8 + q*4, pair p=0..3 -> kp base+p.
template <int MODE>
static __device__ __forceinline__ void store_lds_w4(
        uint32_t (*sA)[W4_KP][W4_STRIDE], uint32_t (*sB)[W4_KP][W4_STRIDE],
        int buf, int tid, const uint32_t* ra, const uint32_t* wp,
        uint32_t scale_splat, uint32_t off_splat) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][row] = ra[it * 4 + j];
        }
    }

    const int brow = tid >> 1;
    const int bhalf = tid & 1;
    const int kp_base = bhalf * 8;
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint32_t x = wp[q];
        if (MODE == 2) x ^= 0x88888888u;
        const int kp0 = kp_base + q * 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t t = (p == 0) ? x : (x >> (4 * p));
            sB[buf][kp0 + p][brow] = w4_deq_pair(t, off_splat, scale_splat);
        }
    }
}

static __device__ __forceinline__ void compute_w4_f16(
        uint32_t (*sA)[W4_KP][W4_STRIDE], uint32_t (*sB)[W4_KP][W4_STRIDE], int buf,
        int rm, int cn, float (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < W4_KP; ++kp) {
        const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm]);
        const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn]);
        const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + 4]);
        const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[i][j] = __builtin_amdgcn_fdot2(
                    w4_as_h2(av[i]), w4_as_h2(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <int MODE>
static __device__ __forceinline__ void gemm_nt_w4a16_body(
        const __half* __restrict__ A, const __half* __restrict__ inv_scale,
        const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        float* __restrict__ C,
        uint32_t (*sA)[W4_KP][W4_STRIDE], uint32_t (*sB)[W4_KP][W4_STRIDE],
        int M, int N, int K, uint64_t group_m) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave & 1;
    const int wave_n = wave >> 1;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 32 + lane_m * 4;
    const int cn = wave_n * 32 + lane_n * 8;

    int tile_m = 0, tile_n = 0;
    w4_tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    uint32_t ra[8], wp[2], scale_s, off_s;
    const int k_stages = K / W4_BK;

    load_stage_w4<MODE>(A, inv_scale, W, scales, zeros, M, N, K, tile_m, tile_n, 0, tid,
                        ra, wp, scale_s, off_s);
    store_lds_w4<MODE>(sA, sB, 0, tid, ra, wp, scale_s, off_s);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        load_stage_w4<MODE>(A, inv_scale, W, scales, zeros, M, N, K, tile_m, tile_n,
                            ks + 1, tid, ra, wp, scale_s, off_s);
        compute_w4_f16(sA, sB, cur, rm, cn, acc);
        store_lds_w4<MODE>(sA, sB, nxt, tid, ra, wp, scale_s, off_s);
        __syncthreads();
    }
    compute_w4_f16(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            float* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_w4a16_awq_kernel(const __half* __restrict__ A,
                              const uint8_t* __restrict__ W,
                              const __half* __restrict__ scales,
                              const __half* __restrict__ zeros,
                              const __half* __restrict__ inv_scale,
                              float* __restrict__ C,
                              uint64_t M64, uint64_t N64, uint64_t K64,
                              uint64_t group_m64, uint64_t flags64) {
    __shared__ __align__(16) uint32_t sA[2][W4_KP][W4_STRIDE];
    __shared__ __align__(16) uint32_t sB[2][W4_KP][W4_STRIDE];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(scales);
    const uint16_t* zr = reinterpret_cast<const uint16_t*>(zeros);
    switch (static_cast<unsigned>(flags64) & 3u) {
        case 0u:
            gemm_nt_w4a16_body<0>(A, inv_scale, W, sc, zr, C, sA, sB, M, N, K, group_m64);
            break;
        case 1u:
            gemm_nt_w4a16_body<1>(A, inv_scale, W, sc, zr, C, sA, sB, M, N, K, group_m64);
            break;
        default:
            gemm_nt_w4a16_body<2>(A, inv_scale, W, sc, zr, C, sA, sB, M, N, K, group_m64);
            break;
    }
}

// ===========================================================================
// W4A16 decode GEMV / batched GEMV (MT = padded M in {1,2,4,8})
// ===========================================================================
// One wave (32 lanes) per output N row, 128 threads (4 waves) per block,
// grid-stride over rows (same launch geometry as production gemv_nt_f16).
// Each lane loads uint4 = 16 packed weight bytes = 32 int4 weights = one
// G=32 group per chunk c (K elements 32c..32c+31). The 4 packed dwords are
// dequantised to 16 packed FP16 K-pairs (4 per dword) and consumed by
// v_dot2_f32_f16 against the activation K-pairs for all MT tokens.
//
// Activation staging in dynamic LDS is swizzled per 1024-K-element block
// (512 half2 dwords) so lane l's quad q read is a conflict-free contiguous
// uint4 at offset blk*512 + q*128 + l*4 (no padding; MT=8, K=4096 exactly
// 64 KiB). Original activation dword j -> block j>>9, within block:
// lane = (j&511)>>4, q = (j&15)>>2, sub = j&3, dest = blk*512 + q*128 +
// lane*4 + sub. Tail blocks are padded to a full 512-dword block in LDS;
// lanes with no chunk (c >= K/32) keep acc=0 and skip loads.
//
// Metadata is the same transposed [K/32, N] fp16 layout as the GEMM kernel:
// scales[c*N + row], zeros[c*N + row] (NULL/ignored for symmetric mode 1).
// Preconditions: K % 32 == 0, K >= 32, MT * padded_kd * 4 <= 65536,
// X/W rows 16-byte aligned (K % 32 implies row stride alignment), scales/
// zeros 2-byte aligned, 4-kind flags same as gemm_nt_w4a16_kernel.
// Output Y is FP32 [M,N]; no intermediate FP16 weight matrix, no atomics.

template <int MT, int MODE>
static __device__ __forceinline__ void gemv_w4_body(
        const __half* __restrict__ X, const __half* __restrict__ inv_scale,
        const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        float* __restrict__ Y, uint32_t* sx, int M, int N, int K, int meta_row) {
    const int kd = K / 2;                  // half2 dwords per activation row
    const int k_blocks = (kd + 511) >> 9;  // 1024-K-element swizzle blocks
    const int padded_kd = k_blocks << 9;
    const int tid = threadIdx.x;

    // Stage activations into the swizzled LDS layout (MT rows; padded rows 0).
    for (int i = tid; i < MT * kd; i += 128) {
        const int m = i / kd;
        const int j = i - m * kd;
        uint32_t v = 0u;
        if (m < M) {
            v = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(X) +
                static_cast<size_t>(m) * K * 2 + static_cast<size_t>(j) * 4);
            const uint32_t sv = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(inv_scale) + static_cast<size_t>(j) * 4);
            v = w4_pk_mul(v, sv);
        }
        const int blk = j >> 9;
        const int r = j & 511;
        const int lane_j = r >> 4;
        const int local = r & 15;
        const int q = local >> 2;
        const int sub = local & 3;
        sx[m * padded_kd + (blk << 9) + (q << 7) + (lane_j << 2) + sub] = v;
    }
    __syncthreads();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = gridDim.x * 4;
    const int nchunks = K >> 5;  // G=32 groups per row

    for (int row = blockIdx.x * 4 + wave; row < N; row += nwarps) {
        const uint8_t* wrow = W + static_cast<size_t>(row) * (K / 2);
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        for (int t = 0; t < k_blocks; ++t) {
            const int c = (t << 5) + lane;
            if (c < nchunks) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wrow + c * 16);
                const size_t midx = meta_row
                    ? static_cast<size_t>(row) * nchunks + c
                    : static_cast<size_t>(c) * N + row;
                const uint16_t sb = scales[midx];
                const uint32_t sc_s = w4_splat16(sb);
                uint32_t off_s;
                if (MODE == 1) {
                    off_s = 0xE408E408u;
                } else {
                    const uint16_t zb = zeros[midx];
                    off_s = w4_off_splat_from_zero_bits(zb);
                }
                const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
                const int abase = (t << 9) + (lane << 2);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t x = wd[q];
                    if (MODE == 2) x ^= 0x88888888u;
                    uint32_t dq[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t tt = (p == 0) ? x : (x >> (4 * p));
                        dq[p] = w4_deq_pair(tt, off_s, sc_s);
                    }
                    const int aoff = abase + (q << 7);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(
                            &sx[m * padded_kd + aoff]);
                        acc[m] = __builtin_amdgcn_fdot2(
                            w4_as_h2(dq[0]), w4_as_h2(xv.x), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(
                            w4_as_h2(dq[1]), w4_as_h2(xv.y), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(
                            w4_as_h2(dq[2]), w4_as_h2(xv.z), acc[m], false);
                        acc[m] = __builtin_amdgcn_fdot2(
                            w4_as_h2(dq[3]), w4_as_h2(xv.w), acc[m], false);
                    }
                }
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] += __shfl_xor(acc[m], off);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) Y[static_cast<size_t>(m) * N + row] = acc[m];
            }
        }
    }
}

#define GEMV_W4_DISPATCH_MODE(MODE)                                                               \
    switch (mt_sel) {                                                                             \
        case 1: gemv_w4_body<1, MODE>(X, inv_scale, W, sc, zr, Y, sx, M, N, K, meta_row); break;  \
        case 2: gemv_w4_body<2, MODE>(X, inv_scale, W, sc, zr, Y, sx, M, N, K, meta_row); break;  \
        case 4: gemv_w4_body<4, MODE>(X, inv_scale, W, sc, zr, Y, sx, M, N, K, meta_row); break;  \
        default: gemv_w4_body<8, MODE>(X, inv_scale, W, sc, zr, Y, sx, M, N, K, meta_row); break; \
    }

extern "C" __global__ __launch_bounds__(128)
void gemv_nt_w4a16_awq_kernel(const __half* __restrict__ X,
                              const uint8_t* __restrict__ W,
                              const __half* __restrict__ scales,
                              const __half* __restrict__ zeros,
                              const __half* __restrict__ inv_scale,
                              float* __restrict__ Y,
                              uint64_t M64, uint64_t N64, uint64_t K64,
                              uint64_t flags64) {
    extern __shared__ uint32_t sx[];
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(scales);
    const uint16_t* zr = reinterpret_cast<const uint16_t*>(zeros);
    const int mt_sel = (M <= 1) ? 1 : ((M <= 2) ? 2 : ((M <= 4) ? 4 : 8));
    const int meta_row = static_cast<int>((flags64 >> 2) & 1u);  // 0=transposed [G,N], 1=row-major [N,G]
    switch (static_cast<unsigned>(flags64) & 3u) {
        case 0u: GEMV_W4_DISPATCH_MODE(0) break;
        case 1u: GEMV_W4_DISPATCH_MODE(1) break;
        default: GEMV_W4_DISPATCH_MODE(2) break;
    }
}
