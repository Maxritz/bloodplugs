// W4A16 small-M GEMM variants (isolated experiment; NOT embedded).
//
//   gemm_nt_w4a16_16x64_kernel : 16x64 tile, 32 threads = 1 wave, lane 4x8
//       = 32 FP32 accumulators (lane_m = lane>>3 0..3, lane_n = lane&7 0..7)
//       sA[2][16][20] (stride 20) = 2,560 B; sB[2][16][68] = 8,704 B;
//       total LDS 11,264 B. One thread stages 2 N rows (64 rows / 32 threads).
//   gemm_nt_w4a16_32x64_kernel : 32x64 tile, 64 threads = 2 waves, 1x2 waves
//       of 32x32, lane 4x8 = 32 accumulators.
//       sA[2][16][36] (stride 36) = 4,608 B; sB[2][16][68] = 8,704 B;
//       total LDS 13,312 B. One thread stages 1 N row (64 rows / 64 threads).
//
// Both preserve the existing W4A16 GEMM semantics: BK=32 (16 k-pairs), G=32,
// double-buffered LDS with one barrier per K stage (load next -> compute cur
// -> store next), fused dequant in the B staging path
// (v_and_or_b32 + v_pk_add_f16 + v_pk_mul_f16), three quantisation modes
// (0 unsigned, 1 symmetric z=8, 2 signed two's-complement XOR), both metadata
// layouts (flags bit 2: 0 = transposed [K/32,N], 1 = row-major [N,K/32]),
// FP32 accumulation, ragged M/N guards. Preconditions: K % 32 == 0, K >= 32.
// No atomics, no GDS/GWS.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define SM_KP 16
#define SM_STRIDE_B 68

static __device__ __forceinline__ __half2 sm_as_h2(uint32_t v) {
    return *reinterpret_cast<__half2*>(&v);
}

static __device__ __forceinline__ uint32_t sm_pk_add(uint32_t a, uint32_t b) {
    __half2 r = __hadd2(sm_as_h2(a), sm_as_h2(b));
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t sm_pk_mul(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(sm_as_h2(a), sm_as_h2(b));
    return *reinterpret_cast<uint32_t*>(&r);
}

static __device__ __forceinline__ uint32_t sm_splat16(uint16_t bits) {
    return static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << 16);
}

static __device__ __forceinline__ uint32_t sm_off_splat_from_zero_bits(uint16_t zbits) {
    __half zh = *reinterpret_cast<__half*>(&zbits);
    const float off = -(1024.0f + __half2float(zh));
    __half oh = __float2half(off);
    uint16_t ob = *reinterpret_cast<uint16_t*>(&oh);
    return sm_splat16(ob);
}

template <int MODE>
static __device__ __forceinline__ void sm_deq_dword(
        uint32_t x, uint32_t off_s, uint32_t sc_s, uint32_t dq[4]) {
    if (MODE == 2) x ^= 0x88888888u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t t = (p == 0) ? x : (x >> (4 * p));
        uint32_t v = (t & 0x000F000Fu) | 0x64006400u;
        v = sm_pk_add(v, off_s);
        v = sm_pk_mul(v, sc_s);
        dq[p] = v;
    }
}

static __device__ __forceinline__ void sm_tile_coords(
        uint32_t group_m, int BM, int BN, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * BN;
        tile_m = static_cast<int>(blockIdx.y) * BM;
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
    tile_m = static_cast<int>(tm) * BM;
    tile_n = static_cast<int>(tn) * BN;
}

template <int MODE, int STRIDE_A>
static __device__ __forceinline__ void sm_compute(
        uint32_t (*sA)[SM_KP][STRIDE_A], uint32_t (*sB)[SM_KP][SM_STRIDE_B], int buf,
        int rm, int cn, float (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < SM_KP; ++kp) {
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
                    sm_as_h2(av[i]), sm_as_h2(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <int MODE>
static __device__ __forceinline__ void sm_meta_load(
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        int row, int g, int N, int total_groups, int meta_row,
        uint32_t& sc_s, uint32_t& off_s) {
    const size_t midx = meta_row
        ? static_cast<size_t>(row) * total_groups + g
        : static_cast<size_t>(g) * N + row;
    sc_s = sm_splat16(scales[midx]);
    if (MODE == 1) {
        off_s = 0xE408E408u;
    } else {
        off_s = sm_off_splat_from_zero_bits(zeros[midx]);
    }
}

// ---------------------------------------------------------------------------
// 32x64: 64 threads = 2 waves (wave_n = wave 0/1), lane 4x8, stride A = 36
// ---------------------------------------------------------------------------
#define SM32_STRIDE_A 36

template <int MODE>
static __device__ __forceinline__ void sm32_load(
        const __half* __restrict__ A, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        int M, int N, int K, int tile_m, int tile_n, int ks, int tid,
        uint32_t* ra, uint32_t* wp, uint32_t& sc_s, uint32_t& off_s) {
    const int k0 = ks * 32;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 64;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int kk = k0 + kp0 * 2;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const __half* ar = A + static_cast<size_t>(tile_m + row) * K;
            va = *reinterpret_cast<const uint4*>(ar + kk);
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y;
        ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
    }
    const int brow = tid;  // 0..63: one full N row group per thread
    const int gn = tile_n + brow;
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    sc_s = 0u; off_s = 0u;
    if (gn < N) {
        const uint8_t* wr = W + static_cast<size_t>(gn) * (K / 2) +
                            static_cast<size_t>(ks) * 16;
        wv = *reinterpret_cast<const uint4*>(wr);
        sm_meta_load<MODE>(scales, zeros, gn, ks, N, K / 32, 0, sc_s, off_s);
    }
    wp[0] = wv.x; wp[1] = wv.y; wp[2] = wv.z; wp[3] = wv.w;
}

template <int MODE>
static __device__ __forceinline__ void sm32_store(
        uint32_t (*sA)[SM_KP][SM32_STRIDE_A], uint32_t (*sB)[SM_KP][SM_STRIDE_B],
        int buf, int tid, const uint32_t* ra, const uint32_t* wp,
        uint32_t sc_s, uint32_t off_s) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 64;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sA[buf][kp0 + j][row] = ra[it * 4 + j];
    }
    const int brow = tid;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        uint32_t dq[4];
        sm_deq_dword<MODE>(wp[d], off_s, sc_s, dq);
        #pragma unroll
        for (int p = 0; p < 4; ++p) sB[buf][d * 4 + p][brow] = dq[p];
    }
}

template <int MODE>
static __device__ __forceinline__ void sm32_body(
        const __half* __restrict__ A, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        float* __restrict__ C,
        uint32_t (*sA)[SM_KP][SM32_STRIDE_A], uint32_t (*sB)[SM_KP][SM_STRIDE_B],
        int M, int N, int K, uint64_t group_m, int meta_row) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int rm = (lane >> 2) * 4;
    const int cn = wave * 32 + (lane & 3) * 8;
    int tile_m = 0, tile_n = 0;
    sm_tile_coords(static_cast<uint32_t>(group_m), 32, 64, tile_m, tile_n);

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int k_stages = K / 32;
    uint32_t ra[8], wp[4], sc_s = 0u, off_s = 0u;

    // Metadata layout for 32x64 is fixed per launch: pass meta_row through.
    // Load uses template meta via a small shim to keep sm32_load compact.
    #define SM32_LOAD(KS, RA, WP, SC, OFF) do {                                   \
        const int _k0 = (KS) * 32;                                                \
        _Pragma("unroll")                                                         \
        for (int it = 0; it < 2; ++it) {                                          \
            const int c = tid + it * 64;                                          \
            const int row = c >> 2;                                               \
            const int kp0 = (c & 3) * 4;                                          \
            uint4 va = make_uint4(0u, 0u, 0u, 0u);                                \
            if (tile_m + row < M) {                                               \
                const __half* ar = A + static_cast<size_t>(tile_m + row) * K;     \
                va = *reinterpret_cast<const uint4*>(ar + _k0 + kp0 * 2);         \
            }                                                                     \
            (RA)[it * 4 + 0] = va.x; (RA)[it * 4 + 1] = va.y;                     \
            (RA)[it * 4 + 2] = va.z; (RA)[it * 4 + 3] = va.w;                     \
        }                                                                         \
        const int _brow = tid;                                                    \
        const int _gn = tile_n + _brow;                                           \
        uint4 _wv = make_uint4(0u, 0u, 0u, 0u);                                   \
        (SC) = 0u; (OFF) = 0u;                                                    \
        if (_gn < N) {                                                            \
            const uint8_t* wr = W + static_cast<size_t>(_gn) * (K / 2) +          \
                                static_cast<size_t>(KS) * 16;                     \
            _wv = *reinterpret_cast<const uint4*>(wr);                            \
            const size_t midx = meta_row                                          \
                ? static_cast<size_t>(_gn) * (K / 32) + (KS)                      \
                : static_cast<size_t>(KS) * N + _gn;                              \
            (SC) = sm_splat16(scales[midx]);                                      \
            if (MODE == 1) (OFF) = 0xE408E408u;                                   \
            else (OFF) = sm_off_splat_from_zero_bits(zeros[midx]);                \
        }                                                                         \
        (WP)[0] = _wv.x; (WP)[1] = _wv.y; (WP)[2] = _wv.z; (WP)[3] = _wv.w;       \
    } while (0)

    SM32_LOAD(0, ra, wp, sc_s, off_s);
    sm32_store<MODE>(sA, sB, 0, tid, ra, wp, sc_s, off_s);
    __syncthreads();
    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        SM32_LOAD(ks + 1, ra, wp, sc_s, off_s);
        sm_compute<MODE, SM32_STRIDE_A>(sA, sB, cur, rm, cn, acc);
        sm32_store<MODE>(sA, sB, nxt, tid, ra, wp, sc_s, off_s);
        __syncthreads();
    }
    sm_compute<MODE, SM32_STRIDE_A>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);
    #undef SM32_LOAD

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

extern "C" __global__ __launch_bounds__(64)
void gemm_nt_w4a16_32x64_kernel(const __half* __restrict__ A,
                                const uint8_t* __restrict__ W,
                                const __half* __restrict__ scales,
                                const __half* __restrict__ zeros,
                                float* __restrict__ C,
                                uint64_t M64, uint64_t N64, uint64_t K64,
                                uint64_t group_m64, uint64_t flags64) {
    __shared__ __align__(16) uint32_t sA[2][SM_KP][SM32_STRIDE_A];
    __shared__ __align__(16) uint32_t sB[2][SM_KP][SM_STRIDE_B];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(scales);
    const uint16_t* zr = reinterpret_cast<const uint16_t*>(zeros);
    const int meta_row = static_cast<int>((flags64 >> 2) & 1u);
    switch (static_cast<unsigned>(flags64) & 3u) {
        case 0u: sm32_body<0>(A, W, sc, zr, C, sA, sB, M, N, K, group_m64, meta_row); break;
        case 1u: sm32_body<1>(A, W, sc, zr, C, sA, sB, M, N, K, group_m64, meta_row); break;
        default: sm32_body<2>(A, W, sc, zr, C, sA, sB, M, N, K, group_m64, meta_row); break;
    }
}

// ---------------------------------------------------------------------------
// 16x64: 32 threads = 1 wave, lane_m = lane>>3 (0..3), lane_n = lane&7 (0..7)
// ---------------------------------------------------------------------------
#define SM16_STRIDE_A 20

template <int MODE>
static __device__ __forceinline__ void sm16_load(
        const __half* __restrict__ A, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        int M, int N, int K, int tile_m, int tile_n, int ks, int tid, int meta_row,
        uint32_t* ra, uint32_t (*wp)[4], uint32_t* scv, uint32_t* ofv) {
    const int k0 = ks * 32;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 32;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int kk = k0 + kp0 * 2;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const __half* ar = A + static_cast<size_t>(tile_m + row) * K;
            va = *reinterpret_cast<const uint4*>(ar + kk);
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y;
        ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
    }
    const int brow0 = tid * 2;
    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int brow = brow0 + rr;
        const int gn = tile_n + brow;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        scv[rr] = 0u; ofv[rr] = 0u;
        if (gn < N) {
            const uint8_t* wr = W + static_cast<size_t>(gn) * (K / 2) +
                                static_cast<size_t>(ks) * 16;
            wv = *reinterpret_cast<const uint4*>(wr);
            const size_t midx = meta_row
                ? static_cast<size_t>(gn) * (K / 32) + ks
                : static_cast<size_t>(ks) * N + gn;
            scv[rr] = sm_splat16(scales[midx]);
            if (MODE == 1) ofv[rr] = 0xE408E408u;
            else ofv[rr] = sm_off_splat_from_zero_bits(zeros[midx]);
        }
        wp[rr][0] = wv.x; wp[rr][1] = wv.y; wp[rr][2] = wv.z; wp[rr][3] = wv.w;
    }
}

template <int MODE>
static __device__ __forceinline__ void sm16_store(
        uint32_t (*sA)[SM_KP][SM16_STRIDE_A], uint32_t (*sB)[SM_KP][SM_STRIDE_B],
        int buf, int tid, const uint32_t* ra, const uint32_t (*wp)[4],
        const uint32_t* scv, const uint32_t* ofv) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 32;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sA[buf][kp0 + j][row] = ra[it * 4 + j];
    }
    const int brow0 = tid * 2;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        uint32_t dq0[4], dq1[4];
        sm_deq_dword<MODE>(wp[0][d], ofv[0], scv[0], dq0);
        sm_deq_dword<MODE>(wp[1][d], ofv[1], scv[1], dq1);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            sB[buf][d * 4 + p][brow0] = dq0[p];
            sB[buf][d * 4 + p][brow0 + 1] = dq1[p];
        }
    }
}

template <int MODE>
static __device__ __forceinline__ void sm16_body(
        const __half* __restrict__ A, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ scales, const uint16_t* __restrict__ zeros,
        float* __restrict__ C,
        uint32_t (*sA)[SM_KP][SM16_STRIDE_A], uint32_t (*sB)[SM_KP][SM_STRIDE_B],
        int M, int N, int K, uint64_t group_m, int meta_row) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane_m = lane >> 3;
    const int lane_n = lane & 7;
    const int rm = lane_m * 4;
    const int cn = lane_n * 8;
    int tile_m = 0, tile_n = 0;
    sm_tile_coords(static_cast<uint32_t>(group_m), 16, 64, tile_m, tile_n);

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int k_stages = K / 32;
    uint32_t ra[8], wp[2][4], scv[2], ofv[2];
    sm16_load<MODE>(A, W, scales, zeros, M, N, K, tile_m, tile_n, 0, tid, meta_row,
                    ra, wp, scv, ofv);
    sm16_store<MODE>(sA, sB, 0, tid, ra, wp, scv, ofv);
    __syncthreads();
    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        sm16_load<MODE>(A, W, scales, zeros, M, N, K, tile_m, tile_n, ks + 1, tid,
                        meta_row, ra, wp, scv, ofv);
        sm_compute<MODE, SM16_STRIDE_A>(sA, sB, cur, rm, cn, acc);
        sm16_store<MODE>(sA, sB, nxt, tid, ra, wp, scv, ofv);
        __syncthreads();
    }
    sm_compute<MODE, SM16_STRIDE_A>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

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

extern "C" __global__ __launch_bounds__(32)
void gemm_nt_w4a16_16x64_kernel(const __half* __restrict__ A,
                                const uint8_t* __restrict__ W,
                                const __half* __restrict__ scales,
                                const __half* __restrict__ zeros,
                                float* __restrict__ C,
                                uint64_t M64, uint64_t N64, uint64_t K64,
                                uint64_t group_m64, uint64_t flags64) {
    __shared__ __align__(16) uint32_t sA[2][SM_KP][SM16_STRIDE_A];
    __shared__ __align__(16) uint32_t sB[2][SM_KP][SM_STRIDE_B];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(scales);
    const uint16_t* zr = reinterpret_cast<const uint16_t*>(zeros);
    const int meta_row = static_cast<int>((flags64 >> 2) & 1u);
    switch (static_cast<unsigned>(flags64) & 3u) {
        case 0u: sm16_body<0>(A, W, sc, zr, C, sA, sB, M, N, K, group_m64, meta_row); break;
        case 1u: sm16_body<1>(A, W, sc, zr, C, sA, sB, M, N, K, group_m64, meta_row); break;
        default: sm16_body<2>(A, W, sc, zr, C, sA, sB, M, N, K, group_m64, meta_row); break;
    }
}
