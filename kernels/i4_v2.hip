// SCMU v2 INT4 SDOT8 experiments around the winning 8x8 lane tile (64 acc).
// Generic template: <ALIGNED, TILE_M, TILE_N, WAVES_M, WAVES_N, LR, LC,
//                    STRIDE_A, STRIDE_B, BK, UNROLL, SPLIT_A>
// K stage BK int4 elements (BK/2 packed bytes, KP = BK/8 dwords per row).
// Variants exported:
//   i4v2_base_kernel    : 8x8, tile 64x128, 1x4 waves, strides 68/132, BK128, unroll4
//   i4v2_s72_132_kernel : A stride 72
//   i4v2_s68_136_kernel : B stride 136
//   i4v2_s72_136_kernel : A 72, B 136 (LDS 26624 B -> 4 blocks/WGP)
//   i4v2_2x2_kernel     : 2x2 waves on tile 64x128
//   i4v2_splitA_kernel  : load B once, A in two 4-row chunks (shorter av live range)
//   i4v2_u2_kernel      : compute loop unroll 2
//   i4v2_u1_kernel      : compute loop unroll 1
//   i4v2_bk256_kernel   : BK=256 (32 kp, 128 B/row/stage)
//   i4v2_4x16_kernel    : 4x16 lane tile (64 acc; 1 A frag + 4 B frags)
//   i4v2_16x4_kernel    : 16x4 lane tile (64 acc; 4 A frags + 1 B frag)

#include <hip/hip_runtime.h>
#include <stdint.h>

static __device__ __forceinline__ uint32_t i4v2_load_b4(const int8_t* row, int idx, int Kbytes) {
    if (idx + 3 < Kbytes) {
        if ((reinterpret_cast<uintptr_t>(row + idx) & 3u) == 0u) {
            return *reinterpret_cast<const uint32_t*>(row + idx);
        }
        const uint8_t* p = reinterpret_cast<const uint8_t*>(row + idx);
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    }
    uint32_t v = 0u;
    uint8_t* b = reinterpret_cast<uint8_t*>(&v);
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (idx + t < Kbytes) b[t] = static_cast<uint8_t>(row[idx + t]);
    }
    return v;
}

template <int TILE_M, int TILE_N>
static __device__ __forceinline__ void i4v2_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * TILE_N;
        tile_m = static_cast<int>(blockIdx.y) * TILE_M;
        return;
    }
    if (gm > gridDim.y) gm = gridDim.y;
    uint32_t group_size = gm * gridDim.x;
    uint32_t group_id = pid / group_size;
    uint32_t first_m = group_id * gm;
    uint32_t group_m_actual = gridDim.y - first_m;
    if (group_m_actual > gm) group_m_actual = gm;
    uint32_t in_group = pid - group_id * group_size;
    tile_m = static_cast<int>(first_m + (in_group % group_m_actual)) * TILE_M;
    tile_n = static_cast<int>(in_group / group_m_actual) * TILE_N;
}

template <bool ALIGNED, int TILE, int KP, int STRIDE, int NT>
static __device__ __forceinline__ void i4v2_load_tile(
        const int8_t* base, int rows_total, int row_base, int Kbytes, int b0, int tid, uint32_t* r) {
    constexpr int CPR = KP / 4;                       // 16-byte chunks per row (4 for BK128, 8 for BK256)
    constexpr int ITERS = TILE * CPR / NT;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * NT;
        const int row = c / CPR;
        const int kp0 = (c % CPR) * 4;
        const int bb = b0 + kp0 * 4;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row_base + row < rows_total) {
            const int8_t* rp = base + static_cast<size_t>(row_base + row) * Kbytes;
            if (ALIGNED && bb + 16 <= Kbytes) {
                v = *reinterpret_cast<const uint4*>(rp + bb);
            } else {
                v.x = i4v2_load_b4(rp, bb, Kbytes);      v.y = i4v2_load_b4(rp, bb + 4, Kbytes);
                v.z = i4v2_load_b4(rp, bb + 8, Kbytes);  v.w = i4v2_load_b4(rp, bb + 12, Kbytes);
            }
        }
        r[it * 4 + 0] = v.x; r[it * 4 + 1] = v.y; r[it * 4 + 2] = v.z; r[it * 4 + 3] = v.w;
    }
}

// Physical kp-plane permutation (source: LDS bank/routing audit, design A).
// 16 planes; logical kp=4q+j -> physical 2q + (j&1) + 8*(j>>1).
// Applied identically to A and B in staging; compute loop reads planes 0..15
// unchanged (both operands hold the same logical kp), so the integer sum is
// merely reordered and stays bit-exact. Makes every ds_write2_b32 half
// conflict-free for stride 68/132 (Vp=17/33 == 1 mod 8).
static __device__ __forceinline__ constexpr int i4v2_pk(int kp) {
    return ((kp & 12) >> 1) | (kp & 1) | ((kp & 2) << 2);
}

template <int TILE, int KP, int STRIDE, int NT, bool PERM>
static __device__ __forceinline__ void i4v2_store_tile(
        uint32_t (*s)[KP][STRIDE], int buf, int tid, const uint32_t* r) {
    constexpr int CPR = KP / 4;
    constexpr int ITERS = TILE * CPR / NT;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it * NT;
        const int row = c / CPR;
        const int kp0 = (c % CPR) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pj = PERM ? i4v2_pk(kp0 + j) : (kp0 + j);
            s[buf][pj][row] = r[it * 4 + j];
        }
    }
}

#define I4V2_DOTS_ROW(av, i) \
    _Pragma("unroll") \
    for (int j = 0; j < LC; ++j) { \
        acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false); \
    }

template <int KP, int STRIDE_A, int STRIDE_B, int LR, int LC, bool SPLIT_A>
static __device__ __forceinline__ void i4v2_compute_one(
        uint32_t (*sA)[KP][STRIDE_A], uint32_t (*sB)[KP][STRIDE_B], int buf, int kp,
        int rm, int cn, int32_t (*acc)[LC]) {
    constexpr int ACH = LR / 4;
    constexpr int BCH = LC / 4;
    uint32_t bv[LC];
    #pragma unroll
    for (int c = 0; c < BCH; ++c) {
        const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
        bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
    }
    if (SPLIT_A) {
        #pragma unroll
        for (int c = 0; c < ACH; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            const uint32_t avc[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < LC; ++j) {
                    acc[c * 4 + i][j] = __builtin_amdgcn_sdot8(static_cast<int>(avc[i]), static_cast<int>(bv[j]), acc[c * 4 + i][j], false);
                }
            }
        }
    } else {
        uint32_t av[LR];
        #pragma unroll
        for (int c = 0; c < ACH; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < LR; ++i) {
            #pragma unroll
            for (int j = 0; j < LC; ++j) {
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
            }
        }
    }
}

template <int KP, int STRIDE_A, int STRIDE_B, int LR, int LC, int UNROLL, bool SPLIT_A>
static __device__ __forceinline__ void i4v2_compute(
        uint32_t (*sA)[KP][STRIDE_A], uint32_t (*sB)[KP][STRIDE_B], int buf,
        int rm, int cn, int32_t (*acc)[LC]) {
    #pragma unroll (UNROLL)
    for (int kp = 0; kp < KP; ++kp) {
        i4v2_compute_one<KP, STRIDE_A, STRIDE_B, LR, LC, SPLIT_A>(sA, sB, buf, kp, rm, cn, acc);
    }
}

template <bool ALIGNED, int TILE_M, int TILE_N, int WAVES_M, int WAVES_N,
          int LR, int LC, int STRIDE_A, int STRIDE_B, int BK, int UNROLL, bool SPLIT_A, bool PERM>
static __device__ __forceinline__ void i4v2_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[(BK / 8)][STRIDE_A], uint32_t (*sB)[(BK / 8)][STRIDE_B],
        int M, int N, int K, uint64_t group_m) {
    constexpr int KP = BK / 8;
    constexpr int BSTAGE = BK / 2;
    constexpr int NT = WAVES_M * WAVES_N * 32;
    constexpr int RA = TILE_M * KP / NT;
    constexpr int RB = TILE_N * KP / NT;
    constexpr int WTM = TILE_M / WAVES_M;
    constexpr int WTN = TILE_N / WAVES_N;
    constexpr int LNC = WTN / LC;
    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave / WAVES_N;
    const int wave_n = wave % WAVES_N;
    const int lane_m = lane / LNC;
    const int lane_n = lane % LNC;
    const int rm = wave_m * WTM + lane_m * LR;
    const int cn = wave_n * WTN + lane_n * LC;

    int tile_m = 0, tile_n = 0;
    i4v2_tile_coords<TILE_M, TILE_N>(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[LR][LC];
    #pragma unroll
    for (int i = 0; i < LR; ++i)
        #pragma unroll
        for (int j = 0; j < LC; ++j) acc[i][j] = 0;

    uint32_t ra[RA], rb[RB];
    const int k_stages = (KB + BSTAGE - 1) / BSTAGE;

    i4v2_load_tile<ALIGNED, TILE_M, KP, STRIDE_A, NT>(A, M, tile_m, KB, 0, tid, ra);
    i4v2_load_tile<ALIGNED, TILE_N, KP, STRIDE_B, NT>(B, N, tile_n, KB, 0, tid, rb);
    i4v2_store_tile<TILE_M, KP, STRIDE_A, NT, PERM>(sA, 0, tid, ra);
    i4v2_store_tile<TILE_N, KP, STRIDE_B, NT, PERM>(sB, 0, tid, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        i4v2_load_tile<ALIGNED, TILE_M, KP, STRIDE_A, NT>(A, M, tile_m, KB, (ks + 1) * BSTAGE, tid, ra);
        i4v2_load_tile<ALIGNED, TILE_N, KP, STRIDE_B, NT>(B, N, tile_n, KB, (ks + 1) * BSTAGE, tid, rb);
        i4v2_compute<KP, STRIDE_A, STRIDE_B, LR, LC, UNROLL, SPLIT_A>(sA, sB, cur, rm, cn, acc);
        i4v2_store_tile<TILE_M, KP, STRIDE_A, NT, PERM>(sA, nxt, tid, ra);
        i4v2_store_tile<TILE_N, KP, STRIDE_B, NT, PERM>(sB, nxt, tid, rb);
        __syncthreads();
    }
    i4v2_compute<KP, STRIDE_A, STRIDE_B, LR, LC, UNROLL, SPLIT_A>(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < LR; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < LC; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

#define I4V2_KERNEL(NAME, TM, TN, WM, WN, LR, LC, SA, SB, BK, UNROLL, SPLIT)                 \
extern "C" __global__ __launch_bounds__((WM) * (WN) * 32)                                     \
void NAME(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C, \
          uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {                       \
    __shared__ __align__(16) uint32_t sA[2][(BK) / 8][SA];                                   \
    __shared__ __align__(16) uint32_t sB[2][(BK) / 8][SB];                                   \
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64); \
    if ((K & 31) == 0)                                                                        \
        i4v2_body<true, TM, TN, WM, WN, LR, LC, SA, SB, BK, UNROLL, SPLIT, false>(A, B, C, sA, sB, M, N, K, group_m); \
    else                                                                                      \
        i4v2_body<false, TM, TN, WM, WN, LR, LC, SA, SB, BK, UNROLL, SPLIT, false>(A, B, C, sA, sB, M, N, K, group_m); \
}

I4V2_KERNEL(i4v2_base_kernel,    64, 128, 1, 4, 8, 8, 68, 132, 128, 4, false)
I4V2_KERNEL(i4v2_s72_132_kernel, 64, 128, 1, 4, 8, 8, 72, 132, 128, 4, false)
I4V2_KERNEL(i4v2_s68_136_kernel, 64, 128, 1, 4, 8, 8, 68, 136, 128, 4, false)
I4V2_KERNEL(i4v2_s72_136_kernel, 64, 128, 1, 4, 8, 8, 72, 136, 128, 4, false)
I4V2_KERNEL(i4v2_2x2_kernel,     64, 128, 2, 2, 8, 8, 68, 132, 128, 4, false)
I4V2_KERNEL(i4v2_splitA_kernel,  64, 128, 1, 4, 8, 8, 68, 132, 128, 4, true)
I4V2_KERNEL(i4v2_u2_kernel,      64, 128, 1, 4, 8, 8, 68, 132, 128, 2, false)
I4V2_KERNEL(i4v2_u1_kernel,      64, 128, 1, 4, 8, 8, 68, 132, 128, 1, false)
I4V2_KERNEL(i4v2_bk256_kernel,   64, 128, 1, 4, 8, 8, 68, 132, 256, 4, false)
I4V2_KERNEL(i4v2_4x16_kernel,    64, 128, 1, 4, 4, 16, 68, 132, 128, 4, false)
I4V2_KERNEL(i4v2_16x4_kernel,    64, 128, 1, 4, 16, 4, 68, 132, 128, 4, false)

// 8-unit cluster: one workgroup of 8 waves (256 threads), 2x4 wave map on a
// 128x128 output tile (8x8 lanes = 64 acc/lane), shared LDS staging, BK128.
// LDS: A 2x16x132 + B 2x16x132 dwords = 33,792 B (vs 25,600 B for 64x128).
I4V2_KERNEL(i4v2_cluster8_kernel,     128, 128, 2, 4, 8, 8, 132, 132, 128, 4, false)
// Same 8-wave 128x128 cluster with BK64 (half the LDS: 16,896 B).
I4V2_KERNEL(i4v2_cluster8_bk64_kernel, 128, 128, 2, 4, 8, 8, 132, 132, 64, 4, false)

// Same template with physical kp-plane permutation in staging only.
#define I4V2_PK_KERNEL(NAME, TM, TN, WM, WN, LR, LC, SA, SB, BK, UNROLL, SPLIT)               \
extern "C" __global__ __launch_bounds__((WM) * (WN) * 32)                                     \
void NAME(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C, \
          uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {                       \
    __shared__ __align__(16) uint32_t sA[2][(BK) / 8][SA];                                   \
    __shared__ __align__(16) uint32_t sB[2][(BK) / 8][SB];                                   \
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64); \
    if ((K & 31) == 0)                                                                        \
        i4v2_body<true, TM, TN, WM, WN, LR, LC, SA, SB, BK, UNROLL, SPLIT, true>(A, B, C, sA, sB, M, N, K, group_m); \
    else                                                                                      \
        i4v2_body<false, TM, TN, WM, WN, LR, LC, SA, SB, BK, UNROLL, SPLIT, true>(A, B, C, sA, sB, M, N, K, group_m); \
}
I4V2_PK_KERNEL(i4v2_pk_kernel,           64, 128, 1, 4, 8, 8, 68, 132, 128, 4, false)
I4V2_PK_KERNEL(i4v2_pk_splitA_kernel,    64, 128, 1, 4, 8, 8, 68, 132, 128, 4, true)
I4V2_PK_KERNEL(i4v2_cluster8_pk_kernel, 128, 128, 2, 4, 8, 8, 132, 132, 128, 4, false)
