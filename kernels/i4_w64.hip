// Wave64 INT4 SDOT8 GEMM variant for gfx1031 — compile with -mwavefrontsize64.
// Proper lane mapping for 64-lane waves (not just a compiler flag on the wave32
// kernel): 128 threads = 2 waves of 64 lanes; each wave covers 32 rows x 64 cols
// (lane_m = lane>>3 -> 4 rows, lane_n = lane&7 -> 8 cols), so two waves cover the
// same 64x64 block tile as the wave32 control.
// LDS: [2][16 kp][68 dwords] stride 68, double buffered, 1 barrier/stage.
// Per kp per lane: 1x ds_read_b128 (A) + 2x ds_read_b128 (B) -> 32 sdot8.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define W64_BK 128
#define W64_KP (W64_BK / 8)      // 16 k-octets (8 int4 per dot)
#define W64_BSTAGE (W64_BK / 2)  // 64 packed bytes per row per stage
#define W64_STRIDE 68

static __device__ __forceinline__ uint32_t w64_load_b4(const int8_t* row, int idx, int Kbytes) {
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

static __device__ __forceinline__ void w64_tile_coords(uint32_t group_m, int& tile_m, int& tile_n) {
    uint32_t pid = blockIdx.x + blockIdx.y * gridDim.x;
    uint32_t gm = group_m;
    if (gm == 0u) {
        tile_n = static_cast<int>(blockIdx.x) * 64;
        tile_m = static_cast<int>(blockIdx.y) * 64;
        return;
    }
    if (gm > gridDim.y) gm = gridDim.y;
    uint32_t group_size = gm * gridDim.x;
    uint32_t group_id = pid / group_size;
    uint32_t first_m = group_id * gm;
    uint32_t group_m_actual = gridDim.y - first_m;
    if (group_m_actual > gm) group_m_actual = gm;
    uint32_t in_group = pid - group_id * group_size;
    tile_m = static_cast<int>(first_m + (in_group % group_m_actual)) * 64;
    tile_n = static_cast<int>(in_group / group_m_actual) * 64;
}

template <bool ALIGNED>
static __device__ __forceinline__ void w64_load_stage(
        const int8_t* A, const int8_t* B, int M, int N, int Kbytes,
        int tile_m, int tile_n, int b0, int tid, uint32_t* ra, uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        const int bb = b0 + kp0 * 4;
        uint4 va = make_uint4(0u, 0u, 0u, 0u);
        uint4 vb = make_uint4(0u, 0u, 0u, 0u);
        if (tile_m + row < M) {
            const int8_t* ar = A + static_cast<size_t>(tile_m + row) * Kbytes;
            if (ALIGNED && bb + 16 <= Kbytes) va = *reinterpret_cast<const uint4*>(ar + bb);
            else {
                va.x = w64_load_b4(ar, bb, Kbytes);      va.y = w64_load_b4(ar, bb + 4, Kbytes);
                va.z = w64_load_b4(ar, bb + 8, Kbytes);  va.w = w64_load_b4(ar, bb + 12, Kbytes);
            }
        }
        if (tile_n + row < N) {
            const int8_t* br = B + static_cast<size_t>(tile_n + row) * Kbytes;
            if (ALIGNED && bb + 16 <= Kbytes) vb = *reinterpret_cast<const uint4*>(br + bb);
            else {
                vb.x = w64_load_b4(br, bb, Kbytes);      vb.y = w64_load_b4(br, bb + 4, Kbytes);
                vb.z = w64_load_b4(br, bb + 8, Kbytes);  vb.w = w64_load_b4(br, bb + 12, Kbytes);
            }
        }
        ra[it * 4 + 0] = va.x; ra[it * 4 + 1] = va.y; ra[it * 4 + 2] = va.z; ra[it * 4 + 3] = va.w;
        rb[it * 4 + 0] = vb.x; rb[it * 4 + 1] = vb.y; rb[it * 4 + 2] = vb.z; rb[it * 4 + 3] = vb.w;
    }
}

static __device__ __forceinline__ void w64_store_stage(
        uint32_t (*sA)[W64_KP][W64_STRIDE], uint32_t (*sB)[W64_KP][W64_STRIDE], int buf,
        int tid, const uint32_t* ra, const uint32_t* rb) {
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int c = tid + it * 128;
        const int row = c >> 2;
        const int kp0 = (c & 3) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sA[buf][kp0 + j][row] = ra[it * 4 + j];
            sB[buf][kp0 + j][row] = rb[it * 4 + j];
        }
    }
}

static __device__ __forceinline__ void w64_compute(
        uint32_t (*sA)[W64_KP][W64_STRIDE], uint32_t (*sB)[W64_KP][W64_STRIDE], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < W64_KP; ++kp) {
        const uint4 a4 = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm]);
        const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn]);
        const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + 4]);
        const uint32_t av[4] = {a4.x, a4.y, a4.z, a4.w};
        const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
    }
}

template <bool ALIGNED>
static __device__ __forceinline__ void gemm_nt_i4_w64_body(
        const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
        uint32_t (*sA)[W64_KP][W64_STRIDE], uint32_t (*sB)[W64_KP][W64_STRIDE],
        int M, int N, int K, uint64_t group_m) {
    const int KB = K / 2;
    const int tid = threadIdx.x;                 // 0..127
    const int wave = tid >> 6;                   // 0..1  (two 64-lane waves)
    const int lane = tid & 63;                   // 0..63
    const int lane_m = lane >> 3;                // 0..7  -> 4 rows each
    const int lane_n = lane & 7;                 // 0..7  -> 8 cols each
    const int rm = wave * 32 + lane_m * 4;       // 0..60
    const int cn = lane_n * 8;                   // 0..56

    int tile_m = 0, tile_n = 0;
    w64_tile_coords(static_cast<uint32_t>(group_m), tile_m, tile_n);

    int32_t acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0;

    uint32_t ra[8], rb[8];
    const int k_stages = (KB + W64_BSTAGE - 1) / W64_BSTAGE;

    w64_load_stage<ALIGNED>(A, B, M, N, KB, tile_m, tile_n, 0, tid, ra, rb);
    w64_store_stage(sA, sB, 0, tid, ra, rb);
    __syncthreads();

    for (int ks = 0; ks + 1 < k_stages; ++ks) {
        const int cur = ks & 1;
        const int nxt = cur ^ 1;
        w64_load_stage<ALIGNED>(A, B, M, N, KB, tile_m, tile_n, (ks + 1) * W64_BSTAGE, tid, ra, rb);
        w64_compute(sA, sB, cur, rm, cn, acc);
        w64_store_stage(sA, sB, nxt, tid, ra, rb);
        __syncthreads();
    }
    w64_compute(sA, sB, (k_stages - 1) & 1, rm, cn, acc);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = tile_m + rm + i;
        if (gm < M) {
            int32_t* crow = C + static_cast<size_t>(gm) * N;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gn = tile_n + cn + j;
                if (gn < N) crow[gn] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void gemm_nt_i4_w64_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B, int32_t* __restrict__ C,
                           uint64_t M64, uint64_t N64, uint64_t K64, uint64_t group_m) {
    __shared__ __align__(16) uint32_t sA[2][W64_KP][W64_STRIDE];
    __shared__ __align__(16) uint32_t sB[2][W64_KP][W64_STRIDE];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    if ((K & 31) == 0)
        gemm_nt_i4_w64_body<true>(A, B, C, sA, sB, M, N, K, group_m);
    else
        gemm_nt_i4_w64_body<false>(A, B, C, sA, sB, M, N, K, group_m);
}
