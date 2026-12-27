// SCMU v7: persistent Stream-K prototype (isolated experiment; not embedded).
//
// One persistent launch of W workgroups (W = 60 = 20 WGPs x 3 resident c8
// blocks at 256 threads / 33,792 B LDS / <=160 VGPR) divides the full
// tile-stage work space U = T * S (T output tiles, S = K/128 stages) evenly:
//   worker w owns units [floor(U*w/W), floor(U*(w+1)/W))
// A unit is one (tile, K stage). Workers sweep their range tile by tile,
// accumulating each segment with the frozen c8 8x8/128x128 core and writing a
// full 128x128 int32 partial tile into a deterministic slot:
//   P[(tile_id * max_slots + slot) * 16384]
// where tile_id is the physical linear tile (tm * tiles_n + tn) and slot is
// the count of earlier workers whose unit range overlaps this tile's
// scheduling range [sched_t*S, (sched_t+1)*S). No atomics, no lookback, no
// cross-WGP sync; partial ordering is reproducible.
//
// i4v7_combine_kernel sums the overlapping worker slots per tile into C.
// Exact for any M,N (ragged tiles store padded 128x128 partials; the combine
// kernel bounds-checks M,N), K % 128 == 0, K >= 128, 16-byte aligned A/B/C.
//
// NOTE: requires W = gridDim.x <= U = T*S so every worker owns at least one
// unit and the overlapping workers of a tile are contiguous. max_slots is
// computed on the host as the maximum overlapping-worker count over all tiles.
// Both kernels must receive the same W, max_slots and group_m.

#include <hip/hip_runtime.h>
#include <stdint.h>

template <int UNROLL>
static __device__ __forceinline__ void i4v7_compute(
        uint32_t (*sA)[16][132], uint32_t (*sB)[16][132], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll (UNROLL)
    for (int kp = 0; kp < 16; ++kp) {
        uint32_t av[8], bv[8];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
            bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
    }
}

static __device__ __forceinline__ void i4v7_compute_dyn(
        uint32_t (*sA)[16][132], uint32_t (*sB)[16][132], int buf,
        int rm, int cn, int32_t (*acc)[8]) {
    #pragma unroll 4
    for (int kp = 0; kp < 16; ++kp) {
        uint32_t av[8], bv[8];
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sA[buf][kp][rm + c * 4]);
            av[c * 4 + 0] = v.x; av[c * 4 + 1] = v.y; av[c * 4 + 2] = v.z; av[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sB[buf][kp][cn + c * 4]);
            bv[c * 4 + 0] = v.x; bv[c * 4 + 1] = v.y; bv[c * 4 + 2] = v.z; bv[c * 4 + 3] = v.w;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = __builtin_amdgcn_sdot8(static_cast<int>(av[i]), static_cast<int>(bv[j]), acc[i][j], false);
    }
}

// Same c8 swizzle (group_m over M tiles walking N) applied to linear tile id.
static __device__ __forceinline__ void i4v7_tile_coords(
        int t, int tiles_m, int tiles_n, uint32_t group_m, int& tm, int& tn) {
    uint32_t gm = group_m;
    if (gm == 0u) { tm = t / tiles_n; tn = t % tiles_n; return; }
    if (gm > static_cast<uint32_t>(tiles_m)) gm = static_cast<uint32_t>(tiles_m);
    const uint32_t gsize = gm * static_cast<uint32_t>(tiles_n);
    const uint32_t gid = static_cast<uint32_t>(t) / gsize;
    const uint32_t first_m = gid * gm;
    uint32_t gma = static_cast<uint32_t>(tiles_m) - first_m;
    if (gma > gm) gma = gm;
    const uint32_t in_group = static_cast<uint32_t>(t) - gid * gsize;
    tm = static_cast<int>(first_m + (in_group % gma));
    tn = static_cast<int>(in_group / gma);
}

// Inverse of i4v7_tile_coords: physical tile (tm, tn) -> scheduling index.
static __device__ __forceinline__ int i4v7_sched_of_tile(
        int tm, int tn, int tiles_m, int tiles_n, uint32_t group_m) {
    uint32_t gm = group_m;
    if (gm == 0u) return tm * tiles_n + tn;
    if (gm > static_cast<uint32_t>(tiles_m)) gm = static_cast<uint32_t>(tiles_m);
    const uint32_t gsize = gm * static_cast<uint32_t>(tiles_n);
    const uint32_t gid = static_cast<uint32_t>(tm) / gm;
    const uint32_t first_m = gid * gm;
    uint32_t gma = static_cast<uint32_t>(tiles_m) - first_m;
    if (gma > gm) gma = gm;
    const uint32_t in_group = (static_cast<uint32_t>(tm) - first_m) +
                              static_cast<uint32_t>(tn) * gma;
    return static_cast<int>(gid * gsize + in_group);
}

// Requires W <= U so every worker owns at least one unit and the workers
// overlapping any scheduling tile are exactly [first_w, last_w].
static __device__ __forceinline__ int i4v7_first_worker(int t0, int U, int W) {
    return static_cast<int>((static_cast<long>(t0) + 1) * W - 1) / U;
}

static __device__ __forceinline__ int i4v7_last_worker(int t1, int U, int W) {
    return static_cast<int>(static_cast<long>(t1) * W - 1) / U;
}

extern "C" __global__ __launch_bounds__(256)
void i4v7_streamk_kernel(const int8_t* __restrict__ A, const int8_t* __restrict__ B,
                         int32_t* __restrict__ P,
                         uint64_t M64, uint64_t N64, uint64_t K64,
                         uint64_t group_m64, uint64_t max_slots64) {
    __shared__ __align__(16) uint32_t sA[2][16][132];
    __shared__ __align__(16) uint32_t sB[2][16][132];
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const int tiles_m = (M + 127) / 128;
    const int tiles_n = (N + 127) / 128;
    const int T = tiles_m * tiles_n;
    const int S = K / 128;
    const int U = T * S;
    const int W = static_cast<int>(gridDim.x);
    const int w = static_cast<int>(blockIdx.x);
    const int max_slots = static_cast<int>(max_slots64);
    const uint32_t gm = static_cast<uint32_t>(group_m64);
    const long u_start = static_cast<long>(U) * w / W;
    const long u_end = static_cast<long>(U) * (w + 1) / W;
    if (u_start >= u_end) return;

    const int KB = K / 2;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_m = wave >> 2;
    const int wave_n = wave & 3;
    const int lane_m = lane >> 2;
    const int lane_n = lane & 3;
    const int rm = wave_m * 64 + lane_m * 8;
    const int cn = wave_n * 32 + lane_n * 8;
    const int r0 = tid >> 2;
    const int kp0 = (tid & 3) * 4;

    for (long u = u_start; u < u_end; ) {
        const int sched_t = static_cast<int>(u / S);
        const int s0 = static_cast<int>(u - static_cast<long>(sched_t) * S);
        int tm = 0, tn = 0;
        i4v7_tile_coords(sched_t, tiles_m, tiles_n, gm, tm, tn);
        const int tile_m = tm * 128;
        const int tile_n = tn * 128;
        const int tile_id = tm * tiles_n + tn;
        int len = S - s0;
        const long remain = u_end - u;
        if (static_cast<long>(len) > remain) len = static_cast<int>(remain);

        int32_t acc[8][8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[i][j] = 0;

        int rA0 = tile_m + r0, rA1 = tile_m + r0 + 64;
        int rB0 = tile_n + r0, rB1 = tile_n + r0 + 64;
        if (rA0 >= M) rA0 = M - 1;
        if (rA1 >= M) rA1 = M - 1;
        if (rB0 >= N) rB0 = N - 1;
        if (rB1 >= N) rB1 = N - 1;
        const int koff = s0 * 64 + kp0 * 4;
        const int8_t* pA0 = A + static_cast<size_t>(rA0) * KB + koff;
        const int8_t* pA1 = A + static_cast<size_t>(rA1) * KB + koff;
        const int8_t* pB0 = B + static_cast<size_t>(rB0) * KB + koff;
        const int8_t* pB1 = B + static_cast<size_t>(rB1) * KB + koff;

        uint32_t ra[8], rb[8];
        auto load_stage = [&](int ks) {
            const int off = ks * 64;
            const uint4 a0 = *reinterpret_cast<const uint4*>(pA0 + off);
            const uint4 a1 = *reinterpret_cast<const uint4*>(pA1 + off);
            const uint4 b0 = *reinterpret_cast<const uint4*>(pB0 + off);
            const uint4 b1 = *reinterpret_cast<const uint4*>(pB1 + off);
            ra[0] = a0.x; ra[1] = a0.y; ra[2] = a0.z; ra[3] = a0.w;
            ra[4] = a1.x; ra[5] = a1.y; ra[6] = a1.z; ra[7] = a1.w;
            rb[0] = b0.x; rb[1] = b0.y; rb[2] = b0.z; rb[3] = b0.w;
            rb[4] = b1.x; rb[5] = b1.y; rb[6] = b1.z; rb[7] = b1.w;
        };
        auto store_stage = [&](int buf) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sA[buf][kp0 + j][r0] = ra[j];
                sA[buf][kp0 + j][r0 + 64] = ra[4 + j];
                sB[buf][kp0 + j][r0] = rb[j];
                sB[buf][kp0 + j][r0 + 64] = rb[4 + j];
            }
        };

        __syncthreads();  // previous segment finished reading LDS
        load_stage(0);
        store_stage(0);
        __syncthreads();

        int ks = 0;
        for (; ks + 2 < len; ks += 2) {
            load_stage(ks + 1);
            i4v7_compute<4>(sA, sB, 0, rm, cn, acc);
            store_stage(1);
            __syncthreads();
            load_stage(ks + 2);
            i4v7_compute<4>(sA, sB, 1, rm, cn, acc);
            store_stage(0);
            __syncthreads();
        }
        for (; ks + 1 < len; ++ks) {
            load_stage(ks + 1);
            i4v7_compute_dyn(sA, sB, ks & 1, rm, cn, acc);
            store_stage((ks & 1) ^ 1);
            __syncthreads();
        }
        i4v7_compute_dyn(sA, sB, (len - 1) & 1, rm, cn, acc);

        // Slot numbers count overlapping workers of this tile's *scheduling*
        // range [sched_t*S, (sched_t+1)*S), in increasing worker order.
        const int slot = w - i4v7_first_worker(sched_t * S, U, W);
        int32_t* ptile = P + static_cast<size_t>(tile_id * max_slots + slot) * 16384;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t* prow = ptile + (rm + i) * 128 + cn;
            reinterpret_cast<uint4*>(prow)[0] = make_uint4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            reinterpret_cast<uint4*>(prow)[1] = make_uint4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
        }
        u += len;
    }
}

extern "C" __global__ __launch_bounds__(256)
void i4v7_combine_kernel(const int32_t* __restrict__ P, int32_t* __restrict__ C,
                         uint64_t M64, uint64_t N64, uint64_t K64,
                         uint64_t max_slots64, uint64_t W64, uint64_t group_m64) {
    const int M = static_cast<int>(M64), N = static_cast<int>(N64), K = static_cast<int>(K64);
    const int max_slots = static_cast<int>(max_slots64);
    const int W = static_cast<int>(W64);
    const uint32_t gm = static_cast<uint32_t>(group_m64);
    const int tiles_m = (M + 127) / 128;
    const int tiles_n = (N + 127) / 128;
    const int T = tiles_m * tiles_n;
    const int S = K / 128;
    const int U = T * S;
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    if ((N & 3) == 0) {
        const int n4 = N >> 2;
        const uint64_t total4 = static_cast<uint64_t>(M) * n4;
        int4* c4 = reinterpret_cast<int4*>(C);
        for (uint64_t idx = i; idx < total4; idx += stride) {
            const int row = static_cast<int>(idx / n4);
            const int col = static_cast<int>((idx % n4) * 4);
            const int tm = row >> 7, tn = col >> 7;
            const int tile = tm * tiles_n + tn;
            const int lr = row & 127, lc = col & 127;
            const int sched = i4v7_sched_of_tile(tm, tn, tiles_m, tiles_n, gm);
            const int t0 = sched * S;
            const int first_w = i4v7_first_worker(t0, U, W);
            const int last_w = i4v7_last_worker(t0 + S, U, W);
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int wp = first_w, slot = 0; wp <= last_w; ++wp, ++slot) {
                const int32_t* ptile = P + static_cast<size_t>(tile * max_slots + slot) * 16384;
                const int4 v = *reinterpret_cast<const int4*>(ptile + lr * 128 + lc);
                s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            }
            c4[idx] = make_int4(s0, s1, s2, s3);
        }
    } else {
        const uint64_t total = static_cast<uint64_t>(M) * N;
        for (uint64_t idx = i; idx < total; idx += stride) {
            const int row = static_cast<int>(idx / N);
            const int col = static_cast<int>(idx % N);
            const int tm = row >> 7, tn = col >> 7;
            const int tile = tm * tiles_n + tn;
            const int lr = row & 127, lc = col & 127;
            const int sched = i4v7_sched_of_tile(tm, tn, tiles_m, tiles_n, gm);
            const int t0 = sched * S;
            const int first_w = i4v7_first_worker(t0, U, W);
            const int last_w = i4v7_last_worker(t0 + S, U, W);
            int32_t sum = 0;
            for (int wp = first_w, slot = 0; wp <= last_w; ++wp, ++slot) {
                const int32_t* ptile = P + static_cast<size_t>(tile * max_slots + slot) * 16384;
                sum += ptile[lr * 128 + lc];
            }
            C[idx] = sum;
        }
    }
}
