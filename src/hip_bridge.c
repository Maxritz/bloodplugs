// Thin C bridge between the Blood plugin DLL and the HIP runtime (amdhip64).
//
// The HIP DLL is loaded dynamically (LoadLibraryA/GetProcAddress) so the
// resulting bloodplugs.dll has no hard import dependency on ROCm: it loads
// anywhere, and a GPU call reports a clean error when HIP is not available.
//
// Kernel code objects are compiled offline for gfx1031 (clang --offload-arch
// =gfx1031), embedded in the Blood library, and handed to hipModuleLoadData.

#include <windows.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef int hipError_t;
typedef void* hipModule_t;
typedef void* hipFunction_t;
typedef void* hipStream_t;
typedef void* hipEvent_t;

typedef hipError_t (*pfn_hipInit)(unsigned int);
typedef hipError_t (*pfn_hipGetDeviceCount)(int*);
typedef hipError_t (*pfn_hipSetDevice)(int);
typedef hipError_t (*pfn_hipMalloc)(void**, size_t);
typedef hipError_t (*pfn_hipFree)(void*);
typedef hipError_t (*pfn_hipMemcpy)(void*, const void*, size_t, int);
typedef hipError_t (*pfn_hipModuleLoadData)(hipModule_t*, const void*);
typedef hipError_t (*pfn_hipModuleGetFunction)(hipFunction_t*, hipModule_t, const char*);
typedef hipError_t (*pfn_hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int,
                                                unsigned int, unsigned int, unsigned int,
                                                unsigned int, unsigned int, hipStream_t,
                                                void**, void**);
typedef hipError_t (*pfn_hipDeviceSynchronize)(void);
typedef const char* (*pfn_hipGetErrorString)(hipError_t);
typedef hipError_t (*pfn_hipEventCreate)(hipEvent_t*);
typedef hipError_t (*pfn_hipEventRecord)(hipEvent_t, hipStream_t);
typedef hipError_t (*pfn_hipEventSynchronize)(hipEvent_t);
typedef hipError_t (*pfn_hipEventElapsedTime)(float*, hipEvent_t, hipEvent_t);

static HMODULE g_dll = NULL;
static pfn_hipInit p_hipInit = NULL;
static pfn_hipGetDeviceCount p_hipGetDeviceCount = NULL;
static pfn_hipSetDevice p_hipSetDevice = NULL;
static pfn_hipMalloc p_hipMalloc = NULL;
static pfn_hipFree p_hipFree = NULL;
static pfn_hipMemcpy p_hipMemcpy = NULL;
static pfn_hipModuleLoadData p_hipModuleLoadData = NULL;
static pfn_hipModuleGetFunction p_hipModuleGetFunction = NULL;
static pfn_hipModuleLaunchKernel p_hipModuleLaunchKernel = NULL;
static pfn_hipDeviceSynchronize p_hipDeviceSynchronize = NULL;
static pfn_hipGetErrorString p_hipGetErrorString = NULL;
static pfn_hipEventCreate p_hipEventCreate = NULL;
static pfn_hipEventRecord p_hipEventRecord = NULL;
static pfn_hipEventSynchronize p_hipEventSynchronize = NULL;
static pfn_hipEventElapsedTime p_hipEventElapsedTime = NULL;

static int g_ready = 0;          // 1 after successful init
static int g_device_count = 0;
static char g_msg[512] = "ok";
static int g_last_code = 0;

static hipModule_t g_module = NULL;
static hipModule_t g_w4_module = NULL;
static hipFunction_t g_fn_w4_gemm = NULL;
static hipFunction_t g_fn_w4_gemv = NULL;
static hipModule_t g_w4awq_module = NULL;
static hipFunction_t g_fn_w4awq_gemm = NULL;
static hipFunction_t g_fn_w4awq_gemv = NULL;
static hipFunction_t g_fn_f16 = NULL;
static hipFunction_t g_fn_i8 = NULL;
static hipFunction_t g_fn_i4 = NULL;
static hipFunction_t g_fn_i16 = NULL;
static hipFunction_t g_fn_i4_coop1 = NULL;
static hipFunction_t g_fn_gemv_f16 = NULL;
static hipFunction_t g_fn_gemv_i16 = NULL;
static hipFunction_t g_fn_gemv_i8 = NULL;
static hipFunction_t g_fn_gemv_i4 = NULL;
static hipFunction_t g_fn_i4_8x8 = NULL;
static hipFunction_t g_fn_i4_8x4 = NULL;
static hipFunction_t g_fn_i4_c8 = NULL;
static hipEvent_t g_ev_start = NULL;
static hipEvent_t g_ev_stop = NULL;
static int g_timing_pending = 0;
static double g_last_ms = 0.0;

static void set_error(int code, const char* what) {
    g_last_code = code;
    if (what) {
        snprintf(g_msg, sizeof(g_msg), "%s", what);
    } else {
        snprintf(g_msg, sizeof(g_msg), "hip error %d", code);
    }
}

static void set_hip_error(const char* where, hipError_t rc) {
    const char* detail = p_hipGetErrorString ? p_hipGetErrorString(rc) : NULL;
    if (!detail) detail = "unknown HIP error";
    snprintf(g_msg, sizeof(g_msg), "%s: %s (%d)", where, detail, (int)rc);
    g_last_code = (int)rc;
}

static int load_symbols_from(HMODULE h) {
    p_hipInit = (pfn_hipInit)(void*)GetProcAddress(h, "hipInit");
    p_hipGetDeviceCount = (pfn_hipGetDeviceCount)(void*)GetProcAddress(h, "hipGetDeviceCount");
    p_hipSetDevice = (pfn_hipSetDevice)(void*)GetProcAddress(h, "hipSetDevice");
    p_hipMalloc = (pfn_hipMalloc)(void*)GetProcAddress(h, "hipMalloc");
    p_hipFree = (pfn_hipFree)(void*)GetProcAddress(h, "hipFree");
    p_hipMemcpy = (pfn_hipMemcpy)(void*)GetProcAddress(h, "hipMemcpy");
    p_hipModuleLoadData = (pfn_hipModuleLoadData)(void*)GetProcAddress(h, "hipModuleLoadData");
    p_hipModuleGetFunction = (pfn_hipModuleGetFunction)(void*)GetProcAddress(h, "hipModuleGetFunction");
    p_hipModuleLaunchKernel = (pfn_hipModuleLaunchKernel)(void*)GetProcAddress(h, "hipModuleLaunchKernel");
    p_hipDeviceSynchronize = (pfn_hipDeviceSynchronize)(void*)GetProcAddress(h, "hipDeviceSynchronize");
    p_hipGetErrorString = (pfn_hipGetErrorString)(void*)GetProcAddress(h, "hipGetErrorString");
    p_hipEventCreate = (pfn_hipEventCreate)(void*)GetProcAddress(h, "hipEventCreate");
    p_hipEventRecord = (pfn_hipEventRecord)(void*)GetProcAddress(h, "hipEventRecord");
    p_hipEventSynchronize = (pfn_hipEventSynchronize)(void*)GetProcAddress(h, "hipEventSynchronize");
    p_hipEventElapsedTime = (pfn_hipEventElapsedTime)(void*)GetProcAddress(h, "hipEventElapsedTime");
    return p_hipInit && p_hipGetDeviceCount && p_hipSetDevice && p_hipMalloc && p_hipFree &&
           p_hipMemcpy && p_hipModuleLoadData && p_hipModuleGetFunction &&
           p_hipModuleLaunchKernel && p_hipDeviceSynchronize && p_hipGetErrorString &&
           p_hipEventCreate && p_hipEventRecord && p_hipEventSynchronize && p_hipEventElapsedTime;
}

static HMODULE try_load(const char* path) {
    if (!path || !path[0]) return NULL;
    return LoadLibraryA(path);
}

static HMODULE open_hip_dll(void) {
    // Prefer an explicit/ROCm 10 installation over the DLL search path:
    // System32 can hold a different amdhip64_7.dll that sees no gfx1031 device.
    char env_path[1024];
    DWORD n = GetEnvironmentVariableA("BLOODPLUGS_HIP_DLL", env_path, (DWORD)sizeof(env_path));
    if (n > 0 && n < (DWORD)sizeof(env_path)) {
        HMODULE h = try_load(env_path);
        if (h) return h;
    }
    const char* roots[] = {"HIP_PATH", "ROCM_PATH"};
    for (int r = 0; r < 2; ++r) {
        char root[1024];
        DWORD rn = GetEnvironmentVariableA(roots[r], root, (DWORD)sizeof(root));
        if (rn > 0 && rn < (DWORD)sizeof(root)) {
            char full[1200];
            snprintf(full, sizeof(full), "%s\\bin\\amdhip64_7.dll", root);
            HMODULE h = try_load(full);
            if (h) return h;
            snprintf(full, sizeof(full), "%s\\bin\\amdhip64.dll", root);
            h = try_load(full);
            if (h) return h;
        }
    }
    HMODULE h = try_load("C:\\Rocm10\\bin\\amdhip64_7.dll");
    if (h) return h;
    const char* names[] = {"amdhip64_7.dll", "amdhip64.dll", "amdhip64_6.dll"};
    for (int i = 0; i < 3; ++i) {
        h = try_load(names[i]);
        if (h) return h;
    }
    return NULL;
}

int32_t bp_bridge_init(void) {
    if (g_ready) return 0;
    if (!g_dll) {
        g_dll = open_hip_dll();
        if (!g_dll) {
            set_error(-100, "could not load amdhip64_7.dll (set BLOODPLUGS_HIP_DLL or HIP_PATH)");
            return -100;
        }
        if (!load_symbols_from(g_dll)) {
            set_error(-101, "amdhip64 loaded but required HIP runtime symbols are missing");
            return -101;
        }
    }
    hipError_t rc = p_hipInit(0);
    if (rc != 0) {
        set_hip_error("hipInit", rc);
        return (int32_t)rc;
    }
    int count = 0;
    rc = p_hipGetDeviceCount(&count);
    if (rc != 0) {
        set_hip_error("hipGetDeviceCount", rc);
        return (int32_t)rc;
    }
    if (count <= 0) {
        set_error(-102, "no HIP device found");
        return -102;
    }
    rc = p_hipSetDevice(0);
    if (rc != 0) {
        set_hip_error("hipSetDevice", rc);
        return (int32_t)rc;
    }
    g_device_count = count;
    if (!g_ev_start) p_hipEventCreate(&g_ev_start);
    if (!g_ev_stop) p_hipEventCreate(&g_ev_stop);
    g_ready = 1;
    g_last_code = 0;
    snprintf(g_msg, sizeof(g_msg), "ok");
    return 0;
}

int32_t bp_bridge_device_count(void) {
    return (int32_t)g_device_count;
}

uint64_t bp_bridge_alloc(uint64_t bytes) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return 0; }
    if (bytes == 0) { set_error(-111, "allocation of zero bytes"); return 0; }
    void* p = NULL;
    hipError_t rc = p_hipMalloc(&p, (size_t)bytes);
    if (rc != 0) { set_hip_error("hipMalloc", rc); return 0; }
    return (uint64_t)(uintptr_t)p;
}

int32_t bp_bridge_free(uint64_t ptr) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    if (ptr == 0) return 0;
    hipError_t rc = p_hipFree((void*)(uintptr_t)ptr);
    if (rc != 0) { set_hip_error("hipFree", rc); return (int32_t)rc; }
    return 0;
}

static int32_t copy_h2d(uint64_t dst, const void* src, uint64_t bytes) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    if (!src || dst == 0 || bytes == 0) { set_error(-112, "invalid H2D copy"); return -112; }
    hipError_t rc = p_hipMemcpy((void*)(uintptr_t)dst, src, (size_t)bytes, 1 /* H2D */);
    if (rc != 0) { set_hip_error("hipMemcpy H2D", rc); return (int32_t)rc; }
    return 0;
}

static int32_t copy_d2h(void* dst, uint64_t src, uint64_t bytes) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    if (!dst || src == 0 || bytes == 0) { set_error(-112, "invalid D2H copy"); return -112; }
    hipError_t rc = p_hipMemcpy(dst, (const void*)(uintptr_t)src, (size_t)bytes, 2 /* D2H */);
    if (rc != 0) { set_hip_error("hipMemcpy D2H", rc); return (int32_t)rc; }
    return 0;
}

// Slice-shaped wrappers: Blood passes (ptr, count); the bridge converts to bytes.
int32_t bp_bridge_write_f16(uint64_t dst, const void* src, size_t count) { return copy_h2d(dst, src, (uint64_t)count * 2u); }
int32_t bp_bridge_write_i16(uint64_t dst, const void* src, size_t count) { return copy_h2d(dst, src, (uint64_t)count * 2u); }
int32_t bp_bridge_write_i8(uint64_t dst, const void* src, size_t count) { return copy_h2d(dst, src, (uint64_t)count); }
int32_t bp_bridge_write_u8(uint64_t dst, const void* src, size_t count) { return copy_h2d(dst, src, (uint64_t)count); }
int32_t bp_bridge_read_f32(void* dst, size_t count, uint64_t src) { return copy_d2h(dst, src, (uint64_t)count * 4u); }
int32_t bp_bridge_read_i32(void* dst, size_t count, uint64_t src) { return copy_d2h(dst, src, (uint64_t)count * 4u); }
int32_t bp_bridge_read_u8(void* dst, size_t count, uint64_t src) { return copy_d2h(dst, src, (uint64_t)count); }

uint64_t g_swizzle_override = 0;
void bp_bridge_set_swizzle(uint64_t group_m) { g_swizzle_override = group_m; }
uint64_t bp_bridge_get_swizzle(void) { return g_swizzle_override; }

// Decode GEMV auto-dispatch threshold (model rows): 0 = disable GEMV, 1..8 = explicit cap,
// 9 = auto per-mode default in Blood (f16/i16: 4, i8/i4: 8).
uint64_t g_gemv_max = 9;
void bp_bridge_set_gemv_max(uint64_t v) { g_gemv_max = v; }
uint64_t bp_bridge_get_gemv_max(void) { return g_gemv_max; }

// W4A16 C ABI opt-in feature flag: default disabled so existing FP16/INT
// callers and the production INT4 kernel blob are unaffected until enabled.
uint64_t g_w4a16_enabled = 0;
void bp_bridge_set_w4a16_enabled(uint64_t v) { g_w4a16_enabled = v ? 1u : 0u; }
uint64_t bp_bridge_get_w4a16_enabled(void) { return g_w4a16_enabled; }

// Experimental W4A16+AWQ opt-in flag/module (separate from the production
// W4A16 blob and selector; disabled by default).
uint64_t g_w4a16_awq_enabled = 0;
void bp_bridge_set_w4a16_awq_enabled(uint64_t v) { g_w4a16_awq_enabled = v ? 1u : 0u; }
uint64_t bp_bridge_get_w4a16_awq_enabled(void) { return g_w4a16_awq_enabled; }

int32_t bp_bridge_load(const void* image) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    if (!image) { set_error(-113, "null kernel image"); return -113; }
    if (g_module && g_fn_f16 && g_fn_i8 && g_fn_i4 && g_fn_i16 && g_fn_i4_coop1 &&
        g_fn_gemv_f16 && g_fn_gemv_i16 && g_fn_gemv_i8 && g_fn_gemv_i4 &&
        g_fn_i4_8x8 && g_fn_i4_8x4 && g_fn_i4_c8) return 0;
    hipError_t rc = p_hipModuleLoadData(&g_module, image);
    if (rc != 0) { set_hip_error("hipModuleLoadData", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_f16, g_module, "gemm_nt_f16_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_f16_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i8, g_module, "gemm_nt_i8_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i8_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i4, g_module, "gemm_nt_i4_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i4_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i16, g_module, "gemm_nt_i16_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i16_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i4_coop1, g_module, "gemm_nt_i4_coop1_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i4_coop1_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_gemv_f16, g_module, "gemv_nt_f16_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemv_nt_f16_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_gemv_i16, g_module, "gemv_nt_i16_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemv_nt_i16_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_gemv_i8, g_module, "gemv_nt_i8_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemv_nt_i8_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_gemv_i4, g_module, "gemv_nt_i4_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemv_nt_i4_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i4_8x8, g_module, "gemm_nt_i4_8x8_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i4_8x8_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i4_8x4, g_module, "gemm_nt_i4_8x4_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i4_8x4_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_i4_c8, g_module, "gemm_nt_i4_c8_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_i4_c8_kernel)", rc); return (int32_t)rc; }
    return 0;
}

// W4A16 lives in a separate code object (src/w4a16_blob.blood), loaded on demand
// by the first W4A16 call. The production INT4/FP16 kernel module is untouched.
int32_t bp_bridge_load_w4a16(const void* image) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    if (!image) { set_error(-113, "null kernel image"); return -113; }
    if (g_w4_module && g_fn_w4_gemm && g_fn_w4_gemv) return 0;
    hipError_t rc = p_hipModuleLoadData(&g_w4_module, image);
    if (rc != 0) { set_hip_error("hipModuleLoadData(w4a16)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_w4_gemm, g_w4_module, "gemm_nt_w4a16_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_w4a16_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_w4_gemv, g_w4_module, "gemv_nt_w4a16_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemv_nt_w4a16_kernel)", rc); return (int32_t)rc; }
    return 0;
}

// Experimental W4A16+AWQ module: separate code object loaded on demand by the
// AWQ C ABI only. Production W4A16 module/selector stay untouched.
int32_t bp_bridge_load_w4a16_awq(const void* image) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    if (!image) { set_error(-113, "null kernel image"); return -113; }
    if (g_w4awq_module && g_fn_w4awq_gemm && g_fn_w4awq_gemv) return 0;
    hipError_t rc = p_hipModuleLoadData(&g_w4awq_module, image);
    if (rc != 0) { set_hip_error("hipModuleLoadData(w4a16_awq)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_w4awq_gemm, g_w4awq_module, "gemm_nt_w4a16_awq_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemm_nt_w4a16_awq_kernel)", rc); return (int32_t)rc; }
    rc = p_hipModuleGetFunction(&g_fn_w4awq_gemv, g_w4awq_module, "gemv_nt_w4a16_awq_kernel");
    if (rc != 0) { set_hip_error("hipModuleGetFunction(gemv_nt_w4a16_awq_kernel)", rc); return (int32_t)rc; }
    return 0;
}

// kernel: 0 = fp16 dot2, 1 = int8 dot4, 2 = int4 dot8, 3 = int16 dot2, 4 = int4 coop1.
// Every kernel argument is an 8-byte slot (pointers and uint64 dimensions);
// the bridge turns the flat u64 array into the void** kernelParams HIP wants.
int32_t bp_bridge_launch(uint32_t kernel, uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t bx, uint32_t by, uint32_t bz, uint32_t lds,
                         const uint64_t* args, uint64_t nargs) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    hipFunction_t fn = NULL;
    switch (kernel) {
        case 0: fn = g_fn_f16; break;
        case 1: fn = g_fn_i8; break;
        case 2: fn = g_fn_i4; break;
        case 3: fn = g_fn_i16; break;
        case 4: fn = g_fn_i4_coop1; break;
        case 5: fn = g_fn_gemv_f16; break;
        case 6: fn = g_fn_gemv_i8; break;
        case 7: fn = g_fn_gemv_i4; break;
        case 8: fn = g_fn_gemv_i16; break;
        case 9: fn = g_fn_i4_8x8; break;
        case 10: fn = g_fn_i4_8x4; break;
        case 11: fn = g_fn_i4_c8; break;
        case 12: fn = g_fn_w4_gemm; break;
        case 13: fn = g_fn_w4_gemv; break;
        case 14: fn = g_fn_w4awq_gemm; break;
        case 15: fn = g_fn_w4awq_gemv; break;
        default: break;
    }
    if (!fn) { set_error(-114, "kernel not loaded"); return -114; }
    if (!args || nargs == 0 || nargs > 16) { set_error(-115, "bad kernel args"); return -115; }
    uint64_t vals[16];
    void* params[16];
    for (uint64_t i = 0; i < nargs; ++i) {
        vals[i] = args[i];
        params[i] = &vals[i];
    }
    if (g_ev_start && g_ev_stop) p_hipEventRecord(g_ev_start, NULL);
    hipError_t rc = p_hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, lds, NULL, params, NULL);
    if (rc != 0) { set_hip_error("hipModuleLaunchKernel", rc); return (int32_t)rc; }
    if (g_ev_start && g_ev_stop) {
        p_hipEventRecord(g_ev_stop, NULL);
        g_timing_pending = 1;
    }
    return 0;
}

int32_t bp_bridge_sync(void) {
    if (!g_ready) { set_error(-110, "bridge not initialized"); return -110; }
    hipError_t rc = p_hipDeviceSynchronize();
    if (rc != 0) { set_hip_error("hipDeviceSynchronize", rc); return (int32_t)rc; }
    if (g_timing_pending && g_ev_start && g_ev_stop) {
        rc = p_hipEventSynchronize(g_ev_stop);
        if (rc != 0) { set_hip_error("hipEventSynchronize", rc); return (int32_t)rc; }
        float ms = 0.0f;
        rc = p_hipEventElapsedTime(&ms, g_ev_start, g_ev_stop);
        if (rc != 0) { set_hip_error("hipEventElapsedTime", rc); return (int32_t)rc; }
        g_last_ms = (double)ms;
        g_timing_pending = 0;
    }
    return 0;
}

double bp_bridge_last_ms(void) { return g_last_ms; }

int32_t bp_bridge_error(void) { return (int32_t)g_last_code; }

uint64_t bp_bridge_message_copy(char* out, size_t cap) {
    if (!out || cap == 0) return 0;
    size_t len = strlen(g_msg);
    size_t n = len < cap - 1 ? len : cap - 1;
    memcpy(out, g_msg, n);
    out[n] = '\0';
    return (uint64_t)n;
}
