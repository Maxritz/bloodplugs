#include "rdna2_llm/rdna2_llm.h"
#include "internal/error_internal.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>

namespace {
thread_local std::string g_last_error = "ok";
}

void rdna2_set_error(const char *fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    buf[sizeof(buf) - 1] = '\0';
    g_last_error = buf;
}

void rdna2_clear_error(void) {
    g_last_error = "ok";
}

extern "C" RDNA2_LLM_API rdna2_status_t rdna2_get_last_error(char *buffer, size_t buffer_size) {
    if (!buffer || buffer_size == 0) {
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    const size_t n = g_last_error.size();
    const size_t copy = (n < buffer_size - 1) ? n : (buffer_size - 1);
    std::memcpy(buffer, g_last_error.data(), copy);
    buffer[copy] = '\0';
    return RDNA2_OK;
}

extern "C" RDNA2_LLM_API const char *rdna2_status_name(rdna2_status_t status) {
    switch (status) {
        case RDNA2_OK: return "RDNA2_OK";
        case RDNA2_ERR_INVALID_ARGUMENT: return "RDNA2_ERR_INVALID_ARGUMENT";
        case RDNA2_ERR_INVALID_STRUCT_SIZE: return "RDNA2_ERR_INVALID_STRUCT_SIZE";
        case RDNA2_ERR_ABI_MISMATCH: return "RDNA2_ERR_ABI_MISMATCH";
        case RDNA2_ERR_UNSUPPORTED: return "RDNA2_ERR_UNSUPPORTED";
        case RDNA2_ERR_UNSUPPORTED_ARCH: return "RDNA2_ERR_UNSUPPORTED_ARCH";
        case RDNA2_ERR_UNSUPPORTED_FORMAT: return "RDNA2_ERR_UNSUPPORTED_FORMAT";
        case RDNA2_ERR_INVALID_SHAPE: return "RDNA2_ERR_INVALID_SHAPE";
        case RDNA2_ERR_INVALID_ALIGNMENT: return "RDNA2_ERR_INVALID_ALIGNMENT";
        case RDNA2_ERR_NO_DEVICE: return "RDNA2_ERR_NO_DEVICE";
        case RDNA2_ERR_HIP: return "RDNA2_ERR_HIP";
        case RDNA2_ERR_OUT_OF_MEMORY: return "RDNA2_ERR_OUT_OF_MEMORY";
        case RDNA2_ERR_BUFFER_TOO_SMALL: return "RDNA2_ERR_BUFFER_TOO_SMALL";
        case RDNA2_ERR_NOT_FOUND: return "RDNA2_ERR_NOT_FOUND";
        case RDNA2_ERR_INTERNAL: return "RDNA2_ERR_INTERNAL";
        default: return "RDNA2_ERR_UNKNOWN";
    }
}
