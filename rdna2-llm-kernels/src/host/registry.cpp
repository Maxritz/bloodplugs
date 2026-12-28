/* Phase 0 capability registry: design catalogue only.
 *
 * Every record is PLANNED with compiled=0, reachable=0. No operator/format is
 * advertised as implemented until its kernel family passes its gates. Record
 * IDs are public registry IDs, not internal HIP kernel IDs.
 */
#include "rdna2_llm/rdna2_llm.h"
#include "internal/error_internal.h"

#include <cstring>
#include <cstdio>

namespace {
struct FormatRow {
    uint32_t format;
    uint32_t tier;
    const char *name;
};
const FormatRow kFormats[] = {
    {RDNA2_FMT_F16, RDNA2_FMT_TIER_A, "F16"},
    {RDNA2_FMT_F32, RDNA2_FMT_TIER_A, "F32"},
    {RDNA2_FMT_BF16, RDNA2_FMT_TIER_A, "BF16"},
    {RDNA2_FMT_Q8_0, RDNA2_FMT_TIER_A, "Q8_0"},
    {RDNA2_FMT_Q4_0, RDNA2_FMT_TIER_A, "Q4_0"},
    {RDNA2_FMT_Q4_1, RDNA2_FMT_TIER_A, "Q4_1"},
    {RDNA2_FMT_Q5_0, RDNA2_FMT_TIER_A, "Q5_0"},
    {RDNA2_FMT_Q5_1, RDNA2_FMT_TIER_A, "Q5_1"},
    {RDNA2_FMT_W4A16_G32, RDNA2_FMT_TIER_A, "W4A16_G32"},
    {RDNA2_FMT_Q2_K, RDNA2_FMT_TIER_B, "Q2_K"},
    {RDNA2_FMT_Q3_K, RDNA2_FMT_TIER_B, "Q3_K"},
    {RDNA2_FMT_Q4_K, RDNA2_FMT_TIER_B, "Q4_K"},
    {RDNA2_FMT_Q5_K, RDNA2_FMT_TIER_B, "Q5_K"},
    {RDNA2_FMT_Q6_K, RDNA2_FMT_TIER_B, "Q6_K"},
    {RDNA2_FMT_IQ_RESERVED, RDNA2_FMT_TIER_C, "IQ_RESERVED"},
    {RDNA2_FMT_TERNARY_RESERVED, RDNA2_FMT_TIER_C, "TERNARY_RESERVED"},
    {RDNA2_FMT_FP8_RESERVED, RDNA2_FMT_TIER_C, "FP8_RESERVED"},
};

struct KernelRow {
    const char *name;
    uint32_t op;
    uint32_t arithmetic;
    uint32_t execution;
    uint64_t format_mask;
    uint64_t layout_mask;
};
#define FBIT(f) (1ull << (f))
const KernelRow kPlannedKernels[] = {
    {"matrix.f16_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_F16F16, RDNA2_EXEC_GEMM, FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_NT_ROW_MAJOR | RDNA2_LAYOUT_STRIDED},
    {"matrix.f16_gemv", RDNA2_OP_MATVEC_BATCH, RDNA2_ARITH_F16F16, RDNA2_EXEC_BATCHED_GEMV, FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.i8_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_I8I8, RDNA2_EXEC_GEMM, FBIT(RDNA2_FMT_Q8_0), RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.i8_gemv", RDNA2_OP_MATVEC_BATCH, RDNA2_ARITH_I8I8, RDNA2_EXEC_BATCHED_GEMV, FBIT(RDNA2_FMT_Q8_0), RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.i16_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_I16I16, RDNA2_EXEC_GEMM, 0, RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.i16_gemv", RDNA2_OP_MATVEC_BATCH, RDNA2_ARITH_I16I16, RDNA2_EXEC_BATCHED_GEMV, 0, RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.i4_c8_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_I4I4, RDNA2_EXEC_GEMM, 0, RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.i4_gemv", RDNA2_OP_MATVEC_BATCH, RDNA2_ARITH_I4I4, RDNA2_EXEC_BATCHED_GEMV, 0, RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"matrix.w4a16_g32_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_W4A16, RDNA2_EXEC_GEMM, FBIT(RDNA2_FMT_W4A16_G32), RDNA2_LAYOUT_NT_ROW_MAJOR | RDNA2_LAYOUT_W4_META_TRANSPOSED},
    {"matrix.w4a16_g32_gemv", RDNA2_OP_MATVEC_BATCH, RDNA2_ARITH_W4A16, RDNA2_EXEC_BATCHED_GEMV, FBIT(RDNA2_FMT_W4A16_G32), RDNA2_LAYOUT_NT_ROW_MAJOR | RDNA2_LAYOUT_W4_META_TRANSPOSED | RDNA2_LAYOUT_W4_META_ROW_MAJOR},
    {"matrix.w4a16_chunked_gemv", RDNA2_OP_MATVEC_BATCH, RDNA2_ARITH_W4A16, RDNA2_EXEC_BATCHED_GEMV, FBIT(RDNA2_FMT_W4A16_G32), RDNA2_LAYOUT_W4_META_TRANSPOSED | RDNA2_LAYOUT_W4_META_ROW_MAJOR},
    {"matrix.w4a16_smallm_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_W4A16, RDNA2_EXEC_SMALL_M_GEMM, FBIT(RDNA2_FMT_W4A16_G32), RDNA2_LAYOUT_NT_ROW_MAJOR | RDNA2_LAYOUT_W4_META_TRANSPOSED},
    {"matrix.grouped_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_F16F16, RDNA2_EXEC_GROUPED_GEMM, FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_NT_ROW_MAJOR | RDNA2_LAYOUT_STRIDED},
    {"matrix.split_k_gemm", RDNA2_OP_MATMUL, RDNA2_ARITH_F16F16, RDNA2_EXEC_SPLIT_K, FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_NT_ROW_MAJOR},
    {"ops.rmsnorm", RDNA2_OP_RMSNORM, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ELEMENTWISE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_BF16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"ops.layernorm", RDNA2_OP_LAYERNORM, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ELEMENTWISE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_BF16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"ops.residual_add", RDNA2_OP_RESIDUAL, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ELEMENTWISE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_BF16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"ops.rope", RDNA2_OP_ROPE, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ROPE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"ops.swiglu", RDNA2_OP_SWIGLU, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ELEMENTWISE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_BF16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"ops.embedding_gather", RDNA2_OP_EMBEDDING_GATHER, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ELEMENTWISE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_BF16) | FBIT(RDNA2_FMT_Q8_0), RDNA2_LAYOUT_STRIDED},
    {"ops.softmax", RDNA2_OP_SOFTMAX, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ELEMENTWISE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"attention.prefill_flash", RDNA2_OP_ATTENTION_PREFILL, RDNA2_ARITH_F16F16, RDNA2_EXEC_ATTENTION, FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_STRIDED},
    {"attention.decode", RDNA2_OP_ATTENTION_DECODE, RDNA2_ARITH_F16F16, RDNA2_EXEC_ATTENTION, FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_HEAD_MAJOR_KV | RDNA2_LAYOUT_PAGED_KV},
    {"attention.kv_append", RDNA2_OP_KV_APPEND, RDNA2_ARITH_ELEMENTWISE, RDNA2_EXEC_ATTENTION, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_Q8_0), RDNA2_LAYOUT_HEAD_MAJOR_KV | RDNA2_LAYOUT_PAGED_KV},
    {"sampling.sample", RDNA2_OP_SAMPLE, RDNA2_ARITH_F32F32, RDNA2_EXEC_SAMPLING, FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
    {"moe.router_dispatch", RDNA2_OP_MOE_DISPATCH, RDNA2_ARITH_F32F32, RDNA2_EXEC_MOE, FBIT(RDNA2_FMT_F32) | FBIT(RDNA2_FMT_F16), RDNA2_LAYOUT_STRIDED},
    {"moe.combine", RDNA2_OP_MOE_COMBINE, RDNA2_ARITH_F16F16, RDNA2_EXEC_MOE, FBIT(RDNA2_FMT_F16) | FBIT(RDNA2_FMT_F32), RDNA2_LAYOUT_STRIDED},
};
#undef FBIT
constexpr uint32_t kKernelCount = (uint32_t)(sizeof(kPlannedKernels) / sizeof(kPlannedKernels[0]));
}

uint32_t rdna2_registry_planned_operator_mask(void) {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < kKernelCount; ++i) {
        mask |= (1ull << kPlannedKernels[i].op);
    }
    return (uint32_t)mask;
}

uint32_t rdna2_registry_planned_format_mask(void) {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < kKernelCount; ++i) mask |= kPlannedKernels[i].format_mask;
    return (uint32_t)mask;
}

extern "C" RDNA2_LLM_API uint32_t rdna2_kernel_registry_count(void) {
    return kKernelCount;
}

extern "C" RDNA2_LLM_API rdna2_status_t rdna2_get_kernel_registry(uint32_t index, rdna2_kernel_record *out) {
    if (!out) {
        rdna2_set_error("kernel record output pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    if (out->abi_version != RDNA2_LLM_ABI_VERSION) {
        rdna2_set_error("ABI version mismatch: caller=%u library=%u", out->abi_version, RDNA2_LLM_ABI_VERSION);
        return RDNA2_ERR_ABI_MISMATCH;
    }
    if (out->struct_size != (uint32_t)sizeof(rdna2_kernel_record)) {
        rdna2_set_error("struct_size mismatch for rdna2_kernel_record");
        return RDNA2_ERR_INVALID_STRUCT_SIZE;
    }
    if (index >= kKernelCount) {
        rdna2_set_error("kernel registry index %u out of range (count=%u)", index, kKernelCount);
        return RDNA2_ERR_NOT_FOUND;
    }
    std::memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(rdna2_kernel_record);
    out->abi_version = RDNA2_LLM_ABI_VERSION;
    out->record_id = index;
    const KernelRow &row = kPlannedKernels[index];
    std::snprintf(out->name, sizeof(out->name), "%s", row.name);
    out->op = row.op;
    out->status = RDNA2_KERNEL_STATUS_PLANNED;
    out->arithmetic = row.arithmetic;
    out->execution = row.execution;
    out->format_mask = row.format_mask;
    out->layout_mask = row.layout_mask;
    out->arch_mask = RDNA2_ARCH_GFX1031;
    out->compiled = 0;
    out->reachable = 0;
    rdna2_clear_error();
    return RDNA2_OK;
}

extern "C" RDNA2_LLM_API rdna2_status_t rdna2_query_format(uint32_t format, rdna2_format_info *out) {
    if (!out) {
        rdna2_set_error("format output pointer is null");
        return RDNA2_ERR_INVALID_ARGUMENT;
    }
    if (out->abi_version != RDNA2_LLM_ABI_VERSION) {
        rdna2_set_error("ABI version mismatch: caller=%u library=%u", out->abi_version, RDNA2_LLM_ABI_VERSION);
        return RDNA2_ERR_ABI_MISMATCH;
    }
    if (out->struct_size != (uint32_t)sizeof(rdna2_format_info)) {
        rdna2_set_error("struct_size mismatch for rdna2_format_info");
        return RDNA2_ERR_INVALID_STRUCT_SIZE;
    }
    for (const FormatRow &row : kFormats) {
        if (row.format == format) {
            std::memset(out, 0, sizeof(*out));
            out->struct_size = (uint32_t)sizeof(rdna2_format_info);
            out->abi_version = RDNA2_LLM_ABI_VERSION;
            out->format = row.format;
            out->tier = row.tier;
            out->implemented = 0;
            out->validated = 0;
            std::snprintf(out->name, sizeof(out->name), "%s", row.name);
            rdna2_clear_error();
            return RDNA2_OK;
        }
    }
    rdna2_set_error("format %u is not in the catalogue", format);
    return RDNA2_ERR_UNSUPPORTED_FORMAT;
}
