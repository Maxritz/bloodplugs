/* RDNA2 LLM Kernel Pack — explicit quantised weight format identifiers.
 *
 * Format support is explicit; the library never guesses a format from a byte
 * count or model name. Phase 0 defines the public identifiers and catalogue
 * metadata only: NO format is advertised as implemented or validated yet
 * (rdna2_format_info.implemented == 0 for all entries). Each format requires
 * its own specification, CPU unpack/dequant reference, device tile loader,
 * numerical tests and registration before being marked implemented.
 */
#ifndef RDNA2_LLM_FORMATS_H
#define RDNA2_LLM_FORMATS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Formats are grouped in tiers. Numeric values are stable public identifiers. */
enum {
    RDNA2_FMT_NONE = 0,
    /* Tier A: first useful GGUF + canonical W4A16 coverage (planned) */
    RDNA2_FMT_F16 = 1,
    RDNA2_FMT_F32 = 2,
    RDNA2_FMT_BF16 = 3,
    RDNA2_FMT_Q8_0 = 4,
    RDNA2_FMT_Q4_0 = 5,
    RDNA2_FMT_Q4_1 = 6,
    RDNA2_FMT_Q5_0 = 7,
    RDNA2_FMT_Q5_1 = 8,
    RDNA2_FMT_W4A16_G32 = 9,
    /* Tier B: K-quant coverage (planned) */
    RDNA2_FMT_Q2_K = 10,
    RDNA2_FMT_Q3_K = 11,
    RDNA2_FMT_Q4_K = 12,
    RDNA2_FMT_Q5_K = 13,
    RDNA2_FMT_Q6_K = 14,
    /* Tier C: later special formats (reserved, not planned for first release) */
    RDNA2_FMT_IQ_RESERVED = 15,
    RDNA2_FMT_TERNARY_RESERVED = 16,
    RDNA2_FMT_FP8_RESERVED = 17,
    RDNA2_FMT_COUNT = 18
};

enum {
    RDNA2_FMT_TIER_A = 1,
    RDNA2_FMT_TIER_B = 2,
    RDNA2_FMT_TIER_C = 3
};

typedef struct rdna2_format_info {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t format;
    uint32_t tier;
    uint32_t implemented;       /* 0 in Phase 0 for every format */
    uint32_t validated;         /* 0 in Phase 0 for every format */
    char name[32];
    uint32_t reserved[8];
} rdna2_format_info;

#ifdef __cplusplus
}
#endif

#endif /* RDNA2_LLM_FORMATS_H */
