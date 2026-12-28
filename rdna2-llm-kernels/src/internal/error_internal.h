#ifndef RDNA2_LLM_ERROR_INTERNAL_H
#define RDNA2_LLM_ERROR_INTERNAL_H

#include "rdna2_llm/types.h"

void rdna2_set_error(const char *fmt, ...);
void rdna2_clear_error(void);

/* Internal helpers shared between runtime query and host registry. */
int32_t rdna2_hip_device_count(int32_t *count_out);
int32_t rdna2_hip_query_props(uint32_t device_id, rdna2_device_info *out);
uint32_t rdna2_registry_planned_operator_mask(void);
uint32_t rdna2_registry_planned_format_mask(void);

#endif
