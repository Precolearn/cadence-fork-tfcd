/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_ANS_H
#define TFCD_ANS_H
#include <stddef.h>
#include <stdint.h>
#define TFCD_ANS_ABI UINT64_C(0x54464344414e5303)
typedef uint32_t (*tfcd_nibble)(void);
uint64_t tfcd_ans_size(uint32_t index);
int32_t tfcd_ans_init(void *arena, size_t capacity, const uint64_t state[8], uint64_t spent,
                      uint32_t arm);
int32_t tfcd_ans_tick(void *arena, const double sample[24], uint64_t result[24]);
int32_t tfcd_ans_tick_random(void *arena, const double sample[24], uint64_t result[24],
                             tfcd_nibble draw);
int32_t tfcd_product(const uint16_t *factors, size_t count, uint64_t ordinal);
#endif
