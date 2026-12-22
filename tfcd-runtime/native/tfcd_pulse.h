/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_PULSE_H
#define TFCD_PULSE_H

#include <stddef.h>
#include <stdint.h>

/* Each row is torso xyz, arm xyz, leg xyz in m/s^2. One complete second. */
int tfcd_pulse_encode(const double input[225], int16_t code[36]);

typedef struct tfcd_pulse_bank tfcd_pulse_bank;
typedef struct {
    int32_t label;       /* -1 is an abstention */
    int32_t strength;    /* 0, 1, 2 */
    int32_t examined;
    int32_t early;       /* proved without searching every class */
} tfcd_pulse_result;

/* Class counts are nonzero, and examples are contiguous by class. */
tfcd_pulse_bank *tfcd_pulse_open(const int16_t *codes, size_t examples,
                                 const uint8_t *counts, size_t classes);
void tfcd_pulse_drop(tfcd_pulse_bank *bank);
/* Use hint = -1 for a reference full traversal. No allocation or mutable global state. */
int tfcd_pulse_search(const tfcd_pulse_bank *bank, const int16_t query[36],
                      int hint, tfcd_pulse_result *out);

#endif
