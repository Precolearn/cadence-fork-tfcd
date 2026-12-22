/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_DELTA_H
#define TFCD_DELTA_H
#include "tfcd_pulse.h"

/* A snapshot is read-only, and owns its copy of all vectors. The caller
   releases it with tfcd_delta_drop. Pass NULL and -1 only for initial load.
   Subsequent changes must append a single five-second lesson in one word. */
typedef struct tfcd_delta tfcd_delta;
tfcd_delta *tfcd_delta_stage(const tfcd_delta *old, int changed, const int16_t *codes,
                             size_t examples, const uint8_t *counts, size_t classes);
const tfcd_pulse_bank *tfcd_delta_searchable(const tfcd_delta *current);
void tfcd_delta_drop(tfcd_delta *current);
int tfcd_delta_stats(const tfcd_delta *current, uint32_t *distances,
                     uint32_t *dirty, uint32_t *bytes);
/* Offline equivalence check. Not called in the ordinary sensing path. */
int tfcd_delta_check(const tfcd_delta *current);
#endif
