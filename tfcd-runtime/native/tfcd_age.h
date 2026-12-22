/* SPDX-License-Identifier: GPL-3.0-only
 * Optional, shadow-only observer for binary feedback. No ownership of the actor. */
#ifndef TFCD_AGE_H
#define TFCD_AGE_H
#include "tfcd.h"

#define TFCD_AGE_LIMIT_NS UINT64_C(8000000)
#define TFCD_AGE_WINDOW 4

typedef struct {
    double prior[4], innovations[TFCD_AGE_WINDOW][4];
    uint32_t count, next;
} TfcdAge;

typedef struct {
    double blind, residual;
    uint64_t fixed, corrected, live;
} TfcdShadow;

/* Begin with a zeroed state per independent group. Only binary, deterministic,
   exactly-one-correct outcomes permit inference from a failed action. */
int tfcd_age_observe(TfcdAge *state, const double x[4], const TfcdDecision *previous, uint64_t reward,
                     const TfcdDecision *current, uint64_t entered, TfcdShadow *shadow);

/* The observer is read-only with respect to the sealed decision. Check again at
   the last available timestamp. A rejected result carries no correction. */
void tfcd_age_finish(const TfcdDecision *sealed, uint64_t now, TfcdShadow *shadow);
#endif
