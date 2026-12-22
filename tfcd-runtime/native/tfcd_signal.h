// SPDX-License-Identifier: GPL-3.0-only
#ifndef TFCD_SIGNAL_H
#define TFCD_SIGNAL_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Row-major input of 128 triaxial readings expressed in g. Caller owns
 * both arrays and must not overlap them. Returns 0 on success, 1 for an
 * ambiguous spectral peak (retry with reference), -1 for invalid data/lengths. */
int tfcd_signal_128(const double *input, size_t samples, double *output, size_t features);

#ifdef __cplusplus
}
#endif
#endif
