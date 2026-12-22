/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_EDGE_H
#define TFCD_EDGE_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define TFCD_EDGE_ABI UINT64_C(0x5446434445000001)
#define TFCD_EDGE_PACKET 196
#define TFCD_EDGE_WIDTH 28
#define TFCD_EDGE_UNKNOWN 255

/* Fixed-size RAM for one exclusive writer. Do not serialize this object.
 * Reinitialize with the position confirmed by the receiver on restart. */
typedef struct { uint64_t opaque[48]; } tfcd_edge;
uint64_t tfcd_edge_abi(void);
size_t tfcd_edge_size(void);
int32_t tfcd_edge_init(tfcd_edge *dst, size_t len, int64_t through, uint64_t saved,
                        uint8_t stable, uint8_t seen);

/* Frame points to 28 TFCDI001 bytes. For a clean end only use NULL, 0.
 * Output is a disjoint, initialized, writable buffer of 196 bytes. A return
 * of zero buffers one input. A positive result is the valid output length.
 * On failure return a negative value and leave state and output unchanged.
 * Keep input until a corresponding disk receipt is confirmed downstream. */
int32_t tfcd_edge_push(tfcd_edge *state, const uint8_t *frame, size_t len,
                        uint8_t *out, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
