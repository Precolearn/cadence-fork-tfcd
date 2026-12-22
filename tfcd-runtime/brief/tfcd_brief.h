/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_BRIEF_H
#define TFCD_BRIEF_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
#define TFCD_BRIEF_ABI UINT64_C(0x5446434442000001)
#define TFCD_BRIEF_PACKET 26
#define TFCD_BRIEF_WIDTH 28

/* Opaque 8-byte aligned state, one exclusive writer. Reinitialize from
 * a confirmed receipt, never from the last successful send alone. */
typedef struct { uint64_t opaque[20]; } tfcd_brief;
uint64_t tfcd_brief_abi(void);
size_t tfcd_brief_size(void);
int32_t tfcd_brief_init(tfcd_brief *dst, size_t len, int64_t through,
                        uint64_t saved, uint8_t stable, uint8_t seen);
/* Nonoverlapping buffers. One 28-byte input, or NULL and zero at EOF.
 * Output capacity >= 26. Zero means pending. Positive means bytes to send
 * now. A negative result leaves state and output unchanged. */
int32_t tfcd_brief_push(tfcd_brief *state, const uint8_t *input, size_t n,
                        uint8_t *out, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
