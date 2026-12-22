/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_ORDER_H
#define TFCD_ORDER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#define TFCD_ORDER_ABI UINT64_C(0x544643444b000001)
uint64_t tfcd_order_abi(void);

/* Recognize an IMU line of up to 2048 bytes. Unescaped field names may
 * be permuted. Supply disjoint buffers, previous = -1 to start, cut = 0
 * or 1 and size = 28. A return of -1 leaves output unchanged and calls
 * for full parsing of the original input. Otherwise returns timestamp. */
int64_t tfcd_order_packet(const uint8_t *input, size_t len, int64_t previous,
                          uint32_t cut, uint8_t *out, size_t size);
#ifdef __cplusplus
}
#endif
#endif
