// SPDX-License-Identifier: GPL-3.0-only
#ifndef TFCD_DECIMAL_H
#define TFCD_DECIMAL_H
#include <stddef.h>
#include <stdint.h>
#define TFCD_DECIMAL_ABI UINT64_C(0x544643444a000001)
#ifdef __cplusplus
extern "C" {
#endif
uint64_t tfcd_decimal_abi(void);
/* The input is one record, not a NUL-terminated string. Supply 28 writable
   output bytes. On a match returns the timestamp and one TFCDI001 record.
   All other cases return -1 without updating the output. The caller then
   has to run the strict general decoder or reject the record. */
int64_t tfcd_decimal_packet(const uint8_t *input, size_t len, int64_t previous,
                            uint32_t segment, uint8_t *output, size_t capacity);
#ifdef __cplusplus
}
#endif
#endif
