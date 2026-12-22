/* SPDX-License-Identifier: GPL-3.0-only
 * A caller owns an aligned, initialized window. No concurrent calls on it.
 * One record: signed LE i64 time in [0, INT64_MAX] ns, then nine LE i16
 * components (torso/arm/leg x,y,z) in units of 1/128 m/s^2, range
 * [-19968,19968]. Last LE u16 is 0 or 1 (first sample after a cut).
 * Time must strictly increase, including after a cut. An interval outside
 * [32,48] ms also cuts the partial window. No padding on the wire.
 */
#ifndef TFCD_IMU_H
#define TFCD_IMU_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define TFCD_IMU_ABI UINT64_C(0x5446434449000001)
#define TFCD_IMU_WIDTH 28u
#define TFCD_IMU_RATE 25u
#define TFCD_IMU_PENDING UINT32_MAX
typedef struct { uint64_t opaque[14]; } tfcd_imu_window;
typedef struct {
    int64_t stamp;             /* time of last accepted input */
    uint32_t dropped, pending; /* cut frames in call, incomplete frames after call */
    uint32_t mask, first;      /* 0..7 or PENDING, first window of segment */
    uint32_t additions, early; /* per call, includes prefixes cut later */
} tfcd_imu_reading;
enum tfcd_imu_fault {
    TFCD_IMU_OK=0, TFCD_IMU_ARGUMENT=1, TFCD_IMU_STATE=2, TFCD_IMU_SIZE=3,
    TFCD_IMU_CLOCK=4, TFCD_IMU_MEASUREMENT=5, TFCD_IMU_FLAGS=6
};
uint64_t tfcd_imu_abi(void);
size_t tfcd_imu_size(uint32_t which); /* 0 window, 1 reading */
/* Supply sizeof(*dest) and -1 for a new stream or the last acknowledged time.
 * All pointers must be disjoint. Window and reading require 8-byte alignment.
 * Failures leave all outputs unchanged. */
uint32_t tfcd_imu_init(tfcd_imu_window *dest, size_t size, int64_t previous);
/* 1..(25-pending) records, len in bytes. A measurement is ready only when
 * mask != TFCD_IMU_PENDING. Submit more records after any dropped prefix. */
uint32_t tfcd_imu_push(tfcd_imu_window *dest, const uint8_t *src, size_t len, tfcd_imu_reading *out);
#ifdef __cplusplus
}
#endif
#endif
