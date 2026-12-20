/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_TRACE_H
#define TFCD_TRACE_H
#include "tfcd.h"
#define HISTORY 680
typedef struct {
    double x[HISTORY][4];
    uint64_t y[HISTORY];
} Samples;
typedef struct {
    uint64_t due, entered, issued, cpu_before, cpu_after;
    TfcdDecision d;
} Frame;
typedef struct {
    uint64_t start, computed, finished, cpu_ns, permit, replays;
    TfcdUpdate task;
} Lesson;
_Static_assert(sizeof(Frame) == 21 * 8 && sizeof(Lesson) == 14 * 8, "binary trace format");
#endif
