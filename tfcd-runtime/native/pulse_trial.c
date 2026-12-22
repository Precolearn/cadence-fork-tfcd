/* SPDX-License-Identifier: GPL-3.0-only */
#define _POSIX_C_SOURCE 200809L
#include "tfcd_pulse.h"

#include <errno.h>
#include <time.h>

static int64_t raw_ns(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC_RAW,&now)) return -1;
    return (int64_t)now.tv_sec*1000000000+now.tv_nsec;
}

static int until(int64_t target) {
    for (;;) {
        const int64_t current=raw_ns();
        if (current<0) return -1;
        const int64_t wait=target-current;
        if (wait<=0) return 0;
        struct timespec left={wait/1000000000,wait%1000000000};
        if (nanosleep(&left,NULL) && errno!=EINTR) return -1;
    }
}

/* Data are 2,845 seconds for a single participant. Output includes every label
   and vote strength. Timing is enabled only for the paced experiment. */
int tfcd_pulse_window(const tfcd_pulse_bank *bank,const double *frames,
                       const uint8_t *aliases,int terms,int fast,
                       int64_t initial_ns,uint8_t *out,int64_t *late,int64_t *work) {
    if (!bank || !frames || !aliases || !out || !work || terms<1 || terms>24 ||
        (initial_ns!=0 && !late) || initial_ns<0 || initial_ns>INT64_MAX-3000000000LL) return -1;
    int hint=-1;
    int64_t examined=0, early=0;
    for (int i=0;i<2845;i++) {
        const int64_t release=initial_ns+1000000LL*i;
        if (initial_ns && until(release)) return -1;
        int16_t signature[36];
        tfcd_pulse_result result;
        if (tfcd_pulse_encode(frames+225*i,signature) ||
            tfcd_pulse_search(bank,signature,fast?hint:-1,&result) ||
            result.label>=terms || result.label< -1) return -1;
        hint=result.label;
        out[2*i]=hint<0?0:aliases[hint]+1;
        out[2*i+1]=(uint8_t)result.strength;
        examined+=result.examined;
        early+=result.early;
        if (initial_ns) {
            late[i]=raw_ns()-release;
            if (late[i]<0) return -1;
        }
    }
    work[0]=examined;
    work[1]=early;
    return 0;
}
