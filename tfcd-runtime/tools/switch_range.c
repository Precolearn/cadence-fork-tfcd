/* SPDX-License-Identifier: GPL-3.0-only
 * Sweep a single switch threshold. Upper ends are exclusive; a tie is not a switch. */
#include "issued_primitives.h"
#include <math.h>

extern int tfcd_witness_set(double, double);
extern int tfcd_witness_read(const void *, unsigned, double *);

static double replay_segment(double start, double limit) {
    check(start >= 0.2 && start <= 1. && start < limit, "interval");
    check(!tfcd_witness_set(start, 1.01), "threshold");
    Log log = {.first = -1, .reward = 2};
    guard(&core);
    int until = -1;
    double end = limit;
    for (int t = 0; t < HISTORY; ++t) {
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        log.asked[t] = plan[t] || t <= until;
        int j = t - 4;
        if (j < 0 || !log.asked[j] || j == fault)
            continue;
        unsigned ok = log.sent[j] == stream.y[j];
        if (!ok)
            until = t + 2;
        apply(&log, stream.x[j], (Receipt){j, log.sent[j], ok}, MATCHED);
        if (log.kept[j]) {
            double s[3];
            check(!tfcd_witness_read(core.actor, log.paid[j], s), "observer");
            check(isfinite(s[0]) && isfinite(s[1]) && isfinite(s[2]), "finite");
            check(core.n > 1 || s[0] < 0.03, "cold start");
            if (s[0] >= 0.03 && s[1] >= 1.01 && start < s[2] && s[2] < end)
                end = s[2];
        }
    }
    check(core.n >= 2 && (fault < 0 || log.asked[fault]), "coverage");
    for (int i = 0; i < HISTORY; ++i)
        log.held[i] = (unsigned char)recall(&branch, hold.x[i], log.context);
    if (fault < 0)
        memcpy(clean, log.asked, HISTORY);
    check(start < end && end <= limit, "did not advance");
    const double bounds[2] = {start, end};
    uint16_t code = (uint16_t)(fault + 1);
    check(fwrite(&code, sizeof(code), 1, stdout) == 1 &&
              fwrite(bounds, sizeof(bounds), 1, stdout) == 1, "bounds");
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(log.replay);
    emit(log.reported);
    emit(log.paid);
    return end;
}

int main(void) {
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
              fread(&stream, sizeof(stream), 1, stdin) == 1 &&
              fread(&hold, sizeof(hold), 1, stdin) == 1 &&
              fread(plan, sizeof(plan), 1, stdin) == 1 && fgetc(stdin) == EOF && !ferror(stdin),
          "fixture");
    for (int j = 0; j < HISTORY; j++)
        check(plan[j] < 2 && (j >= 64 || plan[j]) && stream.y[j] < 2, "schedule");
    double lo = 0.2;
    while (lo <= 1.) {
        fault = -1;
        double hi = replay_segment(lo, nextafter(1., 2.));
        for (fault = 0; fault < HISTORY; ++fault) {
            if (clean[fault]) {
                double here = lo;
                while (here < hi)
                    here = replay_segment(here, hi);
            }
        }
        lo = hi;
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
