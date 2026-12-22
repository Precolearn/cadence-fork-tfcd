/* SPDX-License-Identifier: GPL-3.0-only
 * Serial S1/S2 scheduler for replay. All trial data and arenas are owned by the caller.
 * No access to an actuator, OS scheduling policies or source of live observations. */
#define _POSIX_C_SOURCE 200809L
#include "tfcd_age.h"
#include <errno.h>
#include <time.h>
#include <string.h>

enum { LOGICAL, EDGE, PACED };

typedef struct {
    TfcdDecision decision;
    TfcdShadow shadow;
    uint64_t due, entered, checked, returned, reward, depth, drained, reason;
    uint64_t begin_ns, observer_ns, core_ns, teacher_ns;
} Record;

_Static_assert(sizeof(Record) == 33 * 8, "trace wire size");

static uint64_t clock_ns(void) {
    struct timespec t;
    return clock_gettime(CLOCK_MONOTONIC, &t) ? 0
                                              : (uint64_t)t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}

static int until(uint64_t deadline) {
    struct timespec t = {(time_t)(deadline / 1000000000), (long)(deadline % 1000000000)};
    int e;
    do {
        e = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, NULL);
    } while (e == EINTR);
    return e;
}

/* Reason bits are not mutually exclusive. A batch is learned in order. It only
   exposes the last version, including on the last step of an independent group. */
static uint64_t triggers(const TfcdDecision *d, uint64_t period, uint64_t cadence, uint64_t depth,
                         int force, int reactive, uint64_t reward) {
    uint64_t reason = (depth >= cadence) + (force ? 2 : 0);
    if (reactive) {
        if (!d->serial)
            reason |= 4;
        else if (d->stamp - d->observed_ns + period >= TFCD_AGE_LIMIT_NS)
            reason |= 8;
        if (reward == 0)
            reason |= 16;
    }
    return reason;
}

/* x has groups*each rows of four finite observations. truth has groups*each
   binary values. Only the previously issued action is scored here. */
int tfcd_age_trial(void *lane, void *actor, void *teacher, const TfcdModel *models, const double *x,
                   const uint64_t *truth, Record *rows, size_t groups, size_t each, uint64_t period,
                   uint64_t cadence, unsigned mode, unsigned reactive) {
    if (!lane || !actor || !teacher || !models || !x || !truth || !rows || !groups || groups > 20 ||
        each < 2 || each > 680 || cadence < 1 || cadence > 32 || period < 100000 || period > 10000000 ||
        mode > PACED || reactive > 1 || (mode == EDGE && (period != 3999950 || cadence != 1)) ||
        tfcd_abi() != TFCD_ABI || tfcd_size(3) != sizeof(TfcdModel) ||
        tfcd_size(4) != sizeof(TfcdDecision) || tfcd_size(5) != sizeof(TfcdUpdate) ||
        tfcd_initialize(lane, actor, teacher))
        return -1;
    const uint64_t start = mode == PACED ? clock_ns() + 100000000 : 100000000;
    const uint64_t lease = TFCD_AGE_LIMIT_NS;
    uint64_t depth = 0, serial = 0;
    TfcdAge state = {0};
    for (size_t i = 0; i < groups * each; i++) {
        Record *r = rows + i;
        const size_t j = i % each;
        if (!j) {
            if (depth)
                return -2;
            memset(&state, 0, sizeof state);
        }
        const TfcdDecision *last = j ? &rows[i - 1].decision : NULL;
        TfcdDecision *d = &r->decision;
        TfcdShadow *shadow = &r->shadow;
        const uint64_t due = start + i * period;
        if (mode == PACED && until(due))
            return -3;
        const uint64_t before = clock_ns();
        const uint64_t entered = mode == PACED ? before : due;
        const uint64_t reward = last ? last->issued == truth[i - 1] : 2;
        if (before == 0 || entered < due || (j && truth[i - 1] > 1) ||
            tfcd_begin(lane, actor, models + i / each, x + 4 * i, i, each, due, entered, reward, lease,
                       1, d))
            return -4;
        const uint64_t observed = clock_ns();
        if (tfcd_age_observe(&state, x + 4 * i, last, reward, d, entered, shadow))
            return -5;
        const uint64_t computed = clock_ns();
        uint64_t seal = mode == PACED ? computed : entered + (mode == EDGE ? 99 + j % 3 : 5000);
        if (tfcd_seal(actor, seal, lease, 1, d) || d->safe >= TFCD_DETACHED)
            return -6;
        const uint64_t checked = mode == PACED ? clock_ns() : seal + (mode == EDGE ? j / 3 % 3 : 500);
        tfcd_age_finish(d, checked, shadow);
        const uint64_t stop = clock_ns();
        const uint64_t returned = mode == PACED ? stop : checked;
        if (before > observed || observed > computed || computed > stop || checked < seal ||
            returned < checked)
            return -7;
        if (j)
            depth++;
        if (tfcd_queue_depth(lane) != depth)
            return -8;
        const uint64_t why =
            depth ? triggers(d, period, cadence, depth, j + 1 == each, reactive, reward) : 0;
        r->depth = depth;
        r->drained = why ? depth : 0;
        if (why) {
            for (uint64_t k = depth; k; k--) {
                TfcdUpdate u;
                if (tfcd_microstep(lane, teacher, models, groups, each, 0, &u) != 1 ||
                    u.source != i - k || u.release_ns != start + u.source * period ||
                    u.serial != serial + 1 || tfcd_submit(lane, teacher, k == 1))
                    return -9;
            }
            depth = 0;
            serial++;
        }
        const uint64_t done = clock_ns();
        if (done < stop)
            return -10;
        r->due = due;
        r->entered = entered;
        r->checked = checked;
        r->returned = returned;
        r->reward = reward;
        r->reason = why;
        r->begin_ns = observed - before;
        r->observer_ns = computed - observed;
        r->core_ns = stop - before;
        r->teacher_ns = done - stop;
    }
    return depth || tfcd_queue_depth(lane) ? -11 : 0;
}
