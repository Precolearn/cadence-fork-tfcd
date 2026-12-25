/* SPDX-License-Identifier: GPL-3.0-only
 * Fixed logical time only. Check a continuous native session against hourly
 * restores. */
#include "trace.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PERIOD UINT64_C(1000000)
#define LEASE UINT64_C(8000000)
#define LENGTH (UINT64_C(1) << 63)
#define WORDS 8192
#ifndef PER_HOUR
#define PER_HOUR 3600000
#endif

typedef struct {
    void *lane, *actor, *teacher;
    uint64_t last;
} Session;

static TfcdModel models[20];
static Samples data[20];
static uint8_t trace[PER_HOUR];
static uint64_t saved[WORDS], other[WORDS], tick;
static volatile int active;
static uint64_t allocations, releases, locks;

extern void *__real_malloc(size_t), *__real_calloc(size_t, size_t), *__real_realloc(void *, size_t);
extern void *__real_aligned_alloc(size_t, size_t);
extern int __real_posix_memalign(void **, size_t, size_t), __real_pthread_mutex_lock(void *);
extern void __real_free(void *);

void *__wrap_malloc(size_t n) {
    allocations += active;
    return __real_malloc(n);
}
void *__wrap_calloc(size_t n, size_t z) {
    allocations += active;
    return __real_calloc(n, z);
}
void *__wrap_realloc(void *p, size_t n) {
    allocations += active;
    return __real_realloc(p, n);
}
void *__wrap_aligned_alloc(size_t a, size_t n) {
    allocations += active;
    return __real_aligned_alloc(a, n);
}
int __wrap_posix_memalign(void **p, size_t a, size_t n) {
    allocations += active;
    return __real_posix_memalign(p, a, n);
}
int __wrap_pthread_mutex_lock(void *p) {
    locks += active;
    return __real_pthread_mutex_lock(p);
}
void __wrap_free(void *p) {
    releases += active;
    __real_free(p);
}

static void check(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s at tick %" PRIu64 "\n", what, tick);
        exit(2);
    }
}

static void load(const char *path, void *dst, size_t size) {
    FILE *f = fopen(path, "rb");
    check(f && fread(dst, 1, size, f) == size && fgetc(f) == EOF && !ferror(f), "fixtures");
    check(!fclose(f), "close input");
}

static void *region(unsigned i) {
    size_t n = tfcd_size(i);
    void *p = aligned_alloc(64, (n + 63) / 64 * 64);
    check(n && p != NULL, "arena");
    return p;
}

static Session start(void) {
    Session s = {region(0), region(1), region(2), 0};
    uint64_t counters[3];
    check(!tfcd_initialize(s.lane, s.actor, s.teacher) && !tfcd_filter(s.teacher, 1, counters) &&
              counters[0] == 1,
          "initialize");
    return s;
}

static void step(Session *s, TfcdDecision *d, TfcdUpdate *u) {
    uint64_t t = tick, due = PERIOD * t + 1;
    uint64_t reward = t ? s->last == data[0].y[(t - 1) % HISTORY] : 2;
    check(!tfcd_begin(s->lane, s->actor, models, data[0].x[t % HISTORY], t, LENGTH, due, due,
                      reward, LEASE, 1, d) &&
              !tfcd_seal(s->actor, due + 10, LEASE, 1, d),
          "decision");
    check(d->issued < 2 && d->stage < 3 && d->context < 8 &&
              d->safe == (t < 2 ? TFCD_LOCAL : TFCD_NORMAL) && d->stamp == due + 10 &&
              isfinite(d->margin) && isfinite(d->bound_squared),
          "output");
    if (t >= 2) {
        check(d->serial == t - 1 && d->observed == t - 2 && d->observed_ns == due - 2 * PERIOD,
              "age");
    }
    s->last = d->issued;
    check(tfcd_microstep(s->lane, s->teacher, models, 1, LENGTH, 0, u) == (int)(t > 0),
          "microstep");
    if (t > 0) {
        check(u->source == t - 1 && u->serial == t && u->release_ns == due - PERIOD &&
                  isfinite(u->extent) && isfinite(u->gram_loss) &&
                  !tfcd_submit(s->lane, s->teacher, 1),
              "publication");
    }
    check(!tfcd_queue_depth(s->lane) && !tfcd_pending(s->lane), "pending");
}

static size_t snapshot(Session *s, uint64_t *dst) {
    int n = tfcd_checkpoint(s->lane, s->actor, s->teacher, dst, WORDS, 0);
    check(n > 5 && n <= WORDS && dst[1] == tick && dst[5] == s->last, "checkpoint");
    return (size_t)n;
}

static void compare(Session *s, size_t n) {
    check(snapshot(s, other) == n && !memcmp(saved, other, n * 8), "checkpoint equality");
}

int main(int argc, char **argv) {
    check(argc == 3 && tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(TfcdModel) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate),
          "models inputs");
    load(argv[1], models, sizeof(models));
    load(argv[2], data, sizeof(data));
    FILE *log = fopen("steps.bin", "wbx"), *states = fopen("states.bin", "wbx");
    check(log && states, "new output");
    Session original = start(), resumed = start();
    for (unsigned h = 1; h <= 24; ++h) {
        uint64_t correct = 0, local = 0, stages[3] = {0};
        active = 1;
        for (unsigned i = 0; i < PER_HOUR; ++i, ++tick) {
            TfcdDecision a = {0}, b = {0};
            TfcdUpdate ua = {0}, ub = {0};
            step(&original, &a, &ua);
            step(&resumed, &b, &ub);
            check(!memcmp(&a, &b, sizeof(a)) && !memcmp(&ua, &ub, sizeof(ua)), "divergence");
            correct += a.issued == data[0].y[tick % HISTORY];
            local += a.safe == TFCD_LOCAL;
            stages[a.stage]++;
            trace[i] = a.issued | (a.safe << 1) | (a.stage << 2) | (a.context << 4);
        }
        size_t n = snapshot(&original, saved);
        compare(&resumed, n);
        check(!tfcd_initialize(resumed.lane, resumed.actor, resumed.teacher) &&
                  tfcd_checkpoint(resumed.lane, resumed.actor, resumed.teacher, other, n, 1) ==
                      (int)n,
              "restore");
        resumed.last = saved[5];
        compare(&resumed, n);
        active = 0;
        check(fwrite(trace, 1, sizeof(trace), log) == sizeof(trace) &&
                  fwrite(saved, 8, n, states) == n,
              "record");
        printf("%u %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64 " %" PRIu64
               " %zu %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
               h, tick, correct, local, stages[0], stages[1], stages[2], n, allocations, releases,
               locks);
        check(!fflush(stdout) && !allocations && !releases && !locks, "guard");
    }
    check(!fclose(log) && !fclose(states), "close");
    return 0;
}
