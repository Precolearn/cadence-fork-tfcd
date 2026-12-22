/* SPDX-License-Identifier: GPL-3.0-only
 * Single-use diagnostic harness. The caller owns the immutable replay, the S1/S2
 * storage and the output array until both workers have returned. Never a device. */
#define _GNU_SOURCE
#include "tfcd.h"
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

enum { BLOCK = 4096, LIMIT = 117632, LEASE = 8000000, STEP = 2000000 };
enum { INVALID = 1, OS, ORDER, ENGINE, CAPACITY, DETACHED, CANCEL };
enum { N, GOOD, LATE, BEFORE, LOCAL, STALE, DISPATCH, CORE, RESPONSE, FEED_UPPER,
       CONSUMED, LAG_UPPER, PEAK, MAXIMUM, ABORTS, POST, CORE_SUM, SLOW_SUM,
       ELAPSED_RAW, S1_CPU, S2_CPU, FIELDS };
_Static_assert(ATOMIC_LLONG_LOCK_FREE == 2 && FIELDS == 21, "metrics ABI");

static _Atomic uint64_t done, ack, start;
static _Atomic int failure, ready, final, used;
static void *lane, *teacher, *actor;
static const TfcdModel *model;
static uint64_t (*report)[FIELDS];
static unsigned back, compress;
static uint64_t period, samples;

static void fail(int k) {
    int none = 0;
    atomic_compare_exchange_strong(&failure, &none, k);
}

static uint64_t stamp(clockid_t clock) {
    struct timespec r;
    if (clock_gettime(clock, &r)) {
        fail(OS);
        return 0;
    }
    return (uint64_t)r.tv_sec * 1000000000 + r.tv_nsec;
}

static uint64_t now(void) { return stamp(CLOCK_MONOTONIC); }

static void until(uint64_t t) {
    struct timespec deadline = {(time_t)(t / 1000000000), (long)(t % 1000000000)};
    int r;
    do {
        r = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL);
    } while (r == EINTR);
    if (r)
        fail(OS);
}

static int bind_to(unsigned core) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(core, &mask);
    return !sched_setaffinity(0, sizeof mask, &mask) && sched_getcpu() == (int)core &&
           sched_getscheduler(0) == SCHED_OTHER;
}

static void maximum(uint64_t *old, uint64_t n) {
    if (*old < n)
        *old = n;
}

uint64_t duet_ready(void) { return atomic_load(&done); }
int duet_error(void) { return atomic_load(&failure); }
void duet_cancel(void) { fail(CANCEL); }

/* Acknowledgements can advance only over a completed prefix. One cold writer. */
int duet_ack(uint64_t n) {
    if (n <= atomic_load(&ack) || n > atomic_load(&done))
        return -1;
    atomic_store(&ack, n);
    return 0;
}

static void *learn(void *unused) {
    (void)unused;
    if (!bind_to(back))
        fail(OS);
    atomic_store(&ready, 1);
    uint64_t epoch;
    while (!(epoch = atomic_load(&start)) && !duet_error())
        until(now() + 100000);
    if (duet_error())
        return NULL;
    uint64_t previous = stamp(CLOCK_THREAD_CPUTIME_ID);
    uint64_t skipped = 0;
    for (uint64_t i = 0; i < samples && !duet_error();) {
        uint64_t *s = report[i / BLOCK];
        int ended = atomic_load(&final);
        uint64_t depth = tfcd_queue_depth(lane);
        if (!depth) {
            if (ended) {
                fail(ORDER);
                break;
            }
            uint64_t next = epoch + (i + 1) * period;
            uint64_t t = now();
            until(t < next ? next + 25000 : t + 50000);
            continue;
        }
        if (depth > BLOCK) {
            fail(DETACHED);
            break;
        }
        maximum(&s[PEAK], depth);
        uint64_t lag = compress ? i + 1 - atomic_load(&ack) : 0;
        maximum(&s[LAG_UPPER], lag);
        if (lag > BLOCK) {
            fail(CAPACITY);
            break;
        }
        TfcdUpdate u = {0};
        uint64_t before = now();
        int status = tfcd_microstep(lane, teacher, model, 1, samples + 1, 0, &u);
        if (status != 1 || u.source != i || u.serial != i + 1 - skipped ||
            u.release_ns != epoch + i * period || !isfinite(u.extent) || !isfinite(u.gram_loss)) {
            fail(ORDER);
            break;
        }
        int permit = now() - before < STEP;
        if (tfcd_submit(lane, teacher, permit)) {
            fail(ENGINE);
            break;
        }
        uint64_t cost = now() - before;
        maximum(&s[MAXIMUM], cost);
        s[SLOW_SUM] += cost;
        s[ABORTS] += !permit;
        s[POST] += cost >= STEP;
        skipped += !permit;
        s[CONSUMED]++;
        atomic_store(&done, ++i);
        if (i % BLOCK == 0 || i == samples) {
            uint64_t clock = stamp(CLOCK_THREAD_CPUTIME_ID);
            s[S2_CPU] = clock - previous;
            previous = clock;
        }
    }
    if (sched_getcpu() != (int)back || tfcd_queue_depth(lane))
        fail(ORDER);
    return NULL;
}

int duet_run(const TfcdModel *m, void *channel, void *a, void *b, const double *x,
             const uint8_t *target, uint64_t *out, uint64_t length, uint64_t rows,
             unsigned fore, unsigned slow, unsigned archive, uint64_t step) {
    if (!m || !channel || !a || !b || !x || !target || !out || length < 1 || length > LIMIT ||
        rows != (length + BLOCK - 1) / BLOCK || archive > 1 || step < 10000 || step > 1000000 ||
        fore >= CPU_SETSIZE || slow >= CPU_SETSIZE || fore == slow ||
        tfcd_abi() != TFCD_ABI || tfcd_size(3) != sizeof(TfcdModel) ||
        tfcd_size(4) != sizeof(TfcdDecision) || tfcd_size(5) != sizeof(TfcdUpdate))
        return INVALID;
    if (atomic_exchange(&used, 1))
        return INVALID;
    if (!bind_to(fore))
        return OS;
    lane = channel;
    actor = a;
    teacher = b;
    model = m;
    back = slow;
    compress = archive;
    samples = length;
    period = step;
    report = (uint64_t (*)[FIELDS])out;
    memset(out, 0, sizeof(uint64_t) * FIELDS * rows);
    if (tfcd_initialize(lane, actor, teacher))
        return ENGINE;
    pthread_t worker;
    if (pthread_create(&worker, NULL, learn, NULL))
        return OS;
    while (!atomic_load(&ready) && !duet_error())
        until(now() + 100000);
    uint64_t epoch = now() + 20000000;
    atomic_store(&start, epoch);
    until(epoch);
    uint64_t wall = stamp(CLOCK_MONOTONIC_RAW), cpu = stamp(CLOCK_THREAD_CPUTIME_ID);
    uint64_t last = 0;
    for (uint64_t i = 0; i <= length && !duet_error(); ++i) {
        uint64_t *s = report[(i == length ? i - 1 : i) / BLOCK];
        uint64_t due = epoch + i * period;
        until(due);
        uint64_t entered = now();
        /* The new release completes exactly one PREVIOUS transition. No current
           label enters the actor. The extra release only drains the last label. */
        uint64_t reward = i ? (last == target[i - 1]) : 2;
        uint64_t upper = i - atomic_load(&done);
        TfcdDecision d;
        int status = tfcd_begin(lane, actor, model, x + 4 * (i == length ? 0 : i),
                                i, length + 1, due, entered, reward, LEASE, 1, &d);
        if (status || tfcd_seal(actor, now(), LEASE, 1, &d)) {
            fail(ENGINE);
            break;
        }
        last = d.issued;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t finish = now();
        if (entered < due || finish < entered || d.issued > 1 || d.safe >= TFCD_DETACHED) {
            fail(DETACHED);
            break;
        }
        s[N]++;
        s[GOOD] += reward == 1;
        s[LATE] += finish - due > period;
        s[BEFORE] += entered - due > period;
        s[LOCAL] += d.safe == TFCD_LOCAL;
        s[STALE] += d.safe == TFCD_NORMAL && (!d.serial || finish - d.observed_ns > LEASE);
        maximum(&s[DISPATCH], entered - due);
        maximum(&s[CORE], finish - entered);
        maximum(&s[RESPONSE], finish - due);
        maximum(&s[FEED_UPPER], upper);
        s[CORE_SUM] += finish - entered;
        if (((i + 1) % BLOCK == 0 && i + 1 < length) || i == length) {
            uint64_t w = stamp(CLOCK_MONOTONIC_RAW), c = stamp(CLOCK_THREAD_CPUTIME_ID);
            s[ELAPSED_RAW] = w - wall;
            s[S1_CPU] = c - cpu;
            wall = w;
            cpu = c;
        }
    }
    atomic_store(&final, 1);
    if (pthread_join(worker, NULL) || sched_getcpu() != (int)fore)
        fail(OS);
    if (atomic_load(&done) != length)
        fail(ORDER);
    return duet_error();
}
