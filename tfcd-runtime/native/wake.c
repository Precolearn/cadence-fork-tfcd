/* SPDX-License-Identifier: GPL-3.0-only
 * Two-owner Linux diagnostic. Each request names an inclusive prefix by its
 * length. Futex notifications are hints. The prefix, not a wake count, is truth.
 * The only device used here is a monotonic clock. */
#define _GNU_SOURCE
#include "tfcd.h"
#include <errno.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { EVERY, SIX, AGE, ALERT, SLOW };
enum { CPU_ERROR = 1, CLOCK_ERROR, KERNEL_ERROR, TEACH_ERROR, DATA_ERROR, INIT_ERROR, NOTIFY_ERROR };
#define TTL UINT64_C(8000000)
#define MILLION UINT64_C(1000000)

typedef struct {
    TfcdDecision decision;
    uint64_t due, entered, returned, reward, prior, sent, target, reason, signalled, woke, finished;
} Step;
typedef struct {
    uint64_t event, serial, seen, began, committed, digest, updates, changed;
} Lesson;
typedef struct {
    uint64_t s1_cpu, s2_cpu, sleeps, resumes, timed_out, raced, interrupted, batches, last, elapsed;
} Account;
typedef struct {
    void *lane, *actor, *teacher;
    const TfcdModel *models;
    Step *out;
    Lesson *work;
    Account *stats;
    size_t groups, each;
    unsigned back;
    uint64_t period, origin;
    _Alignas(64) _Atomic uint32_t requested;
    _Alignas(64) _Atomic uint32_t serviced;
    _Alignas(64) _Atomic int error, ready;
} Replay;

_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && sizeof(_Atomic uint32_t) == 4, "32-bit futex word");
_Static_assert(sizeof(Step) == 216 && sizeof(Lesson) == 64 && sizeof(Account) == 80, "wire format");

static void failed(Replay *r, int code) {
    int empty = 0;
    atomic_compare_exchange_strong(&r->error, &empty, code);
}

static uint64_t stamp(Replay *r, clockid_t clock) {
    struct timespec t;
    if (clock_gettime(clock, &t)) {
        failed(r, CLOCK_ERROR);
        return 0;
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}
static uint64_t now(Replay *r) { return stamp(r, CLOCK_MONOTONIC_RAW); }
static uint64_t cpu_time(Replay *r) { return stamp(r, CLOCK_THREAD_CPUTIME_ID); }

static void pause_until(Replay *r, uint64_t due) {
    while (!atomic_load(&r->error)) {
        uint64_t current = now(r);
        if (current >= due || atomic_load(&r->error))
            return;
        uint64_t ns = due - current;
        struct timespec t = {(time_t)(ns / 1000000000), (long)(ns % 1000000000)};
        if (nanosleep(&t, NULL) && errno != EINTR)
            failed(r, CLOCK_ERROR);
    }
}

static int pinned(unsigned cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return !sched_setaffinity(0, sizeof set, &set) && sched_getcpu() == (int)cpu &&
           sched_getscheduler(0) == SCHED_OTHER;
}

static int signal_worker(Replay *r) {
    long k = syscall(SYS_futex, &r->requested, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
    if (k < 0 || k > 1) {
        failed(r, NOTIFY_ERROR);
        return 0;
    }
    return (int)k;
}

static void *learner(void *ptr) {
    Replay *r = ptr;
    if (!pinned(r->back))
        failed(r, CPU_ERROR);
    uint32_t done = 0;
    const uint32_t limit = (uint32_t)(r->groups * (r->each - 1));
    const struct timespec timeout = {1, 0};
    uint64_t start = cpu_time(r);
    Account *a = r->stats;
    atomic_store(&r->ready, 1);
    while (done < limit && !atomic_load(&r->error)) {
        uint32_t goal = atomic_load(&r->requested);
        if (goal == done) {
            a->sleeps++;
            long rc = syscall(SYS_futex, &r->requested, FUTEX_WAIT_PRIVATE, done, &timeout, NULL, 0);
            if (rc == 0)
                a->resumes++;
            else if (errno == EAGAIN)
                a->raced++;
            else if (errno == EINTR)
                a->interrupted++;
            else if (errno == ETIMEDOUT)
                a->timed_out++;
            else
                failed(r, NOTIFY_ERROR);
            continue;
        }
        if (goal < done || goal > limit) {
            failed(r, DATA_ERROR);
            break;
        }
        a->batches++;
        while (done < goal && !atomic_load(&r->error)) {
            Lesson *v = &r->work[done];
            TfcdUpdate u;
            uint64_t event = done + done / (r->each - 1);
            uint64_t begin = now(r);
            if (tfcd_microstep(r->lane, r->teacher, r->models, r->groups, r->each, 0, &u) != 1 ||
                u.source != event || u.serial != (uint64_t)done + 1 ||
                u.release_ns != r->origin + event * r->period || tfcd_submit(r->lane, r->teacher, 1)) {
                failed(r, TEACH_ERROR);
                break;
            }
            *v = (Lesson){u.source, u.serial, goal, begin, now(r), u.digest, u.updates, u.changed};
            done++;
            atomic_store(&r->serviced, done);
        }
    }
    a->last = done;
    a->s2_cpu = cpu_time(r) - start;
    if (sched_getcpu() != (int)r->back)
        failed(r, CPU_ERROR);
    return NULL;
}

static unsigned choose(unsigned policy, uint32_t lag, size_t j, size_t each, const TfcdDecision *d,
                       uint64_t reward) {
    if (!j)
        return 0;
    unsigned flags = j + 1 == each ? 1u : 0u;
    if (policy == EVERY || (policy == SIX && (j - 1) % 6 == 0) || (policy == SLOW && lag >= 24))
        flags |= 2;
    if (policy == AGE || policy == ALERT) {
        if (!d->serial)
            flags |= 4;
        else if (d->stamp - d->observed_ns >= TTL - MILLION)
            flags |= 8;
        if (policy == ALERT && !reward)
            flags |= 16;
        if (lag >= 10)
            flags |= 32;
    }
    return flags;
}

static void foreground(Replay *r, const double *x, const uint64_t *truth, unsigned policy) {
    uint32_t sent = 0, requested = 0;
    uint64_t last = 0;
    const uint64_t start = cpu_time(r);
    for (size_t i = 0; i < r->groups * r->each && !atomic_load(&r->error); i++) {
        size_t j = i % r->each;
        Step *s = &r->out[i];
        TfcdDecision *d = &s->decision;
        uint64_t due = r->origin + i * r->period;
        pause_until(r, due);
        if (atomic_load(&r->error))
            break;
        uint64_t begin = now(r);
        s->prior = atomic_load(&r->serviced);
        uint64_t reward = j ? last == truth[i - 1] : 2;
        if ((j && truth[i - 1] > 1) || begin < due ||
            tfcd_begin(r->lane, r->actor, r->models + i / r->each, x + 4 * i, i, r->each, due, begin,
                       reward, TTL, 1, d) ||
            tfcd_seal(r->actor, now(r), TTL, 1, d) || d->safe >= TFCD_DETACHED || d->issued > 1) {
            failed(r, KERNEL_ERROR);
            break;
        }
        last = d->issued;
        s->returned = now(r);
        if (j)
            sent++;
        unsigned reason = choose(policy, sent - requested, j, r->each, d, reward);
        if (reason) {
            requested = sent;
            s->signalled = now(r);
            atomic_store(&r->requested, requested);
            s->woke = (uint64_t)signal_worker(r);
        }
        s->finished = now(r);
        s->due = due;
        s->entered = begin;
        s->reward = reward;
        s->sent = sent;
        s->target = requested;
        s->reason = reason;
    }
    r->stats->s1_cpu = cpu_time(r) - start;
}

/* Exclusive, initialized storage of tfcd_size(0..2) bytes, 64-byte aligned. The
   caller holds groups models, groups*each inputs and output rows, groups*(each-1)
   lesson rows and one account, all disjoint until the worker has joined. */
int tfcd_wake_trial(void *lane, void *actor, void *teacher, const TfcdModel *models, const double *x,
                    const uint64_t *truth, Step *out, Lesson *work, Account *account, size_t groups,
                    size_t each, unsigned fore, unsigned back, unsigned policy, uint64_t period) {
    if (!lane || !actor || !teacher || !models || !x || !truth || !out || !work || !account || !groups ||
        groups > 20 || each < 2 || each > 65536 || groups * each > 65536 || fore == back ||
        fore >= CPU_SETSIZE || back >= CPU_SETSIZE || policy > SLOW ||
        !((period == MILLION && policy != SLOW) ||
          (period == 5 * MILLION && (policy == SLOW || policy == EVERY))) ||
        tfcd_abi() != TFCD_ABI || tfcd_size(3) != sizeof(TfcdModel) ||
        tfcd_size(4) != sizeof(TfcdDecision) || tfcd_size(5) != sizeof(TfcdUpdate) ||
        tfcd_initialize(lane, actor, teacher))
        return INIT_ERROR;
    cpu_set_t saved;
    if (sched_getaffinity(0, sizeof saved, &saved) || !CPU_ISSET(fore, &saved) ||
        !CPU_ISSET(back, &saved))
        return CPU_ERROR;
    memset(account, 0, sizeof *account);
    memset(out, 0, groups * each * sizeof *out);
    memset(work, 0, groups * (each - 1) * sizeof *work);
    Replay r = {.lane = lane,
                .actor = actor,
                .teacher = teacher,
                .models = models,
                .out = out,
                .work = work,
                .stats = account,
                .groups = groups,
                .each = each,
                .back = back,
                .period = period};
    if (!pinned(fore))
        failed(&r, CPU_ERROR);
    pthread_t worker;
    if (!atomic_load(&r.error)) {
        if (pthread_create(&worker, NULL, learner, &r))
            failed(&r, INIT_ERROR);
        else {
            while (!atomic_load(&r.ready) && !atomic_load(&r.error))
                pause_until(&r, now(&r) + 100000);
            r.origin = now(&r) + 20 * MILLION;
            foreground(&r, x, truth, policy);
            if (atomic_load(&r.error))
                signal_worker(&r);
            if (pthread_join(worker, NULL))
                failed(&r, INIT_ERROR);
            if (atomic_load(&r.serviced) != groups * (each - 1) || tfcd_queue_depth(lane))
                failed(&r, TEACH_ERROR);
            pause_until(&r, r.origin + groups * each * period);
            account->elapsed = now(&r) - r.origin;
            if (sched_getcpu() != (int)fore)
                failed(&r, CPU_ERROR);
        }
    }
    if (sched_setaffinity(0, sizeof saved, &saved))
        failed(&r, CPU_ERROR);
    return atomic_load(&r.error);
}
