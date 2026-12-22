/* SPDX-License-Identifier: GPL-3.0-only
 * Fixed working set. The parent owns a shared tail, also available after a crash.
 * Deliberately uses ONE uninterrupted learner. No release-boundary skip or reset. */
#define _GNU_SOURCE
#include "trace.h"
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { RING = 4096, PERIOD = 1000000, LEASE = 8000000, MICRO = 2000000, BINS = 2001 };
enum { DEADLINE = 1, LOST, BAD_GATE, STALE, ACTOR, WORKER, LATE_UPDATE, OS, BAD_ORDER };
typedef struct {
    _Atomic uint64_t start, completed, finish, failure;
    uint64_t reserved[508];
    Frame recent[RING];
} Recorder;
_Static_assert(ATOMIC_LLONG_LOCK_FREE == 2 && offsetof(Recorder, recent) == 4096, "recorder ABI");

static _Atomic int ready, stopping;
static _Atomic uint64_t credit;
static Recorder *record;
static TfcdModel models[20];
static Samples data[20];
static void *lane, *actor, *teacher;
static unsigned fore, back, profile, founder;
static uint64_t count, core[BINS], latency[BINS], modes[3], max_core, max_latency;
static uint64_t misses, expired, fallback, end_cpu;
static uint64_t dispatch_late, worst_tick, worst_dispatch, worst_compute, max_dispatch;
static struct {
    uint64_t consumed, replay, maximum, over, aborted, peak, cpu_ns, start_ns, end_ns;
} s2;

static void require(int condition, const char *msg) {
    if (!condition) {
        fprintf(stderr, "%s\n", msg);
        exit(2);
    }
}

static uint64_t number(const char *s) {
    char *p;
    errno = 0;
    unsigned long long v = strtoull(s, &p, 10);
    require(!errno && p > s && !*p && *s != '-' && v <= 100000000, "invalid argument");
    return v;
}

static void load(const char *name, void *dst, size_t n) {
    FILE *stream = fopen(name, "rb");
    require(stream && fread(dst, 1, n, stream) == n && fgetc(stream) == EOF && !ferror(stream),
            "fixture");
    require(!fclose(stream), "close fixture");
}

static void *reserve(unsigned index) {
    size_t bytes = tfcd_size(index);
    void *p = NULL;
    require(bytes && bytes <= 4194304 && !posix_memalign(&p, 64, bytes), "arena");
    memset(p, 0, bytes);
    return p;
}

static void withdraw(uint64_t reason) {
    uint64_t clear = 0;
    atomic_compare_exchange_strong(&record->failure, &clear, reason);
}

static uint64_t ns(clockid_t clk) {
    struct timespec t;
    if (clock_gettime(clk, &t)) {
        withdraw(OS);
        return 0;
    }
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static uint64_t now(void) { return ns(CLOCK_MONOTONIC); }

static void until(uint64_t t) {
    struct timespec d = {(time_t)(t / 1000000000), (long)(t % 1000000000)};
    int rc;
    do {
        rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &d, NULL);
    } while (rc == EINTR);
    if (rc)
        withdraw(OS);
}

static int pin(unsigned cpu) {
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(cpu, &m);
    return !sched_setaffinity(0, sizeof m, &m) && sched_getcpu() == (int)cpu;
}

static uint64_t faults(void) {
    struct rusage r;
    if (getrusage(RUSAGE_SELF, &r)) {
        withdraw(OS);
        return 0;
    }
    return (uint64_t)r.ru_minflt + (uint64_t)r.ru_majflt;
}

/* Independently check legal stage, charge, cooldown and run lengths. */
static int transition(TfcdGate *a, const TfcdDecision *d) {
    unsigned next = d->stage;
    if (d->stage > 2 || d->charge > 18)
        return 0;
    if (a->mode == 0) {
        if (next == 1 && a->cool == 0 && a->charge >= 9) {
            a->charge--;
            a->age = 1;
        } else if (next == 0) {
            if (a->charge < 18)
                a->charge++;
            if (a->cool)
                a->cool--;
        } else
            return 0;
    } else if (a->mode == 1) {
        if (next == 2 && (a->age >= 2 || !a->charge))
            a->age = 1;
        else if (next == 1 && a->age < 9 && a->charge) {
            a->age++;
            a->charge--;
        } else
            return 0;
    } else if (a->age == 1 && next == 2)
        a->age = 2;
    else if (a->age == 2 && next == 0) {
        a->age = 0;
        a->cool = 3;
    } else
        return 0;
    a->mode = next;
    return a->charge == d->charge;
}

static void *teach(void *arg) {
    (void)arg;
    if (!pin(back) || sched_getscheduler(0) != SCHED_OTHER)
        withdraw(OS);
    (void)ns(CLOCK_THREAD_CPUTIME_ID);
    atomic_store(&ready, 1);
    uint64_t epoch;
    while (!(epoch = atomic_load(&record->start)) && !atomic_load(&record->failure))
        until(now() + 50000);
    if (atomic_load(&record->failure))
        return NULL;
    until(epoch);
    s2.start_ns = now();
    uint64_t t0 = ns(CLOCK_THREAD_CPUTIME_ID);
    uint64_t spent = 0;
    while (!atomic_load(&record->failure)) {
        int end = atomic_load(&stopping);
        uint64_t depth = tfcd_queue_depth(lane);
        if (depth > RING) {
            withdraw(LOST);
            break;
        }
        if (depth > s2.peak)
            s2.peak = depth;
        if (!depth && end)
            break;
        if (!depth && profile != 2 && spent == atomic_load(&credit)) {
            // The next complete feedback cannot exist before the next S1 release.
            uint64_t earliest = epoch + (s2.consumed + 1) * PERIOD;
            uint64_t t = now();
            until(t < earliest ? earliest + 25000 : t + 50000);
            continue;
        }
        TfcdUpdate u = {0};
        uint64_t start = now();
        int k;
        if (depth) {
            k = tfcd_microstep(lane, teacher, &models[founder], 1, count, 0, &u);
            if (k != 1) {
                withdraw(WORKER);
                break;
            }
            if (u.source != s2.consumed || u.serial != s2.consumed + 1 - s2.aborted ||
                u.release_ns != epoch + u.source * PERIOD || !isfinite(u.extent) ||
                !isfinite(u.gram_loss)) {
                withdraw(BAD_ORDER);
                break;
            }
            int permit = now() - start < MICRO;
            if (tfcd_submit(lane, teacher, permit)) {
                withdraw(WORKER);
                break;
            }
            s2.consumed++;
            s2.aborted += !permit;
        } else {
            k = tfcd_rehearse(teacher, &models[founder], 1, 1);
            if (k < 0 || k == 1) {
                withdraw(WORKER);
                break;
            }
            if (profile != 2)
                spent++;
            if (k == 2)
                s2.replay++;
        }
        uint64_t elapsed = now() - start;
        if (elapsed > s2.maximum)
            s2.maximum = elapsed;
        if (elapsed >= MICRO) {
            s2.over++;
            if (profile)
                withdraw(LATE_UPDATE);
        }
        if (!k)
            until(now() + 50000);
    }
    s2.cpu_ns = ns(CLOCK_THREAD_CPUTIME_ID) - t0;
    s2.end_ns = now();
    if (sched_getscheduler(0) != SCHED_OTHER || sched_getcpu() != (int)back)
        withdraw(OS);
    return NULL;
}

static void bin(uint64_t buckets[BINS], uint64_t value, uint64_t *maximum) {
    if (value > *maximum)
        *maximum = value;
    buckets[value < MICRO ? value / 1000 : BINS - 1]++;
}

static void run(void) {
    TfcdGate state = {0, 18, 0, 0};
    uint64_t last = 0, epoch = atomic_load(&record->start);
    uint64_t c0 = ns(CLOCK_THREAD_CPUTIME_ID);
    for (uint64_t i = 0; i < count && !atomic_load(&record->failure); i++) {
        uint64_t due = epoch + i * PERIOD;
        Frame *f = record->recent + i % RING;
        until(due);
        uint64_t start = now();
        uint64_t reward = i ? (last == data[founder].y[(i - 1) % HISTORY]) : 2;
        int rc = tfcd_begin(lane, actor, &models[founder], data[founder].x[i % HISTORY], i, count, due,
                            start, reward, LEASE, 1, &f->d);
        if (rc || tfcd_seal(actor, now(), LEASE, 1, &f->d)) {
            withdraw(ACTOR);
            break;
        }
        last = f->d.issued;
        atomic_signal_fence(memory_order_seq_cst);
        uint64_t finish = now();
        f->due = due;
        f->entered = start;
        f->issued = finish;
        if (start < due || finish < start)
            withdraw(OS);
        if (start - due > max_dispatch)
            max_dispatch = start - due;
        if (finish - due > max_latency) {
            worst_tick = i;
            worst_dispatch = start - due;
            worst_compute = finish - start;
        }
        bin(core, finish - start, &max_core);
        bin(latency, finish - due, &max_latency);
        if (finish - due > PERIOD) {
            misses++;
            dispatch_late += start - due > PERIOD;
            if (profile)
                withdraw(DEADLINE);
        }
        if (f->d.safe >= TFCD_DETACHED)
            withdraw(LOST);
        if (f->d.safe == TFCD_LOCAL)
            fallback++;
        if (f->d.safe == TFCD_NORMAL && (!f->d.serial || finish - f->d.observed_ns > LEASE)) {
            expired++;
            if (profile)
                withdraw(STALE);
        }
        if (!transition(&state, &f->d))
            withdraw(BAD_GATE);
        else {
            modes[state.mode]++;
            if (state.mode == 2)
                atomic_fetch_add(&credit, 1);
        }
        atomic_store(&record->completed, i + 1);
    }
    atomic_store(&record->finish, now());
    end_cpu = ns(CLOCK_THREAD_CPUTIME_ID) - c0;
    atomic_store(&stopping, 1);
}

static void histogram(const uint64_t *h) {
    putchar('[');
    for (int i = 0; i < BINS; i++)
        printf("%s%" PRIu64, i ? "," : "", h[i]);
    putchar(']');
}

int main(int argc, char **argv) {
    require(argc == 10, "models inputs fore back profile count founder memfd supervisor");
    /* Never leave an unattended FIFO worker behind if the monitor goes away.
       Compare the expected parent after installing the signal to close the startup race. */
    require(!prctl(PR_SET_PDEATHSIG, SIGKILL) && getppid() == (pid_t)number(argv[9]),
            "supervisor unavailable");
    fore = number(argv[3]);
    back = number(argv[4]);
    profile = number(argv[5]);
    count = number(argv[6]);
    founder = number(argv[7]);
    int fd = (int)number(argv[8]);
    require(fore < CPU_SETSIZE && back < CPU_SETSIZE && fore != back && founder < 20 &&
                ((!profile && count >= 100 && count <= 120000) || (profile == 1 && count == 86400000) ||
                 (profile == 2 && count == 28800000)),
            "invalid soak parameters");
    require(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(TfcdModel) &&
                tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate),
            "ABI");
    struct stat st;
    require(!fstat(fd, &st) && st.st_size == (off_t)sizeof(Recorder), "tail file size");
    record = mmap(NULL, sizeof *record, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    require(record != MAP_FAILED, "tail mapping");
    memset(record, 0, sizeof *record);
    memset(core, 0, sizeof core);
    memset(latency, 0, sizeof latency);
    load(argv[1], models, sizeof models);
    load(argv[2], data, sizeof data);
    lane = reserve(0);
    actor = reserve(1);
    teacher = reserve(2);
    require(!tfcd_initialize(lane, actor, teacher), "initialize");
    /* Exercise both paths and all FFI trampolines before starting the clock. */
    TfcdDecision d = {0};
    TfcdUpdate u = {0};
    for (uint64_t i = 0; i < 64; i++) {
        require(!tfcd_begin(lane, actor, &models[founder], data[founder].x[i], i, count, i + 1, i + 1,
                            i ? 1 : 2, LEASE, 1, &d) &&
                    !tfcd_seal(actor, i + 1, LEASE, 1, &d),
                "warm start");
        if (i)
            require(tfcd_microstep(lane, teacher, &models[founder], 1, count, 0, &u) == 1 &&
                        !tfcd_submit(lane, teacher, 1) &&
                        tfcd_rehearse(teacher, &models[founder], 1, 1) == 2,
                    "warm teacher");
    }
    require(!tfcd_initialize(lane, actor, teacher), "reset");
    require(sched_getscheduler(0) == SCHED_OTHER, "launch from normal scheduling policy");
    pthread_t peer;
    pthread_attr_t attr;
    require(!pthread_attr_init(&attr) && !pthread_attr_setstacksize(&attr, 1024 * 1024) &&
                !pthread_create(&peer, &attr, teach, NULL),
            "start S2");
    pthread_attr_destroy(&attr);
    require(pin(fore), "S1 affinity");
    while (!atomic_load(&ready))
        until(now() + 50000);
    require(!atomic_load(&record->failure), "S2 initialization");
    if (profile) {
        struct sched_param s = {.sched_priority = 90};
        require(!mlockall(MCL_CURRENT | MCL_FUTURE), "lock all");
        require(!sched_setscheduler(0, SCHED_FIFO, &s), "FIFO 90");
    }
    (void)ns(CLOCK_THREAD_CPUTIME_ID);
    (void)faults();
    /* The parent establishes a locked RSS watermark during this lead time. */
    atomic_store(&record->start, now() + 300000000);
    uint64_t f0 = faults();
    run();
    if (sched_getcpu() != (int)fore || sched_getscheduler(0) != (profile ? SCHED_FIFO : SCHED_OTHER))
        withdraw(OS);
    if (profile) {
        struct sched_param s = {0};
        require(!sched_setscheduler(0, SCHED_OTHER, &s), "drop FIFO");
    }
    require(!pthread_join(peer, NULL), "join S2");
    uint64_t delta = faults() - f0;
    if (!atomic_load(&record->failure) && (s2.consumed + 1 != count || tfcd_pending(lane)))
        withdraw(BAD_ORDER);
    printf("{");
#define FIELD(k, v) printf("\"" k "\":%" PRIu64 ",", (uint64_t)(v))
    FIELD("failure", atomic_load(&record->failure));
    FIELD("completed", atomic_load(&record->completed));
    FIELD("start_ns", atomic_load(&record->start));
    FIELD("finish_ns", atomic_load(&record->finish));
    FIELD("foreground_cpu_ns", end_cpu);
    FIELD("faults", delta);
    FIELD("calm", modes[0]);
    FIELD("awake", modes[1]);
    FIELD("rest", modes[2]);
    FIELD("deadline_misses", misses);
    FIELD("dispatch_late", dispatch_late);
    FIELD("late_in_core", misses - dispatch_late);
    FIELD("max_dispatch_ns", max_dispatch);
    FIELD("worst_tick", worst_tick);
    FIELD("worst_dispatch_ns", worst_dispatch);
    FIELD("worst_compute_ns", worst_compute);
    FIELD("expired_at_return", expired);
    FIELD("fallback", fallback);
    FIELD("max_latency_ns", max_latency);
    FIELD("max_core_ns", max_core);
    FIELD("s2_ns", s2.cpu_ns);
    FIELD("s2_start_ns", s2.start_ns);
    FIELD("s2_end_ns", s2.end_ns);
    FIELD("max_micro_ns", s2.maximum);
    FIELD("over_wall", s2.over);
    FIELD("aborted", s2.aborted);
    FIELD("replayed", s2.replay);
    FIELD("feedback", s2.consumed);
    FIELD("consumer_peak", s2.peak);
    printf("\"core_us\":");
    histogram(core);
    printf(",\"latency_us\":");
    histogram(latency);
    puts("}");
    return atomic_load(&record->failure) ? 1 : 0;
}
