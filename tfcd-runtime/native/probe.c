/* SPDX-License-Identifier: GPL-3.0-only
 * Linux measurement host. Software commands stay in the prefaulted trace. */
#define _GNU_SOURCE
#include "trace.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define STEP_NS UINT64_C(2000000)
#define STARTUP_NS UINT64_C(20000000000)
#define SLOTS 2001
#define RAW_EVENTS 2

typedef struct {
    _Alignas(64) _Atomic uint64_t ready, stop, epoch, foreground_index, failed;
    _Alignas(64) uint64_t consumed, accepted, replayed, empty, aborted;
    uint64_t work_ns, start, end, cpu_ns, slow_wall, slow_cpu, max_wall, max_cpu;
    uint64_t raw_start, raw_end;
    uint64_t wall[SLOTS], cpu[SLOTS];
} Control;
typedef struct {
    uint64_t value, enabled, running;
} Counter;
typedef struct {
    int fd, err;
    Counter v;
} PMU;
_Static_assert(ATOMIC_LLONG_LOCK_FREE == 2 && ATOMIC_CHAR_LOCK_FREE == 2, "atomic support");

static unsigned long groups, each, n, worker, stress, fault, period, tau, fifo, core, train_core;
static unsigned long park, warm, pull, deadline_ns;
static uint64_t skipped;
static uint64_t raw_before, raw_inner_end, raw_after;
static Control *ctrl;
static void *lane, *actor, *teacher;
static TfcdModel *models;
static Samples *obs;
static Frame *trace;
static Lesson *journal;
static volatile unsigned int timed;
static uint64_t allocations, releases, locks;
extern void *__real_malloc(size_t), *__real_calloc(size_t, size_t), *__real_realloc(void *, size_t);
extern void *__real_aligned_alloc(size_t, size_t);
extern int __real_posix_memalign(void **, size_t, size_t), __real_pthread_mutex_lock(void *);
extern void __real_free(void *);
void *__wrap_malloc(size_t nbytes) {
    if (timed)
        allocations++;
    return __real_malloc(nbytes);
}
void *__wrap_calloc(size_t count, size_t size) {
    if (timed)
        allocations++;
    return __real_calloc(count, size);
}
void *__wrap_realloc(void *p, size_t sz) {
    if (timed)
        allocations++;
    return __real_realloc(p, sz);
}
void *__wrap_aligned_alloc(size_t a, size_t sz) {
    if (timed)
        allocations++;
    return __real_aligned_alloc(a, sz);
}
int __wrap_posix_memalign(void **p, size_t a, size_t sz) {
    if (timed)
        allocations++;
    return __real_posix_memalign(p, a, sz);
}
int __wrap_pthread_mutex_lock(void *p) {
    if (timed)
        locks++;
    return __real_pthread_mutex_lock(p);
}
void __wrap_free(void *p) {
    if (timed)
        releases++;
    __real_free(p);
}

static _Noreturn void fail(const char *reason) {
    if (ctrl) {
        atomic_store(&ctrl->failed, 1);
        atomic_store(&ctrl->stop, 1);
    }
    perror(reason);
    _exit(70);
}
static void check(int value, const char *name) {
    if (!value) {
        errno = EINVAL;
        fail(name);
    }
}
static uint64_t ns(clockid_t c) {
    struct timespec ts;
    if (clock_gettime(c, &ts))
        fail("clock_gettime");
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static uint64_t now(void) { return ns(CLOCK_MONOTONIC); }
static uint64_t cpu_time(void) { return ns(CLOCK_THREAD_CPUTIME_ID); }
static void *mem(size_t size, int shared) {
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE,
                   MAP_ANONYMOUS | (shared ? MAP_SHARED : MAP_PRIVATE), -1, 0);
    if (p == MAP_FAILED)
        fail("mapping");
    memset(p, 0, size);
    return p;
}
static void save(const char *name, void *ptr, size_t bytes) {
    int fd = open(name, O_WRONLY | O_EXCL | O_CREAT, 0600);
    if (fd < 0)
        fail("output exists or unavailable");
    char *q = ptr;
    while (bytes) {
        ssize_t w = write(fd, q, bytes);
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            fail("short write");
        q += w;
        bytes -= (size_t)w;
    }
    if (close(fd))
        fail("close");
}
static _Noreturn void native_error(const char *op, int rc, uint64_t tick, uint64_t complete) {
    timed = 0;
    atomic_store(&ctrl->failed, 1);
    atomic_store(&ctrl->stop, 1);
    fprintf(stderr, "native rejection op=%s rc=%d tick=%" PRIu64 " completed=%" PRIu64 "\n",
            op, rc, tick, complete);
    if (complete)
        save("partial.bin", trace, complete * sizeof(Frame));
    _exit(74);
}
static void read_exact(int fd, void *ptr, size_t bytes) {
    char *p = ptr;
    while (bytes) {
        ssize_t got = read(fd, p, bytes);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            fail("truncated input");
        p += got;
        bytes -= (size_t)got;
    }
}
static void pin(unsigned long cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    check(cpu < CPU_SETSIZE, "cpu index");
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof mask, &mask) != 0 || sched_getcpu() != (int)cpu)
        fail("affinity");
    if (prctl(PR_SET_TIMERSLACK, 1L) != 0)
        fail("slack");
}
__attribute__((noinline)) static void warm_stack(void) {
    volatile unsigned char tmp[262144];
    for (size_t i = 0; i < sizeof tmp; i += 512)
        tmp[i] = 1;
    (void)tmp[0];
}
static void perf_begin(PMU *p, int ix) {
    struct perf_event_attr attr = {0};
    attr.size = sizeof attr;
    attr.type = PERF_TYPE_HARDWARE;
    attr.config = ix ? PERF_COUNT_HW_INSTRUCTIONS : PERF_COUNT_HW_CPU_CYCLES;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    p->fd = (int)syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
    if (p->fd < 0 || ioctl(p->fd, PERF_EVENT_IOC_RESET, 0) || ioctl(p->fd, PERF_EVENT_IOC_ENABLE, 0))
        p->err = errno;
}
static void perf_end(PMU *p) {
    if (p->fd < 0)
        return;
    if (!p->err && (ioctl(p->fd, PERF_EVENT_IOC_DISABLE, 0) ||
                    read(p->fd, &p->v, sizeof p->v) != (ssize_t)sizeof p->v))
        p->err = errno ? errno : EIO;
    close(p->fd);
}
static void sched_stats(uint64_t a[3]) {
    FILE *f = fopen("/proc/thread-self/schedstat", "r");
    if (!f)
        return;
    if (fscanf(f, "%" SCNu64 " %" SCNu64 " %" SCNu64, &a[0], &a[1], &a[2]) != 3)
        a[0] = a[1] = a[2] = 0;
    fclose(f);
}
static void check_end(void) {
    if (atomic_load_explicit(&ctrl->failed, memory_order_acquire))
        native_error("peer", -1, atomic_load(&ctrl->foreground_index), 0);
}

static void park_until(uint64_t when) {
    const struct timespec deadline = {(time_t)(when / 1000000000), (long)(when % 1000000000)};
    int e;
    do {
        e = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL);
    } while (e == EINTR);
    if (e) {
        errno = e;
        fail("absolute wake");
    }
}

static void worker_main(void) {
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() == 1)
        fail("supervisor gone");
    pin(train_core);
    warm_stack();
    memset(journal, 0, n * sizeof(*journal));
    volatile uint8_t *probe = lane;
    for (size_t i = 0; i < tfcd_size(0); i += 4096)
        (void)probe[i];
    if (fifo && mlockall(MCL_CURRENT | MCL_FUTURE))
        fail("worker mlockall");
    PMU pm[RAW_EVENTS] = {0};
    for (int i = 0; i < RAW_EVENTS; i++)
        perf_begin(pm + i, i);
    if (fifo && (pm[0].err || pm[1].err))
        fail("background PMU");
    atomic_store(&ctrl->ready, 1);
    uint64_t activation = 0;
    const uint64_t wait = now() + STARTUP_NS;
    while (!(activation = atomic_load(&ctrl->epoch))) {
        if (atomic_load(&ctrl->stop) || now() > wait)
            _exit(69);
        sched_yield();
    }
    while (now() < activation && !atomic_load(&ctrl->stop)) {
    }
    ctrl->start = now();
    ctrl->raw_start = ns(CLOCK_MONOTONIC_RAW);
    uint64_t cpu0 = cpu_time();
    uint64_t steps = 0, expected = activation + period + 25000;
    for (;;) {
        int end = atomic_load_explicit(&ctrl->stop, memory_order_acquire) != 0;
        uint64_t index = atomic_load_explicit(&ctrl->foreground_index, memory_order_relaxed);
        if (fault && !end && index % each >= 300 && index % each < 332)
            continue;
        int pending = tfcd_pending(lane);
        if (pending < 0)
            native_error("pending", pending, index, 0);
        if (!pending && end)
            break;
        if (!pending && (!stress || (stress == 2 && steps >= 16))) {
            ctrl->empty++;
            if (park && stress != 1) {
                uint64_t t = now();
                park_until(t >= expected ? t + 50000 : expected);
            }
            continue;
        }
        uint64_t a = now(), c0 = pending ? cpu_time() : 0;
        TfcdUpdate update = {0};
        int kind = pending ? tfcd_microstep(lane, teacher, models, groups, each, 0, &update)
                           : tfcd_rehearse(teacher, models, groups, 1);
        if (kind < 0)
            native_error("microstep", kind, index, 0);
        if (!kind) {
            if (end)
                break;
            ctrl->empty++;
            if (park && stress != 1) {
                uint64_t t = now();
                park_until(t >= expected ? t + 50000 : expected);
            }
            continue;
        }
        uint64_t b = now();
        int permit = (b - a) < STEP_NS;
        if (kind == 1) {
            int rc = tfcd_submit(lane, teacher, permit);
            if (rc)
                native_error("submit", rc, index, 0);
        }
        uint64_t finish = now(), cpu = pending ? cpu_time() - c0 : 0, elapsed = finish - a;
        ctrl->work_ns += elapsed;
        ctrl->slow_wall += (elapsed >= STEP_NS);
        ctrl->slow_cpu += (cpu >= STEP_NS);
        ctrl->wall[elapsed < STEP_NS ? elapsed / 1000 : 2000]++;
        if (pending)
            ctrl->cpu[cpu < STEP_NS ? cpu / 1000 : 2000]++;
        if (elapsed > ctrl->max_wall)
            ctrl->max_wall = elapsed;
        if (cpu > ctrl->max_cpu)
            ctrl->max_cpu = cpu;
        if (kind == 2) {
            ctrl->replayed++;
            steps++;
            continue;
        }
        if (ctrl->consumed >= n)
            fail("excess updates");
        journal[ctrl->consumed++] = (Lesson){a, b, finish, cpu, (uint64_t)permit, steps, update};
        ctrl->accepted += (uint64_t)permit;
        ctrl->aborted += (uint64_t)!permit;
        expected = update.release_ns + 2 * period + 25000;
        steps = 0;
    }
    ctrl->cpu_ns = cpu_time() - cpu0;
    ctrl->raw_end = ns(CLOCK_MONOTONIC_RAW);
    ctrl->end = now();
    for (int i = 0; i < RAW_EVENTS; i++)
        perf_end(pm + i);
    save("worker.pmu", pm, sizeof pm);
    _exit(0);
}

static unsigned long parse(const char *s) {
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    check(errno == 0 && end != s && *end == 0 && s[0] != '-', "unsigned integer");
    return v;
}
static void usage(struct rusage *v) {
    if (getrusage(RUSAGE_THREAD, v))
        fail("rusage");
}
static void output_stats(uint64_t start, uint64_t finish, uint64_t cpu, struct rusage *a,
                         struct rusage *b, const uint64_t *before, const uint64_t *after, PMU *pm,
                         int mem_error) {
    FILE *f = fopen("measured.tsv", "wx");
    if (!f)
        fail("output statistics");
#define ENTRY(key, value)                                                                              \
    do {                                                                                               \
        if (fprintf(f, "%s\t%" PRIu64 "\n", key, (uint64_t)(value)) < 0)                               \
            fail("output");                                                                            \
    } while (0)
    ENTRY("start", start);
    ENTRY("end", finish);
    ENTRY("thread", cpu);
    ENTRY("core", core);
    ENTRY("vector_bits", tfcd_vector_width());
    ENTRY("end_core", sched_getcpu());
    ENTRY("train_core", train_core);
    ENTRY("groups", groups);
    ENTRY("each", each);
    ENTRY("n", n);
    ENTRY("period", period);
    ENTRY("deadline_ns", deadline_ns);
    ENTRY("tau", tau);
    ENTRY("worker", worker);
    ENTRY("stress", stress);
    ENTRY("fault", fault);
    ENTRY("fifo", fifo);
    ENTRY("park", park);
    ENTRY("warm", warm);
    ENTRY("pull", pull);
    ENTRY("skipped", skipped);
    ENTRY("epoch", atomic_load(&ctrl->epoch));
    ENTRY("cpu_samples", fifo != 0);
    ENTRY("scheduler", sched_getscheduler(0));
    ENTRY("mlock_errno", mem_error);
    ENTRY("minor", b->ru_minflt - a->ru_minflt);
    ENTRY("major", b->ru_majflt - a->ru_majflt);
    ENTRY("voluntary", b->ru_nvcsw - a->ru_nvcsw);
    ENTRY("involuntary", b->ru_nivcsw - a->ru_nivcsw);
    ENTRY("allocations", allocations);
    ENTRY("frees", releases);
    ENTRY("locks", locks);
    ENTRY("schedule_runs", after[2] - before[2]);
    ENTRY("schedule_wait_ns", after[1] - before[1]);
    ENTRY("schedule_runtime", after[0] - before[0]);
    ENTRY("schedule_total_wait", after[1]);
    ENTRY("updates", ctrl->consumed);
    ENTRY("published", ctrl->accepted);
    ENTRY("aborted", ctrl->aborted);
    ENTRY("replayed", ctrl->replayed);
    ENTRY("empty", ctrl->empty);
    ENTRY("work_ns", ctrl->work_ns);
    ENTRY("bg_start", ctrl->start);
    ENTRY("bg_end", ctrl->end);
    ENTRY("bg_cpu", ctrl->cpu_ns);
    ENTRY("bg_raw_start", ctrl->raw_start);
    ENTRY("bg_raw_end", ctrl->raw_end);
    ENTRY("raw_before", raw_before);
    ENTRY("raw_inner_end", raw_inner_end);
    ENTRY("raw_after", raw_after);
    ENTRY("over_wall", ctrl->slow_wall);
    ENTRY("over_cpu", ctrl->slow_cpu);
    ENTRY("max_wall", ctrl->max_wall);
    ENTRY("max_cpu", ctrl->max_cpu);
    ENTRY("lane_bytes", tfcd_size(0));
    ENTRY("s1_bytes", tfcd_size(1));
    ENTRY("s2_bytes", tfcd_size(2));
    for (int j = 0; j < RAW_EVENTS; j++) {
        PMU *q = &pm[j];
        fprintf(f,
                "pmu%d_errno\t%d\npmu%d_value\t%" PRIu64 "\npmu%d_enabled\t%" PRIu64
                "\npmu%d_running\t%" PRIu64 "\n",
                j, q->err, j, q->v.value, j, q->v.enabled, j, q->v.running);
    }
    if (fclose(f))
        fail("statistics");
    save("frames.bin", trace, n * sizeof(Frame));
    if (worker) {
        save("lessons.bin", journal, ctrl->consumed * sizeof(Lesson));
        save("wall.hist", ctrl->wall, sizeof ctrl->wall);
        save("cpu.hist", ctrl->cpu, sizeof ctrl->cpu);
    }
}

int main(int argc, char **argv) {
    if (argc < 13 || argc > 16) {
        fprintf(stderr, "probe MODELS INPUT GROUPS EACH CPU BG WORKER SATURATE INJECT PERIOD_NS AGE_NS "
                        "FIFO_PRIORITY [SPIN_GUARD_NS [PULL [DEADLINE_NS]]]\n");
        return 64;
    }
    groups = parse(argv[3]);
    each = parse(argv[4]);
    core = parse(argv[5]);
    train_core = parse(argv[6]);
    worker = parse(argv[7]);
    stress = parse(argv[8]);
    fault = parse(argv[9]);
    period = parse(argv[10]);
    tau = parse(argv[11]);
    fifo = parse(argv[12]);
    park = fifo != 0 || argc >= 14;
    warm = argc >= 14 ? parse(argv[13]) : (fifo ? 20000 : 0);
    pull = argc >= 15 ? parse(argv[14]) : 0;
    deadline_ns = argc == 16 ? parse(argv[15]) : period;
    check(deadline_ns > 0 && deadline_ns <= period && (argc < 16 || fifo > 0), "physical deadline");
    check(pull <= 1 && !(pull && fifo), "fixed clock required with FIFO");
    check(warm <= period / 2 && (!park || period >= 100000), "guard");
    check(groups > 0 && groups <= 20 && each >= HISTORY && each <= 6800 && each % HISTORY == 0 &&
              core != train_core && worker <= 1 && stress <= 2 * worker && fault <= worker &&
              period >= 10000 && period <= 100000000 && tau >= 100000 && tau <= 1000000000 &&
              fifo <= 90,
          "settings");
    n = each * groups;
    check(!fifo || period >= 100000, "RT period");
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(TfcdModel) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate),
          "ABI mismatch");
    pin(core);
    ctrl = mem(sizeof(Control), 1);
    lane = mem(tfcd_size(0), 1);
    actor = mem(tfcd_size(1), 0);
    teacher = mem(tfcd_size(2), 0);
    models = mem(groups * sizeof(*models), 0);
    int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        fail("models");
    read_exact(fd, models, groups * sizeof(*models));
    char trailer;
    check(read(fd, &trailer, 1) == 0, "model size");
    close(fd);
    check(!tfcd_initialize(lane, actor, teacher), "initialization");
    // Warm the actual arithmetic before the private input is made visible to S1.
    TfcdDecision sample = {0};
    double calibration[4] = {0.3, 0.2, 0.1, 0.4};
    for (size_t i = 0; i < 64; i++) {
        check(!tfcd_begin(lane, actor, models, calibration, i, each, i + 1, i + 1, i ? 1 : 2, tau, 0,
                          &sample),
              "warm solve");
        check(!tfcd_seal(actor, i + 1, tau, 0, &sample), "warm seal");
    }
    check(!tfcd_initialize(lane, actor, teacher), "reset");
    pid_t child = -1;
    if (worker) {
        journal = mem(n * sizeof(*journal), 1);
        child = fork();
        if (child < 0)
            fail("fork");
        if (!child)
            worker_main();
    }
    obs = mem(groups * sizeof(*obs), 0);
    fd = open(argv[2], O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        fail("samples");
    read_exact(fd, obs, groups * sizeof(*obs));
    check(read(fd, &trailer, 1) == 0, "sample size");
    close(fd);
    for (size_t j = 0; j < groups; j++)
        for (size_t i = 0; i < HISTORY; i++)
            check(obs[j].y[i] < 2, "nonbinary label");
    trace = mem(n * sizeof(*trace), 0);
    warm_stack();
    // COW after fork and first-touch of every foreground write target happen outside the window.
    memset(actor, 0, tfcd_size(1));
    volatile uint8_t *buf = actor;
    buf[0] = 0;
    // The worker is still waiting for epoch. Reset only private foreground storage.
    check(!tfcd_actor_reset(actor), "reset actor");
    const uint64_t wait = now() + STARTUP_NS;
    while (worker && !atomic_load(&ctrl->ready)) {
        if (now() > wait)
            fail("worker timeout");
        check_end();
        sched_yield();
    }
    int mem_error = 0;
    if (fifo) {
        if (mlockall(MCL_CURRENT | MCL_FUTURE))
            fail("mlockall");
        struct sched_param rt = {.sched_priority = (int)fifo};
        if (sched_setscheduler(0, SCHED_FIFO, &rt) || sched_getscheduler(0) != SCHED_FIFO)
            fail("SCHED_FIFO");
    } else {
        if (mlock(actor, tfcd_size(1)) || mlock(lane, tfcd_size(0)) ||
            mlock(models, sizeof(TfcdModel) * groups) || mlock(obs, sizeof(Samples) * groups))
            mem_error = errno;
    }
    struct rusage a = {0}, b = {0};
    uint64_t before[3] = {0}, after[3] = {0};
    PMU pm[RAW_EVENTS] = {0};
    if (park) {
        struct timespec pre = {0, 1000};
        if (clock_nanosleep(CLOCK_MONOTONIC, 0, &pre, NULL))
            fail("warm wait");
    }
    usage(&a);
    usage(&b);
    sched_stats(before);
    (void)cpu_time();
    (void)now();
    for (int i = 0; i < RAW_EVENTS; i++)
        perf_begin(pm + i, i);
    if (fifo && (pm[0].err || pm[1].err))
        fail("foreground PMU");
    /* Include the 10 ms startup lead in the upper bound on the stimulus window.
       S2 cannot begin charging CPU before activation. No per-tick clock conversion. */
    raw_before = ns(CLOCK_MONOTONIC_RAW);
    uint64_t epoch = now() + 10000000;
    atomic_store(&ctrl->epoch, epoch);
    usage(&a);
    uint64_t start = now(), c0 = cpu_time(), last = 0;
    timed = 1;
    for (unsigned long i = 0; i < n; i++) {
        uint64_t due = epoch + (i + skipped) * period;
        Frame *row = &trace[i];
        unsigned long group = i / each, j = i % HISTORY;
        uint64_t entered;
        if (park && due > now() + warm + 2500)
            park_until(due - warm);
        do {
            entered = now();
        } while (entered < due);
        const uint64_t local_start = fifo ? cpu_time() : 0;
        atomic_store_explicit(&ctrl->foreground_index, i, memory_order_relaxed);
        check_end();
        uint64_t reward = (i % each == 0) ? 2 : (obs[group].y[(i - 1) % HISTORY] == last);
        int rc = tfcd_begin(lane, actor, models + group, obs[group].x[j], i, each, due, entered, reward,
                            tau, worker, &row->d);
        if (rc)
            native_error("begin", rc, i, i);
        rc = tfcd_seal(actor, now(), tau, worker, &row->d);
        if (rc)
            native_error("seal", rc, i, i);
        last = row->d.issued;
        atomic_signal_fence(memory_order_seq_cst);
        const uint64_t issued = now(), local_end = fifo ? cpu_time() : 0;
        row->due = due;
        row->entered = entered;
        row->issued = issued;
        row->cpu_before = local_start;
        row->cpu_after = local_end;
        if (row->d.safe == TFCD_DETACHED)
            native_error("feedback_overflow", TFCD_DETACHED, i, i + 1);
        if (fifo && (issued - due > deadline_ns || allocations || releases || locks ||
                     (worker && !row->d.safe && issued - row->d.observed_ns > tau))) {
            timed = 0;
            atomic_store(&ctrl->stop, 1);
            usage(&b);
            sched_stats(after);
            save("partial.bin", trace, (i + 1) * sizeof(Frame));
            fprintf(stderr,
                    "withdrawn at %lu due=%" PRIu64 " dispatch_ns=%" PRIu64 " core_ns=%" PRIu64
                    " wait_ns=%" PRIu64 " heap=%" PRIu64 " frees=%" PRIu64 " locks=%" PRIu64
                    " minor=%ld major=%ld\n",
                    i, due, entered - due, issued - entered, after[1] - before[1], allocations,
                    releases, locks, b.ru_minflt - a.ru_minflt, b.ru_majflt - a.ru_majflt);
            _exit(73);
        }
        // Pull-only sensors can rearm on the next grid boundary. Never synthesize a
        // burst of unacquired readings. Log every missed opportunity, including stalls.
        if (pull && i + 1 < n)
            skipped += (issued - due) / period;
    }
    timed = 0;
    raw_inner_end = ns(CLOCK_MONOTONIC_RAW);
    uint64_t finish = now(), spent = cpu_time() - c0;
    raw_after = ns(CLOCK_MONOTONIC_RAW);
    usage(&b);
    atomic_store(&ctrl->stop, 1);
    for (int i = 0; i < RAW_EVENTS; i++)
        perf_end(pm + i);
    sched_stats(after);
    if (worker) {
        int status = 0;
        if (waitpid(child, &status, 0) != child)
            fail("worker wait");
        if (!WIFEXITED(status) || WEXITSTATUS(status))
            native_error("worker_status", status, n, n);
        check(ctrl->consumed == n - groups, "event loss");
    }
    output_stats(start, finish, spent, &a, &b, before, after, pm, mem_error);
    return 0;
}
