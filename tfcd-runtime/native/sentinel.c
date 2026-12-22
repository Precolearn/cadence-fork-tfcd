/* Standalone 1 ms wake monitor. Pins to CORE, reports ready, stops on STOPFILE. */
#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { PERIOD_NS = 1000000, CHECK_EVERY = 100 };

static uint64_t nanos(struct timespec t) {
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static int bind_core(unsigned core) {
    cpu_set_t mask;
    struct sched_param param = {0};
    CPU_ZERO(&mask);
    CPU_SET(core, &mask);
    return !sched_setaffinity(0, sizeof mask, &mask) && !sched_setscheduler(0, SCHED_OTHER, &param) &&
           sched_getcpu() == (int)core && sched_getscheduler(0) == SCHED_OTHER;
}

static int sleep_until(uint64_t deadline) {
    struct timespec ts = {(time_t)(deadline / 1000000000ull), (long)(deadline % 1000000000ull)};
    int r;
    do {
        r = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL);
    } while (r == EINTR);
    return r;
}

int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    unsigned core = (unsigned)strtoul(argv[1], NULL, 10);
    const char *stop = argv[2];
    pid_t parent = getppid();
    if (!bind_core(core))
        return 1;
    if (fputs("ready\n", stdout) < 0 || fflush(stdout))
        return 1;
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        return 1;
    uint64_t deadline = nanos(now) + PERIOD_NS;
    uint64_t wakes = 0, late = 0, skipped = 0, max_ns = 0;
    for (;;) {
        if (sleep_until(deadline) || clock_gettime(CLOCK_MONOTONIC, &now))
            return 1;
        uint64_t t = nanos(now);
        uint64_t delay = t > deadline ? t - deadline : 0;
        wakes++;
        if (delay > PERIOD_NS)
            late++;
        if (delay > max_ns)
            max_ns = delay;
        if (wakes % CHECK_EVERY == 0 && (access(stop, F_OK) == 0 || getppid() != parent))
            break;
        deadline += PERIOD_NS;
        if (t >= deadline) {
            uint64_t miss = (t - deadline) / PERIOD_NS + 1;
            skipped += miss;
            deadline += miss * PERIOD_NS;
        }
    }
    printf("{\"wakes\":%llu,\"late\":%llu,\"max_ns\":%llu,\"skipped\":%llu}\n",
           (unsigned long long)wakes, (unsigned long long)late, (unsigned long long)max_ns,
           (unsigned long long)skipped);
    return fflush(stdout) ? 1 : 0;
}
