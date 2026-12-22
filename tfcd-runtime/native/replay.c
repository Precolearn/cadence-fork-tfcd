/* SPDX-License-Identifier: GPL-3.0-only
 * Reexecute both ends from observations, replay counts and publication boundaries. */
#include "trace.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t frame, lesson, version, work;
static void require(int condition, const char *what) {
    if (condition)
        return;
    fprintf(stderr, "%s at frame %" PRIu64 ", lesson %" PRIu64 "\n", what, frame, lesson);
    exit(2);
}
static void *reserve(size_t bytes) {
    void *p = aligned_alloc(64, ((bytes + 63) / 64) * 64);
    require(p != NULL, "allocation");
    return p;
}
static void *load(const char *file, size_t bytes) {
    FILE *f = fopen(file, "rb");
    void *p = reserve(bytes);
    require(f && fread(p, 1, bytes, f) == bytes && fgetc(f) == EOF && !ferror(f), "input size");
    require(!fclose(f), "close");
    return p;
}
static uint64_t number(const char *s) {
    char *e = NULL;
    unsigned long long v = strtoull(s, &e, 10);
    require(e != s && !*e && *s != '-', "argument");
    return v;
}
int main(int argc, char **argv) {
    require(argc == 7, "replay MODELS INPUT GROUPS EACH AGE_NS WORKER (in trace directory)");
    uint64_t groups = number(argv[3]), each = number(argv[4]), tau = number(argv[5]),
             worker = number(argv[6]);
    require(groups >= 1 && groups <= 20 && each >= HISTORY && each <= 6800 && !(each % HISTORY) &&
                tau >= 100000 && tau <= 1000000000 && worker < 2 && tfcd_abi() == TFCD_ABI,
            "settings");
    const uint64_t n = groups * each, total = worker ? (n - groups) : 0;
    TfcdModel *model = load(argv[1], groups * sizeof(TfcdModel));
    Samples *obs = load(argv[2], groups * sizeof(Samples));
    Frame *trace = load("frames.bin", n * sizeof(Frame));
    Lesson *log = worker ? load("lessons.bin", total * sizeof(Lesson)) : NULL;
    void *lane = reserve(tfcd_size(0)), *actor = reserve(tfcd_size(1)),
         *teacher = reserve(tfcd_size(2));
    require(!tfcd_initialize(lane, actor, teacher), "initialization");
    uint64_t action = 0;
    for (frame = 0; frame <= n; frame++) {
        uint64_t wanted = frame < n ? trace[frame].d.serial : 0;
        /* A rejected lesson never changes the visible serial. At a model boundary
         * the reader also discards all preceding-group snapshots. Drain these
         * invisible updates once their feedback exists, or replay alone can fill
         * the 4096-entry ring even when the measured producer never detached.
         * A visible publication still requires the exact recorded serial. */
        while ((frame < n && version < wanted) || (frame == n && lesson < total) ||
               (frame < n && lesson < total && tfcd_pending(lane) == 1 &&
                (!log[lesson].permit || log[lesson].task.source / each < frame / each))) {
            require(lesson < total && tfcd_pending(lane) == 1, "publication precedes feedback");
            Lesson *row = &log[lesson];
            require(row->replays <= 1000000 && work + row->replays <= 5000000000ULL,
                    "invalid replay count");
            if (row->replays)
                require(tfcd_rehearse(teacher, model, groups, row->replays) == 2, "replay");
            work += row->replays;
            TfcdUpdate u = {0};
            require(tfcd_microstep(lane, teacher, model, groups, each, 0, &u) == 1 &&
                        u.source + 1 < frame && !memcmp(&u, &row->task, sizeof u),
                    "update mismatch");
            require(row->permit <= 1 && !tfcd_submit(lane, teacher, (uint32_t)row->permit), "submit");
            if (row->permit)
                version = u.serial;
            lesson++;
        }
        if (frame == n)
            break;
        Frame *f = trace + frame;
        uint64_t g = frame / each,
                 prev = frame % each == 0 ? 2 : (obs[g].y[(frame - 1) % HISTORY] == action);
        TfcdDecision d = {0};
        require(!tfcd_begin(lane, actor, model + g, obs[g].x[frame % HISTORY], frame, each, f->due,
                            f->entered, prev, tau, (uint32_t)worker, &d),
                "begin");
        require(!tfcd_seal(actor, f->d.stamp, tau, (uint32_t)worker, &d), "seal");
        require(!memcmp(&d, &f->d, sizeof d), "decision mismatch");
        action = d.issued;
    }
    require(lesson == total && tfcd_pending(lane) == 0, "incomplete replay");
    printf("{\"frames\":%" PRIu64 ",\"feedback\":%" PRIu64 ",\"versions\":%" PRIu64
           ",\"rehearsals_before_updates\":%" PRIu64 ",\"mismatches\":0}\n",
           frame, lesson, version, work);
    return 0;
}
