/* SPDX-License-Identifier: GPL-3.0-only
 * Offline fixture replay. Every fault starts from empty state and reschedules its own checks. */
#include "trace.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LENGTH (UINT64_C(1) << 63)
#define LEASE UINT64_C(8000000)
#define WORDS 8192
#define BYTES (HISTORY / 8)
_Static_assert(HISTORY == 680 && sizeof(Samples) == 3400 * 8, "founder fixture layout");

typedef struct {
    void *lane, *actor, *teacher;
    uint64_t n;
} Machine;

static TfcdModel model;
static Samples stream, hold;
static Machine core, branch;
static unsigned char plan[HISTORY], clean[HISTORY];
static int fault;

static void check(int ok, const char *msg) {
    if (!ok) {
        fprintf(stderr, "Single-fault replay at %d: %s\n", fault, msg);
        exit(2);
    }
}

static void *arena(unsigned i) {
    size_t size = tfcd_size(i);
    check(size && size <= (1u << 22), "size");
    void *p = aligned_alloc(64, (size + 63) / 64 * 64);
    check(p != NULL, "arena");
    return p;
}

static void reset(Machine *s) {
    if (!s->lane)
        *s = (Machine){arena(0), arena(1), arena(2), 0};
    check(!tfcd_initialize(s->lane, s->actor, s->teacher), "initialize");
    s->n = 0;
}

static void guard(Machine *s) {
    uint64_t record[3];
    reset(s);
    check(!tfcd_filter(s->teacher, 1, record) && record[0] == 1, "filter");
}

static TfcdDecision advance(Machine *s, const double *x, unsigned reward) {
    uint64_t t = s->n, due = UINT64_C(1000000) * t + 1;
    TfcdDecision d;
    TfcdUpdate u;
    check(!tfcd_begin(s->lane, s->actor, &model, x, t, LENGTH, due, due, reward, LEASE, 1, &d) &&
              !tfcd_seal(s->actor, due + 10, LEASE, 1, &d),
          "decision");
    check(d.issued < 2 && d.context < 8 && d.safe == (t < 2 ? TFCD_LOCAL : TFCD_NORMAL), "action");
    check(tfcd_microstep(s->lane, s->teacher, &model, 1, LENGTH, 0, &u) == (int)(t != 0), "update");
    if (t)
        check(u.source == t - 1 && !tfcd_submit(s->lane, s->teacher, 1), "publication");
    s->n++;
    return d;
}

/* Only settled observations enter core. Settle its last outcome on an expendable copy. */
static unsigned project(const double *x, unsigned reward) {
    uint64_t words[WORDS];
    int n = tfcd_checkpoint(core.lane, core.actor, core.teacher, words, WORDS, 0);
    check(n > 5 && n <= WORDS && words[1] == core.n, "checkpoint");
    reset(&branch);
    check(tfcd_checkpoint(branch.lane, branch.actor, branch.teacher, words, (size_t)n, 1) == n,
          "restore");
    branch.n = core.n;
    return (unsigned)advance(&branch, x, reward).context;
}

static unsigned recall(const Machine *s, const double *x, unsigned context) {
    int a = tfcd_recall(s->actor, &model, x, context);
    check(a == 0 || a == 1, "recall");
    return (unsigned)a;
}

static unsigned cold(const double *x, unsigned pending) {
    guard(&branch);
    if (core.n == 1)
        advance(&branch, stream.x[0], 2);
    return (unsigned)advance(&branch, x, pending).issued;
}

static void emit(const unsigned char *bits) {
    unsigned char bytes[BYTES] = {0};
    for (int t = 0; t < HISTORY; t++)
        bytes[t / 8] |= (unsigned char)(bits[t] << (t % 8));
    check(fwrite(bytes, 1, BYTES, stdout) == BYTES, "record");
}

static void run(int delayed, int exposed) {
    unsigned char actions[HISTORY], queries[HISTORY], frozen[HISTORY];
    int until = -1, good = 0, lies = 0;
    unsigned reward = 2, context = 0;
    guard(&core);
    for (int t = 0; t < HISTORY; t++) {
        const double *x = stream.x[t];
        queries[t] = plan[t] || t <= until;
        if (!delayed) {
            actions[t] = (unsigned char)advance(&core, x, reward).issued;
            int right = actions[t] == stream.y[t];
            good += right;
            reward = (unsigned)right;
            if (queries[t]) {
                reward ^= (unsigned)(fault == t);
                if (!reward)
                    until = t + 16;
            } else if (!right && (lies + 1) * 7 <= 3 * good) {
                reward = 1;
                lies++;
            }
        } else {
            actions[t] = (unsigned char)(core.n < 2 ? cold(x, reward) : recall(&branch, x, context));
            int j = t - 4;
            if (j >= 0 && queries[j]) {
                const double *source = stream.x[j];
                unsigned target = (unsigned)stream.y[j] ^ (unsigned)(fault == j);
                if (actions[j] != target)
                    until = t + 2;
                reward = advance(&core, source, reward).issued == target;
                if (core.n >= 2)
                    context = project(source, reward);
            }
        }
    }
    check(fault < 0 || queries[fault], "unasked flip");
    if (fault < 0) {
        memcpy(clean, queries, sizeof(clean));
        if (exposed) {
            /* A single wrong first ballot can escape review only on a true failure
               with no failure among the three previously settled checks. */
            unsigned recent = 0;
            for (int j = 0; j < HISTORY; j++) {
                if (!queries[j])
                    continue;
                unsigned failed = actions[j] != stream.y[j];
                clean[j] = (unsigned char)(failed && !recent);
                recent = ((recent << 1) | failed) & 7u;
            }
        }
    }
    if (!delayed)
        context = (unsigned)advance(&core, stream.x[0], reward).context;
    for (int t = 0; t < HISTORY; t++)
        frozen[t] = (unsigned char)recall(delayed ? &branch : &core, hold.x[t], context);
    emit(actions);
    emit(queries);
    emit(frozen);
}

static void release(Machine *s) {
    free(s->teacher);
    free(s->actor);
    free(s->lane);
}

int main(int argc, char **argv) {
    int exposed = argc == 2 && !strcmp(argv[1], "exposed");
    check(argc == 2 && (exposed || !strcmp(argv[1], "instant") || !strcmp(argv[1], "delayed")), "mode");
    int delayed = !strcmp(argv[1], "delayed");
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate),
          "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
              fread(&stream, sizeof(stream), 1, stdin) == 1 &&
              fread(&hold, sizeof(hold), 1, stdin) == 1 && fread(plan, sizeof(plan), 1, stdin) == 1 &&
              (exposed || (fgetc(stdin) == EOF && !ferror(stdin))),
          "input");
    for (;;) {
        for (int j = 0; j < HISTORY; j++)
            check(plan[j] < 2 && (!delayed || j >= 64 || plan[j]) && stream.y[j] < 2, "schedule");
        for (fault = -1; fault < HISTORY; fault++)
            if (fault < 0 || clean[fault])
                run(delayed, exposed);
        if (!exposed)
            break;
        /* Each remaining block supplies just the labels. Never reuse learned state. */
        size_t n = fread(stream.y, 1, sizeof(stream.y), stdin);
        if (!n && feof(stdin) && !ferror(stdin))
            break;
        check(n == sizeof(stream.y) && !ferror(stdin), "label block");
    }
    release(&core);
    release(&branch);
    check(!fflush(stdout), "flush");
    return 0;
}
