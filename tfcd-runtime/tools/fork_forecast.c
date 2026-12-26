/* SPDX-License-Identifier: GPL-3.0-only
 * Diagnostic forks at pre-decision cutoffs. No outcomes are copied between arms. */
#include "issued_primitives.h"

enum { ANCHORS = 24, WINDOW = 100, CAP = 248 };
enum Arm { BASE, ONCE, TWENTY, ACTION_ONLY, QUERY_ONLY, ARMS };
extern void ring_only(uint8_t);

typedef struct {
    Log log;
    unsigned char local[HISTORY];
    int used, pending_regular, until;
} Route;

typedef struct {
    uint64_t words[WORDS];
    int count;
} Snapshot;

static Snapshot seal(Machine *state) {
    Snapshot x = {0};
    x.count = tfcd_checkpoint(state->lane, state->actor, state->teacher, x.words, WORDS, 0);
    check(x.count > 5 && x.count <= WORDS && x.words[1] == state->n, "fork checkpoint");
    return x;
}

static void resume(Machine *state, Snapshot *point) {
    reset(state);
    int count = point->count;
    check(tfcd_checkpoint(state->lane, state->actor, state->teacher, point->words,
                          (size_t)count, 1) == count, "reset to cutoff");
    state->n = point->words[1];
}

/* Bits 0..4 are frozen before this tick's delivery. Bits 5..7 refer to t-4. */
static unsigned char tick(Route *r, int t, int local, int forced) {
    Log *log = &r->log;
    int required = t < HISTORY - 4 && plan[t];
    r->pending_regular -= required;
    int room = r->used + r->pending_regular < CAP;
    int ask = forced < 0 ? required || (room && t < HISTORY - 4 && t <= r->until) : forced;
    r->used += ask;
    check(ask >= required && r->used + r->pending_regular <= CAP, "quota");
    log->asked[t] = (unsigned char)ask;
    ring_only(0);
    unsigned mix = candidate(log, stream.x[t]);
    ring_only(core.n >= 2);
    unsigned recent = candidate(log, stream.x[t]);
    r->local[t] = (unsigned char)local;
    log->sent[t] = (unsigned char)(local ? recent : mix);
    unsigned char record = (unsigned char)(log->sent[t] | (ask << 1) | (local << 2) |
                                           (mix << 3) | (recent << 4));
    int j = t - 4;
    if (j >= 0 && log->asked[j]) {
        ring_only(r->local[j]);
        Receipt delivery = {j, log->sent[j], log->sent[j] == stream.y[j]};
        if (!delivery.success)
            r->until = t + 2;
        apply(log, stream.x[j], delivery, MATCHED);
        record |= (log->kept[j] << 5) | (log->reported[j] << 6) | (log->replay[j] << 7);
    }
    ring_only(0);
    return record;
}

static unsigned char full[HISTORY], paths[ANCHORS][ARMS][WINDOW];

static void fork_at(int id, int at, const Route *r) {
    Snapshot saved = seal(&core);
    Snapshot pending = seal(&branch);
    for (int a = BASE; a < ARMS; ++a) {
        resume(&core, &saved);
        resume(&branch, &pending);
        Route copy = *r;
        for (int d = 0; d < WINDOW; ++d) {
            int take = (a == ONCE && d == 0) || ((a == TWENTY || a == ACTION_ONLY) && d < 20);
            int forced = -1;
            if (a == ACTION_ONLY || a == QUERY_ONLY)
                forced = (paths[id][a == ACTION_ONLY ? BASE : TWENTY][d] >> 1) & 1;
            paths[id][a][d] = tick(&copy, at + d, take, forced);
        }
    }
    resume(&core, &saved);
    resume(&branch, &pending);
}

int main(void) {
    int32_t at[ANCHORS];
    fault = -1;
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
          fread(&stream, sizeof(stream), 1, stdin) == 1 &&
          fread(plan, sizeof(plan), 1, stdin) == 1 &&
          fread(at, sizeof(at), 1, stdin) == 1 && fgetc(stdin) == EOF && !ferror(stdin), "input");
    Route r = {.log = {.first = -1, .reward = 2}, .until = -1};
    guard(&core);
    for (int j = 0; j < HISTORY; ++j) {
        check(stream.y[j] < 2 && plan[j] < 2 && (j >= 64 || plan[j]), "inputs");
        r.pending_regular += j < HISTORY - 4 && plan[j];
    }
    check(r.pending_regular == 217, "phase");
    for (int i = 0; i < ANCHORS; ++i)
        check(at[i] >= 96 && at[i] <= HISTORY - WINDOW, "anchor");
    for (int t = 0; t < HISTORY; ++t) {
        for (int i = 0; i < ANCHORS; ++i)
            if (at[i] == t)
                fork_at(i, t, &r);
        full[t] = tick(&r, t, 0, -1);
    }
    for (int i = 0; i < ANCHORS; ++i)
        check(!memcmp(full + at[i], paths[i][BASE], WINDOW), "fork differs from full replay");
    check(fwrite(full, sizeof(full), 1, stdout) == 1 &&
          fwrite(paths, sizeof(paths), 1, stdout) == 1 && !fflush(stdout), "write");
    release(&core);
    release(&branch);
    return 0;
}
