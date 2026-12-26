/* SPDX-License-Identifier: GPL-3.0-only
 * Change one remembered vote or partition it by the two pre-outcome replay actions. */
#include "issued_primitives.h"

enum Policy { ALL, DIFFER, REPLAY, STORE, POLICIES };
extern void ring_only(uint8_t);
static unsigned char eligible[2][HISTORY];

static void route(enum Policy policy, int site) {
    Log log = {.first = -1, .reward = 2};
    unsigned char jvote[HISTORY], lvote[HISTORY], local[HISTORY], active[HISTORY];
    unsigned char warning[HISTORY], errors[HISTORY] = {0};
    unsigned char replay_j[HISTORY] = {0}, replay_l[HISTORY] = {0}, voter[HISTORY] = {0};
    int until = -1, touched = 0;
    ring_only(0);
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        int recent = 0;
        for (int i = t > 12 ? t - 12 : 0; i <= t - 5; ++i)
            recent += errors[i];
        warning[t] = recent >= 2;
        log.asked[t] = plan[t] || t <= until;
        active[t] = core.n >= 2;
        ring_only(0);
        jvote[t] = (unsigned char)candidate(&log, stream.x[t]);
        ring_only(active[t]);
        lvote[t] = (unsigned char)candidate(&log, stream.x[t]);
        int equal = jvote[t] == lvote[t];
        int warned = warning[t] && active[t];
        local[t] = warned && (!equal || ((policy == ALL) != (t == site)));
        log.sent[t] = local[t] ? lvote[t] : jvote[t];
        int j = t - 4;
        if (j < 0 || !log.asked[j])
            continue;

        ring_only(0);
        replay_j[j] = (unsigned char)candidate(&log, stream.x[j]);
        ring_only(core.n >= 2);
        replay_l[j] = (unsigned char)candidate(&log, stream.x[j]);
        int both = warning[j] && active[j] && jvote[j] == lvote[j];
        if (both && policy < REPLAY && site < 0)
            eligible[policy][j] = 1;
        if (site == j)
            touched += both;
        voter[j] = local[j];
        if (both && policy >= REPLAY)
            voter[j] = (replay_j[j] != replay_l[j]) == (policy == REPLAY);
        ring_only(voter[j]);
        Receipt r = {j, log.sent[j], log.sent[j] == stream.y[j]};
        apply(&log, stream.x[j], r, MATCHED);
        check(log.replay[j] == (voter[j] ? replay_l[j] : replay_j[j]), "replay");
        if (!r.success) {
            errors[j] = 1;
            until = t + 2;
        }
    }
    check(touched == (site >= 0), "site not exposed");
    ring_only(0);
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(log.replay);
    emit(log.reported);
    emit(log.paid);
    emit(jvote);
    emit(lvote);
    emit(local);
    emit(active);
    emit(warning);
    emit(replay_j);
    emit(replay_l);
    emit(voter);
}

int main(void) {
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
          fread(&stream, sizeof(stream), 1, stdin) == 1 &&
          fread(&hold, sizeof(hold), 1, stdin) == 1 &&
          fread(plan, sizeof(plan), 1, stdin) == 1 && fgetc(stdin) == EOF && !ferror(stdin),
          "input");
    for (int j = 0; j < HISTORY; ++j)
        check(plan[j] < 2 && (j >= 64 || plan[j]) && stream.y[j] < 2, "fixture");
    for (enum Policy policy = ALL; policy < POLICIES; ++policy)
        route(policy, -1);
    for (enum Policy policy = ALL; policy < REPLAY; ++policy)
        for (int site = 0; site < HISTORY; ++site)
            if (eligible[policy][site])
                route(policy, site);
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
