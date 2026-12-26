/* SPDX-License-Identifier: GPL-3.0-only
 * Isolated test. Record the selected vote even if both choices agree. */
#include "issued_primitives.h"

enum Arm { A, B, C, D, E, F, G, K, ARMS };
extern void ring_only(uint8_t);
static unsigned char root[HISTORY], response[HISTORY];

static void route(enum Arm arm) {
    Log log = {.first = -1, .reward = 2};
    unsigned char jvote[HISTORY], lvote[HISTORY], local[HISTORY], active[HISTORY];
    unsigned char warning[HISTORY], errors[HISTORY] = {0};
    int until = -1;
    ring_only(0);
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        int recent = 0;
        for (int i = t > 12 ? t - 12 : 0; i <= t - 5; ++i)
            recent += errors[i] && (arm != K || log.kept[i]);
        warning[t] = recent >= 2;
        log.asked[t] = (arm == B) ? root[t] : (arm == D) ? response[t]
                                                            : (plan[t] || t <= until);
        active[t] = core.n >= 2;
        ring_only(0);
        jvote[t] = (unsigned char)candidate(&log, stream.x[t]);
        ring_only(active[t]);
        lvote[t] = (unsigned char)candidate(&log, stream.x[t]);
        local[t] = active[t] && arm != A && arm != D && (arm == G || warning[t]) &&
                   (arm != E || jvote[t] != lvote[t]);
        log.sent[t] = local[t] ? lvote[t] : jvote[t];
        int j = t - 4;
        if (j < 0 || !log.asked[j] || j == fault)
            continue;
        /* Only the historical action receives an outcome. */
        Receipt r = {j, log.sent[j], log.sent[j] == stream.y[j]};
        errors[j] = !r.success;
        if (errors[j])
            until = t + 2;
        ring_only(local[j] && arm != F);
        apply(&log, stream.x[j], r, MATCHED);
    }
    ring_only(0);
    check(core.n >= 2 && (fault < 0 || log.asked[fault]), "delayed readout");
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    if (arm == A)
        memcpy(root, log.asked, HISTORY);
    if (arm == C)
        memcpy(response, log.asked, HISTORY);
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
}

int main(int argc, char **argv) {
    check(argc == 2, "expected fault");
    fault = atoi(argv[1]);
    check(fault == -1 || fault == 8, "dispute");
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
          fread(&stream, sizeof(stream), 1, stdin) == 1 &&
          fread(&hold, sizeof(hold), 1, stdin) == 1 &&
          fread(plan, sizeof(plan), 1, stdin) == 1 && fgetc(stdin) == EOF && !ferror(stdin),
          "input");
    for (int j = 0; j < HISTORY; ++j)
        check(plan[j] < 2 && (j >= 64 || plan[j]) && stream.y[j] < 2, "fixture");
    for (enum Arm arm = A; arm < ARMS; ++arm)
        route(arm);
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
