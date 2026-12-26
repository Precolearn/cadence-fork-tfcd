/* SPDX-License-Identifier: GPL-3.0-only
 * Offline observer of settled actions. No classification output is fed into the controller. */
#include "issued_primitives.h"

extern unsigned tfcd_conflict_band(const void *actor, unsigned success);

static void classify(void) {
    Log log = {.first = -1, .reward = 2};
    unsigned char bands[3][HISTORY] = {{0}};
    guard(&core);
    int until = -1;
    for (int t = 0; t < HISTORY; t++) {
        log.asked[t] = plan[t] || t <= until;
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        int j = t - 4;
        if (j < 0 || !log.asked[j] || j == fault)
            continue;
        unsigned success = (unsigned)(log.sent[j] == stream.y[j]);
        if (!success)
            until = t + 2;
        Receipt receipt = {j, log.sent[j], success};
        apply(&log, stream.x[j], receipt, MATCHED);
        if (log.kept[j]) {
            unsigned code = tfcd_conflict_band(core.actor, log.paid[j]);
            check(code <= 4, "invalid band");
            for (int k = 0; k < 3; k++)
                bands[k][j] = (unsigned char)((code >> k) & 1u);
        }
    }
    check(core.n >= 2 && (fault < 0 || log.asked[fault]), "unreachable");
    for (int t = 0; t < HISTORY; t++)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    if (fault == -1)
        memcpy(clean, log.asked, HISTORY);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(log.replay);
    emit(log.reported);
    emit(log.paid);
    for (int k = 0; k < 3; k++)
        emit(bands[k]);
}

int main(void) {
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate),
          "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
          fread(&stream, sizeof(stream), 1, stdin) == 1 &&
          fread(&hold, sizeof(hold), 1, stdin) == 1 &&
          fread(plan, sizeof(plan), 1, stdin) == 1 && fgetc(stdin) == EOF && !ferror(stdin),
          "fixture");
    for (int j = 0; j < HISTORY; j++)
        check(plan[j] < 2 && (j >= 64 || plan[j]) && stream.y[j] < 2, "schedule");
    fault = -1;
    classify();
    for (fault = 0; fault < HISTORY; fault++)
        if (clean[fault])
            classify();
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
