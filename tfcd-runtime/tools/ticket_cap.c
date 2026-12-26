/* SPDX-License-Identifier: GPL-3.0-only
 * Finite-horizon receipt control. Only the fixture judge sees stream.y.
 * The ballot proof reduces all two-lie realizations to the first split. */
#include "issued_primitives.h"

static unsigned char result(const Log *log, int j) {
    return log->sent[j] == stream.y[j];
}

static void episode(int cap, int pulse) {
    Log log = {.first = -1, .reward = 2};
    unsigned char ready[HISTORY] = {0}, alarm[HISTORY] = {0}, writes[HISTORY] = {0};
    int until = -1, first = 0, count = 0;
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        log.asked[t] = t < HISTORY - 4 && count < cap && (plan[t] || t <= until);
        count += log.asked[t];
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        int j = t - 4;
        if (j >= 0 && log.asked[j]) {
            if (fault == j) {
                alarm[t] = 1;
            } else {
                ready[j] = 1;
                log.reported[j] = result(&log, j);
                alarm[t] = !log.reported[j];
            }
        }
        if (fault >= 0 && fault + 8 == t) {
            ready[fault] = 1;
            log.reported[fault] = result(&log, fault);
            alarm[t] |= !log.reported[fault];
        }
        if (alarm[t])
            until = t + pulse;
        while (first <= j) {
            if (log.asked[first]) {
                if (!ready[first])
                    break;
                Receipt r = {first, log.sent[first], log.reported[first]};
                apply(&log, stream.x[first], r, MATCHED);
                writes[t] += log.kept[first];
            }
            ++first;
        }
        check(writes[t] <= 5, "burst");
    }
    check(count <= cap && core.n >= 2 && (fault < 0 || log.asked[fault]), "cap or split");
    if (fault < 0)
        memcpy(clean, log.asked, HISTORY);
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(alarm);
    for (int b = 0; b < 3; ++b) {
        unsigned char bits[HISTORY];
        for (int j = 0; j < HISTORY; ++j)
            bits[j] = (writes[j] >> b) & 1;
        emit(bits);
    }
}

int main(int argc, char **argv) {
    check(argc == 1 || argc == 3, "expected fault and control");
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
          fread(&stream, sizeof(stream), 1, stdin) == 1 &&
          fread(&hold, sizeof(hold), 1, stdin) == 1 &&
          fread(plan, sizeof(plan), 1, stdin) == 1 && fgetc(stdin) == EOF && !ferror(stdin),
          "input");
    for (int j = 0; j < HISTORY; ++j)
        check(plan[j] < 2 && (j >= 64 || plan[j]) && stream.y[j] < 2, "fixture");
    if (argc == 3) {
        int control = atoi(argv[2]);
        fault = atoi(argv[1]);
        check(fault >= -1 && fault < HISTORY - 4 && control >= 0 && control <= 2 &&
              (!control || fault < 0), "mode");
        episode(control ? HISTORY : 232, control == 2 ? 2 : 3);
    } else {
        fault = -1;
        episode(232, 3);
        for (fault = 0; fault < HISTORY - 4; ++fault)
            if (clean[fault])
                episode(232, 3);
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
