/* SPDX-License-Identifier: GPL-3.0-only
 * Test harness for the difference between a historical action and the one replay would issue. */
#define main single_fault_main
#include "single_fault.c"
#undef main

enum Contract { MATCHED, ATMOST, ATLEAST, UNIQUE, COPIED, CONTRACTS };

typedef struct {
    int step;
    unsigned sent, success;
} Receipt;

typedef struct {
    unsigned char sent[HISTORY], asked[HISTORY], held[HISTORY], kept[HISTORY];
    unsigned char replay[HISTORY], reported[HISTORY], paid[HISTORY];
    int first;
    unsigned reward, context;
} Log;

static unsigned candidate(const Log *log, const double *x) {
    if (!core.n)
        return cold(x, log->reward);
    if (core.n == 1) {
        guard(&branch);
        check(log->first >= 0, "missing first receipt");
        advance(&branch, stream.x[log->first], 2);
        return (unsigned)advance(&branch, x, log->reward).issued;
    }
    return recall(&branch, x, log->context);
}

/* Called only for a settled receipt. This operation needs no task labels. */
static void apply(Log *log, const double *x, Receipt receipt, enum Contract rule) {
    int j = receipt.step;
    unsigned again = candidate(log, x);
    check(receipt.sent == log->sent[j] && log->asked[j], "not the issued action");
    log->replay[j] = (unsigned char)again;
    log->reported[j] = (unsigned char)receipt.success;
    unsigned corrected = receipt.success;
    if (receipt.sent != again) {
        if (rule == MATCHED || (rule == ATMOST && !receipt.success) ||
            (rule == ATLEAST && receipt.success))
            return;
        if (rule != COPIED)
            corrected = !receipt.success;
    }
    check(advance(&core, x, log->reward).issued == again, "candidate changed at use");
    log->kept[j] = 1;
    log->paid[j] = (unsigned char)corrected;
    log->reward = corrected;
    if (log->first < 0)
        log->first = j;
    if (core.n >= 2)
        log->context = project(x, log->reward);
}

static void outcome(enum Contract rule) {
    Log log = {.first = -1, .reward = 2};
    guard(&core);
    int until = -1;
    for (int t = 0; t < HISTORY; t++) {
        log.asked[t] = plan[t] || t <= until;
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        int j = t - 4;
        if (j < 0 || !log.asked[j])
            continue;
        /* Only the fixture side of the test can read the exogenous outcome.
           One bad ballot means a conflict. There is no majority in a tie. */
        unsigned right = log.sent[j] == stream.y[j];
        unsigned other = right ^ (unsigned)(j == fault);
        if (right != other)
            continue;
        Receipt receipt = {j, log.sent[j], right};
        if (!receipt.success)
            until = t + 2;
        apply(&log, stream.x[j], receipt, rule);
    }
    check(core.n >= 2 && (fault < 0 || log.asked[fault]), "incomplete replay");
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    if (fault < 0)
        memcpy(clean, log.asked, HISTORY);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(log.replay);
    emit(log.reported);
    emit(log.paid);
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
    for (enum Contract mode = MATCHED; mode < CONTRACTS; mode++) {
        fault = -1;
        outcome(mode);
        for (fault = 0; fault < HISTORY; fault++)
            if (clean[fault])
                outcome(mode);
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
