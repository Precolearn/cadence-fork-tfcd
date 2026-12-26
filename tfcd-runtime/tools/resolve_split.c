/* SPDX-License-Identifier: GPL-3.0-only
 * Only the fixture oracle can inspect the answer. The learner receives the success of the
 * original action. A separate exhaustive check reduces all two-fault ballots to this clock. */
#include "issued_primitives.h"

enum Rule { WAIT, ALERT, DROP, IGNORE, RULES };

static Receipt judge(const Log *log, int j) {
    unsigned sent = log->sent[j];
    return (Receipt){j, sent, sent == stream.y[j]};
}

static void simulate(enum Rule rule) {
    Log log = {.first = -1, .reward = 2};
    unsigned char signal[HISTORY] = {0}, writes[HISTORY] = {0}, ready[HISTORY] = {0};
    int until = -1, next = 0;
    int revisit = rule == WAIT || rule == ALERT;
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        log.asked[t] = plan[t] || t <= until;
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        int j = t - 4;
        if (j >= 0 && log.asked[j]) {
            if (fault == j) {
                signal[t] = rule == ALERT || rule == DROP;
                if (!revisit)
                    ready[j] = 2;
            } else {
                Receipt r = judge(&log, j);
                ready[j] = 1;
                log.reported[j] = (unsigned char)r.success;
                if (!r.success)
                    signal[t] = 1;
            }
        }
        if (fault >= 0 && revisit && t == fault + 8) {
            Receipt r = judge(&log, fault);
            ready[fault] = 1;
            log.reported[fault] = (unsigned char)r.success;
            if (!r.success)
                signal[t] = 1;
        }
        if (signal[t])
            until = t + 2;
        while (next <= j) {
            if (log.asked[next]) {
                if (!ready[next])
                    break;
                if (ready[next] == 1) {
                    Receipt r = {next, log.sent[next], log.reported[next]};
                    apply(&log, stream.x[next], r, MATCHED);
                    writes[t] += log.kept[next];
                }
            }
            ++next;
        }
        check(writes[t] <= 5, "write burst");
    }
    check(core.n >= 2 && (fault < 0 || log.asked[fault]), "phantom receipt");
    if (fault < 0)
        memcpy(clean, log.asked, HISTORY);
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(signal);
    for (int b = 0; b < 3; ++b) {
        unsigned char bits[HISTORY];
        for (int t = 0; t < HISTORY; ++t)
            bits[t] = (writes[t] >> b) & 1;
        emit(bits);
    }
}

int main(int argc, char **argv) {
    check(argc == 1 || argc == 3, "expected no arguments or fault and rule");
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
        fault = atoi(argv[1]);
        int id = atoi(argv[2]);
        check(fault >= 0 && fault < HISTORY && id >= 0 && id < RULES, "index");
        simulate((enum Rule)id);
    } else {
        fault = -1;
        simulate(WAIT);
        for (fault = 0; fault < HISTORY; ++fault)
            if (clean[fault])
                for (enum Rule mode = WAIT; mode < RULES; ++mode)
                    simulate(mode);
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
