/* SPDX-License-Identifier: GPL-3.0-only
 * Test driver only. Reuse the pinned ABI harness without changing its original replay.
 * One detached copy is used to read the last arrived answer, never a future one. */
#define main single_fault_replay_main
#include "single_fault.c"
#undef main

enum Rule { WAIT, ALERT, DROP, IGNORE, RULES };

static void dispute(enum Rule rule) {
    unsigned char actions[HISTORY], queries[HISTORY], frozen[HISTORY];
    unsigned char used[HISTORY] = {0}, signal[HISTORY] = {0}, writes[HISTORY] = {0};
    unsigned char ready[HISTORY] = {0}, target[HISTORY] = {0};
    unsigned reward = 2, context = 0;
    int until = -1, first = -1, next = 0;
    int revisit = rule == WAIT || rule == ALERT;
    int extra = rule == ALERT || rule == DROP;
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        const double *x = stream.x[t];
        queries[t] = plan[t] || t <= until;
        if (core.n == 0)
            actions[t] = (unsigned char)cold(x, reward);
        else if (core.n == 1) {
            check(first >= 0, "first settled sample");
            guard(&branch);
            advance(&branch, stream.x[first], 2);
            actions[t] = (unsigned char)advance(&branch, x, reward).issued;
        } else
            actions[t] = (unsigned char)recall(&branch, x, context);

        /* Compare two outcomes of the action that was actually sent. */
        int j = t - 4;
        if (j >= 0 && queries[j]) {
            if (j == fault) {
                if (extra)
                    signal[t] = 1;
                if (!revisit)
                    ready[j] = 2; /* skip, do not treat as incorrect */
            } else {
                target[j] = (unsigned char)stream.y[j];
                ready[j] = 1;
                if (actions[j] != target[j])
                    signal[t] = 1;
            }
        }
        if (revisit && fault >= 0 && t == fault + 8) {
            target[fault] = (unsigned char)stream.y[fault];
            ready[fault] = 1;
            if (actions[fault] != target[fault])
                signal[t] = 1;
        }
        if (signal[t])
            until = t + 2;

        while (next <= j) {
            if (queries[next]) {
                if (!ready[next])
                    break;
                if (ready[next] == 1) {
                    const double *point = stream.x[next];
                    if (first < 0)
                        first = next;
                    reward = advance(&core, point, reward).issued == target[next];
                    used[next] = 1;
                    ++writes[t];
                    if (core.n >= 2)
                        context = project(point, reward);
                }
            }
            ++next;
        }
        check(writes[t] <= 5, "catch-up size");
    }
    check(core.n >= 2 && (fault < 0 || queries[fault]), "unasked conflict");
    if (fault == -1)
        memcpy(clean, queries, sizeof(clean));
    for (int t = 0; t < HISTORY; ++t)
        frozen[t] = (unsigned char)recall(&branch, hold.x[t], context);
    emit(actions);
    emit(queries);
    emit(frozen);
    emit(used);
    emit(signal);
    for (int b = 0; b < 3; ++b) {
        unsigned char bits[HISTORY];
        for (int t = 0; t < HISTORY; ++t)
            bits[t] = (writes[t] >> b) & 1;
        emit(bits);
    }
}

int main(void) {
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(model) &&
              tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate),
          "ABI");
    check(fread(&model, sizeof(model), 1, stdin) == 1 &&
          fread(&stream, sizeof(stream), 1, stdin) == 1 &&
          fread(&hold, sizeof(hold), 1, stdin) == 1 && fread(plan, sizeof(plan), 1, stdin) == 1 &&
          fgetc(stdin) == EOF && !ferror(stdin), "input");
    for (int j = 0; j < HISTORY; ++j)
        check(plan[j] < 2 && (j >= 64 || plan[j]) && stream.y[j] < 2, "schedule");
    fault = -1;
    dispute(WAIT);
    for (fault = 0; fault < HISTORY; ++fault)
        if (clean[fault])
            for (enum Rule policy = WAIT; policy < RULES; ++policy)
                dispute(policy);
    release(&core);
    release(&branch);
    check(!fflush(stdout), "flush");
    return 0;
}
