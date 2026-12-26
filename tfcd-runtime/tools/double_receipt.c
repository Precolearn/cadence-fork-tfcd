/* SPDX-License-Identifier: GPL-3.0-only
 * Test-only enumerator. The build extracts the unmodified action, projection and
 * receipt primitives from the pinned issued_outcome.c into this temporary header. */
#include "issued_primitives.h"

static void address(int j) {
    unsigned pos = (unsigned)(j + 1);
    check(putchar((int)(pos & 255u)) != EOF && putchar((int)(pos >> 8)) != EOF, "address");
}

static void experiment(int first, int second, unsigned char *observed, int output) {
    Log log = {.first = -1, .reward = 2};
    fault = first;
    guard(&core);
    int until = -1;
    for (int t = 0; t < HISTORY; t++) {
        log.asked[t] = plan[t] || t <= until;
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        int j = t - 4;
        if (j < 0 || !log.asked[j])
            continue;
        unsigned truth = log.sent[j] == stream.y[j];
        /* Each fault is one inverted ballot. Equal addresses invert both. */
        unsigned left = truth ^ (unsigned)(j == first);
        unsigned right = truth ^ (unsigned)(j == second);
        if (left != right)
            continue;
        if (!left)
            until = t + 2;
        Receipt receipt = {j, log.sent[j], left};
        apply(&log, stream.x[j], receipt, MATCHED);
    }
    check(core.n >= 2 && (first < 0 || log.asked[first]) && (second < 0 || log.asked[second]),
          "unreachable address");
    if (observed)
        memcpy(observed, log.asked, HISTORY);
    if (!output)
        return;
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    address(first);
    address(second);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(log.replay);
    emit(log.reported);
    emit(log.paid);
}

int main(int argc, char **argv) {
    check(argc == 2 && (!strcmp(argv[1], "singles") || !strcmp(argv[1], "pairs")), "mode");
    int singles = !strcmp(argv[1], "singles");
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
    experiment(-1, -1, clean, singles);
    unsigned char follow[HISTORY];
    for (int j = 0; j < HISTORY; ++j) {
        if (!clean[j])
            continue;
        experiment(j, -1, follow, singles);
        if (singles) {
            experiment(j, j, NULL, 1);
        } else {
            for (int k = j + 1; k < HISTORY; ++k)
                if (follow[k])
                    experiment(j, k, NULL, 1);
        }
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
