/* SPDX-License-Identifier: GPL-3.0-only
 * Replay a complete negative truth table on identical inputs. The bitsets
 * are an offline diagnostic and never reach the decision function. */
#include "issued_primitives.h"

extern void select_table(uint8_t);
extern uint8_t visited_entries(void);

static void begin_case(unsigned char rule) {
    select_table(rule);
    guard(&core);
}

static void end_case(void) {
    check(fputc(visited_entries(), stdout) != EOF, "entry addresses");
}

static void instant(unsigned char rule) {
    unsigned char issued[HISTORY];
    unsigned reward = 2;
    begin_case(rule);
    for (int t = 0; t < HISTORY; ++t) {
        issued[t] = (unsigned char)advance(&core, stream.x[t], reward).issued;
        reward = issued[t] == stream.y[t];
    }
    emit(issued);
    end_case();
}

static void focus(unsigned char rule) {
    Log log = {.first = -1, .reward = 2};
    int end = -1;
    begin_case(rule);
    for (int t = 0; t < HISTORY; ++t) {
        log.asked[t] = plan[t] || t <= end;
        log.sent[t] = (unsigned char)candidate(&log, stream.x[t]);
        const int j = t - 4;
        if (j < 0 || j == fault || !log.asked[j])
            continue;
        Receipt receipt = {j, log.sent[j], log.sent[j] == stream.y[j]};
        if (!receipt.success)
            end = t + 2;
        apply(&log, stream.x[j], receipt, MATCHED);
    }
    check(core.n >= 2 && (fault < 0 || log.asked[fault]), "actual address");
    for (int t = 0; t < HISTORY; ++t)
        log.held[t] = (unsigned char)recall(&branch, hold.x[t], log.context);
    emit(log.sent);
    emit(log.asked);
    emit(log.held);
    emit(log.kept);
    emit(log.replay);
    emit(log.reported);
    emit(log.paid);
    end_case();
}

int main(int argc, char **argv) {
    unsigned char rules[256];
    uint16_t count;
    check(argc == 2 && (!strcmp(argv[1], "now") || !strcmp(argv[1], "focus")), "mode");
    int later = !strcmp(argv[1], "focus");
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model &&
          tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&count, sizeof count, 1, stdin) == 1 && count > 0 && count <= 256 &&
          fread(rules, 1, count, stdin) == count, "table list");
    for (int i = 1; i < count; ++i)
        check(rules[i-1] < rules[i], "table order");
    check(fread(&model, sizeof model, 1, stdin) == 1 &&
          fread(&stream, sizeof stream, 1, stdin) == 1, "fixture");
    if (later)
        check(fread(&hold, sizeof hold, 1, stdin) == 1 &&
              fread(plan, sizeof plan, 1, stdin) == 1, "holdout");
    for (int i = 0; i < HISTORY; ++i)
        check(stream.y[i] <= 1 && (!later || (plan[i] <= 1 && (i >= 64 || plan[i]))), "labels");
    check(fgetc(stdin) == EOF && !ferror(stdin), "end");
    for (int i = 0; i < count; ++i) {
        fault = -1;
        if (later) {
            focus(rules[i]);
            fault = 8;
            focus(rules[i]);
        } else {
            instant(rules[i]);
        }
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
