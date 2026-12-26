/* SPDX-License-Identifier: GPL-3.0-only
 * Adjacent runs extend a prefix by one receipt, then recompute the suffix. */
#include "issued_primitives.h"

enum { RULES = 5, CENTER = 3, WRITES = HISTORY - 1 };
extern void switch_arm(uint32_t);
extern uint32_t last_entry(void);
static uint16_t entries[RULES][WRITES];

static void path(unsigned before, unsigned after, int prefix) {
    unsigned char sent[HISTORY];
    unsigned reward = 2;
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        switch_arm(t <= prefix ? before : after);
        sent[t] = (unsigned char)advance(&core, stream.x[t], reward).issued;
        if (t) {
            unsigned cell = last_entry();
            check(cell < 512 && ((cell >> 3) & 1) == reward, "receipt");
            if (before == after)
                entries[before][t-1] = (uint16_t)cell;
            else if (t <= prefix)
                check(entries[before][t-1] == cell, "prefix");
        }
        reward = sent[t] == stream.y[t];
    }
    emit(sent);
}

static void pair(unsigned before, unsigned after) {
    int count = 0;
    unsigned char different[WRITES];
    for (int j = 0; j < WRITES; ++j) {
        unsigned mask = entries[before][j] >> 4;
        different[j] = (unsigned char)(((mask >> before) ^ (mask >> after)) & 1);
        if (!different[j])
            ++count;
    }
    int rank = 0;
    for (int j = 0; j < WRITES; ++j) {
        if (different[j] || !rank || rank == count/2 || rank == count-1) {
            uint16_t prefix = (uint16_t)(j+1);
            check(fwrite(&prefix, sizeof prefix, 1, stdout) == 1, "index");
            path(before, after, j+1);
        }
        rank += !different[j];
    }
}

int main(void) {
    (void)apply;
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model &&
          tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof model, 1, stdin) == 1 &&
          fread(&stream, sizeof stream, 1, stdin) == 1 &&
          fgetc(stdin) == EOF && !ferror(stdin), "data");
    for (int t = 0; t < HISTORY; ++t)
        check(stream.y[t] <= 1, "binary");
    for (unsigned i = 0; i < RULES; ++i) {
        path(i, i, WRITES);
        check(fwrite(entries[i], sizeof entries[i], 1, stdout) == 1, "cells");
    }
    for (unsigned j = 0; j < RULES; ++j) {
        if (j != CENTER) {
            pair(CENTER, j);
            pair(j, CENTER);
        }
    }
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
