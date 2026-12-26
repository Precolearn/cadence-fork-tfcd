/* SPDX-License-Identifier: GPL-3.0-only
 * Every new cut restarts the same actor, schedule and external time. */
#include "table_paths.h"
#include <math.h>

extern void set_split(uint8_t, double);
extern double split_value(unsigned);
extern uint32_t split_count(unsigned);

static void sweep(int mode, unsigned char rule, unsigned char axis) {
    double lo = -32.;
    while (lo < 32.) {
        const unsigned char spec[2] = {rule, axis};
        check(fwrite(spec, sizeof spec, 1, stdout) == 1, "spec");
        set_split(axis, lo);
        if (mode)
            focus(rule);
        else
            instant(rule);
        double ends[2] = {split_value(0), split_value(1)};
        uint32_t counts[2] = {split_count(0), split_count(1)};
        check(isfinite(ends[1]) && ends[0] == lo && lo < ends[1] && ends[1] <= 32. &&
              counts[1] <= counts[0] && (axis != 6 || ends[1] == 32.), "interval");
        check(fwrite(ends, sizeof ends, 1, stdout) == 1 &&
              fwrite(counts, sizeof counts, 1, stdout) == 1, "bounds");
        lo = ends[1];
    }
}

int main(int argc, char **argv) {
    check(argc == 2 && (!strcmp(argv[1],"now") || !strcmp(argv[1],"clean") ||
                         !strcmp(argv[1],"fault")), "mode");
    int later = strcmp(argv[1],"now") != 0;
    fault = !strcmp(argv[1],"fault") ? 8 : -1;
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model &&
          tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    check(fread(&model, sizeof model, 1, stdin) == 1 &&
          fread(&stream, sizeof stream, 1, stdin) == 1, "fixture");
    if (later)
        check(fread(&hold, sizeof hold, 1, stdin) == 1 &&
              fread(plan, sizeof plan, 1, stdin) == 1, "holdout");
    for (int i = 0; i < HISTORY; ++i)
        check(stream.y[i] <= 1 && (!later || (plan[i] <= 1 && (i >= 64 || plan[i]))), "labels");
    check(fgetc(stdin) == EOF && !ferror(stdin), "end");
    for (int rule = 254; rule >= 250; rule -= 4)
        for (int k = 6; k >= 0; --k)
            sweep(later, (unsigned char)rule, (unsigned char)k);
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
