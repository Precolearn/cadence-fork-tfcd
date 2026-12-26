/* SPDX-License-Identifier: GPL-3.0-only
 * Visit only intersections with ranges still live before this paired batch. */
#include "table_paths.h"
#include <math.h>

extern void set_split(uint8_t, double);
extern double split_value(unsigned);
extern uint32_t split_count(unsigned);

static void cover(const unsigned char spec[2], double lo, double hi) {
    check((spec[0] == 250 || spec[0] == 254) &&
          (spec[1] == 1 || spec[1] == 2 || spec[1] == 5) &&
          -32. <= lo && lo < hi && hi <= 32., "region");
    while (lo < hi) {
        check(fwrite(spec, 2, 1, stdout) == 1, "spec");
        set_split(spec[1], lo);
        instant(spec[0]);
        double ends[2] = {split_value(0), split_value(1)};
        uint32_t counts[2] = {split_count(0), split_count(1)};
        check(-32. <= ends[0] && ends[0] <= lo && lo < ends[1] &&
              ends[1] <= 32. && counts[1] <= counts[0], "coverage");
        check(fwrite(ends, sizeof ends, 1, stdout) == 1 &&
              fwrite(counts, sizeof counts, 1, stdout) == 1, "path");
        lo = ends[1];
    }
}

int main(void) {
    (void)focus;
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model &&
          tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    uint32_t n;
    check(fread(&model, sizeof model, 1, stdin) == 1 &&
          fread(&stream, sizeof stream, 1, stdin) == 1 &&
          fread(&n, sizeof n, 1, stdin) == 1 && n > 0, "data");
    for (int t = 0; t < HISTORY; ++t)
        check(stream.y[t] <= 1, "feedback");
    for (uint32_t i = 0; i < n; ++i) {
        unsigned char spec[2];
        double bounds[2];
        check(fread(spec, 2, 1, stdin) == 1 &&
              fread(bounds, sizeof bounds, 1, stdin) == 1, "range");
        cover(spec, bounds[0], bounds[1]);
    }
    check(fgetc(stdin) == EOF && !ferror(stdin), "trailing data");
    release(&branch);
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
