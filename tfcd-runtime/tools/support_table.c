/* SPDX-License-Identifier: GPL-3.0-only
 * Evaluate the cross product of two four-bit decision tables on a sealed
 * shadow tape. Only the offered actions at the current index are visible. */
#include <stdint.h>
#include <stdio.h>

enum { BYTES = 85, N = 680, TABLES = 256 };
static int bit(const unsigned char row[BYTES], int t) {
    return (row[t / 8] >> (t % 8)) & 1;
}
int main(void) {
    unsigned char x[5][BYTES];
    size_t size;
    while ((size = fread(x, 1, sizeof x, stdin)) == sizeof x) {
        int balance = 0, use = 0;
        int16_t result[TABLES][2] = {{0}};
        for (int t = 60; t < N; ++t) {
            int a = bit(x[0], t);
            if (a == bit(x[1], t))
                continue;
            int tag = 2 * (a == bit(x[3], t)) + (a == bit(x[2], t));
            int change[TABLES] = {0};
            if (use) {
                for (int i = 0; i < TABLES; ++i) {
                    int score = result[i][0];
                    change[i] = score >= 0 && ((i >> (tag + 4 * (score == 0))) & 1);
                }
            }
            int gain = a == bit(x[4], t) ? 1 : -1;
            if (use) {
                for (int i = 0; i < TABLES; ++i) {
                    result[i][0] += change[i] * gain;
                    result[i][1] += change[i];
                }
            }
            balance += use ? -gain : gain;
            if (balance < 0)
                balance = 0;
            if (balance >= 2) {
                balance = 0;
                use = !use;
            }
        }
        if (fwrite(result, 1, sizeof result, stdout) != sizeof result)
            return 2;
    }
    return size || ferror(stdin) || fflush(stdout) ? 1 : 0;
}
