/* SPDX-License-Identifier: GPL-3.0-only
 * A finite replay of the fixed cascade. A decision is recorded before its outcome is used. */
#include <stdint.h>
#include <string.h>

enum { N = 632, WARM = 36, OWNERS = 9, SIZE = 1 + OWNERS * 2 };

static int one(const uint8_t *guess, const uint8_t *owner, const uint8_t *truth,
               const uint8_t *home, const uint8_t *ref, int ref_ready, int8_t *out) {
    int loss[N], personal[OWNERS] = {0};
    int ok = 0, positive = 0, global = 0;
    int age = 0, drift = 0, reverse = 0;
    int trial[OWNERS] = {0}, ledger[OWNERS] = {0}, lead[OWNERS] = {0};
    int joined[OWNERS] = {0};
    memset(out, 0, SIZE);
    for (int t = 0; t < N; ++t) {
        int p = owner[t];
        if (t == WARM) {
            if (!ref_ready || ok < 24 || positive < 3 || positive > 33) {
                for (int j = WARM; j < N; ++j) {
                    int g = owner[j];
                    ledger[g] += (ref[j] == truth[j]) - (home[j] == truth[j]);
                    if (ledger[g] < -1)
                        return -1;
                    if (ledger[g] < 0)
                        out[1 + OWNERS + g] = -1;
                }
                return 0;
            }
            out[0] = 1;
        }
        if (t >= WARM) {
            int s = personal[p];
            if (s > -2 && s < 2)
                s = global >= 8 ? 2 : global <= -8 ? -2 : 0;
            int a = (!s || trial[p] < 0) ? home[t] : guess[t] ^ (s > 0);
            int b = ledger[p] < 0 ? home[t] : joined[p] ? a : ref[t];
            int baseline = (home[t] == truth[t]), r = (ref[t] == truth[t]);
            int right = (b == truth[t]);
            trial[p] += (a == truth[t]) - baseline;
            ledger[p] += right - baseline;
            if (trial[p] < -1 || ledger[p] < -1)
                return -1;
            out[1 + p] += (int8_t)(right - r);
            if (ledger[p] < 0)
                out[1 + OWNERS + p] = -1;
            lead[p] += r - (a == truth[t]);
            if (lead[p] < 0)
                joined[p] = 1;
        } else {
            ok += guess[t] == truth[t];
            positive += guess[t];
        }
        loss[t] = guess[t] != truth[t] ? 1 : -1;
        global += loss[t];
        if (t >= 24)
            global -= loss[t - 24];
        personal[p] += loss[t];
        if (t - age >= 64)
            personal[owner[t - 64]] -= loss[t - 64];
        if (t >= WARM && t < N - 1) {
            drift += reverse ? -loss[t] : loss[t];
            if (drift < 0)
                drift = 0;
            if (drift == 8) {
                drift = 0;
                reverse = !reverse;
                age = t + 1;
                memset(personal, 0, sizeof personal);
            }
        }
    }
    return 0;
}

int label_orbit(int n, const uint8_t *guess, const uint8_t *owner, const uint8_t *truth,
                const uint8_t *home, const uint8_t *ref, int ref_ready, int8_t *out) {
    if (n < 1 || n > 5832 || (ref_ready != 0 && ref_ready != 1))
        return -1;
    int count[OWNERS] = {0};
    for (int t = 0; t < N; ++t) {
        if (owner[t] >= OWNERS || truth[t] > 1 || home[t] > 1 || ref[t] > 1)
            return -2;
        if (t >= WARM && ++count[owner[t]] > 127)
            return -3;
    }
    for (int i = 0; i < n; ++i) {
        if (one(guess + N * i, owner, truth, home, ref, ref_ready, out + SIZE * i))
            return -4;
    }
    return 0;
}
