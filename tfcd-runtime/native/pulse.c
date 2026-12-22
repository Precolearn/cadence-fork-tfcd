/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_pulse.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH = 36, BOUND = 1280, WORDS = 24, PER_WORD = 40, CAP = WORDS * PER_WORD };
enum { THRESHOLD = WIDTH * 128 * 128 / 2 };
_Static_assert(6LL * WIDTH * (2 * BOUND) * (2 * BOUND) < INT32_MAX, "distance overflow");

struct tfcd_pulse_bank {
    int terms;
    int offsets[WORDS + 1];
    int32_t separation[CAP];
    int16_t data[CAP][WIDTH];
};

static int16_t pack(double x) {
    const double clipped = fmax(-10., fmin(x, 10.));
    return (int16_t)floor(128. * clipped + .5);
}

int tfcd_pulse_encode(const double input[225], int16_t code[36]) {
    if (!input || !code) return -1;
    for (int i = 0; i < 225; i++)
        if (!(fabs(input[i]) <= 156.)) return -1;
    for (int site = 0; site < 3; site++) {
        double rows[25][4], mean[4] = {0};
        for (int t = 0; t < 25; t++) {
            double ss = 0.;
            for (int j = 0; j < 3; j++) {
                const double value = input[9*t + 3*site + j] / 9.80665;
                rows[t][j] = value;
                ss += value * value;
                mean[j] += value;
            }
            rows[t][3] = sqrt(ss);
            mean[3] += rows[t][3];
        }
        for (int j = 0; j < 4; j++) {
            mean[j] /= 25.;
            const double slope = (rows[24][j] - rows[0][j]) / 24.;
            double variance = 0., diff = 0.;
            for (int t = 0; t < 25; t++) {
                const double delta = rows[t][j] - mean[j];
                variance += delta*delta;
                if (t) {
                    const double d = (rows[t][j] - rows[t-1][j]) - slope;
                    diff += d*d;
                }
            }
            const int slot = 12*site + j;
            code[slot] = pack(6.*mean[j]);
            code[slot+4] = pack(log(.001 + sqrt(variance/25.)));
            code[slot+8] = pack(.7*log(.001 + sqrt(diff/24.)));
        }
    }
    return 0;
}

static int valid(const int16_t *x) {
    for (int j = 0; j < WIDTH; j++)
        if (x[j] < -BOUND || x[j] > BOUND) return 0;
    return 1;
}

static int32_t distance2(const int16_t *x, const int16_t *y) {
    int32_t sum = 0;
    for (int j = 0; j < WIDTH; j++) {
        const int32_t d = (int32_t)x[j] - (int32_t)y[j];
        sum += d*d;
    }
    return sum;
}

tfcd_pulse_bank *tfcd_pulse_open(const int16_t *codes, size_t examples,
                                 const uint8_t *counts, size_t classes) {
    if (!codes || !counts || !classes || classes > WORDS || !examples || examples > CAP)
        return NULL;
    int count = 0;
    for (size_t i = 0; i < classes; i++) {
        if (!counts[i] || counts[i] > PER_WORD) return NULL;
        count += counts[i];
    }
    if ((size_t)count != examples) return NULL;
    for (int i = 0; i < count; i++)
        if (!valid(codes + i*WIDTH)) return NULL;
    tfcd_pulse_bank *b = calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->terms = (int)classes;
    memcpy(b->data, codes, examples*sizeof(b->data[0]));
    for (int i = 0; i < count; i++) b->separation[i] = INT32_MAX;
    for (int g = 0; g < b->terms; g++) {
        const int first = b->offsets[g];
        b->offsets[g+1] = first + counts[g];
        for (int i = first; i < b->offsets[g+1]; i++) {
            for (int j = 0; j < first; j++) {
                const int32_t d = distance2(b->data[i],b->data[j]);
                if (d < b->separation[i]) b->separation[i] = d;
                if (d < b->separation[j]) b->separation[j] = d;
            }
        }
    }
    return b;
}

void tfcd_pulse_drop(tfcd_pulse_bank *bank) { free(bank); }

int tfcd_pulse_search(const tfcd_pulse_bank *b, const int16_t query[36],
                      int hint, tfcd_pulse_result *out) {
    if (!b || !query || !out || hint < -1 || hint >= b->terms || !valid(query)) return -1;
    *out = (tfcd_pulse_result){-1, 0, 0, 0};
    int32_t best = INT32_MAX, next = INT32_MAX;
    int winner = -1;
    for (int pos = 0; pos < b->terms; pos++) {
        int word = pos;
        if (hint >= 0) word = !pos ? hint : (pos <= hint ? pos - 1 : pos);
        int32_t nearest = INT32_MAX;
        for (int i = b->offsets[word]; i < b->offsets[word+1]; i++) {
            const int32_t d = distance2(query, b->data[i]);
            out->examined++;
            if (word == hint && d <= THRESHOLD && 6*d < b->separation[i]) {
                out->label = word;
                out->strength = 2;
                out->early = 1;
                return 0;
            }
            if (d < nearest) nearest = d;
        }
        if (nearest < best) {
            next = best;
            best = nearest;
            winner = word;
        } else if (nearest < next) next = nearest;
    }
    /* The second distance is infinite when only one name exists. */
    if (best <= THRESHOLD && best < next && 5*best <= 4LL*next) {
        out->label = winner;
        out->strength = 1 + (5*best <= 3LL*next);
    }
    return 0;
}
