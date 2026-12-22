/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_delta.h"
/* Build this extension as its own translation unit. The original library and
   its measured source remain fixed. Reuse the private bank definition, integer
   distance, and identical search implementation without copying their logic. */
#include "pulse.c"

enum { LESSON = 5 };
struct tfcd_delta {
    tfcd_pulse_bank bank;
    int16_t nearest[CAP];
    uint32_t distances;
    uint32_t dirty;
};
_Static_assert(CAP < INT16_MAX, "witness index");

static void offer(tfcd_delta *d, int i, int j, int32_t v) {
    const int32_t prior = d->bank.separation[i];
    if (v < prior || (v == prior && j < d->nearest[i])) {
        d->nearest[i] = (int16_t)j;
        d->bank.separation[i] = v;
    }
}

static int retain(const tfcd_delta *old, int changed, tfcd_delta *d, uint8_t *dirty) {
    int map[CAP];
    const tfcd_pulse_bank *from = &old->bank;
    tfcd_pulse_bank *to = &d->bank;
    if (changed < 0 || changed > from->terms ||
        to->terms != from->terms + (changed == from->terms)) return -1;
    /* Compute the permutation of retained vectors, checking every copied byte. */
    for (int word = 0; word < to->terms; word++) {
        int a = from->offsets[word], b = to->offsets[word];
        int n = word == from->terms ? 0 : from->offsets[word+1] - a;
        int append = word == changed ? LESSON : 0;
        int skip = n + append > PER_WORD ? LESSON : 0;
        if (to->offsets[word+1] - b != n - skip + append) return -1;
        for (int j = 0; j < skip; j++) map[a+j] = -1;
        for (int j = skip; j < n; j++) {
            int k = b + j - skip;
            if (memcmp(from->data[a+j], to->data[k], sizeof(to->data[k]))) return -1;
            map[a+j] = k;
        }
    }
    for (int i = 0; i < from->offsets[from->terms]; i++) {
        if (map[i] < 0) continue;
        int j = old->nearest[i];
        if (j >= 0 && map[j] < 0) continue;
        /* If no foreign class previously existed the inherited distance is
           INT32_MAX. Every newly inserted row will still be tested below. */
        int k = map[i];
        dirty[k] = 0;
        to->separation[k] = from->separation[i];
        d->nearest[k] = j < 0 ? -1 : (int16_t)map[j];
    }
    return 0;
}

tfcd_delta *tfcd_delta_stage(const tfcd_delta *old, int changed, const int16_t *codes,
                             size_t examples, const uint8_t *counts, size_t classes) {
    if (!codes || !counts || !classes || classes > WORDS || !examples || examples > CAP ||
        (!old && changed != -1)) return NULL;
    int total = 0;
    for (size_t g = 0; g < classes; g++) {
        if (!counts[g] || counts[g] > PER_WORD || counts[g] % LESSON) return NULL;
        total += counts[g];
    }
    if ((size_t)total != examples) return NULL;
    for (int i = 0; i < total; i++)
        if (!valid(codes + WIDTH*i)) return NULL;
    tfcd_delta *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    tfcd_pulse_bank *b = &d->bank;
    b->terms = (int)classes;
    memcpy(b->data, codes, examples*sizeof(b->data[0]));
    uint8_t dirty[CAP];
    for (int i = 0; i < total; i++) {
        dirty[i] = 1;
        d->nearest[i] = -1;
        b->separation[i] = INT32_MAX;
    }
    for (int g = 0; g < b->terms; g++)
        b->offsets[g+1] = b->offsets[g] + counts[g];
    if (old && retain(old, changed, d, dirty)) {
        free(d);
        return NULL;
    }
    for (int g = 0; g < b->terms; g++) {
        for (int i = b->offsets[g]; i < b->offsets[g+1]; i++) {
            if (!dirty[i]) continue;
            d->dirty++;
            for (int h = 0; h < b->terms; h++) {
                if (h == g) continue;
                for (int j = b->offsets[h]; j < b->offsets[h+1]; j++) {
                    /* A dirty-dirty pair is visited by the larger index only. */
                    if (dirty[j] && j > i) continue;
                    int32_t v = distance2(b->data[i], b->data[j]);
                    offer(d, i, j, v);
                    offer(d, j, i, v);
                    d->distances++;
                }
            }
        }
    }
    return d;
}

const tfcd_pulse_bank *tfcd_delta_searchable(const tfcd_delta *d) {
    return d ? &d->bank : NULL;
}
void tfcd_delta_drop(tfcd_delta *d) { free(d); }

int tfcd_delta_stats(const tfcd_delta *d, uint32_t *pairs, uint32_t *dirty, uint32_t *bytes) {
    if (!d || !pairs || !dirty || !bytes) return -1;
    *pairs = d->distances;
    *dirty = d->dirty;
    *bytes = sizeof(*d);
    return 0;
}

int tfcd_delta_check(const tfcd_delta *d) {
    if (!d) return -1;
    const tfcd_pulse_bank *b = &d->bank;
    const int n = b->offsets[b->terms];
    uint8_t counts[WORDS];
    for (int g = 0; g < b->terms; g++)
        counts[g] = (uint8_t)(b->offsets[g+1]-b->offsets[g]);
    int16_t flat[CAP*WIDTH];
    memcpy(flat, b->data, (size_t)n*sizeof(b->data[0]));
    tfcd_pulse_bank *reference = tfcd_pulse_open(flat, n, counts, b->terms);
    if (!reference) return -1;
    int ok = 1;
    for (int g = 0; g < b->terms; g++) {
        for (int i = b->offsets[g]; i < b->offsets[g+1]; i++) {
            int j = d->nearest[i];
            if (b->separation[i] != reference->separation[i]) ok = 0;
            if (b->terms == 1) {
                if (j != -1) ok = 0;
            } else if (j < 0 || j >= n || (j >= b->offsets[g] && j < b->offsets[g+1]) ||
                       distance2(b->data[i], b->data[j]) != b->separation[i]) ok = 0;
        }
    }
    tfcd_pulse_drop(reference);
    return ok ? 0 : -1;
}
