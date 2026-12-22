/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_delta.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { CLASSES = 24, RETAIN = 40, WIDTH = 36, PORTION = 5 };
static int16_t dictionary[CLASSES][RETAIN*WIDTH], flat[CLASSES*RETAIN*WIDTH];
static uint8_t counts[CLASSES];
static uint32_t state = 175393U;
static unsigned draw(void) {
    state ^= state<<13;
    state ^= state>>17;
    state ^= state<<5;
    return state;
}
static int load(int n) {
    int count = 0;
    for (int i = 0; i < n; i++) {
        memcpy(flat + count*WIDTH, dictionary[i], (size_t)counts[i]*WIDTH*sizeof(int16_t));
        count += counts[i];
    }
    return count;
}
static void insert(int g, int kind) {
    if (counts[g] == RETAIN) {
        memmove(dictionary[g], dictionary[g]+PORTION*WIDTH,
                (RETAIN-PORTION)*WIDTH*sizeof(int16_t));
        counts[g] -= PORTION;
    }
    for (int i = 0; i < PORTION*WIDTH; i++) {
        int v = 0;
        if (kind == 1) v = (int)(draw()%2561)-1280;
        if (kind == 2) v = draw()%2 ? 1280 : -1280;
        if (kind == 3) v = (int)(draw()%3)-1;
        dictionary[g][counts[g]*WIDTH+i] = (int16_t)v;
    }
    counts[g] += PORTION;
}

int main(void) {
    unsigned queries = 0, tables = 0, evictions = 0;
    uint64_t scanned = 0, required = 0;
    uint32_t size = 0;
    assert(!tfcd_delta_stage(NULL, 1, flat, 1, counts, 0));
    assert(!tfcd_delta_stage(NULL, -1, NULL, 5, counts, 1));
    assert(!tfcd_delta_stage(NULL, -1, flat, 5, counts, 25));
    assert(!tfcd_delta_stage(NULL, -1, flat, 961, counts, 24));
    assert(!tfcd_delta_searchable(NULL));
    assert(tfcd_delta_check(NULL) != 0);
    for (int kind=0; kind<4; kind++) {
        memset(counts, 0, sizeof counts);
        tfcd_delta *bank = NULL;
        int groups = 0;
        for (int i = 0; i < 320; i++) {
            int k = i < 192 ? i%CLASSES : (int)(draw()%CLASSES);
            if (counts[k] == RETAIN) evictions++;
            if (k == groups) groups++;
            insert(k, kind);
            int n = load(groups);
            tfcd_delta *next = tfcd_delta_stage(bank, bank?k:-1, flat, n, counts, groups);
            assert(next);
            tfcd_delta_drop(bank);
            bank = next;
            assert(tfcd_delta_check(bank) == 0);
            uint32_t pairs, dirty;
            assert(tfcd_delta_stats(bank, &pairs, &dirty, &size) == 0);
            int naive = n*n;
            for (int j = 0; j < groups; j++) naive -= counts[j]*counts[j];
            assert(pairs<=(unsigned)naive/2 && dirty>=5 && dirty<=(unsigned)n);
            required += (unsigned)naive/2;
            scanned += pairs;
            tables++;
            tfcd_pulse_bank *ref = tfcd_pulse_open(flat, n, counts, groups);
            assert(ref);
            for (int j = 0; j < 8; j++) {
                int16_t x[WIDTH];
                int chosen = (int)(draw()%(unsigned)n);
                for (int f=0; f<WIDTH; f++)
                    x[f]=j%2?flat[chosen*WIDTH+f]:(int16_t)((int)(draw()%2561)-1280);
                int hint = j == 0 ? -1 : (int)(draw()%(unsigned)groups);
                tfcd_pulse_result a,b;
                assert(!tfcd_pulse_search(ref, x, hint, &a));
                assert(!tfcd_pulse_search(tfcd_delta_searchable(bank), x, hint, &b));
                assert(a.label == b.label && a.strength == b.strength &&
                       a.examined == b.examined && a.early == b.early);
                queries++;
            }
            tfcd_pulse_drop(ref);
            assert(!tfcd_delta_stage(bank, groups+1, flat, n, counts, groups));
            if (n == CLASSES*RETAIN) {
                int other = k == 0 ? RETAIN*WIDTH : 0;
                int16_t original = flat[other];
                flat[other] = original == 0 ? 1 : 0;
                assert(!tfcd_delta_stage(bank, k, flat, n, counts, groups));
                flat[other] = original;
            }
        }
        tfcd_delta_drop(bank);
    }
    assert(scanned < required && tables==1280 && evictions==512 && queries==10240);
    printf("delta C %u tables %u evictions %u searches %llu/%llu distances %u bytes\n",
           tables, evictions, queries, (unsigned long long)scanned, (unsigned long long)required, size);
    return 0;
}
