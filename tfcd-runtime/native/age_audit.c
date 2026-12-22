/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_age.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static size_t boundaries(void) {
    size_t n = 0;
    const uint64_t offsets[] = {0, 1, TFCD_AGE_LIMIT_NS - 1, TFCD_AGE_LIMIT_NS, TFCD_AGE_LIMIT_NS + 1};
    for (uint64_t safe = 0; safe < 3; safe++)
        for (uint64_t version = 0; version < 2; version++)
            for (uint64_t known = 0; known < 2; known++)
                for (uint64_t bit = 0; bit < 2; bit++)
                    for (uint64_t top = 0; top < 2; top++)
                        for (size_t i = 0; i < 5; i++)
                            for (uint64_t extra = 0; extra <= 2; extra++) {
                                uint64_t s = top ? UINT64_MAX - 2 - TFCD_AGE_LIMIT_NS - 1 : 1;
                                uint64_t stamp = s + offsets[i];
                                TfcdDecision d = {.local = bit,
                                                  .safe = safe,
                                                  .serial = version,
                                                  .observed_ns = s,
                                                  .stamp = stamp};
                                TfcdShadow out = {.blind = -.25,
                                                  .residual = .125,
                                                  .corrected = 1 - bit,
                                                  .fixed = 1 - bit,
                                                  .live = known};
                                tfcd_age_finish(&d, stamp + extra, &out);
                                int accept =
                                    !safe && version && known && offsets[i] + extra <= TFCD_AGE_LIMIT_NS;
                                assert(out.live == (uint64_t)accept);
                                assert(out.corrected == (accept ? 1 - bit : bit) &&
                                       out.fixed == out.corrected);
                                assert(out.blind == (accept ? -.25 : 0.) &&
                                       out.residual == (accept ? .125 : 0.));
                                n++;
                            }
    return n;
}

int main(void) {
    size_t n = boundaries();
    TfcdDecision d = {.serial = 1, .observed_ns = 100, .local = 1, .stamp = 101, .margin = -.75};
    TfcdAge s = {0};
    TfcdShadow o = {0};
    const double x[4] = {1., 0., 0., 0.}, bad[4] = {NAN, 0., 0., 0.};
    assert(tfcd_age_observe(&s, bad, NULL, 2, &d, 101, &o) < 0);
    assert(tfcd_age_observe(&s, x, NULL, 0, &d, 101, &o) < 0);
    assert(tfcd_age_observe(&s, x, NULL, 2, &d, 101, &o) == 0 && o.live && !o.corrected);
    TfcdDecision copy = d;
    for (size_t i = 0; i < 4096; i++) {
        TfcdDecision p = {.issued = 0, .margin = -1., .stamp = 99};
        uint64_t age = i % 2 ? TFCD_AGE_LIMIT_NS : 1;
        assert(tfcd_age_observe(&s, x, &p, 0, &d, 100 + age, &o) == 0);
        assert(o.blind == 1. && o.fixed == 1 && o.live);
        assert(o.residual == (i % 2 ? 1. : 2. / TFCD_AGE_LIMIT_NS) && o.corrected == i % 2);
        assert(s.next == (i + 1) % 4 && s.count == (i < 4 ? i + 1 : 4));
        assert(!memcmp(&d, &copy, sizeof d));
    }
    tfcd_age_finish(&d, 100, &o);
    assert(!o.live && o.corrected == 1 && o.residual == 0.);
    d.observed_ns = 110;
    o.live = 1;
    tfcd_age_finish(&d, 111, &o);
    assert(!o.live);
    assert(tfcd_age_observe(&s, x, &d, 2, &d, 112, &o) < 0);
    assert(tfcd_age_observe(&s, x, NULL, 2, &d, 112, &o) < 0);
    s.next = 4;
    assert(tfcd_age_observe(&s, x, &d, 1, &d, 112, &o) < 0);
    printf("age guard %zu boundary checks, 4096 ring writes\n", n);
    return 0;
}
