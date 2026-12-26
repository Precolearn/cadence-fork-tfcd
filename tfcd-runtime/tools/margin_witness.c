/* SPDX-License-Identifier: GPL-3.0-only
 * Immediate-receipt witness generator. Research builds only, one call at a time. */
#include "trace.h"
#include <stdlib.h>

extern int tfcd_witness_set(double m, double f);
extern int tfcd_witness_read(const void *actor, unsigned ok, double *dst);

int witness_steps(const TfcdModel *model, const Samples *s, double m, double f,
                  unsigned char *action, double *values) {
    void *arena[3] = {NULL, NULL, NULL};
    int result = -1;
    if (!model || !s || !action || !values || tfcd_abi() != TFCD_ABI ||
        tfcd_size(3) != sizeof(*model) || tfcd_size(4) != sizeof(TfcdDecision) ||
        tfcd_size(5) != sizeof(TfcdUpdate) || tfcd_witness_set(m, f))
        return -2;
    for (unsigned j = 0; j < 3; ++j) {
        size_t size = tfcd_size(j);
        if (!size || size > (1u << 22))
            goto leave;
        arena[j] = aligned_alloc(64, (size + 63) / 64 * 64);
        if (!arena[j])
            goto leave;
    }
    uint64_t record[3];
    if (tfcd_initialize(arena[0], arena[1], arena[2]) ||
        tfcd_filter(arena[2], 1, record) || record[0] != 1)
        goto leave;
    unsigned reward = 2;
    for (unsigned t = 0; t < HISTORY; t++) {
        uint64_t when = UINT64_C(3999995) * t + 1;
        TfcdDecision d;
        TfcdUpdate u;
        if (s->y[t] > 1 ||
            tfcd_begin(arena[0], arena[1], model, s->x[t], t, UINT64_C(1) << 63,
                       when, when, reward, 8000000, 1, &d) ||
            tfcd_seal(arena[1], when + 10, 8000000, 1, &d) ||
            d.issued >= 2 || d.safe != (t < 2 ? TFCD_LOCAL : TFCD_NORMAL) ||
            d.issued != (t < 2 ? d.local : d.proposed) || d.context >= 2 ||
            tfcd_microstep(arena[0], arena[2], model, 1, UINT64_C(1) << 63, 0, &u) !=
                (int)(t != 0) ||
            (t && (u.source != t - 1 || tfcd_submit(arena[0], arena[2], 1))))
            goto leave;
        action[t] = (unsigned char)d.issued;
        reward = d.issued == s->y[t];
        if (tfcd_witness_read(arena[1], reward, values + 3 * t))
            goto leave;
    }
    result = 0;
leave:
    for (unsigned j = 0; j < 3; ++j)
        free(arena[j]);
    return result;
}
