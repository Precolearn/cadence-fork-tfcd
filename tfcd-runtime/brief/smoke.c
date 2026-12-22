/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_brief.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    tfcd_brief device;
    uint8_t frame[28] = {0}, out[TFCD_BRIEF_PACKET];
    assert(tfcd_brief_abi() == TFCD_BRIEF_ABI);
    assert(tfcd_brief_size() <= sizeof device);
    assert(tfcd_brief_init(&device, sizeof device - 1, -1, 0, 255, 255) < 0);
    assert(tfcd_brief_init(&device, sizeof device, -1, 1, 255, 255) < 0);
    assert(tfcd_brief_init(&device, sizeof device, -1, 0, 255, 255) == 0);
    for (uint64_t i = 0; i < 77; ++i) {
        uint64_t stamp = 40000000 * i;
        for (unsigned j = 0; j < 8; ++j) frame[j] = (uint8_t)(stamp >> (8 * j));
        if (i == 49) {
            memset(out, 0x7e, sizeof out);
            assert(tfcd_brief_push(&device, frame, 28, out, 25) < 0);
            assert(tfcd_brief_push(&device, frame, 27, out, sizeof out) < 0);
            frame[25] = 0x7f;
            assert(tfcd_brief_push(&device, frame, 28, out, sizeof out) < 0);
            frame[25] = 0;
            for (unsigned j = 0; j < sizeof out; ++j) assert(out[j] == 0x7e);
        }
        int result = tfcd_brief_push(&device, frame, 28, out, sizeof out);
        assert(result == (i == 24 ? 14 : i % 25 == 24 ? 6 : 0));
        if (i == 49) assert(out[0] & 16);
        if (i == 74) assert(!(out[0] & 16));
    }
    assert(tfcd_brief_push(&device, NULL, 1, out, sizeof out) < 0);
    assert(tfcd_brief_push(&device, NULL, 0, out, sizeof out) == 19);
    assert(out[0] == 255 && out[1] == 255 && out[2] == 2);
    assert(tfcd_brief_push(&device, NULL, 0, out, sizeof out) < 0);
    assert(tfcd_brief_push(&device, frame, 28, out, sizeof out) < 0);
    printf("TFCD brief state %zu bytes, ABI and boundaries OK\n", tfcd_brief_size());
    return 0;
}
