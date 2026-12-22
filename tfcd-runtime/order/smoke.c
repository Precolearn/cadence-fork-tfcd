/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_order.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

int main(void) {
    static const uint8_t good[] =
        "{\"leg\":[5,0,-2],\"arm\":[0.01171875,0,0],"
        "\"at_ns\":9223372036854775807,\"torso\":[1,-1,0.00390625]}";
    static const uint8_t bad[] =
        "{\"leg\":[5,0,-2],\"arm\":[1,0,0],\"at_ns\":0,\"torso\":[1,2,3,4]}";
    uint8_t out[28], prev[28];
    assert(tfcd_order_abi() == TFCD_ORDER_ABI);
    assert(tfcd_order_packet(good,sizeof good-1,-1,1,out,sizeof out) == INT64_MAX);
    static const uint8_t expected[] = {
        255,255,255,255,255,255,255,127,128,0,128,255,0,0,
        2,0,0,0,0,0,128,2,0,0,0,255,1,0
    };
    assert(!memcmp(out,expected,sizeof out));
    memcpy(prev,out,sizeof out);
    assert(tfcd_order_packet(good,sizeof good-1,INT64_MAX,0,out,sizeof out) == -1);
    assert(tfcd_order_packet(bad,sizeof bad-1,-1,0,out,sizeof out) == -1);
    assert(tfcd_order_packet(NULL,0,-1,0,out,sizeof out) == -1);
    assert(tfcd_order_packet(good,sizeof good-1,-1,1,out,27) == -1);
    assert(!memcmp(out,prev,sizeof out));
    return 0;
}
