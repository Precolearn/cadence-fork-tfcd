// SPDX-License-Identifier: GPL-3.0-only
#include "tfcd_decimal.h"
#include <assert.h>
#include <string.h>

int main(void){
    const uint8_t p[] = "{\"at_ns\":120,\"torso\":[0.00390625,-0.01171875,9],\"arm\":[1,2,3],\"leg\":[0,0,0]}";
    uint8_t out[28], copy[28];
    assert(tfcd_decimal_abi()==TFCD_DECIMAL_ABI);
    assert(tfcd_decimal_packet(p,sizeof(p)-1,119,1,out,sizeof(out))==120);
    assert(out[0]==120 && !out[1] && !out[8] && !out[9]);
    assert(out[10]==254 && out[11]==255 && out[26]==1 && !out[27]);
    memcpy(copy,out,sizeof(out));
    assert(tfcd_decimal_packet(p,sizeof(p),119,0,out,sizeof(out))==-1);
    assert(tfcd_decimal_packet(p,sizeof(p)-1,120,0,out,sizeof(out))==-1);
    assert(tfcd_decimal_packet(p,sizeof(p)-1,119,0,out,sizeof(out)-1)==-1);
    assert(tfcd_decimal_packet(p,sizeof(p)-1,119,2,out,sizeof(out))==-1);
    assert(tfcd_decimal_packet(NULL,3,119,0,out,sizeof(out))==-1);
    assert(memcmp(copy,out,sizeof(out))==0);
    return 0;
}
