/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_edge.h"
#include <assert.h>
#include <string.h>
#include <stdio.h>

static void put(uint8_t *r, uint64_t t, int a) {
    memset(r,0,28);
    for (int i=0;i<8;i++) r[i]=(uint8_t)(t>>(i*8));
    r[8]=(uint8_t)a;
    r[9]=(uint8_t)((uint16_t)a>>8);
}

int main(void) {
    _Static_assert(sizeof(tfcd_edge)==384,"edge RAM");
    tfcd_edge a;
    uint8_t frame[28]={0}, out[196]={0};
    assert(tfcd_edge_abi()==TFCD_EDGE_ABI && tfcd_edge_size()<=384);
    assert(tfcd_edge_init(&a,384,-1,1,255,255)<0);
    assert(tfcd_edge_init(&a,384,-1,0,255,255)==0);
    assert(tfcd_edge_push(&a,NULL,28,out,196)<0);
    assert(tfcd_edge_push(&a,frame,27,out,196)<0);
    assert(tfcd_edge_push(&a,frame,28,out,195)<0);
    for (int i=0;i<350;i++){
        uint64_t stamp=(uint64_t)i*40000000;
        put(frame,stamp,20000);
        uint8_t prior[196];
        memcpy(prior,out,sizeof out);
        assert(tfcd_edge_push(&a,frame,28,out,196)<0);
        assert(!memcmp(out,prior,sizeof out));
        put(frame,stamp,i%2?512:-512);
        int n=tfcd_edge_push(&a,frame,28,out,196);
        if(i==24) assert(n==53 && out[0]==1 && out[1]==1 && out[48]==17);
        else if(i==49) assert(n==53 && out[0]==2 && out[1]==1 && out[48]==33);
        else if(i==349) assert(n==196 && out[0]==3 && out[1]==12 && out[48]==1);
        else assert(n==0 && !memcmp(out,prior,sizeof out));
    }
    assert(tfcd_edge_push(&a,NULL,0,out,196)==40);
    assert(out[0]==4 && out[1]==0 && out[2]==0 && out[3]==12);
    assert(tfcd_edge_push(&a,NULL,0,out,196)<0);
    assert(tfcd_edge_push(&a,frame,28,out,196)<0);
    printf("tfcd-edge state %zu, caller space %zu, packet %zu\n",tfcd_edge_size(),sizeof a,sizeof out);
    return 0;
}
