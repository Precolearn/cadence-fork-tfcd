/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_imu.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(tfcd_imu_window)==112 && _Alignof(tfcd_imu_window)==8, "window layout");
_Static_assert(sizeof(tfcd_imu_reading)==32 && _Alignof(tfcd_imu_reading)==8, "result layout");

int main(void) {
    tfcd_imu_window w;
    tfcd_imu_reading r;
    assert(tfcd_imu_abi()==TFCD_IMU_ABI);
    assert(tfcd_imu_size(0)==sizeof w && tfcd_imu_size(1)==sizeof r);
    assert(tfcd_imu_size(2)==0);
    assert(tfcd_imu_init(NULL,sizeof w,-1)==TFCD_IMU_ARGUMENT);
    assert(tfcd_imu_init(&w,sizeof w,-2)==TFCD_IMU_CLOCK);
    assert(tfcd_imu_init(&w,sizeof w-1,-1)==TFCD_IMU_ARGUMENT);
    assert(tfcd_imu_init(&w,sizeof w,-1)==0);
    uint8_t packets[TFCD_IMU_WIDTH*TFCD_IMU_RATE]={0};
    for (size_t j=0;j<25;++j) {
        uint8_t *p=packets+TFCD_IMU_WIDTH*j;
        uint64_t stamp=40000000*j;
        for (size_t i=0;i<8;++i) p[i]=(uint8_t)(stamp>>(8*i));
        p[9]=p[25]=j&1 ? 0xb2 : 0x4e;
    }
    const size_t n=TFCD_IMU_WIDTH*11;
    assert(tfcd_imu_push(&w,packets,n,&r)==0);
    assert(r.stamp==400000000 && r.mask==TFCD_IMU_PENDING && r.pending==11);
    assert(r.additions==15 && r.early==2 && r.first==1 && r.dropped==0);
    tfcd_imu_window before=w;
    tfcd_imu_reading last=r;
    assert(tfcd_imu_push(&w,packets,sizeof packets,&r)==TFCD_IMU_SIZE);
    assert(tfcd_imu_push(&w,packets,n,NULL)==TFCD_IMU_ARGUMENT);
    assert(tfcd_imu_push(&w,packets,n,&r)==TFCD_IMU_CLOCK);
    packets[sizeof packets-1]=1;
    assert(tfcd_imu_push(&w,packets+n,sizeof packets-n,&r)==TFCD_IMU_FLAGS);
    assert(!memcmp(&before,&w,sizeof w) && !memcmp(&last,&r,sizeof r));
    packets[sizeof packets-1]=0;
    assert(tfcd_imu_push(&w,packets+n,sizeof packets-n,&r)==0);
    assert(r.stamp==960000000 && r.pending==0 && r.mask==5);
    assert(r.first==1 && r.additions==14 && r.early==0 && r.dropped==0);
    puts("tfcd-imu validated C layout, chunk boundary and atomic error handling");
    return 0;
}
