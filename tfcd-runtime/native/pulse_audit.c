/* SPDX-License-Identifier: GPL-3.0-only */
/* Sanitizer harness with an independently accumulated integer reference. */
#include "tfcd_pulse.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int16_t data[960][36];
static uint32_t seed = 891489;
static int16_t sample(void) {
    seed = 1664525U * seed + 1013904223U;
    return (int16_t)((int32_t)(seed % 2561u)-1280);
}

static void exercise(int extreme) {
    uint8_t count[24];
    memset(count,40,sizeof(count));
    for (int i = 0; i < 960; i++)
        for (int j = 0; j < 36; j++)
            data[i][j] = extreme ? ((i&1)?1280:-1280) : sample();
    tfcd_pulse_bank *b = tfcd_pulse_open(&data[0][0],960,count,24);
    assert(b);
    int16_t x[36] = {0};
    tfcd_pulse_result out;
    assert(tfcd_pulse_search(b,x,-2,&out) != 0);
    assert(tfcd_pulse_search(b,x,24,&out) != 0);
    x[35] = 1281;
    assert(tfcd_pulse_search(b,x,0,&out) != 0);
    for (int t = 0; t < 900; t++) {
        for (int j = 0; j < 36; j++)
            x[j] = t%3 ? data[t][j] : sample();
        int64_t d[24],best=INT64_MAX,other=INT64_MAX;
        int label = -1;
        for (int n = 0; n < 24; n++) {
            d[n]=INT64_MAX;
            for (int k = 0; k < 40; k++) {
                int64_t v = 0;
                for (int j = 35; j >= 0; j--) {
                    int64_t a = x[j]-data[n*40+k][j];
                    v+=a*a;
                }
                if (v < d[n]) d[n]=v;
            }
            if (d[n]<best) { best=d[n]; label=n; }
        }
        for (int k=0;k<24;k++) if (k!=label && d[k]<other) other=d[k];
        int power=0;
        if (best>294912 || best==other || best*5>4*other) label=-1;
        else power=1+(best*5<=3*other);
        const int hints[3] = {-1,t/40,(t+7)%24};
        for (int j=0;j<3;j++) {
            assert(tfcd_pulse_search(b,x,hints[j],&out)==0);
            assert(out.label==label && out.strength==power);
            assert(out.examined>0 && out.examined<=960);
            assert(!out.early || (out.strength==2 && hints[j]==label));
        }
    }
    tfcd_pulse_drop(b);
    assert(!tfcd_pulse_open(&data[0][0],959,count,24));
    assert(!tfcd_pulse_open(&data[0][0],960,count,25));
    data[959][35]=-1281;
    assert(!tfcd_pulse_open(&data[0][0],960,count,24));
    count[0]=0;
    assert(!tfcd_pulse_open(&data[0][0],920,count,24));
}

int main(void) {
    double x[225]={0};
    int16_t v[36];
    assert(tfcd_pulse_encode(x,v)==0);
    for (int j=0;j<225;j++) x[j]=(j&1)?156.:-156.;
    assert(tfcd_pulse_encode(x,v)==0);
    x[224]=NAN;
    assert(tfcd_pulse_encode(x,v)!=0);
    x[224]=INFINITY;
    assert(tfcd_pulse_encode(x,v)!=0);
    assert(tfcd_pulse_encode(NULL,v)!=0);
    tfcd_pulse_drop(NULL);
    exercise(0);
    exercise(1);
    puts("pulse C self-check OK: 5400 searches against an int64 reference, 960 examples per bank");
    return 0;
}
