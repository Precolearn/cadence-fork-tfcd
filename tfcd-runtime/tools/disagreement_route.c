/* SPDX-License-Identifier: GPL-3.0-only
 * Record the independent proposals. The choice never enters either shadow. */
#include "issued_primitives.h"
#include <float.h>

static void neighbors(int t, unsigned char *a, unsigned char *b) {
    double d[5] = {DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX};
    unsigned char v[5] = {0};
    for (int k = 1; k <= 96 && k <= t; ++k) {
        int u = t - k;
        double dist = 0.;
        for (int j = 0; j < 4; ++j) {
            double dx = stream.x[t][j] - stream.x[u][j];
            dist += dx * dx;
        }
        int pos = 5;
        while (pos && dist < d[pos-1]) {
            if (pos < 5) {
                d[pos] = d[pos-1];
                v[pos] = v[pos-1];
            }
            --pos;
        }
        if (pos < 5) {
            d[pos] = dist;
            v[pos] = (unsigned char)stream.y[u];
        }
        if (k == 48)
            *a = v[0]+v[1]+v[2]+v[3]+v[4] >= 3;
    }
    *b = v[0]+v[1]+v[2]+v[3]+v[4] >= 3;
}

static void episode(void) {
    unsigned char a[HISTORY], h[HISTORY], truth[HISTORY];
    unsigned char k[HISTORY] = {0}, l[HISTORY] = {0};
    unsigned reward = 2;
    guard(&core);
    for (int t = 0; t < HISTORY; ++t) {
        TfcdDecision d = advance(&core, stream.x[t], reward);
        check(d.local < 2 && stream.y[t] < 2, "binary");
        a[t] = (unsigned char)d.issued;
        h[t] = (unsigned char)d.local;
        if (t >= 60)
            neighbors(t, &k[t], &l[t]);
        truth[t] = (unsigned char)stream.y[t];
        reward = a[t] == truth[t];
    }
    emit(a);
    emit(k);
    emit(l);
    emit(h);
    emit(truth);
}

int main(void) {
    (void)apply;
    check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model &&
          tfcd_size(4) == sizeof(TfcdDecision) && tfcd_size(5) == sizeof(TfcdUpdate), "ABI");
    for (int j = 0; j < 40; ++j) {
        check(fread(&model,sizeof model,1,stdin) == 1 &&
              fread(&stream,sizeof stream,1,stdin) == 1, "stream");
        episode();
    }
    check(fgetc(stdin) == EOF && !ferror(stdin), "end");
    release(&core);
    check(!fflush(stdout), "flush");
    return 0;
}
