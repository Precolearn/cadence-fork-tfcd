/* Offline experiment. Each lane sees only matured ordinary replies. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { LIMIT = 127, OPTIONS = 12, START = 20, DELAY = 5, MODES = 2 };
typedef uint8_t Bit;
typedef struct {
    int credit[MODES], first;
    Bit misses[OPTIONS];
    Bit move[MODES][LIMIT];
} Lane;

static int emit(const Bit *src, int n) {
    return fwrite(src, 1, (size_t)n, stdout) == (size_t)n;
}

/* r is the actually received ordinary tape for this test. Lane i+1
   considers a single correction at i. Nothing is changed before i+5. */
static int replay(int n, int m, const Bit *r, Bit predict[OPTIONS][LIMIT]) {
    Lane bank[LIMIT+1];
    Bit due[MODES][LIMIT] = {{0}};
    memset(bank, 0, sizeof bank);
    for (int z=0; z<=n; ++z) {
        bank[z].first = -1;
        bank[z].credit[0] = bank[z].credit[1] = 1;
    }
    for (int t=DELAY; t<n; ++t) {
        int j = t-DELAY;
        for (int z=0; z<=n; ++z) {
            Lane *v = bank+z;
            int label = r[j] ^ (z==j+1);
            int best = 0;
            for (int p=0; p<m; ++p) {
                v->misses[p] += (predict[p][j] != label);
                if (v->misses[p] < v->misses[best]) best = p;
            }
            if (t<START) continue;
            int use = v->misses[0] > v->misses[best]+2 ? best : 0;
            int different = predict[use][t] != predict[1][t];
            if (different && v->first<0) v->first=t;
            for (int k=0; k<MODES; ++k) {
                if (v->move[k][j] && label!=predict[1][j]) {
                    v->credit[k] += (k==0 && v->first==j) ? 1 : 2;
                }
                Bit action = different && v->credit[k]>0;
                v->move[k][t]=action;
                v->credit[k]-=action;
                if (z && action!=bank[0].move[k][t] && !due[k][z-1]) {
                    if (z-1>j) return 0;
                    due[k][z-1]=(Bit)t;
                }
            }
        }
    }
    for (int k=0; k<MODES; ++k) {
        if (!emit(bank[0].move[k],n) || !emit(due[k],n)) return 0;
    }
    return 1;
}

static int record(Bit *bits, int n) {
    if (fread(bits,1,(size_t)n,stdin)!=(size_t)n) return 0;
    for (int t=0;t<n;++t) if (bits[t]>1) return 0;
    return 1;
}

int main(void) {
    Bit predict[OPTIONS][LIMIT], y[LIMIT], r[LIMIT];
    int n;
    while ((n=fgetc(stdin))!=EOF) {
        int m=fgetc(stdin);
        if (m<2 || m>OPTIONS || n<=START || n>LIMIT || !record(y,n)) return 2;
        for (int j=0;j<m;++j) if (!record(predict[j],n)) return 2;
        for (int wrong=-1;wrong<n;++wrong) {
            memcpy(r,y,(size_t)n);
            if (wrong>=0) r[wrong]^=1;
            if (!replay(n,m,r,predict)) return 3;
        }
    }
    return ferror(stdin) || fflush(stdout)==EOF;
}
