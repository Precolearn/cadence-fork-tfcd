/* Finite replay only. The scheduler sees one new ordinary reply per tick.
   Actual discrepancies terminate the schedule at the indicated slot. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { WIDTH=127, BANKS=12, LAG=5, START=20 };
typedef uint8_t Byte;
typedef struct {
    int cash, first, pick, stable, errors[BANKS];
    Byte take[WIDTH];
} Record;
typedef struct {
    Byte tick[WIDTH], slot[WIDTH];
} Book;

static int smaller(int a, int b) { return a<b ? a : b; }
static int larger(int a, int b) { return a>b ? a : b; }

/* Tie priority follows bank order, except that D has its own margin. */
static void arrive(Record *v, int t, int answer, int m, Byte bank[BANKS][WIDTH]) {
    int j=t-LAG;
    int *e=v->errors;
    int p=1;
    for (int k=0;k<m;k++) {
        e[k]+=bank[k][j]!=answer;
        if (k>1 && e[k]<e[p]) p=k;
    }
    int margin=e[0]-e[p];
    if (margin<3) {
        v->pick=0;
        v->stable=2-margin;
    } else {
        v->pick=p;
        v->stable=margin-3;
        for (int k=1;k<m;k++) if (k!=p)
            v->stable=smaller(v->stable,e[k]-e[p]-(k<p));
    }
    if (v->take[j] && answer!=bank[1][j]) v->cash+=j==v->first ? 1 : 2;
    if (t>=START && v->cash>0 && bank[1][t]!=bank[v->pick][t]) {
        if (v->first<0) v->first=t;
        v->take[t]=1;
        --v->cash;
    }
}

static int future(const Record *base, const Record *alt, int t, int i, int unanimous) {
    if (unanimous) return WIDTH;
    int same=base->pick==alt->pick;
    int span=same ? smaller(base->stable,alt->stable) : 0;
    int wait=START;
    if (base->take[i]) {
        if (!same || base->pick!=1)
            span=smaller(span,smaller(base->cash,alt->cash));
    } else if (!base->cash) {
        wait=WIDTH;
        for (int j=t-LAG+1;j<=t;++j) if (base->take[j]) {
            wait=j+LAG;
            break;
        }
    }
    return smaller(WIDTH,larger(wait,t+span+1));
}

/* Exact deficit of the current cumulative queue. Slot bit 2 means urgent.
   A disagreement in the last optional slot gets a third vote at t+1. */
static int issue(int t, int n, int b, const Byte *lower, Book *book) {
    int counts[WIDTH]={0};
    int nearest=n, last=t-LAG, size=0;
    for (int i=0;i<=last;i++) if (!book->tick[i] && lower[i]<n) {
        if (lower[i]<t) return 0;
        nearest=smaller(nearest,lower[i]);
        ++counts[lower[i]];
        ++size;
    }
    int jobs=counts[t];
    int need=jobs;
    if (jobs>=b) return 0;
    for (int u=t+1;u<n && (b-1)*(u-t)<=size;u++) {
        jobs+=counts[u];
        need=larger(need,jobs-((b-1)*(u-t)-1));
    }
    if (need>b) return 0;
    int paid=0;
    for (int u=nearest; paid<need && u<n; u++) {
        if (!counts[u]) continue;
        for (int i=0;i<=last && paid<need;i++) if (!book->tick[i] && lower[i]==u) {
            book->tick[i]=(Byte)t;
            book->slot[i]=(Byte)((++paid)+(u==t ? 4 : 0));
        }
    }
    return paid==need;
}

static int replay(int n, int m, const Byte *reports, Byte bank[BANKS][WIDTH]) {
    Record lanes[WIDTH+1]={0};
    Book books[2]={0};
    Byte lower[WIDTH]={0}, pivot[WIDTH]={0}, uniform[WIDTH]={0};
    for (int k=0;k<=n;k++) {
        lanes[k].first=-1;
        lanes[k].cash=1;
    }
    for (int t=LAG;t<n;t++) {
        int j=t-LAG;
        uniform[j]=1;
        for (int k=1;k<m;k++) if (bank[k][j]!=bank[0][j]) uniform[j]=0;
        /* A correction shares the complete prefix before this receipt. */
        lanes[j+1]=lanes[0];
        arrive(lanes,t,reports[j],m,bank);
        for (int i=0;i<=j;i++) if (!pivot[i]) {
            Record *alt=&lanes[i+1];
            arrive(alt,t,reports[j]^(i==j),m,bank);
            if (alt->take[t]!=lanes->take[t]) {
                if (lower[i]>t) return 0;
                pivot[i]=lower[i]=(Byte)t;
            } else {
                int bound=future(lanes,alt,t,i,uniform[i]);
                if (bound<=t) return 0;
                lower[i]=(Byte)larger(lower[i],bound);
            }
        }
        for (int q=0;q<2;q++) if (!issue(t,n,q+2,lower,&books[q])) return 0;
    }
    const Byte *out[]={lanes->take,pivot,books[0].tick,books[0].slot,
                       books[1].tick,books[1].slot};
    for (int k=0;k<6;k++) if (fwrite(out[k],1,(size_t)n,stdout)!=(size_t)n) return 0;
    return 1;
}
static int record(Byte *bits, int n) {
    if (fread(bits,1,(size_t)n,stdin)!=(size_t)n) return 0;
    for (int t=0;t<n;++t) if (bits[t]>1) return 0;
    return 1;
}

int main(void) {
    Byte predict[BANKS][WIDTH], y[WIDTH], r[WIDTH];
    int n;
    while ((n=fgetc(stdin))!=EOF) {
        int m=fgetc(stdin);
        if (m<2 || m>BANKS || n<=START || n>WIDTH || !record(y,n)) return 2;
        for (int j=0;j<m;++j) if (!record(predict[j],n)) return 2;
        for (int wrong=-1;wrong<n-LAG;++wrong) {
            memcpy(r,y,(size_t)n);
            if (wrong>=0) r[wrong]^=1;
            if (!replay(n,m,r,predict)) return 3;
        }
    }
    return ferror(stdin) || fflush(stdout)==EOF;
}
