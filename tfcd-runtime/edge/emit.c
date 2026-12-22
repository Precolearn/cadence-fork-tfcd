/* SPDX-License-Identifier: GPL-3.0-only
 * A foreground byte-stream adapter. The device code itself needs no libc. */
#include "tfcd_edge.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static bool integer(const char **text, uint64_t *dst, uint64_t limit, char end) {
    const char *p = *text;
    uint64_t n = 0;
    if (*p < '0' || *p > '9') return false;
    do {
        uint64_t d = (uint64_t)(*p++ - '0');
        if (n > (limit-d)/10) return false;
        n = n*10 + d;
    } while (*p >= '0' && *p <= '9');
    if (*p != end) return false;
    *text = p+1;
    *dst = n;
    return true;
}

static bool resume(tfcd_edge *node, const char *arg) {
    uint64_t stamp=0, n, stable, seen;
    bool blank = !strncmp(arg,"-1:",3);
    if (blank) arg += 3;
    else if (!integer(&arg,&stamp,INT64_MAX,':')) return false;
    if (!integer(&arg,&n,INT64_MAX,':') || !integer(&arg,&stable,255,':') ||
        !integer(&arg,&seen,255,0)) return false;
    return tfcd_edge_init(node,sizeof(*node),blank ? -1 : (int64_t)stamp,n,
                          (uint8_t)stable,(uint8_t)seen)==0;
}

static int stop(const char *msg) {
    fprintf(stderr, "tfcd-edge: %s. Check the last durable receipt before resuming.\n", msg);
    return 2;
}

int main(int argc,char **argv) {
    tfcd_edge s;
    uint8_t frame[TFCD_EDGE_WIDTH];
    uint8_t packet[TFCD_EDGE_PACKET]={0};
    if (tfcd_edge_abi()!=TFCD_EDGE_ABI || tfcd_edge_size()>sizeof s)
        return stop("ABI mismatch");
    if (argc>2 || !resume(&s,argc==1 ? "-1:0:255:255" : argv[1]))
        return stop("bad position");
    if (fread(frame,1,8,stdin)!=8 || memcmp(frame,"TFCDI001",8)!=0)
        return stop("bad source header");
    if (fwrite("TFCDE001",1,8,stdout)!=8 || fflush(stdout)!=0) return stop("write");
    for (;;) {
        size_t n=fread(frame,1,sizeof frame,stdin);
        if (ferror(stdin) || (n!=sizeof frame && (n || !feof(stdin))))
            return stop("incomplete source frame");
        int32_t used = tfcd_edge_push(&s,n?frame:NULL,n,packet,sizeof packet);
        if (used<0 || (size_t)used>sizeof packet) return stop("invalid frame or state");
        if (used>0 && (fwrite(packet,1,(size_t)used,stdout)!=(size_t)used || fflush(stdout)!=0))
            return stop("write");
        if (!n) return used>0 ? 0 : stop("missing end");
    }
}
