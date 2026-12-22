/* SPDX-License-Identifier: GPL-3.0-only */
/* The grid is a background research kernel. The qualified controller never
   depends on its memory, timing or results. No allocations in a sweep. */
#include "tfcd.h"
#include "tfcd_mesh.h"
#include <math.h>
#include <string.h>

enum { WIDTH = 64, LIMIT = 96, DENSE = 1, RESET = 2, STRIDE = 1346 };
typedef struct {
    double offer[WIDTH], emitted[2], candidate[2];
    uint32_t queue[2];
    uint8_t mask, queued, changed;
} Cell;

size_t tfcd_mesh_bytes(uint32_t s) {
    return (s >= 4 && s <= 64 && (s & (s-1)) == 0) ? s * s * sizeof(Cell) : 0;
}

static uint32_t boundary(uint32_t i, uint32_t s) {
    return (i % s != 0) | ((i % s != s-1) << 1) |
           ((i >= s) << 2) | ((i < s*(s-1)) << 3);
}

static uint32_t neighbor(uint32_t i, uint32_t s, uint32_t k) {
    switch (k) {
    case 0: return i - 1;
    case 1: return i + 1;
    case 2: return i - s;
    default: return i + s;
    }
}

static const double *model(const double *base, uint32_t i, uint32_t s) {
    return base + STRIDE * ((i & 1) + 2 * ((i / s) & 1));
}

static void enqueue(Cell *c, uint32_t bank, uint32_t *count, uint32_t i) {
    if (!c[i].queued) {
        c[i].queued = 1;
        c[(*count)++].queue[bank] = i;
    }
}

/* Evaluate before writing any motor. A queue is only an index set,
   so ordering of the active cells cannot affect an addition order. */
static int candidate(Cell *c, const double *w, double *m, uint32_t s, uint32_t i) {
    double u = c[i].emitted[0], v = c[i].emitted[1];
    double hidden[WIDTH];
    uint32_t mask = c[i].mask;
    for (uint32_t k = 0; k < 4; ++k) {
        if (!(mask & (1u << k))) continue;
        uint32_t j = neighbor(i,s,k);
        u += c[j].emitted[0] * 0x1p-8;
        v += c[j].emitted[1] * 0x1p-8;
    }
    for (uint32_t a = 0; a < WIDTH; ++a)
        hidden[a] = c[i].offer[a] + (u*w[384+a] + v*w[448+a]);
    if (tfcd_emit(hidden, WIDTH)) return -1;
    u = v = 0.0;
    for (uint32_t a = 0; a < WIDTH; ++a) {
        u += hidden[a] * w[256+a];
        v += hidden[a] * w[320+a];
    }
    c[i].candidate[0] = u += w[512];
    c[i].candidate[1] = v += w[513];
    double x = u - m[2*i], y = v - m[2*i+1];
    double sq = x*x + y*y;
    if (!isfinite(sq)) return -1;
    c[i].changed = sq > 0x1p-60;
    return 0;
}

int32_t tfcd_mesh_step(uint32_t s, const double *base, void *work, size_t bytes,
                       double *m, uint32_t count, const uint32_t *ids,
                       const double *x, const uint8_t *links, uint32_t policy,
                       uint64_t *stats) {
    if (!base || !work || !m || !stats || !tfcd_mesh_bytes(s) ||
        bytes != tfcd_mesh_bytes(s) || policy > 3 || (uintptr_t)work % _Alignof(Cell))
        return -1;
    const uint32_t n = s*s, dense = policy & DENSE;
    if (count > n || (count && (!ids || !x || !links)) ||
        ((policy & RESET) && count != n)) return -2;
    for (uint32_t t = 0; t < count; ++t) {
        uint32_t i = ids[t];
        if (i >= n || (t && ids[t-1] >= i) || (links[t] & ~boundary(i,s))) return -3;
        for (uint32_t a = 0; a < 4; ++a)
            if (!(fabs(x[t*4+a]) <= 4)) return -4;
    }
    memset(stats, 0, 5*sizeof(*stats));
    if (policy & RESET) {
        memset(work, 0, bytes);
        memset(m, 0, n*2*sizeof(*m));
    }
    Cell *c = work;
    uint32_t active = 0, bank = 0;
    for (uint32_t t = 0; t < count; ++t) {
        uint32_t i = ids[t];
        const double *w = model(base,i,s);
        double input[4];
        memcpy(input,x+4*t,sizeof input);
        if (tfcd_emit(input,4)) return -5;
        c[i].mask = links[t];
        for (uint32_t a = 0; a < WIDTH; ++a) {
            double p = 0;
            for (uint32_t b = 0; b < 4; ++b) p += input[b]*w[64*b+a];
            c[i].offer[a] = p + w[514+a];
        }
        if (!dense) enqueue(c,bank,&active,i);
    }
    if (dense && count) active = n;
    while (active) {
        if (++stats[0] > LIMIT) return -6;
        stats[1] += active;
        if (stats[3] < active) stats[3] = active;
        uint32_t next = 0;
        for (uint32_t a = 0; a < active; ++a) {
            uint32_t i = dense ? a : c[a].queue[bank];
            c[i].queued = 0;
            if (candidate(c,model(base,i,s),m,s,i)) return -7;
        }
        for (uint32_t a = 0; a < active; ++a) {
            uint32_t i = dense ? a : c[a].queue[bank];
            if (!c[i].changed) continue;
            ++stats[2];
            memcpy(m+2*i,c[i].candidate,2*sizeof(*m));
            memcpy(c[i].emitted,c[i].candidate,2*sizeof(*m));
            if (tfcd_emit(c[i].emitted,2)) return -8;
            if (dense) {
                next = n;
                continue;
            }
            enqueue(c,bank^1,&next,i);
            /* Propagate to recipients, including one-way connections. */
            uint32_t possible = boundary(i,s);
            for (uint32_t k = 0; k < 4; ++k) {
                if (!(possible & (1u<<k))) continue;
                uint32_t j = neighbor(i,s,k);
                if (c[j].mask & (1u << (k^1))) enqueue(c,bank^1,&next,j);
            }
        }
        active = next;
        bank ^= 1;
    }
    stats[4] = count;
    return 0;
}
