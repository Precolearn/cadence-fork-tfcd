/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_mesh.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t state = 217u;
static uint32_t draw(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void exercise(const double *models, uint32_t side, uint32_t steps) {
    const uint32_t n = side * side;
    const size_t bytes = tfcd_mesh_bytes(side);
    const size_t motor_bytes = n * sizeof(double) * 2;
    void *a = malloc(bytes), *b = malloc(bytes);
    double *ma = malloc(motor_bytes), *mb = malloc(motor_bytes);
    double *x = calloc(4*n, sizeof(double));
    uint8_t *mask = calloc(n, 1);
    uint32_t *ids = malloc(n*sizeof(uint32_t));
    uint64_t sparse[5], full[5];
    assert(a && b && ma && mb && x && mask && ids && bytes);
    for (uint32_t i = 0; i < n; ++i) ids[i] = i;
    assert(tfcd_mesh_step(side, models, a, bytes, ma, n, ids, x, mask, 2, sparse) == 0);
    assert(tfcd_mesh_step(side, models, b, bytes, mb, n, ids, x, mask, 3, full) == 0);
    assert(tfcd_mesh_step(side, models, a, bytes-1, ma, n, ids, x, mask, 0, sparse) < 0);
    assert(tfcd_mesh_step(side, models, a, bytes, ma, n+1, ids, x, mask, 0, sparse) < 0);
    mask[0] = 1;
    assert(tfcd_mesh_step(side, models, a, bytes, ma, n, ids, x, mask, 0, sparse) < 0);
    mask[0] = 0;
    x[3] = NAN;
    assert(tfcd_mesh_step(side, models, a, bytes, ma, n, ids, x, mask, 0, sparse) < 0);
    x[3] = 0.;
    for (uint32_t t = 0; t < steps; ++t) {
        uint32_t count = 0;
        uint32_t pick = draw()%n;
        for (uint32_t i = 0; i < n; ++i) {
            if (t%37 && i != pick && (draw()%n) > 3) continue;
            ids[count] = i;
            uint32_t allowed = (i%side ? 1u : 0u) | (i%side < side-1 ? 2u : 0u)
                             | (i>=side ? 4u : 0u) | (i<n-side ? 8u : 0u);
            mask[count] = draw() & allowed;
            for (uint32_t j = 0; j < 4; ++j)
                x[4*count+j] = (draw()%8193)/1024.0 - 4.0;
            ++count;
        }
        assert(tfcd_mesh_step(side, models, a, bytes, ma, count, ids, x, mask, 0, sparse) == 0);
        assert(tfcd_mesh_step(side, models, b, bytes, mb, count, ids, x, mask, 1, full) == 0);
        assert(sparse[0] == full[0] && sparse[1] <= full[1] && sparse[2] == full[2]);
        assert(memcmp(ma,mb,motor_bytes) == 0);
    }
    printf("side %u, %u graph updates, bitwise equal\n",side,steps);
    free(a); free(b); free(ma); free(mb); free(x); free(mask); free(ids);
}

int main(void) {
    double models[4*1346];
    FILE *f = fopen("src/tfcd/data/models.bin","rb");
    assert(f && fread(models,sizeof(models),1,f)==1);
    fclose(f);
    assert(!tfcd_mesh_bytes(3) && !tfcd_mesh_bytes(65));
    for (uint32_t side = 4; side <= 64; side *= 2) exercise(models,side,4096/side);
    return 0;
}
