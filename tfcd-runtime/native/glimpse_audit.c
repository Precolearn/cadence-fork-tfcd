#include "tfcd_glimpse.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

int main(void) {
    int32_t t[TFCD_G_HEADER + 4 * 10] = {2, 0, 1};
    int16_t x[2 * TFCD_G_SAMPLES];
    int8_t y[2];
    struct tfcd_glimpse_result r[2];
    for (size_t i = 0; i < 2 * TFCD_G_SAMPLES; ++i)
        x[i] = i % 2 ? 19968 : -19968;
    for (int i = 0; i < 10; ++i) {
        int row = TFCD_G_HEADER + 4 * i;
        t[row] = i;
        t[row + 1] = 0;
        t[row + 2] = i - 1;
        t[row + 3] = -2;
    }
    t[2] = 10;
    assert(!tfcd_glimpse_new(t, TFCD_G_HEADER + 4 * 10));
    t[2] = 1;
    for (int f = 0; f < TFCD_G_HEADER + 4; ++f)
        assert(!tfcd_glimpse_new(t, (size_t)f));
    int32_t bad[] = {INT32_MIN, INT32_MAX, -2000000000, 65000000};
    for (int i = 0; i < TFCD_G_HEADER + 4; ++i) {
        int32_t orig = t[i];
        for (int j = 0; j < 4; ++j) {
            t[i] = bad[j];
            assert(!tfcd_glimpse_new(t, TFCD_G_HEADER + 4));
        }
        t[i] = orig;
    }
    for (int i = 0; i < 30; ++i) {
        t[TFCD_G_HEADER] = i;
        struct tfcd_glimpse *m = tfcd_glimpse_new(t, TFCD_G_HEADER + 4);
        assert(m);
        assert(tfcd_glimpse_labels(m, x, 450, 0, y, SIZE_MAX));
        assert(tfcd_glimpse_labels(m, x, 449, 0, y, 2));
        assert(tfcd_glimpse_labels(m, NULL, 450, 0, y, 2));
        assert(tfcd_glimpse_labels(m, x, 450, 5, y, 2));
        assert(tfcd_glimpse_predict(m, x, 450, 0, NULL, 2));
        assert(tfcd_glimpse_predict(NULL, x, 450, 0, r, 2));
        assert(!tfcd_glimpse_predict(m, x, 450, 0, r, 2));
        for (int j = 0; j <= 4; ++j) {
            assert(!tfcd_glimpse_labels(m, x, 450, j, y, 2));
            assert(r[0].label == y[0] && r[1].label == y[1]);
        }
        x[449] = INT16_MIN;
        assert(tfcd_glimpse_predict(m, x, 450, 4, r, 2));
        x[449] = 19968;
        tfcd_glimpse_free(m);
    }
    tfcd_glimpse_free(NULL);
    return 0;
}
