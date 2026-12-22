#include "tfcd_glimpse.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { BOUND = 19968, LIMIT = 69172, CHANNELS = 9, SEC = 25, BAND = 10 };
static const int lags[] = {1, 4, 8, 12};
_Static_assert(sizeof(struct tfcd_glimpse_result) == 60 * sizeof(int32_t), "motion result ABI");

struct gate {
    int32_t col, limit, low, high;
    uint64_t fence;
};

struct tfcd_glimpse {
    int words, relative;
    int32_t roots[9];
    int32_t reference[4][30];
    uint64_t length[3][3];
    struct gate splits[];
};

static inline int64_t square(int64_t x) { return x * x; }
static inline uint64_t squared3(const int32_t *x) {
    return (uint64_t)(square(x[0]) + square(x[1]) + square(x[2]));
}

static int legal(int i, int32_t v) {
    return i % BAND >= 7 ? v >= -BOUND && v <= BOUND : v >= 0 && v <= LIMIT;
}

static int depth(int32_t x, int before, const uint8_t *length, int words) {
    if (x < 0)
        return x >= -words ? 0 : -1;
    return x < before ? length[x] : -1;
}

/* The normalized floor is <= threshold iff the original integer feature
 * is <= raw_limit. For RMS features, convert this to a strict upper bound
 * on the sum of squares. Clamp only above the proven maximum feature. */
static uint64_t fence(const struct tfcd_glimpse *m, int col, int limit) {
    int j = col % BAND;
    if (j >= 7)
        return 0;
    uint64_t last = (uint64_t)limit;
    if (m->relative && last < LIMIT) {
        last = ((last + 1) * (uint64_t)m->reference[3][col] - 1) / 512;
        if (last > LIMIT)
            last = LIMIT;
    }
    if (j == 1)
        return last + 1;
    uint64_t weight = j < 3 ? SEC * SEC : SEC - lags[j - 3];
    return (last + 1) * (last + 1) * weight;
}

struct tfcd_glimpse *tfcd_glimpse_new(const int32_t *t, size_t n) {
    if (!t || n < TFCD_G_HEADER || t[0] < 0 || t[0] > TFCD_G_WORDS || (t[1] != 0 && t[1] != 1) ||
        t[2] < 0 || t[2] > TFCD_G_NODES || n != TFCD_G_HEADER + 4u * (size_t)t[2] ||
        (!t[0] && t[2]))
        return NULL;
    struct tfcd_glimpse *m = calloc(1, sizeof(*m) + (size_t)t[2] * sizeof(struct gate));
    if (!m)
        return NULL;
    m->words = t[0];
    m->relative = t[1];
    memcpy(m->roots, t + 3, sizeof(m->roots));
    memcpy(m->reference, t + 12, sizeof(m->reference));
    for (int k = 0; k < 4; ++k) {
        for (int col = 0; col < 30; ++col) {
            int32_t v = m->reference[k][col];
            if (!legal(col, v) || (!t[1] && v))
                goto invalid;
            if (t[1] && k == 3 && col % BAND < 7 && !v)
                goto invalid;
        }
        if (k < 3) {
            for (int i = 0; i < 3; ++i) {
                m->length[k][i] = squared3(m->reference[k] + i * BAND + 7);
                if (t[1] && !m->length[k][i])
                    goto invalid;
            }
        }
    }
    uint8_t levels[TFCD_G_NODES];
    for (int i = 0; i < t[2]; ++i) {
        const int32_t *v = t + TFCD_G_HEADER + 4 * i;
        int a = depth(v[2], i, levels, t[0]), b = depth(v[3], i, levels, t[0]);
        if (a < 0 || b < 0 || a >= 9 || b >= 9 || v[0] < 0 || v[0] >= 30 || !legal(v[0], v[1]))
            goto invalid;
        levels[i] = (uint8_t)(1 + (a > b ? a : b));
        m->splits[i] = (struct gate){v[0], v[1], v[2], v[3], fence(m, v[0], v[1])};
    }
    for (int i = 0; i < 9; ++i) {
        if (m->words ? depth(m->roots[i], t[2], levels, t[0]) < 0 : m->roots[i] != -1)
            goto invalid;
    }
    return m;
invalid:
    free(m);
    return NULL;
}

void tfcd_glimpse_free(struct tfcd_glimpse *m) { free(m); }

typedef struct tfcd_glimpse_result Result;
typedef struct tfcd_glimpse Model;

typedef struct {
    const int16_t *samples;
    const Model *model;
    Result *out;
    uint64_t raw[30];
    uint64_t magnitude[3];
    int32_t axes[3][3];
    int moments;
} Scratch;

/* Guard both sides of every integer square root. Even the largest input,
 * a product of two squared lengths, is below 2^61. */
static inline uint64_t root(Scratch *s, uint64_t x) {
    uint64_t k = (uint64_t)sqrt((double)x);
    while (k * k > x)
        --k;
    while ((k + 1) * (k + 1) <= x)
        ++k;
    ++s->out->roots;
    return k;
}

static inline void moments(Scratch *s, int site) {
    if (s->moments & (1 << site))
        return;
    s->moments |= 1 << site;
    int64_t sum[3] = {0}, power = 0;
    for (int i = 0; i < SEC; ++i) {
        const int16_t *v = s->samples + i * CHANNELS + 3 * site;
        for (int j = 0; j < 3; ++j) {
            int32_t z = v[j];
            power += z * z;
            sum[j] += z;
        }
    }
    int64_t variance = SEC * power;
    for (int j = 0; j < 3; ++j) {
        variance -= square(sum[j]);
        /* SEC is odd. Nearest-integer division is symmetric about zero. */
        s->axes[site][j] = (int32_t)((sum[j] + (sum[j] < 0 ? -12 : 12)) / SEC);
    }
    s->magnitude[site] = squared3(s->axes[site]);
    s->raw[site * BAND] = (uint64_t)variance;
    s->out->measured |= 1 << (site * BAND);
}

static inline void lengths(Scratch *s, int site) {
    uint64_t low = UINT64_MAX, high = 0, sum = 0, sums = 0;
    for (int i = 0; i < SEC; ++i) {
        const int16_t *v = s->samples + i * CHANNELS + 3 * site;
        uint64_t k = root(s, (uint64_t)(square(v[0]) + square(v[1]) + square(v[2])));
        if (k < low)
            low = k;
        if (k > high)
            high = k;
        sum += k;
        sums += k * k;
    }
    s->raw[site * BAND + 1] = high - low;
    s->raw[site * BAND + 2] = SEC * sums - sum * sum;
    s->out->measured |= 6 << (site * BAND);
}
static inline void compute(Scratch *s, int k) {
    if (s->out->measured & (1 << k))
        return;
    int site = k / BAND, j = k % BAND;
    if (j == 0 || j >= 7) {
        moments(s, site);
        if (j >= 7)
            s->out->measured |= 1 << k;
    } else if (j < 3) {
        lengths(s, site);
    } else {
        int lag = lags[j - 3];
        int64_t total = 0;
        const int16_t *a = s->samples + 3 * site;
        const int16_t *b = a + lag * CHANNELS;
        for (int i = 0; i < SEC - lag; ++i) {
            const int pos = i * CHANNELS;
            for (int d = 0; d < 3; ++d) {
                int32_t u = (int32_t)b[pos + d] - a[pos + d];
                total += u * u; /* 39936^2 fits. The sum requires 64 bits. */
            }
        }
        s->raw[k] = (uint64_t)total;
        s->out->measured |= 1 << k;
    }
}

/* For n lengths with range r, D=n*sum(l_i^2)-sum(l_i)^2 satisfies
 * n*r^2/2 <= D <= n^2*r^2/4. At the minimum and maximum alone,
 * squared deviations from the mean sum to at least r^2/2. For the
 * upper bound, deviation from the range midpoint suffices. */
static inline int by_range(Scratch *s, int k, uint64_t fence_value) {
    int site = k / BAND, start = site * BAND + 1;
    if (!(s->out->measured & (1 << start))) {
        uint32_t low = UINT32_MAX, high = 0;
        for (int i = 0; i < SEC; ++i) {
            const int16_t *v = s->samples + i * CHANNELS + 3 * site;
            uint32_t p = (uint32_t)(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (p < low)
                low = p;
            if (p > high)
                high = p;
        }
        uint64_t top = root(s, high);
        s->raw[start] = top - root(s, low);
        s->out->measured |= 1 << start;
    }
    if (k != start && !(s->out->measured & (1 << k))) {
        uint64_t r = s->raw[start];
        if (SEC * r * r >= 2 * fence_value)
            return 0;
        if (SEC * SEC * r * r < 4 * fence_value)
            return 1;
        lengths(s, site);
    }
    return s->raw[k] < fence_value;
}

static inline int32_t feature(Scratch *s, int k) {
    Result *out = s->out;
    if (out->materialized & (1 << k))
        return out->code[k];
    compute(s, k);
    int j = k % BAND, site = k / BAND;
    const Model *m = s->model;
    int64_t v;
    if (j >= 7) {
        const int32_t *a = s->axes[site];
        v = a[j - 7];
        if (m->relative) {
            const int32_t *b = m->reference[j - 7] + site * BAND + 7;
            int64_t dot = 0;
            for (int i = 0; i < 3; ++i)
                dot += (int64_t)a[i] * b[i];
            int64_t norm = (int64_t)root(s, s->magnitude[site] * m->length[j - 7][site]);
            v = norm ? dot * 1024 / norm : 0;
        }
    } else {
        uint64_t x = s->raw[k];
        if (j == 1)
            v = (int64_t)x;
        else if (j < 3)
            v = (int64_t)root(s, x) / SEC;
        else
            v = (int64_t)root(s, x / (uint64_t)(SEC - lags[j - 3]));
        if (m->relative) {
            v = v * 512 / m->reference[3][k];
            if (v > LIMIT)
                v = LIMIT;
        }
    }
    out->materialized |= 1 << k;
    out->code[k] = (int32_t)v;
    return (int32_t)v;
}

static int evaluate(const Model *m, const int16_t *x, int mode, Result *out) {
    for (int i = 0; i < TFCD_G_SAMPLES; ++i)
        if (x[i] < -BOUND || x[i] > BOUND)
            return -2;
    memset(out, 0, sizeof(*out));
    out->label = -1;
    Scratch s;
    s.samples = x;
    s.model = m;
    s.out = out;
    s.moments = 0;
    if (mode == TFCD_G_DENSE) {
        for (int j = 0; j < TFCD_G_MEASURES; ++j)
            feature(&s, j);
    }
    if (!m->words)
        return 0;
    int leader = 0, rival = 0;
    for (int tree = 0; tree < TFCD_G_TREES; ++tree) {
        int32_t i = m->roots[tree];
        while (i >= 0) {
            const struct gate *g = m->splits + i;
            int k = g->col, low;
            ++out->tests;
            if (mode == TFCD_G_RANGE && (k % BAND == 1 || k % BAND == 2))
                low = by_range(&s, k, g->fence);
            else if (mode >= TFCD_G_SQUARED && k % BAND < 7) {
                compute(&s, k);
                low = s.raw[k] < g->fence;
            } else
                low = feature(&s, k) <= g->limit;
            i = low ? g->low : g->high;
        }
        int word = -1 - i;
        int tally = ++out->votes[word];
        ++out->trees;
        if (word != leader) {
            if (tally > out->votes[leader]) {
                rival = out->votes[leader];
                leader = word;
            } else if (tally > rival)
                rival = tally;
        }
        if (mode >= TFCD_G_EARLY && out->votes[leader] > rival + (TFCD_G_TREES - 1 - tree))
            break;
    }
    out->label = out->votes[leader] > rival ? leader : -1;
    return 0;
}

static int batch(const Model *m, const int16_t *x, size_t count, int mode, Result *data,
                 int8_t *labels, size_t seconds) {
    if (!m || !x || (!data && !labels) || !seconds ||
        seconds > SIZE_MAX / (TFCD_G_SAMPLES * sizeof(int16_t)) ||
        count != seconds * TFCD_G_SAMPLES || mode < 0 || mode > TFCD_G_RANGE)
        return -1;
    for (size_t i = 0; i < seconds; ++i) {
        Result local;
        Result *a = data ? data + i : &local;
        int status = evaluate(m, x + i * TFCD_G_SAMPLES, mode, a);
        if (status)
            return status;
        if (labels)
            labels[i] = (int8_t)a->label;
    }
    return 0;
}

int tfcd_glimpse_predict(const Model *m, const int16_t *x, size_t count, int mode, Result *out,
                         size_t n) {
    return batch(m, x, count, mode, out, NULL, n);
}

int tfcd_glimpse_labels(const Model *m, const int16_t *x, size_t count, int mode, int8_t *labels,
                        size_t n) {
    return batch(m, x, count, mode, NULL, labels, n);
}
