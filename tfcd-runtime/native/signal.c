// SPDX-License-Identifier: GPL-3.0-only
#include "tfcd_signal.h"
#include <math.h>

enum { N = 128, H = 64, C = 4, D = 80 };

/* Decimation in time with seven fixed radix-2 stages. Use separate storage
 * for the real and imaginary components. Normalization excludes the DC bin. */
static int spectrum(const double x[N], double *out) {
    double r[N], im[N] = {0}, p[H];
    unsigned j = 0;
    for (unsigned i = 0; i < N; ++i) {
        r[j] = x[i];
        unsigned bit = N / 2;
        while (bit && (j & bit)) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
    }
    for (unsigned width = 2; width <= N; width *= 2) {
        double theta = -6.283185307179586476925286766559 / (double)width;
        double cr = cos(theta), ci = sin(theta), wr = 1., wi = 0.;
        for (unsigned k = 0; k < width / 2; ++k) {
            for (unsigned a = k; a < N; a += width) {
                unsigned b = a + width / 2;
                double u = wr * r[b] - wi * im[b], v = wi * r[b] + wr * im[b];
                r[b] = r[a] - u;
                im[b] = im[a] - v;
                r[a] += u;
                im[a] += v;
            }
            double next = wr * cr - wi * ci;
            wi = wi * cr + wr * ci;
            wr = next;
        }
    }
    double top = -1., second = -1.;
    unsigned index = 0;
    for (unsigned i = 0; i < H; ++i) {
        p[i] = (r[i + 1] * r[i + 1] + im[i + 1] * im[i + 1]) / (H * H);
        if (p[i] > top) {
            second = top;
            top = p[i];
            index = i;
        } else if (p[i] > second)
            second = p[i];
    }
    if (top > 0. && sqrt(top) - sqrt(second) <= 1.e-11 * (1. + sqrt(top)))
        return 1;
    out[10 * C] = (double)index / H;
    static const unsigned bins[] = {0, 2, 4, 6, 9, 13, 20, 32, H};
    for (unsigned i = 0; i < 8; ++i) {
        double sum = 0.;
        for (unsigned k = bins[i]; k < bins[i + 1]; ++k)
            sum += p[k];
        out[(11 + i) * C] = log(.001 + sqrt(sum));
    }
    return 0;
}

int tfcd_signal_128(const double *input, size_t samples, double *output, size_t features) {
    if (!input || !output || samples != N || features != D)
        return -1;
    double z[C][N];
    for (unsigned i = 0; i < N; ++i) {
        double norm = 0.;
        for (unsigned j = 0; j < 3; ++j) {
            double v = input[3 * i + j];
            if (!(fabs(v) <= 16.))
                return -1;
            z[j][i] = v;
            norm += v * v;
        }
        z[3][i] = sqrt(norm);
    }
    output[0] = 1.;
    for (unsigned j = 0; j < C; ++j) {
        double *x = z[j], *out = output + 1 + j;
        double mean = 0., mad = 0., sum2 = 0., vabs = 0., mu = 0., var = 0.;
        double lo = x[0], hi = x[0];
        for (unsigned i = 0; i < N; ++i) {
            mean += x[i];
            if (x[i] < lo)
                lo = x[i];
            if (x[i] > hi)
                hi = x[i];
            if (i) {
                double v = x[i] - x[i - 1];
                vabs += fabs(v);
                mu += v;
            }
        }
        mean /= N;
        mu /= (N - 1);
        for (unsigned i = 1; i < N; ++i) {
            double d = (x[i] - x[i - 1]) - mu;
            var += d * d;
        }
        for (unsigned i = 0; i < N; ++i) {
            x[i] -= mean;
            sum2 += x[i] * x[i];
            mad += fabs(x[i]);
        }
        double sigma = sqrt(sum2 / N), scale = sigma < 0.0001 ? 0.0001 : sigma;
        out[0] = mean;
        out[C] = sigma;
        out[2 * C] = log(sigma + .001);
        out[3 * C] = vabs / (N - 1);
        out[4 * C] = sqrt(var / (N - 1));
        out[5 * C] = mad / N;
        out[6 * C] = lo - mean;
        out[7 * C] = hi - mean;
        if (spectrum(x, out))
            return 1;
        double cube = 0., fourth = 0.;
        for (unsigned i = 0; i < N; ++i) {
            double v = x[i] / scale;
            x[i] = v;
            cube += v * v * v;
            fourth += v * v * v * v;
        }
        out[8 * C] = cube / N;
        out[9 * C] = fourth / (N * 10);
    }
    unsigned t = 77;
    for (unsigned j = 0; j < 3; ++j)
        for (unsigned k = j + 1; k < 3; ++k) {
            double sum = 0.;
            for (unsigned i = 0; i < N; ++i)
                sum += z[j][i] * z[k][i];
            output[t++] = sum / N;
        }
    return 0;
}
