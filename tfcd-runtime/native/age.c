/* SPDX-License-Identifier: GPL-3.0-only */
#include "tfcd_age.h"
#include <math.h>

static double clip(double x) { return x < -1. ? -1. : x > 1. ? 1. : x; }

static int fresh(const TfcdDecision *d, uint64_t at) {
    return d->safe == TFCD_NORMAL && d->serial && d->observed_ns && d->observed_ns <= at &&
           at - d->observed_ns <= TFCD_AGE_LIMIT_NS;
}

int tfcd_age_observe(TfcdAge *state, const double x[4], const TfcdDecision *previous, uint64_t reward,
                     const TfcdDecision *current, uint64_t entered, TfcdShadow *shadow) {
    if (!state || !x || !current || !shadow || state->count > TFCD_AGE_WINDOW ||
        state->next >= TFCD_AGE_WINDOW || !isfinite(current->margin) || current->local > 1 ||
        current->proposed > 1 || current->safe >= TFCD_DETACHED)
        return -1;

    double energy = 0.;
    for (size_t k = 0; k < 4; k++) {
        if (!isfinite(x[k]) || fabs(x[k]) > 128.)
            return -2;
        energy += x[k] * x[k];
    }
    const double scale = 1. / sqrt(energy > 1. ? energy : 1.);
    if (previous) {
        if (reward > 1 || previous->issued > 1 || previous->safe >= TFCD_DETACHED || !previous->stamp ||
            previous->stamp > entered || !isfinite(previous->margin))
            return -3;
        double label = previous->issued == reward ? 1. : -1.;
        double error = label - clip(previous->margin);
        for (size_t k = 0; k < 4; k++)
            state->innovations[state->next][k] = error * state->prior[k];
        if (state->count < TFCD_AGE_WINDOW)
            state->count++;
        state->next = (state->next + 1) % TFCD_AGE_WINDOW;
    } else if (reward != 2 || state->count || state->next)
        return -4;
    for (size_t k = 0; k < 4; k++)
        state->prior[k] = x[k] * scale;
    *shadow = (TfcdShadow){.fixed = current->local, .corrected = current->local};
    if (!fresh(current, entered))
        return 0;

    double total = 0.;
    for (size_t j = 0; j < state->count; j++) {
        double dot = 0.;
        for (size_t k = 0; k < 4; k++)
            dot += state->prior[k] * state->innovations[j][k];
        total += dot;
    }
    const double signal = state->count ? total / (double)state->count : 0.;
    if (!isfinite(signal))
        return -5;
    const double age = (double)(entered - current->observed_ns) / TFCD_AGE_LIMIT_NS;
    shadow->blind = clip(0.5 * signal);
    shadow->residual = clip(age * signal);
    shadow->fixed = current->margin + shadow->blind > 0.;
    shadow->corrected = current->margin + shadow->residual > 0.;
    shadow->live = 1;
    return 0;
}

void tfcd_age_finish(const TfcdDecision *sealed, uint64_t now, TfcdShadow *shadow) {
    if (!shadow->live || !fresh(sealed, now) || !sealed->stamp || now < sealed->stamp ||
        !fresh(sealed, sealed->stamp))
        *shadow = (TfcdShadow){.fixed = sealed->local, .corrected = sealed->local};
}
