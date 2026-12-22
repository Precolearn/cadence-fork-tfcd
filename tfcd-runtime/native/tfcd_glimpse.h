#ifndef TFCD_GLIMPSE_H
#define TFCD_GLIMPSE_H
#include <stddef.h>
#include <stdint.h>

/* A snapshot has 3 header integers (words, calibrated, node count), nine
 * roots, four 30-component reference points, then at most 3447 splits
 * (feature, threshold, left, right). A leaf for word k is -1-k.
 * The constructor checks all sizes, indices and depths and copies its input. */
enum {
    TFCD_G_TREES = 9,
    TFCD_G_WORDS = 24,
    TFCD_G_MEASURES = 30,
    TFCD_G_SAMPLES = 225,
    TFCD_G_HEADER = 132,
    TFCD_G_NODES = 3447
};
enum tfcd_glimpse_mode {
    TFCD_G_DENSE = 0,   /* All measurements and all votes. */
    TFCD_G_PATHS = 1,   /* Measure on demand, retain all votes. */
    TFCD_G_EARLY = 2,   /* A provably final label, tally may be incomplete. */
    TFCD_G_SQUARED = 3, /* Also compare squared measurements to derived bounds. */
    TFCD_G_RANGE = 4    /* Use bounds based on the range before evaluating all lengths. */
};

struct tfcd_glimpse;

struct tfcd_glimpse_result {
    int32_t label; /* -1 for a tie or empty evidence */
    int32_t trees;
    int32_t tests;
    int32_t roots;
    int32_t measured;     /* bit j: computed a statistic for this feature */
    int32_t materialized; /* bit j: code[j] is the exact normalized feature */
    int32_t votes[TFCD_G_WORDS];
    int32_t code[TFCD_G_MEASURES];
};

struct tfcd_glimpse *tfcd_glimpse_new(const int32_t *table, size_t words);
void tfcd_glimpse_free(struct tfcd_glimpse *model);

/* Input must contain 225 signed 1/128 m/s^2 samples per second, arranged
 * [second][time][site][axis]. Counts are elements, not bytes. Nonoverlapping
 * naturally aligned arrays required. On any error discard the entire output.
 * Construction may allocate. Prediction keeps all scratch on the stack. */
int tfcd_glimpse_predict(const struct tfcd_glimpse *model, const int16_t *input, size_t count,
                         int mode, struct tfcd_glimpse_result *output, size_t seconds);
int tfcd_glimpse_labels(const struct tfcd_glimpse *model, const int16_t *input, size_t count,
                        int mode, int8_t *labels, size_t seconds);
#endif
