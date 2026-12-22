/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef TFCD_RUNTIME_H
#define TFCD_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#define TFCD_ABI UINT64_C(0x5446434400030002)
/* Decision.safe. DETACHED latches after feedback overflow. Qualification must fail. */
enum { TFCD_NORMAL = 0, TFCD_LOCAL = 1, TFCD_DETACHED = 2 };
typedef struct {
    double weights[4][64], w[2][64], r[2][64], motor_bias[2], bias[64], basis[64][12];
} TfcdModel;
typedef struct {
    uint64_t serial, observed, observed_ns, checksum, changed, context, stage, charge, steps;
    uint64_t proposed, local, issued, safe, stamp;
    double margin, bound_squared;
} TfcdDecision;
typedef struct {
    uint64_t source, serial, release_ns, digest, updates, changed;
    double extent, gram_loss;
} TfcdUpdate;
typedef struct {
    uint32_t mode, charge, age, cool;
} TfcdGate;
uint64_t tfcd_abi(void);
uint32_t tfcd_vector_width(void);
size_t tfcd_size(uint32_t index);
int32_t tfcd_actor_reset(void *actor);
int32_t tfcd_recall(const void *actor, const TfcdModel *model, const double x[4], uint32_t context);
/* 0 reads counters. 1 enables filtering once before consuming the first event. */
int32_t tfcd_filter(void *teacher, uint32_t enable, uint64_t out[3]);
int32_t tfcd_initialize(void *channel, void *actor, void *teacher);
/* Exclusive quiescent host, single model, drained lane. Load only into fresh
 * initialized arenas. Returns the word count, or -1 on an invalid state. */
int32_t tfcd_checkpoint(void *channel, void *actor, void *teacher, uint64_t *words,
                        size_t length, uint32_t load);
int32_t tfcd_begin(const void *channel, void *actor, const TfcdModel *model, const double x[4],
                   uint64_t tick, uint64_t per_model, uint64_t due, uint64_t entered,
                   uint64_t last_reward, uint64_t max_age, uint32_t worker, TfcdDecision *decision);
int32_t tfcd_seal(void *actor, uint64_t now, uint64_t max_age, uint32_t worker, TfcdDecision *decision);
int32_t tfcd_microstep(const void *channel, void *teacher, const TfcdModel *models, size_t count,
                       uint64_t per_model, uint32_t replay_when_idle, TfcdUpdate *update);
int32_t tfcd_pending(const void *channel);
uint64_t tfcd_queue_depth(const void *channel);
int32_t tfcd_rehearse(void *teacher, const TfcdModel *models, size_t count, uint64_t steps);
int32_t tfcd_submit(const void *channel, void *teacher, uint32_t permit);
int32_t tfcd_transition(const TfcdGate *old, uint32_t signal, TfcdGate *next);
int32_t tfcd_solve_batch(size_t n, size_t dim, const double *x, const double *s, const double *w,
                         const double *r, const double *bias, double *out);
int32_t tfcd_emit(double *data, size_t n);
#endif
