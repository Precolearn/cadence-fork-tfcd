/* SPDX-License-Identifier: GPL-3.0-only
 * Independent 680-step fallback capture. Stream one batch at a time. */
#include "tfcd.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 680, WORLDS = 8, FOUNDERS = 20 };
static TfcdModel models[FOUNDERS];
static double inputs[N][4];
static uint8_t labels[WORLDS][N], local[WORLDS][N];

static void require(int ok, const char *message) {
  if (!ok) {
    fprintf(stderr, "reserve replay failed at %s\n", message);
    exit(EXIT_FAILURE);
  }
}

static void *acquire(unsigned kind) {
  size_t n = tfcd_size(kind);
  require(n > 0 && n < SIZE_MAX - 63, "arena");
  void *p = aligned_alloc(64, (n + 63) & ~(size_t)63);
  require(p != NULL, "allocation");
  return p;
}

static void trial(unsigned i, unsigned w) {
  const uint64_t each = UINT64_C(1) << 63, tau = 8000000;
  uint64_t reward = 2, filter[3];
  void *pipe = acquire(0), *actor = acquire(1), *teacher = acquire(2);
  require(!tfcd_initialize(pipe, actor, teacher), "initialize");
  require(!tfcd_filter(teacher, 1, filter) && filter[0] == 1, "guard");
  for (uint64_t t = 0; t < N; ++t) {
    uint64_t when = 1 + 1000000 * t;
    TfcdDecision frame = {0};
    TfcdUpdate step = {0};
    require(!tfcd_begin(pipe, actor, &models[i], inputs[t], t, each, when, when,
                        reward, tau, 1, &frame), "begin");
    require(!tfcd_seal(actor, when + 10, tau, 1, &frame), "seal");
    require(frame.local < 2 && frame.issued < 2 && frame.safe == (t < 2), "action");
    require(tfcd_microstep(pipe, teacher, &models[i], 1, each, 0, &step) == (t > 0),
            "feedback");
    if (t) require(step.source == t - 1 && !tfcd_submit(pipe, teacher, 1), "order");
    require(labels[w][t] <= 1, "label");
    local[w][t] = (uint8_t)frame.local;
    reward = (frame.issued == labels[w][t]);
  }
  free(teacher);
  free(actor);
  free(pipe);
}

int main(void) {
  require(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof(TfcdModel), "abi");
  require(fread(models, sizeof models, 1, stdin) == 1, "models");
  int index;
  while ((index = fgetc(stdin)) != EOF) {
    require(index >= 0 && index < FOUNDERS, "founder");
    require(fread(inputs, sizeof inputs, 1, stdin) == 1, "readings");
    require(fread(labels, sizeof labels, 1, stdin) == 1, "labels");
    for (unsigned w = 0; w < WORLDS; ++w) trial((unsigned)index, w);
    require(fwrite(local, sizeof local, 1, stdout) == 1 && fflush(stdout) == 0, "output");
  }
  require(!ferror(stdin), "read");
  return 0;
}
