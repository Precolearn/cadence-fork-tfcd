/* SPDX-License-Identifier: GPL-3.0-only
 * Four short guarded histories. Only the previous report enters the native API. */
#include "tfcd.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { ROWS = 120, CASES = 4 };
static TfcdModel model;
static double inputs[ROWS][4];
static uint8_t labels[CASES][ROWS];

static void check(int valid, const char *item) {
  if (!valid) {
    fprintf(stderr, "local witness failed at %s\n", item);
    exit(1);
  }
}

static void *arena(unsigned tag) {
  size_t n = tfcd_size(tag);
  check(n && n <= SIZE_MAX - 63, "arena size");
  void *p = aligned_alloc(64, (n + 63) / 64 * 64);
  check(p != NULL, "allocation");
  return p;
}

static void run(const uint8_t answers[ROWS]) {
  const uint64_t span = UINT64_C(1) << 63;
  const uint64_t lease = 8000000;
  void *pipe = arena(0), *actor = arena(1), *worker = arena(2);
  uint64_t filter[3], prior = 2;
  check(!tfcd_initialize(pipe, actor, worker), "initialize");
  check(!tfcd_filter(worker, 1, filter) && filter[0] == 1, "filter");
  for (uint64_t t = 0; t < ROWS; ++t) {
    uint64_t due = 1 + t * 1000000;
    TfcdDecision d = {0};
    TfcdUpdate u = {0};
    check(!tfcd_begin(pipe, actor, &model, inputs[t], t, span, due, due, prior,
                      lease, 1, &d), "observe");
    check(!tfcd_seal(actor, due + 10, lease, 1, &d), "seal");
    check(d.issued <= 1 && d.local <= 1 && d.safe == (t < 2), "action");
    check(tfcd_microstep(pipe, worker, &model, 1, span, 0, &u) == (int)(t > 0),
          "teacher");
    if (t)
      check(u.source == t - 1 && !tfcd_submit(pipe, worker, 1), "schedule");
    check(!tfcd_queue_depth(pipe) && !tfcd_pending(pipe), "drained");
    check(fwrite(&d, sizeof d, 1, stdout) == 1, "record");
    prior = d.issued == answers[t];
  }
  free(pipe);
  free(actor);
  free(worker);
}

int main(void) {
  check(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof model &&
            tfcd_size(4) == 128 && tfcd_size(5) == 64, "ABI");
  check(fread(&model, sizeof model, 1, stdin) == 1, "model");
  check(fread(inputs, sizeof inputs, 1, stdin) == 1, "observations");
  check(fread(labels, sizeof labels, 1, stdin) == 1, "answers");
  check(fgetc(stdin) == EOF && !ferror(stdin), "trailing input");
  for (int i = 0; i < CASES; ++i) {
    for (int j = 0; j < ROWS; ++j)
      check(labels[i][j] <= 1, "answer bit");
    run(labels[i]);
  }
  check(fflush(stdout) == 0, "flush");
  return 0;
}
