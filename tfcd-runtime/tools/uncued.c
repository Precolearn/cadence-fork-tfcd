/* SPDX-License-Identifier: GPL-3.0-only
 * Independent wire replay for the explicit and unprompted return controls. */
#include "tfcd.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WORDS = 8192, TRAIN = 420, TEST = 120 };
static const uint64_t lease = 8000000, span = UINT64_C(1) << 63;
static double history[TRAIN][4], revisit[TEST][4];
static uint8_t answer[TRAIN], old[TEST];
static TfcdModel founder;
static uint64_t image[WORDS], probe[WORDS];

typedef struct {
  void *pipe, *actor, *teacher;
} Host;

static void require(int ok, const char *why) {
  if (!ok) {
    fprintf(stderr, "uncued replay failed at %s\n", why);
    exit(2);
  }
}

static void load(void *ptr, size_t n) {
  require(fread(ptr, 1, n, stdin) == n, "fixture");
}

static void send_record(const void *ptr, size_t n) {
  require(fwrite(ptr, 1, n, stdout) == n, "output");
}

static void *alloc_arena(unsigned tag) {
  size_t n = tfcd_size(tag);
  void *ptr = aligned_alloc(64, (n + 63) / 64 * 64);
  require(n && ptr, "allocation");
  return ptr;
}

static Host start(int guard) {
  Host h = {alloc_arena(0), alloc_arena(1), alloc_arena(2)};
  require(!tfcd_initialize(h.pipe, h.actor, h.teacher), "initialize");
  if (guard) {
    uint64_t filter[3];
    require(!tfcd_filter(h.teacher, 1, filter) && filter[0] == 1, "guard");
  }
  return h;
}

static void release(Host h) {
  free(h.pipe);
  free(h.actor);
  free(h.teacher);
}

static size_t save(Host h, uint64_t *to) {
  int n = tfcd_checkpoint(h.pipe, h.actor, h.teacher, to, WORDS, 0);
  require(n > 5 && n <= WORDS, "checkpoint");
  return (size_t)n;
}

static Host restore(size_t n) {
  Host h = start(0);
  memcpy(probe, image, n * 8);
  require(tfcd_checkpoint(h.pipe, h.actor, h.teacher, probe, n, 1) == (int)n,
          "restore");
  require(save(h, probe) == n && !memcmp(probe, image, n * 8), "round trip");
  return h;
}

static TfcdDecision step(Host h, int mode, const double x[4], uint64_t t,
                         int last, int level) {
  uint64_t due = 1 + 1000000 * t;
  TfcdDecision d = {0};
  TfcdUpdate u = {0};
  require(!tfcd_begin(h.pipe, h.actor, &founder, x, t, span, due, due, last,
                      lease, 1, &d),
          "begin");
  require(!tfcd_seal(h.actor, due + 10, lease, 1, &d), "seal");
  require(d.stage <= 2 && d.context < 8 && d.issued < 2 && d.local < 2 &&
              d.safe != TFCD_DETACHED,
          "decision");
  require(tfcd_microstep(h.pipe, h.teacher, &founder, 1, span, 0, &u) ==
              (int)(t != 0),
          "consume");
  if (t) {
    require(u.source == t - 1 && !tfcd_submit(h.pipe, h.teacher, 1),
            "publication");
  }
  int budget = (mode == 1) ? 1 : ((mode == 2 && level == 2) ? 4 : 0);
  if (budget) {
    int status = tfcd_rehearse(h.teacher, &founder, 1, budget);
    require(status == 0 || status == 2, "rehearse");
  }
  require(!tfcd_queue_depth(h.pipe) && !tfcd_pending(h.pipe), "drained");
  send_record(&d, sizeof d);
  send_record(&u, sizeof u);
  return d;
}

static void returns(int mode, size_t n, int last, int level) {
  static const int limits[] = {0, 1, 8, 16};
  for (int rule = 0; rule < 2; ++rule) {
    for (int j = 0; j < 4; ++j) {
      Host run = n ? restore(n) : start(mode == 2);
      int report = last, prior = level;
      for (int i = 0; i < TEST; ++i) {
        TfcdDecision d =
            step(run, mode, revisit[i], (n ? TRAIN : 0) + i, report, prior);
        report = ((int)d.issued == (old[i] ^ rule)) ^ (i < limits[j]);
        prior = (int)d.stage;
      }
      release(run);
    }
  }
}

static uint8_t bank[TEST][8];
static uint64_t settled[WORDS];

static void scan_contexts(Host h, int q, TfcdDecision d) {
  size_t n = save(h, settled);
  for (int k = 0; k < 8; ++k) {
    int v = tfcd_recall(h.actor, &founder, revisit[q], k);
    require(v == -1 || v == 0 || v == 1, "bank value");
    if (q == 0) {
      for (int i = 0; i < TEST; ++i) {
        int z = tfcd_recall(h.actor, &founder, revisit[i], k);
        require((z == -1 && v == -1) || (v >= 0 && (z == 0 || z == 1)),
                "bank coverage");
        bank[i][k] = (uint8_t)z;
      }
    }
    require(bank[q][k] == (uint8_t)v, "inconsistent fixed readout");
  }
  require(bank[q][d.context] == d.issued, "selected context");
  require(save(h, probe) == n && !memcmp(probe, settled, n * 8),
          "post-settlement recall mutation");
}

static void trial(int mode, int inspect) {
  Host h = start(mode == 2);
  unsigned cue[3] = {0};
  int last = 2, level = 0;
  size_t n = 0;
  for (int j = 0; j < TRAIN; ++j) {
    double v[4];
    for (int k = 0; k < 4; ++k) {
      v[k] = history[j][j < 300 ? k : (k + 2) % 4];
    }
    TfcdDecision d = step(h, mode, v, j, last, level);
    level = (int)d.stage;
    last = d.issued == answer[j];
    if (j == 150)
      cue[0] = d.context;
    if (j == 290)
      cue[1] = d.context;
    if (j == 419)
      cue[2] = d.context;
    if (j == 159 || j == 299 || j == 419) {
      n = save(h, image);
      uint32_t size = (uint32_t)(8 * n);
      send_record(&size, 4);
      send_record(image, size);
      if (mode == 2) {
        release(h);
        h = restore(n);
      }
    }
  }
  for (int i = 0; i < TEST; ++i) {
    for (int k = 0; k < 3; ++k) {
      int a = tfcd_recall(h.actor, &founder, revisit[i], cue[k]);
      require(a == 0 || a == 1, "frozen context");
      uint8_t action = (uint8_t)a;
      send_record(&action, 1);
    }
    Host one = restore(n);
    TfcdDecision d = step(one, mode, revisit[i], TRAIN, last, level);
    if (inspect)
      scan_contexts(one, i, d);
    release(one);
  }
  require(save(h, probe) == n && !memcmp(probe, image, n * 8),
          "recall mutation");
  release(h);
  returns(mode, n, last, level);
  if (inspect)
    send_record(bank, sizeof bank);
}

int main(int argc, char **argv) {
  int inspect = argc == 2 && !strcmp(argv[1], "--bank");
  require(argc == 1 || inspect || (argc == 2 && !strcmp(argv[1], "--fresh")),
          "arguments");
  require(tfcd_abi() == TFCD_ABI && tfcd_size(3) == sizeof founder &&
              tfcd_size(4) == 128 && tfcd_size(5) == 64,
          "ABI");
  load(&founder, sizeof founder);
  load(history, sizeof history);
  load(answer, sizeof answer);
  load(revisit, sizeof revisit);
  load(old, sizeof old);
  require(getc(stdin) == EOF && !ferror(stdin), "trailing input");
  for (int j = 0; j < TRAIN; ++j)
    require(answer[j] < 2, "training label");
  for (int j = 0; j < TEST; ++j)
    require(old[j] < 2, "query label");
  for (int mode = 0; mode < 3; ++mode)
    if (argc == 1 || inspect)
      trial(mode, inspect);
    else
      returns(mode, 0, 2, 0);
  require(fflush(stdout) == 0, "flush");
  return 0;
}
