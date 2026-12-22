/* SPDX-License-Identifier: GPL-3.0-only
 * Host adapter. No stdio or operating system is required on the device. */
#include "tfcd_brief.h"
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static bool number(const char **p, uintmax_t *out, uintmax_t high, char end) {
    if (**p < '0' || **p > '9') return false;
    char *tail;
    errno = 0;
    *out = strtoumax(*p, &tail, 10);
    if (errno || *tail != end || *out > high) return false;
    *p = tail + 1;
    return true;
}

static bool init(tfcd_brief *device, const char *pos) {
    uintmax_t stamp = 0, saved, stable, seen;
    bool blank = !strncmp(pos, "-1:", 3);
    if (blank) pos += 3;
    else if (!number(&pos, &stamp, INT64_MAX, ':')) return false;
    if (!number(&pos, &saved, INT64_MAX, ':') || !number(&pos, &stable, 255, ':') ||
        !number(&pos, &seen, 255, 0)) return false;
    return tfcd_brief_init(device, sizeof *device, blank ? -1 : (int64_t)stamp, saved,
                           (uint8_t)stable, (uint8_t)seen) == 0;
}

static bool send_bytes(const void *buf, size_t n) {
    return fwrite(buf, 1, n, stdout) == n && fflush(stdout) == 0;
}

static int run(int argc, char **argv) {
    tfcd_brief device;
    uint8_t raw[TFCD_BRIEF_WIDTH], record[TFCD_BRIEF_PACKET];
    if (argc > 2 || tfcd_brief_abi() != TFCD_BRIEF_ABI || tfcd_brief_size() > sizeof device ||
        !init(&device, argc == 1 ? "-1:0:255:255" : argv[1])) return 2;
    if (fread(raw, 1, 8, stdin) != 8 || memcmp(raw, "TFCDI001", 8) ||
        !send_bytes("TFCDB001", 8)) return 3;
    for (;;) {
        size_t n = fread(raw, 1, sizeof raw, stdin);
        if (ferror(stdin) || (n != sizeof raw && (n != 0 || !feof(stdin)))) return 4;
        int32_t size = tfcd_brief_push(&device, n ? raw : NULL, n, record, sizeof record);
        if (size < 0 || (size_t)size > sizeof record || (!n && !size)) return 5;
        if (size && !send_bytes(record, (size_t)size)) return 6;
        if (!n) return 0;
    }
}

int main(int argc, char **argv) {
    int status = run(argc, argv);
    if (status) fprintf(stderr, "tfcd-brief: stopped (%d). Verify source and last durable receipt.\n", status);
    return status;
}
