/* SPDX-License-Identifier: GPL-3.0-only */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int onboard_run(const uint8_t *, size_t);

int onboard_input(uint8_t *buf, size_t n) {
    size_t count = fread(buf, 1, n, stdin);
    if (ferror(stdin)) return -1;
    if (count == n) return 1;
    return count == 0 && feof(stdin) ? 0 : -1;
}

int onboard_output(const uint8_t *buf, size_t n) {
    return fwrite(buf, 1, n, stdout) == n && fflush(stdout) == 0;
}

int main(int argc, char **argv) {
    if (argc != 1 && argc != 2) return 2;
    const char *arg = argc == 2 ? argv[1] : "-1:0:255:255";
    int status = onboard_run((const uint8_t *)arg, strlen(arg));
    if (status) fprintf(stderr, "onboard sender stopped (%d). Check the last saved position.\n", status);
    return status;
}
