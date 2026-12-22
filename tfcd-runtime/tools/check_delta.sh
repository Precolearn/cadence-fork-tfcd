#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../native"
audit=$(mktemp)
trap 'rm -f -- "$audit"' EXIT
gcc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie \
    pulse_delta.c delta_audit.c -lm -o "$audit"
ASAN_OPTIONS=detect_leaks=1 "$audit"
