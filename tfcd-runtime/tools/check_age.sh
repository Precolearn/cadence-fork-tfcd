#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../native"
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/age" "$tmp/observer.o" && rmdir -- "$tmp"' EXIT
flags=(-std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
gcc "${flags[@]}" -c age.c -o "$tmp/observer.o"
if nm -u "$tmp/observer.o" | grep -E '(alloc|free|lock|fopen|read|write)'; then
    printf 'Unexpected dependency in observer\n' >&2
    exit 1
fi
gcc "${flags[@]}" -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
    -no-pie age.c age_audit.c -lm -o "$tmp/age"
ASAN_OPTIONS=detect_leaks=1 "$tmp/age"
