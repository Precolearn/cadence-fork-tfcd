#!/usr/bin/env bash
# Run after tools/compile.sh, with GCC's AddressSanitizer and UBSan.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -f -- "$out/audit" && rmdir -- "$out"' EXIT
gcc -std=c11 -O1 -g -Werror -Wall -Wextra -fno-fast-math -ffp-contract=off \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie \
  native/mesh.c native/mesh_audit.c -Lsrc/tfcd -Wl,-rpath,"$PWD/src/tfcd" -l:libtfcd_s1.so -lm -o "$out/audit"
"$out/audit"
