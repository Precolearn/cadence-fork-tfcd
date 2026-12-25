#!/usr/bin/env bash
# One continuous native prefix vs hourly restores. No physical clock or hardware approval.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-endurance.XXXXXXXX")
out=$(realpath -e "$out")
printf 'Logical state replay in %s\n' "$out"
printf '%s  %s\n' 42f2849647475c2bf7c02b246127d160da1ebe5ee2ae0dc2245dd92b34fbf62d research/ENDURANCE_PROTOCOL.md | sha256sum -c -
bash tools/compile.sh
wrap=()
for symbol in malloc calloc realloc aligned_alloc posix_memalign free pthread_mutex_lock; do
    wrap+=("-Wl,--wrap=$symbol")
done
data="$PWD/src/tfcd/data"
for run in first second; do
    folder="$out/$run"
    mkdir "$folder"
    cargo build --manifest-path native/Cargo.toml --locked --offline --release --target-dir "$folder/build"
    gcc -std=c11 -O3 -Werror -Wall -Wextra -fno-fast-math -static -Inative tools/state_endurance.c \
        "$folder/build/release/libtfcd_s1.a" "${wrap[@]}" -lm -pthread -ldl -o "$folder/check"
    (cd "$folder" && ./check "$data/models.bin" "$data/inputs.bin" | tee hours.txt)
    python tools/check_endurance.py "$folder"
done
for file in steps.bin states.bin hours.txt endurance.json; do
    cmp "$out/first/$file" "$out/second/$file"
done
cmp "$out/first/endurance.json" research/evidence/endurance.json
echo "Both logical runs reproduced. No hardware qualification."
