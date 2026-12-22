#!/usr/bin/env bash
# Rebuild into a fresh local directory. No installation, package download or hardware access.
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: bash tools/onboard_native.sh NEW_OUTPUT_DIRECTORY" >&2; exit 2; fi
d=$(realpath -m -- "$1")
mkdir -m700 -- "$d"
cd "$(dirname "$0")/.."
rustfmt --edition 2021 --check brief/onboard/lib.rs brief/onboard/feed.rs
f=(--edition=2021 -D warnings -C overflow-checks=yes -C opt-level=3 -C codegen-units=1
   --remap-path-prefix "$PWD"=/tfcd -L "dependency=$d")
rustc "${f[@]}" --test brief/onboard/model.rs -o "$d/model-check"
"$d/model-check"
f+=(-C panic=abort)
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_imu sensor/src/lib.rs -o "$d/libtfcd_imu.rlib"
imu=("--extern" "tfcd_imu=$d/libtfcd_imu.rlib")
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_edge edge/src/lib.rs \
    "${imu[@]}" -o "$d/libtfcd_edge.rlib"
f+=(--extern "tfcd_edge=$d/libtfcd_edge.rlib")
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_brief brief/src/lib.rs \
    "${imu[@]}" -o "$d/libtfcd_brief.rlib"
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_onboard brief/onboard/lib.rs \
    --extern "tfcd_brief=$d/libtfcd_brief.rlib" -o "$d/libtfcd_onboard.rlib"
rustc "${f[@]}" --crate-type=staticlib --crate-name=tfcd_stream brief/onboard/feed.rs \
    --extern "tfcd_onboard=$d/libtfcd_onboard.rlib" -o "$d/libstream.a"
gcc -std=c11 -O2 -Wall -Wextra -Werror -static brief/onboard/feed.c "$d/libstream.a" -o "$d/tfcd-onboard-send"
printf 'Built %s/tfcd-onboard-send\n' "$d"
