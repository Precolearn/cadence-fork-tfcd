#!/usr/bin/env bash
# Optional replay target. All code and UART I/O are inside QEMU, not a hardware flash tool.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 2 || -e "$1" || ( $2 != normal && $2 != probe ) ]]; then echo 'Usage: bash tools/onboard_m4.sh NEW_DIRECTORY normal|probe' >&2; exit 2; fi
mkdir -m700 "$1"
d=$(realpath "$1")
target=thumbv7em-none-eabi
f=(--edition=2021 --target="$target" -C target-cpu=cortex-m4
   -C panic=abort -C opt-level=s -C overflow-checks=yes -C codegen-units=1
   --remap-path-prefix "$PWD"=/tfcd)
rustc -Vv | tee "$d/compiler.txt"
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_imu sensor/src/lib.rs -o "$d/libtfcd_imu.rlib"
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_edge edge/src/lib.rs \
    --extern "tfcd_imu=$d/libtfcd_imu.rlib" -o "$d/libtfcd_edge.rlib"
rustc "${f[@]}" --crate-type=rlib --crate-name=tfcd_brief brief/src/lib.rs \
    --extern "tfcd_imu=$d/libtfcd_imu.rlib" --extern "tfcd_edge=$d/libtfcd_edge.rlib" \
    -L "dependency=$d" -o "$d/libtfcd_brief.rlib"
extra=()
if [[ $2 == probe ]]; then extra+=(--cfg acknowledge); fi
printf '%s\n' "$2" > "$d/mode.txt"
rustc "${f[@]}" "${extra[@]}" --crate-type=rlib --crate-name=tfcd_onboard brief/onboard/lib.rs \
    --extern "tfcd_brief=$d/libtfcd_brief.rlib" --extern "tfcd_edge=$d/libtfcd_edge.rlib" \
    -L "dependency=$d" -o "$d/libtfcd_onboard.rlib"
# Reuse the existing UART driver unchanged. Its encoder interface (named
# tfcd_brief in the driver) is supplied by the wrapper built above.
rustc "${f[@]}" --crate-type=bin --crate-name=tfcd_onboard_uart brief/m4/main.rs \
    --extern "tfcd_brief=$d/libtfcd_onboard.rlib" \
    --extern "tfcd_edge=$d/libtfcd_edge.rlib" -L "dependency=$d" -C lto=fat \
    -C link-arg=-Tbrief/m4/board.ld -C "link-arg=-Map=$d/board.map" -o "$d/board.elf"
readelf -h -A -SW "$d/board.elf" > "$d/elf.txt"
readelf -Ws "$d/board.elf" > "$d/symbols.txt"
sha256sum "$d/board.elf"
grep -E 'Machine:|vectors |ARM.exidx |text |rodata |sample |data |bss ' "$d/elf.txt"
