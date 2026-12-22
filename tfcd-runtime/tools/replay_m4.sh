#!/usr/bin/env bash
# Optional offline test. Requires an already configured compiler and virtual machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
command -v qemu-system-arm >/dev/null
command -v readelf >/dev/null
command -v rustc >/dev/null
dest=$(mktemp -d)
printf 'Saved local results in %s\n' "$dest"
for n in 1 2;do
   bash tools/edge_m4.sh "$dest/$n"
   python tools/edge_m4.py "$dest/$n"
   python tools/edge_m4.py "$dest/$n" --audit
done
for f in board.elf host.bin uart.bin report.json; do cmp "$dest/1/$f" "$dest/2/$f"; done
printf 'Same firmware, UART stream, host reference and report\n'
