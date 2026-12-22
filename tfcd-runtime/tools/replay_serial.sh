#!/usr/bin/env bash
# Optional offline test. Requires an already configured compiler and virtual machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
command -v qemu-system-arm >/dev/null
command -v readelf >/dev/null
command -v rustc >/dev/null
if [[ $# == 0 ]]; then
    dest=$(mktemp -d)
elif [[ $# == 1 ]]; then
    dest=$(realpath -m -- "$1")
    mkdir -m700 -- "$dest"
else
    echo 'Expected either no argument or a new directory for the two firmware builds' >&2
    exit 2
fi
printf 'Saved local results in %s\n' "$dest"
for n in 1 2;do
   bash tools/serial_m4.sh "$dest/$n"
   python tools/serial_m4.py "$dest/$n"
   python tools/serial_m4.py "$dest/$n" --audit
done
python tools/serial_m4.py "$dest/2" --audit --compare "$dest/1/report.json"
for f in board.elf recording.host; do cmp "$dest/1/$f" "$dest/2/$f"; done
printf 'Same firmware, sensory records and host output. Local WFI counts may differ.\n'
