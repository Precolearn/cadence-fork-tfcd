#!/usr/bin/env bash
# Optional QEMU run. No network access, flashing, real peripherals or installation.
set -euo pipefail
if [[ $# != 1 ]];then echo 'Usage: bash tools/replay_onboard.sh NEW_DIRECTORY' >&2;exit 2;fi
dest=$(realpath -m -- "$1")
mkdir -m700 -- "$dest"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
command -v qemu-system-arm >/dev/null
bash tools/onboard_native.sh "$dest/host" | tee "$dest/native.log"
for mode in normal probe;do
    for n in 1 2;do
        tag="$mode-$n"
        bash tools/onboard_m4.sh "$dest/$tag" "$mode" | tee "$dest/$tag.build"
        python -u tools/onboard_m4.py "$dest/$tag" --native "$dest/host/tfcd-onboard-send" | tee "$dest/$tag.log"
        python tools/onboard_m4.py "$dest/$tag" --compare "$dest/$mode-1/report.json"
        cmp "$dest/$tag/board.elf" "$dest/$mode-1/board.elf"
        cmp "$dest/$tag/recording.native" "$dest/normal-1/recording.native"
    done
done
python tools/onboard_m4.py "$dest/normal-1" --compare "$dest/probe-1/report.json"
echo 'All four firmware builds and both output streams agreed.'
