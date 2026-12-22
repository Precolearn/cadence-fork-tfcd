#!/usr/bin/env bash
# Use the local packages previously installed by replay_doors.sh. Offline.
set -euo pipefail
if [[ $# -ne 2 ]]; then
    echo 'Usage: bash tools/replay_reassess.sh MINIGRID_PACKAGES NEW_RESULTS' >&2
    exit 2
fi
pkgs=$(realpath -e -- "$1")
target=$(realpath -m -- "$2")
mkdir -m700 -- "$target"
cd "$(dirname "$0")/.."
export PYGAME_HIDE_SUPPORT_PROMPT=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$pkgs:$PWD/src"
for group in dev full;do
    opts=()
    if [[ $group == dev ]];then opts+=(--development); fi
    for k in 1 2;do
        if [[ $k == 2 ]];then opts+=(--compare "$target/reassess-$group-1/report.json");fi
        name="$target/reassess-$group-$k"
        python -u tools/reassess_eval.py "$name" --times "$name.times" "${opts[@]}" | tee "$name.log"
        python -u tools/reassess_eval.py "$name" --audit "${opts[@]}" | tee "$name.audit"
        cmp "$name/report.json" "research/evidence/reassess-$group-$k.json"
    done
done
echo "Both alphabets, all feedback conditions and every recorded choice matched."
