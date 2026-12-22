#!/usr/bin/env bash
# No peripheral access. Run prepare + pilot, quick, and optionally full with exact clock inputs.
set -euo pipefail
if [[ $# != 2 || ( $2 != quick && $2 != full ) ]];then
    echo 'Usage: bash tools/onboard_run.sh DIRECTORY_WITH_INPUT_AND_BRIEF_REPORTS quick|full' >&2
    exit 2
fi
root=$(realpath -e -- "$1")
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
board="$root/onboard-board"
for f in input/input.json pages-compact-1/report.json brief-clock-pilot/report.json brief-clock-quick/report.json;do
    test -f "$root/$f" || { echo "Missing $root/$f" >&2; exit 1; }
done
for folder in "$board" "$root"/onboard-{clock-{pilot,quick,full},quiet};do
    test ! -e "$folder" || { echo "Already exists: $folder" >&2; exit 1; }
done
bash tools/replay_onboard.sh "$board"
quiet=(python -u tools/onboard_quiet.py "$root" "$board/normal-1" "$board/host/tfcd-onboard-send"
       "$root/brief-clock-quick/report.json" "$root/onboard-quiet")
clock=(python -u tools/onboard_clock.py "$root" "$board/probe-1")
"${clock[@]}" "$root/brief-clock-pilot/report.json" "$root/onboard-clock-pilot" pilot
"${quiet[@]}"
for stage in quick full;do
    if [[ $stage == full && $2 == quick ]];then break;fi
    path="$root/onboard-clock-$stage"
    "${clock[@]}" "$root/brief-clock-quick/report.json" "$path" "$stage"
    "${quiet[@]}" --compare "$path/report.json"
done
