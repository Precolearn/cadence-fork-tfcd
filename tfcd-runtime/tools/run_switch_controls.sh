#!/usr/bin/env bash
# Matched switches, direction, and confirmation. Offline comparisons only.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then verify=yes; shift; fi
if [[ $# -gt 1 || ${1:-} == --* ]]; then
    echo "usage: bash tools/run_switch_controls.sh [--verify] [har.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
names=(switch_pair switch_direction recent_confirmation confirmation_repeat)
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
if [[ $verify == yes ]]; then
    for study in "${names[@]}"; do
        python "tools/check_$study.py" "$har" "research/evidence/${study//_/-}.json"
    done
    echo "Verified all four matched HAR comparisons."
    exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-switch.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
for pass in first second; do
    mkdir "$out/$pass"
    for study in "${names[@]}"; do
        stem="${study//_/-}.json"
        path="$out/$pass/$study"
        python "tools/${study}_eval.py" "$har" "$path"
        if [[ $study != confirmation_repeat || $pass == second ]]; then
            python "tools/check_$study.py" "$har" "$path/$stem"
        fi
        cmp "$path/$stem" "research/evidence/$stem"
        if [[ $pass == second ]]; then cmp "$path/$stem" "$out/first/$study/$stem"; fi
    done
done
echo "Two identical HAR replays. No production controller or hardware setting changed."
