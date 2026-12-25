#!/usr/bin/env bash
# Repeat all experiments from independently verified inputs without touching live memories.
set -euo pipefail
if [[ $# != 0 && $# != 2 && $# != 3 ]]; then
    echo "usage: bash tools/run_probe_controls.sh [disjoint-events.jsonl personal-events.jsonl [har.zip]]" >&2
    exit 2
fi
har=$(realpath -e "${3:-$HOME/tfcd-work/har.zip}")
if (( $# )); then
    donor=$(realpath -e "$1")
    personal=$(realpath -e "$2")
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-probes.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/check_probe_bound.py
if (( ! $# )); then
    mkdir "$out/control"
    TMPDIR="$out/control" TFCD_TRANSFER=personal bash tools/run_handover.sh
    root=("$out"/control/tfcd-handover.*)
    [[ ${#root[@]} == 1 && -d ${root[0]} ]]
    personal="${root[0]}/personal-first/events.jsonl"
    source=("${root[0]}"/donor/tfcd-reliability.*/disjoint/first/events.jsonl)
    [[ ${#source[@]} == 1 && -f ${source[0]} && -f $personal ]]
    donor=${source[0]}
fi
for run in first second; do
    mkdir "$out/$run"
    for name in requery two_probes probe_clock; do
        folder="$out/$run/$name"
        inputs=("$har" "$donor")
        case "$name" in
            requery) inputs+=("$personal") ;;
            two_probes) inputs+=("$out/$run/requery/events.jsonl") ;;
        esac
        python "tools/${name}_eval.py" "${inputs[@]}" "$folder"
        python "tools/check_$name.py" "${inputs[@]}" "$folder"
        report=${name//_/-}.json
        cmp "$folder/$report" "research/evidence/$report"
        if [[ $run == second ]]; then
            ledger=events.jsonl.gz
            if [[ $name == requery ]]; then ledger=events.jsonl; fi
            cmp "$folder/$ledger" "$out/first/$name/$ledger"
        fi
    done
done
echo "Both probe replays match. No verification of physical outcomes."
