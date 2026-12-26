#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 4 ]];then
    saved=$(realpath -e "$2")
    previous=$(realpath -e "$3")
    extra=$(realpath -e "$4")
    shift 4
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_support_table.sh [--verify tape previous extra] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_support_table_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-support-table.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    previous="$out/previous"
    extra="$out/extra"
    python tools/disagreement_route_eval.py "$har" "$previous" --workers "$workers"
    python tools/zero_point_eval.py "$har" "$extra" --workers "$workers"
fi
for run in first second;do
    python tools/support_table_select.py "$previous" "$extra" "$out/$run-choice.json"
done
cmp "$out/first-choice.json" "$out/second-choice.json"
choice="$out/first-choice.json"
if [[ -z $saved ]];then
    for run in first second;do
        python tools/support_table_eval.py "$choice" "$har" "$out/$run" --workers "$workers"
        python tools/support_table_scores.py "$previous" "$extra" "$choice" "$out/$run" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/support-table.json
    done
    for file in proposals.gz groups.json;do cmp "$out/first/$file" "$out/second/$file";done
    saved="$out/first"
fi
python tools/support_table_scores.py "$previous" "$extra" "$choice" "$saved" "$out/checked.json"
cmp "$out/checked.json" research/evidence/support-table.json
python tools/check_support_table.py "$previous" "$extra" "$choice" "$saved" "$out/checked.json"
python tools/check_support_replay.py "$har" "$saved" "$choice" --workers "$workers"
