#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -ge 3 ]];then
    saved=$(realpath -e "$2")
    confirmation=$(realpath -e "$3")
    shift 3
fi
(( $# <= 1 )) || { echo 'usage: bash tools/run_switch_outage.sh [--verify tape confirmation] [har.zip]' >&2;exit 2; }
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_switch_outage_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-switch-outage.XXXXXXXX")")
echo "Output: $out"
if [[ -z $saved ]];then
    confirmation="$out/confirmation"
    python tools/switch_confirm_eval.py "$har" "$confirmation" --workers "$workers"
    cmp "$confirmation/switch-confirm.json" research/evidence/switch-confirm.json
    for run in first second;do
        python tools/switch_outage_eval.py "$har" "$out/$run" --workers "$workers"
        python tools/switch_outage_scores.py "$out/$run" "$har" "$confirmation" "$out/$run.json"
        cmp "$out/$run.json" research/evidence/switch-outage.json
    done
    for file in now.gz late.gz segments.json;do cmp "$out/first/$file" "$out/second/$file";done
    saved="$out/first"
fi
python tools/switch_outage_scores.py "$saved" "$har" "$confirmation" "$out/checked.json"
cmp "$out/checked.json" research/evidence/switch-outage.json
python tools/check_switch_outage.py "$har" "$saved" "$out/checked.json" --workers "$workers"
