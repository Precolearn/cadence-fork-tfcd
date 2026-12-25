#!/usr/bin/env bash
# Repeatable offline comparisons across the three existing sit/stand archives.
set -euo pipefail
if [[ $# != 0 && $# != 3 ]]; then
    echo "usage: bash tools/run_witness_route.sh [har.zip motion.zip wisdm-uci.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
motion=$(realpath -e "${2:-$HOME/tfcd-work/motion.zip}")
phone=$(realpath -e "${3:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-witness-route.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
study=${TFCD_STUDY:-witness-route}
options=()
name=${study//-/_}
case "$study" in
    witness-route) events=events.jsonl ;;
    locality) events=events.jsonl.gz ;;
    projection) events=events.jsonl.gz; name=locality; options=(--projection) ;;
    *) echo "TFCD_STUDY must be witness-route, locality or projection" >&2; exit 2 ;;
esac
for run in first second; do
    bash tools/compile.sh
    python "tools/${name}_eval.py" "$har" "$motion" "$phone" "$out/$run" "${options[@]}"
    python "tools/check_${name}.py" "$har" "$motion" "$phone" "$out/$run" "${options[@]}"
    if [[ $study == projection ]]; then
        python tools/authority_eval.py "$out/$run/$events"
    fi
done
for name in "$events" "$study.json"; do
    cmp "$out/first/$name" "$out/second/$name"
done
cmp "$out/first/$study.json" "research/evidence/$study.json"
echo "Decision evidence reproduced. Research thresholds are separate."
