#!/usr/bin/env bash
# Offline comparisons. A reproduced failed research gate is not a test failure.
set -euo pipefail
if [[ $# != 0 && $# != 2 ]]; then
    echo "usage: bash tools/run_reliability.sh [har.zip motion.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
case "${TFCD_STUDY:-}" in
    ""|reference|physical-reference|scope|return)
        motion=$(realpath -e "${2:-$HOME/tfcd-work/motion.zip}") ;;
esac
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-reliability.XXXXXXXX")
out=$(realpath -e "$out")
workers=${TFCD_WORKERS:-4}
studies=(context-lock capacity reference physical-reference quorum late-audit confirmed paired scope spacing return startup origins disjoint)
if [[ -n ${TFCD_STUDY:-} ]]; then
    if [[ " ${studies[*]} " != *" $TFCD_STUDY "* || $TFCD_STUDY == *" "* ]]; then
        echo "Unknown comparison $TFCD_STUDY" >&2
        exit 2
    fi
    studies=("$TFCD_STUDY")
fi
echo "Output: $out"
bash tools/compile.sh
for study in "${studies[@]}"; do
    for run in first second; do
        folder="$out/$study/$run"
        echo "Running $study ($run)"
        case "$study" in
            context-lock|capacity)
                name=${study//-/_}
                python "tools/${name}_eval.py" "$har" "$folder"
                python "tools/check_${name}.py" "$har" "$folder"
                ;;
            reference|physical-reference|scope|return)
                name=${study}_eval
                if [[ $study == physical-reference ]]; then name=physical_reference; fi
                python "tools/$name.py" "$har" "$motion" "$folder"
                python "tools/check_${study//-/_}.py" "$folder" "$har" "$motion"
                ;;
            quorum)
                python tools/quorum_eval.py "$folder" --workers "$workers"
                python tools/quorum_scores.py "$folder"
                python tools/check_quorum.py "$folder"
                python tools/triplet_comparison.py "$folder"
                ;;
            late-audit)
                python tools/late_audit_eval.py "$folder" --workers "$workers"
                python tools/check_late_audit.py "$folder" --workers "$workers"
                ;;
            confirmed)
                python tools/confirmed_eval.py "$folder" --workers "$workers"
                python tools/check_confirmed.py "$folder"
                ;;
            spacing|startup)
                python tools/spacing_eval.py "$har" "$folder" --workers "$workers" --study "$study"
                python tools/check_spacing.py "$har" "$folder" --workers "$workers" --study "$study"
                ;;
            paired|origins|disjoint)
                python "tools/${study}_eval.py" "$har" "$folder" --workers "$workers"
                python "tools/check_${study}.py" "$har" "$folder" --workers "$workers"
                ;;
        esac
    done
    files=(events.jsonl "$study.json")
    if [[ $study == capacity ]]; then files+=(repeated.txt); fi
    if [[ $study == quorum ]]; then files+=(triplet.json); fi
    for name in "${files[@]}"; do
        cmp "$out/$study/first/$name" "$out/$study/second/$name"
        if [[ $name == *.json ]]; then
            cmp "$out/$study/first/$name" "research/evidence/$name"
        fi
    done
    echo "Reproduced $study"
done
echo "All offline comparisons match. No physical approval."
