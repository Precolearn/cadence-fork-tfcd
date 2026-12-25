#!/usr/bin/env bash
# Reuse a verified donor trace, or reconstruct it twice from the existing archives.
set -euo pipefail
if (( $# > 2 )); then
    echo "usage: bash tools/run_handover.sh [disjoint-events.jsonl [har.zip]]" >&2
    exit 2
fi
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
if (( $# > 0 )); then donor=$(realpath -e "$1"); fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
studies=(handover quota substitution personal)
if [[ -n ${TFCD_TRANSFER:-} ]]; then
    case "$TFCD_TRANSFER" in
        handover|quota|substitution|personal) studies=("$TFCD_TRANSFER") ;;
        *) echo "Unknown transfer control" >&2; exit 2 ;;
    esac
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-handover.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
if (( ! $# )); then
    mkdir "$out/donor"
    TMPDIR="$out/donor" TFCD_STUDY=disjoint bash tools/run_reliability.sh
    sources=("$out"/donor/tfcd-reliability.*/disjoint/first/events.jsonl)
    [[ ${#sources[@]} == 1 && -f ${sources[0]} ]]
    donor=${sources[0]}
fi
for study in "${studies[@]}"; do
    name=$study
    flags=()
    workers=(--workers "${TFCD_WORKERS:-2}")
    case "$study" in
        quota) name=handover; flags=(--quota) ;;
        personal) workers=() ;;
    esac
    for run in first second; do
        folder="$out/$study-$run"
        python "tools/${name}_eval.py" "$har" "$donor" "$folder" "${workers[@]}" "${flags[@]}"
        python "tools/check_$name.py" "$har" "$donor" "$folder" "${flags[@]}"
        if [[ $study == substitution ]]; then
            python tools/availability_eval.py "$har" "$folder/events.jsonl"
        fi
    done
    for file in events.jsonl "$study.json"; do
        cmp "$out/$study-first/$file" "$out/$study-second/$file"
    done
    cmp "$out/$study-first/$study.json" "research/evidence/$study.json"
    echo "Reproduced $study"
done
echo "All transfer comparisons match. No physical approval."
