#!/usr/bin/env bash
# Verify the six held-out comparisons. Raw files are never modified.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# >= 2 && $# <= 4 )) || { echo 'expected ledger directory and optional HAR and WISDM' >&2;exit 2; }
    verify=yes
    folder=$(realpath -e "$2")
    shift 2
elif (( $# > 2 )); then
    echo 'usage: bash tools/run_qualified_check.sh [--verify directory] [har.zip [wisdm-uci.zip]]' >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
archive=$(realpath -e "${2:-$HOME/tfcd-work/wisdm-uci.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}" PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/qualified-check.json
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-qualified.XXXXXXXX")")
    echo "Output: $out"
    for pass in first second; do
        python tools/qualified_check_eval.py "$har" "$archive" "$out/$pass"
        python tools/qualified_check_scores.py "$out/$pass"
        cmp "$out/$pass/qualified-check.json" "$ref"
    done
    for name in har-345 har-369 phone watch phone-new watch-new; do
        cmp "$out/first/$name.bin.gz" "$out/second/$name.bin.gz"
    done
    cmp "$out/first/selection.json" "$out/second/selection.json"
    cmp "$out/first/trace.json" "$out/second/trace.json"
    folder="$out/first"
fi
cmp "$folder/qualified-check.json" "$ref"
python tools/check_qualified_check.py "$har" "$archive" "$folder"
echo "Reproduced all six held-out cohorts. See the separate score and cost criteria for each group."
