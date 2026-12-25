#!/usr/bin/env bash
# The last two paths must point to the full rotation archives.
set -euo pipefail
if (( $# == 5 )) && [[ $1 == --verify ]]; then
    paths=("$(realpath -e "$2")" "$(realpath -e "$3")")
    shift 3
elif (( $# != 2 )); then
    echo "usage: bash tools/run_independent_cuts.sh [--verify native.bin.gz dual64.bin.gz] rotation-native.bin.gz rotation-dual64.bin.gz" >&2
    exit 2
fi
prior=("$(realpath -e "$1")" "$(realpath -e "$2")")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/independent-cuts.json
if [[ ! -v paths[0] ]]; then
    out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-cuts.XXXXXXXX")
    out=$(realpath -e "$out")
    echo "Output: $out"
    for run in first second; do
        base="$out/$run"
        python tools/independent_cuts_eval.py "$base"
        paths=("$base/native.bin.gz" "$base/dual64.bin.gz")
        python tools/independent_cuts_scores.py "${paths[@]}" "$base/independent-cuts.json"
        cmp "$base/independent-cuts.json" "$ref"
    done
    for layout in native dual64; do
        cmp "$out/first/$layout.bin.gz" "$out/second/$layout.bin.gz"
    done
fi
python tools/check_independent_cuts.py "${paths[@]}" "${prior[@]}" "$ref"
echo "Compared all independent cuts with both synchronous archives."
