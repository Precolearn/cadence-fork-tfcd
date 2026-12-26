#!/usr/bin/env bash
set -euo pipefail
saved=
if [[ ${1:-} == --verify && $# -eq 2 ]];then
    saved=$(realpath -e "$2")
    shift 2
fi
(( $# == 0 )) || { echo 'usage: bash tools/run_vote_state.sh [--verify sites_dir]' >&2;exit 2; }
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
workers=${TFCD_WORKERS:-2}
[[ "$workers" =~ ^[1-8]$ ]] || { echo 'TFCD_WORKERS must be 1 to 8' >&2;exit 2; }
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_vote_state_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-vote-state.XXXXXXXX")")
echo "Output: $out"
for part in first second;do
    input=$saved
    if [[ -z $input ]];then
        input="$out/$part"
        python tools/mode_site_eval.py "$input" --workers "$workers"
    fi
    python tools/vote_state_scores.py "$input" "$out/$part.json"
    cmp "$out/$part.json" research/evidence/vote-state.json
done
if [[ -z $saved ]];then
    for f in sites.json sites.gz;do cmp "$out/first/$f" "$out/second/$f";done
fi
python tools/check_vote_state.py "$input" "$out/second.json"
