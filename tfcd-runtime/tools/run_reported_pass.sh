#!/usr/bin/env bash
set -euo pipefail
ref=
if [[ $# == 2 && $1 == --verify ]]; then
    ref=$(realpath -e "$2")
elif [[ $# == 0 || $# == 3 ]]; then
    har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
    motion=$(realpath -e "${2:-$HOME/tfcd-work/motion.zip}")
    phone=$(realpath -e "${3:-$HOME/tfcd-work/wisdm-uci.zip}")
else
    echo 'usage: bash tools/run_reported_pass.sh [har.zip motion.zip wisdm-uci.zip | --verify events.jsonl]' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_reported_pass_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-reported-pass.XXXXXXXX")")
echo "Output: $out"
if [[ -z $ref ]];then
    bash tools/compile.sh
    python tools/witness_route_eval.py "$har" "$motion" "$phone" "$out/source"
    python tools/check_witness_route.py "$har" "$motion" "$phone" "$out/source"
    cmp "$out/source/witness-route.json" research/evidence/witness-route.json
    ref="$out/source/events.jsonl"
fi
for part in first second;do
    python tools/reported_pass_scores.py "$ref" "$out/$part.json"
    cmp "$out/$part.json" research/evidence/reported-pass.json
done
cmp "$out/first.json" "$out/second.json"
python tools/check_reported_pass.py "$ref" "$out/first.json"
