#!/usr/bin/env bash
# Compare feedback channels on the same input sequence. No device actions.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then verify=yes; shift; fi
if [[ $# -gt 1 || ${1:-} == --* ]]; then
    echo "usage: bash tools/run_attribution.sh [--verify] [har.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_attribution_bound.py
ref=research/evidence/attribution.json
if [[ $verify == yes ]]; then
    python tools/check_attribution.py "$har" "$ref"
    exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-attribution.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
for pass in first second; do
    python tools/attribution_eval.py "$har" "$out/$pass"
    cmp "$out/$pass/attribution.json" "$ref"
done
python tools/check_attribution.py "$har" "$ref"
echo "Two action attribution replays and an independent reconstruction match."
