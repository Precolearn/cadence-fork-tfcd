#!/usr/bin/env bash
# Fixed recipient audit. All selection comparisons are retrospective.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then verify=yes; shift; fi
if [[ $# -gt 1 || ${1:-} == --* ]]; then
    echo "usage: bash tools/run_recipient.sh [--verify] [har.zip]" >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/recipient.json
if [[ $verify == yes ]]; then
    python tools/check_recipient.py "$har" "$ref"
    exit 0
fi
out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-recipients.XXXXXXXX")
out=$(realpath -e "$out")
echo "Output: $out"
for pass in first second; do
    python tools/recipient_eval.py "$har" "$out/$pass"
    cmp "$out/$pass/recipient.json" "$ref"
done
cmp "$out/first/opportunities.bin.gz" "$out/second/opportunities.bin.gz"
python tools/check_recipient.py "$har" "$ref" "$out/first/opportunities.bin.gz"
echo "Two recipient replays and an independent reconstruction match."
