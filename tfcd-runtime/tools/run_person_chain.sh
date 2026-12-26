#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]];then echo 'usage: bash tools/run_person_chain.sh har.zip' >&2;exit 2;fi
har=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_person_chain_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-person-chain.XXXXXXXX")")
echo "Output: $out"
for part in first second;do
    python tools/person_chain_eval.py "$har" "$out/$part"
    python tools/person_chain_scores.py "$out/$part" "$out/$part.json"
    cmp "$out/$part.json" research/evidence/person-chain.json
done
for f in episodes.json episodes.gz;do cmp "$out/first/$f" "$out/second/$f";done
python tools/check_person_chain.py "$har" "$out/first" "$out/first.json"
