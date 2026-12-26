#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]];then echo 'usage: bash tools/run_learned_correction.sh har.zip' >&2;exit 2;fi
har=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
python tools/check_learned_correction_bound.py
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-learned-correction.XXXXXXXX")")
echo "Output: $out"
for part in first second;do
    prior="$out/$part-prior.json"
    python tools/learned_correction_eval.py "$har" "$prior"
    cmp "$prior" research/evidence/learned-correction-prior.json
    python tools/learned_correction_eval.py "$har" "$prior" "$out/$part"
    python tools/learned_correction_book.py "$out/$part" "$prior" "$out/$part-book"
    python tools/learned_correction_scores.py "$out/$part" "$prior" "$out/$part-book" "$out/$part.json"
    cmp "$out/$part.json" research/evidence/learned-correction.json
done
for f in paid.json paid.gz;do cmp "$out/first/$f" "$out/second/$f";done
for f in decisions.json decisions.gz;do cmp "$out/first-book/$f" "$out/second-book/$f";done
python tools/check_learned_correction.py "$har" "$out/first" "$out/first-prior.json" "$out/first-book" "$out/first.json"
