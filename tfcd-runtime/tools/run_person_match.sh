#!/usr/bin/env bash
# The live-context run supplies the matched streams. Keep the same frozen parent.
set -euo pipefail
(( $#==1 )) || { echo 'usage: bash tools/run_person_match.sh live/first' >&2; exit 2; }
saved=$(realpath -e "$1")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-person-match.XXXXXXXX")")
echo "Output: $out"
python tools/check_person_match_bound.py
for run in first second; do
    python tools/person_match_scores.py "$saved" "$out/$run.json"
    cmp "$out/$run.json" research/evidence/person-match.json
done
python tools/check_person_match.py "$saved" "$out/first.json"
