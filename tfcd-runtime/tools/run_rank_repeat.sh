#!/usr/bin/env bash
# Run from an unpacked source tree. Each arm uses its own temporary library.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 2 || $# == 3 )) || { echo 'expected revisit.bin.gz and optional HAR' >&2;exit 2; }
    verify=yes
    branches=$(realpath -e "$2")
    shift 2
elif (( $# > 1 )); then
    echo 'usage: bash tools/run_rank_repeat.sh [--verify revisit.bin.gz] [har.zip]' >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/rank-repeat.json
if [[ $(uname -m) == aarch64 ]]; then export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+lse"; fi
if [[ $verify == no ]]; then
    out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-rank-repeat.XXXXXXXX")")
    echo "Output: $out"
    for round in first second; do
        python tools/rank_repeat_eval.py "$har" "$out/$round"
        python tools/rank_repeat_scores.py "$har" "$out/$round"
        cmp "$out/$round/rank-repeat.json" "$ref"
    done
    cmp "$out/first/trace.json" "$out/second/trace.json"
    cmp "$out/first/revisit.bin.gz" "$out/second/revisit.bin.gz"
    branches="$out/first/revisit.bin.gz"
fi
python tools/check_rank_repeat.py "$har" "$branches" "$ref"
echo "Verified repeated rank alarms, equal-width controls and paired counts."
