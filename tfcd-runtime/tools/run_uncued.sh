#!/usr/bin/env bash
# Run from an unpacked source tree. Build just the original controller in a temporary directory.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 2 || $# == 3 )) || { echo 'expected branches.bin.gz and optional HAR' >&2;exit 2; }
    verify=yes
    branches=$(realpath -e "$2")
    shift 2
elif (( $# > 1 )); then
    echo 'usage: bash tools/run_uncued.sh [--verify branches.bin.gz] [har.zip]' >&2
    exit 2
fi
har=$(realpath -e "${1:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/uncued.json
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-uncued.XXXXXXXX")")
echo "Output: $out"
if [[ $(uname -m) == aarch64 ]]; then export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+lse"; fi
cargo build --manifest-path native/Cargo.toml --locked --release --offline --target-dir "$out/controller"
lib="$out/controller/release/libtfcd_s1.so"
if [[ $verify == no ]]; then
    for round in first second; do
        python tools/uncued_eval.py "$har" "$out/$round" --library "$lib"
        cmp "$out/$round/uncued.json" "$ref"
    done
    cmp "$out/first/branches.bin.gz" "$out/second/branches.bin.gz"
    branches="$out/first/branches.bin.gz"
fi
python tools/check_uncued.py "$har" "$branches" "$ref" --library "$lib"
echo "Matched all stored, uncued and continued returns."
