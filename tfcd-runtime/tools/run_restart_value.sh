#!/usr/bin/env bash
# Run from an unpacked source tree. Build just the original controller in a temporary directory.
set -euo pipefail
verify=no
if [[ ${1:-} == --verify ]]; then
    (( $# == 3 || $# == 4 )) || { echo 'expected restart.bin.gz, branches.bin.gz and optional HAR' >&2;exit 2; }
    verify=yes
    restart=$(realpath -e "$2")
    shift 2
elif (( $# < 1 || $# > 2 )); then
    echo 'usage: bash tools/run_restart_value.sh [--verify restart.bin.gz] branches.bin.gz [har.zip]' >&2
    exit 2
fi
branches=$(realpath -e "$1")
har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_NET_OFFLINE=true PYTHONDONTWRITEBYTECODE=1
(cd research && sha256sum --strict --quiet -c EVIDENCE.sha256)
ref=research/evidence/restart-value.json
out=$(realpath -e "$(mktemp -d "${TMPDIR:-/tmp}/tfcd-restart.XXXXXXXX")")
echo "Output: $out"
if [[ $(uname -m) == aarch64 ]]; then export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+lse"; fi
cargo build --manifest-path native/Cargo.toml --locked --release --offline --target-dir "$out/controller"
lib="$out/controller/release/libtfcd_s1.so"
if [[ $verify == no ]]; then
    for round in first second; do
        python tools/restart_value_eval.py "$har" "$out/$round" --library "$lib"
        cmp "$out/$round/restart-value.json" "$ref"
    done
    cmp "$out/first/restart.bin.gz" "$out/second/restart.bin.gz"
    restart="$out/first/restart.bin.gz"
fi
python tools/check_restart_value.py "$har" "$branches" "$restart" "$ref" --library "$lib"
echo "Verified retained and blank sessions on the same observations and reported labels."
