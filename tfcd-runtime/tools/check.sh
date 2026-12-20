#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/native/target}"
ruff check src tests setup.py
ruff format --check src tests setup.py
mypy --strict --python-executable "$(command -v python)" src
for crate in native agency; do
    manifest="$crate/Cargo.toml"
    cargo fmt --manifest-path "$manifest" --check
    cargo clippy --manifest-path "$manifest" --all-targets --release --locked --offline -- -D warnings
    cargo test --manifest-path "$manifest" --release --locked --offline -- --nocapture --test-threads=1
done
bash tools/compile.sh
python -m tfcd.cli self-test
python -m pytest -q "$@"
