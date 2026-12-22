#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/src"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/native/target}"
ruff check src tests setup.py tools/*.py
# The original age and wake measurements seal this exact acquisition script
# (including its one-line binary column order). Still lint it and validate every byte.
printf '%s  %s\n' a0446e7a78cc8697e7a21cfbebc94edc05abbc1c808a59e5b5b5edf3155f45bb tools/age_trials.py | sha256sum --check -
ruff format --check src tests setup.py tools/*.py --force-exclude --extend-exclude tools/age_trials.py
mypy --strict --python-executable "$(command -v python)" src
for crate in native agency sensor codec order edge brief; do
    manifest="$crate/Cargo.toml"
    cargo fmt --manifest-path "$manifest" --check
    cargo clippy --manifest-path "$manifest" --all-targets --release --locked --offline -- -D warnings
    cargo test --manifest-path "$manifest" --release --locked --offline -- --nocapture --test-threads=1
done
bash tools/compile.sh
bash tools/check_imu.sh
bash tools/check_decimal.sh
bash tools/check_order.sh
bash tools/check_edge.sh
bash tools/check_brief.sh
python -m tfcd.cli self-test
python -m pytest -q "$@"
