#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 || -e "$1" || ! "$1" = /* ]]; then
  echo "Expected one fresh absolute destination directory." >&2
  exit 64
fi
umask 022
unset PYTHONPATH RUSTFLAGS CARGO_TARGET_DIR
export SOURCE_DATE_EPOCH=1797724800
export PYTHONHASHSEED=0
python -m build --no-isolation --outdir "$1"
(
  cd "$1"
  sha256sum -- ./*.whl ./*.tar.gz > SHA256SUMS
)
