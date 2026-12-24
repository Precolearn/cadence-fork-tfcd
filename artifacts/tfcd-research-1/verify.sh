#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
sha256sum -c SHA256SUMS.txt
out=$(mktemp -d)
printf 'Working directory: %s\n' "$out"
for name in tfcd-linux-x86_64 tfcd-source-patch tfcd-experiments; do
    python3.12 -m zipfile -e "$name.zip" "$out"
done
cd "$out"
sha256sum --quiet -c SHA256SUMS.txt
cd 執行套件
sha256sum -c SHA256SUMS.txt
python3.12 -m venv "$out/env"
unset PYTHONPATH
"$out/env/bin/python" -m pip install --no-index --find-links . ./tfcd_runtime-*.whl
"$out/env/bin/tfcd-runtime" self-test
printf 'Ready: %q --home --open --port 0\n' "$out/env/bin/tfcd-home"
