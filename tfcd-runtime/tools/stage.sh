#!/usr/bin/env bash
# Install to a fresh local prefix only. No service registration or privilege changes.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^/[A-Za-z0-9_./-]+$ || -e "$1" || -L "$1" ]]; then
    echo "Usage: tools/stage.sh /new/absolute/prefix [local-wheel]" >&2
    exit 64
fi
root="$1"
artifact="${2:-.}"
unset PYTHONPATH VIRTUAL_ENV
umask 022
mkdir -m 755 "$root"
"${PYTHON:-python3}" -m venv "$root/venv"
"$root/venv/bin/python" -m pip install "$artifact"
"$root/venv/bin/python" -m pip check
install -d "$root/config"
install -m 644 config/default.toml "$root/config/"
sed "s#/opt/tfcd/#$root/#g" service/tfcd.service >"$root/tfcd.service"
OPENBLAS_NUM_THREADS=1 "$root/venv/bin/tfcd-runtime" self-test
printf 'Staged in %s. No system service has been enabled.\n' "$root"
