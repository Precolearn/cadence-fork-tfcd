#!/usr/bin/env bash
# Reproduce the optional external trials in a fresh directory. No global installs.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash tools/replay_doors.sh --fetch | WHEEL_DIRECTORY [NEW_OUTPUT_DIRECTORY]" >&2
    exit 2
fi
if [[ $# == 2 ]]; then
    target=$(realpath -m -- "$2")
    mkdir -m700 -- "$target"
else
    target=$(mktemp -d)
fi
printf 'MiniGrid replay in %s\n' "$target"
if [[ $1 == --fetch ]]; then
    wheels="$target/wheels"
    mkdir -m700 "$wheels"
else
    wheels=$(realpath -e -- "$1")
fi
cd "$(dirname "$0")/.."
export PYGAME_HIDE_SUPPORT_PROMPT=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$target/packages:$PWD/src"
python - <<'PY'
from importlib.metadata import version
import sys
if (sys.version_info[:2],version("numpy"),version("typing_extensions")) != ((3,12),"2.5.5","4.16.0"):
    raise SystemExit("Need Python 3.12, numpy 2.5.5 and typing_extensions 4.16.0 for the published replay")
PY
args=(--no-deps --only-binary=:all: --require-hashes -r tools/doors-requirements.txt)
if [[ $1 == --fetch ]];then
    python -m pip --disable-pip-version-check download "${args[@]}" -d "$wheels"
fi
python -m pip --disable-pip-version-check install "${args[@]}" --no-index --find-links "$wheels" --target "$target/packages"
for group in dev full;do
    opts=()
    if [[ $group == dev ]];then opts+=(--development); fi
    for k in 1 2;do
        if [[ $k == 2 ]];then opts+=(--compare "$target/doors-$group-1/report.json");fi
        name="$target/doors-$group-$k"
        python -u tools/door_eval.py "$name" "${opts[@]}" | tee "$name.log"
        python -u tools/door_eval.py "$name" --audit "${opts[@]}" | tee "$name.audit"
        cmp "$name/report.json" "research/evidence/doors-$group-$k.json"
    done
done
echo "Both alphabets and every recorded trial matched."
if [[ ${TFCD_CHANGE:-} == 1 ]]; then
    bash tools/replay_changes.sh "$target/packages" "$target/change"
fi
if [[ ${TFCD_SUCCESSOR:-} == 1 ]]; then
    bash tools/replay_successor.sh "$target/packages" "$target/successor"
fi
if [[ ${TFCD_RECONFIRM:-} == 1 ]]; then
    bash tools/replay_reconfirm.sh "$target/packages" "$target/reconfirm"
fi
if [[ ${TFCD_REASSESS:-} == 1 ]]; then
    bash tools/replay_reassess.sh "$target/packages" "$target/reassess"
fi
