#!/usr/bin/env bash
# Dedicated replay. No internet unless --fetch is explicitly supplied.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    printf 'Usage: bash tools/replay_scenes.sh --fetch | CACHED_SOURCE_DIRECTORY [NEW_OUTPUT_DIRECTORY]\n' >&2
    exit 2
fi
if [[ $# == 2 ]]; then
    dest=$(realpath -m -- "$2")
    mkdir -m 700 -- "$dest"
else
    dest=$(mktemp -d)
fi
printf 'Local gSCAN results in %s\n' "$dest"
fetch=()
if [[ $1 == --fetch ]]; then
    source_dir="$dest/source"
    fetch+=(--fetch)
else
    source_dir=$(realpath -e -- "$1")
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -m 700 "$dest/logs"
execute_trial() {
    local key=$1
    shift
    printf 'Running %s\n' "$key"
    "$@" > "$dest/logs/$key.log" 2>&1 || { tail -n 18 "$dest/logs/$key.log" >&2;return 1; }
}
for group in dev full; do
    opts=()
    key=grounded
    if [[ $group == dev ]]; then opts+=(--development); key=grounded-dev; fi
    cache="$dest/$group"
    execute_trial "$key-source" python tools/grounded_source.py "$source_dir" "$cache" "${opts[@]}" "${fetch[@]}"
    execute_trial "$key-1" python tools/grounded_eval.py "$cache" "$dest/$key-1" "${opts[@]}"
    execute_trial "$key-2" python tools/grounded_eval.py "$cache" "$dest/$key-2" "${opts[@]}" --recode "$dest/$key-1/report.json"
done
attr="$dest/attributes"
execute_trial grounded-export python tools/grounded_attributes.py export "$attr" --source "$source_dir"
execute_trial grounded-predict python tools/grounded_attributes.py predict "$attr"
execute_trial grounded-score python tools/grounded_attributes.py score "$attr" --source "$source_dir" --original "$dest/grounded-1/report.json"
execute_trial scene-cards python tools/make_scene_cards.py "$dest/dev" src/tfcd/data/scene_cards.json --check
execute_trial scene-1 python tools/scene_inquiry.py "$dest/dev" "$dest/scene-1.json"
execute_trial scene-2 python tools/scene_inquiry.py "$dest/dev" "$dest/scene-2.json" --compare "$dest/scene-1.json"
printf 'Confirmed both sources, recoding, attribute replay, teaching schedules and offline cards.\n'
