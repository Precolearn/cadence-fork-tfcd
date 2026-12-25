#!/usr/bin/env bash
# Default to replaying saved measurements. Collect fresh windows only by explicit request.
set -euo pipefail
usage() {
    echo "usage: bash tools/run_footprint.sh [--verify FOOTPRINT_FOLDER MAPPING_FOLDER | --measure [har.zip]]" >&2
    exit 2
}
root=$(realpath -e "$(dirname "$0")/..")
export PYTHONPATH="$root/src" PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if (( $# == 0 )); then
    cd "$root"
    python tools/check_footprint.py
    python tools/mapping_eval.py
    exit 0
fi
case "$1" in
    --verify)
        (( $# == 3 )) || usage
        foot=$(realpath -e "$2")
        maps=$(realpath -e "$3")
        cd "$root"
        ;;
    --measure)
        (( $# <= 2 )) || usage
        har=$(realpath -e "${2:-$HOME/tfcd-work/har.zip}")
        out=$(mktemp -d "${TMPDIR:-/tmp}/tfcd-pages.XXXXXXXX")
        out=$(realpath -e "$out")
        echo "Output: $out"
        foot="$out/footprint"
        maps="$out/mapping"
        cd "$root"
        python - "$har" <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, "tools")
from check_validity import require, sha
from footprint_eval import CORES
require(set(CORES) <= os.sched_getaffinity(0), "need logical CPUs 2, 4, 6 and 8")
require(sha(Path(sys.argv[1])) == json.loads(Path("research/evidence/disjoint.json").read_bytes())["har"], "HAR source")
PY
        bash tools/compile.sh
        python tools/footprint_eval.py "$har" "$foot"
        python tools/check_footprint.py "$foot"
        python tools/mapping_eval.py --measure "$har" "$maps"
        ;;
    *) usage ;;
esac
python tools/check_footprint.py "$foot"
python tools/mapping_eval.py --verify "$maps"
echo "Reconciled diagnostic samples. No hardware qualification."
