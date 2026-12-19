#!/usr/bin/env bash
# From the repository root in an activated venv. Black uses duel13 separately.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=${1:?provide a series directory containing prior/game.pgn}
first=${2:-1}
case $first in 1|2|3|4) ;; *) exit 2;; esac
for i in 1 2 3 4; do
    if [ "$i" -lt "$first" ]; then continue; fi
    game="$root/game$i"
    case $i in
        1|4) opts=(--version 12);;
        2|3) opts=(--version 13 --memory "$root/memory$((i-1)).json");;
    esac
    python -m benchmarks.tcfd.duel13 --dir "$game" --prepare "${opts[@]}"
    python -u -m benchmarks.tcfd.duel13 --dir "$game" --play
    if [ "$i" -le 3 ]; then
        src="$game"
        prev=()
        if [ "$i" = 1 ]; then
            src="$root/prior"
        else
            prev=(--memory "$game/memory.json")
        fi
        python -m benchmarks.tcfd.strategy13 "$src/game.pgn" "${prev[@]}" \
            --out "$root/memory$i.json" --receipt "$root/learn$i.json"
    fi
    python -m benchmarks.tcfd.judge12 "$game/game.pgn" --out "$game/complete.tmp"
    mv "$game/complete.tmp" "$game/judge.json"
done
python -m benchmarks.tcfd.compare13 --dir "$root" --out "$root/comparison.json"
