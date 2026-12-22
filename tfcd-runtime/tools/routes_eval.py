"""All one-obstacle triples against independent all-pairs distances in the simulator."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from tfcd.continuity import PaidWindow
from tfcd.intervention import Interventions
from tfcd.life import Mind
from tfcd.worlds import NAMES, Plant

STATES = list(itertools.product(range(5), repeat=2))
COUNT = len(STATES)


def score(plant, model):
    # Only the external critic sees actual transitions, never the learned planner.
    truth = np.array([[STATES.index(plant.transition(x, k)) for k in range(4)] for x in STATES])
    refused = shortest = wrong = 0
    lengths = [0] * 26
    for bad, blocked in enumerate(STATES):
        d = np.full((COUNT, COUNT), 10000, dtype=int)
        d[np.arange(COUNT)[:, None], truth] = 1
        np.fill_diagonal(d, 0)
        d[:, bad] = 10000
        d[bad, :] = 10000
        for k in range(COUNT):
            d = np.minimum(d, d[:, k, None] + d[None, k, :])
        for i, x in enumerate(STATES):
            for j, y in enumerate(STATES):
                p = model.plan(x, y, blocked) if model else None
                if p is None:
                    refused += int(d[i, j] >= 10000)
                    wrong += int(d[i, j] < 10000)
                    continue
                current = i
                valid = current != bad
                for key in p:
                    current = int(truth[current, key])
                    valid = valid and current != bad
                ok = bool(valid and current == j and len(p) == d[i, j])
                shortest += int(ok)
                wrong += int(not ok)
                lengths[len(p)] += 1
    return dict(legal_shortest=shortest, rejected_impossible=refused, wrong=wrong, lengths=lengths)


def run():
    values = []
    for seed in range(200, 220):
        mind = Mind()
        for i, name in enumerate(NAMES):
            plant = Plant(name, seed)
            w = PaidWindow(i * 1800, (i + 1) * 1800, seed=seed, null_windows=True)
            w.gate = Interventions(seed, spent=i * 1800, null_windows=True, randomize=False)
            mind.study(plant, w, 1800, adaptive=True)
            result = score(plant, mind.models[name] if mind.ready(name) else None)
            values.append(dict(seed=seed, name=name, seen=w.used, ready=mind.ready(name), **result))
        print(seed, flush=True)
    totals = {
        key: sum(v[key] for v in values) for key in ("legal_shortest", "rejected_impossible", "wrong")
    }
    return dict(
        schema="tfcd.routes.v1",
        worlds=list(NAMES),
        seeds=list(range(200, 220)),
        steps_cap=1800,
        trained="adaptive, deterministic offline draws",
        cases=len(values) * COUNT**3,
        reference="Floyd-Warshall on simulator, one forbidden cell, endpoints included",
        **totals,
        rows=values,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    r = run()
    with args.output.open("x") as out:
        json.dump(r, out, sort_keys=True, separators=(",", ":"))
        out.write("\n")
    print({k: v for k, v in r.items() if k != "rows"})
