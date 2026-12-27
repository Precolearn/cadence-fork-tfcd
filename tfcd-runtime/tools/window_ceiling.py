"""Omniscient suffix upper bounds. No adaptive controller, no new decisions."""

import argparse
from pathlib import Path

from check_validity import require
from core_ablation_ceiling import request
from core_ablation_eval import put
from detector_audit import classify

from tfcd.artifacts import fixture

CUTS = (160, 300, 420, 560)


def edges(n):
    size = min(n + 1, 24)
    return [size] + [v for v in (size // 2, size // 4) if v >= 5]


def reachable(paid, until):
    active = {0}
    for j in range(until - 4):
        if paid[j]:
            active = {dest for n in active for dest in edges(n)}
    return active


def legal(allowed, arrival, initial):
    """Per-window maximum on the DAG. Before this window accumulated reward is zero."""
    scores = []
    for start in range(23):
        active = dict.fromkeys(initial, 0)
        for dt in range(start + 20):
            future = {}
            for n, prev in active.items():
                hit = int(dt >= start and (allowed[dt] >> (n - 1)) & 1)
                for key in edges(n) if arrival[dt] else [n]:
                    future[key] = max(prev + hit, future.get(key, -1))
            active = future
        scores.append(max(active.values()))
    return scores


def cell(x, y, paid, cut):
    mask = []
    for t in range(cut, cut + 42):
        dates = [j for j in range(t - 4) if paid[j]][-24:]
        require(len(dates) == 24, "not full")
        hit = sum(1 << (n - 1) for n in range(1, 25) if classify(x, y, t, dates[-n:]) == y[t])
        mask.append(hit)
    earliest = [sum(bool(v) for v in mask[t : t + 20]) for t in range(23)]
    path = legal(mask, paid[cut - 4 : cut + 38], reachable(paid, cut))
    require(all(a >= b for a, b in zip(earliest, path, strict=True)), "nesting")
    return dict(
        cut=cut, eligible=mask, free=earliest, path=path, forced=[j for j, v in enumerate(mask) if not v]
    )


def score():
    _, x, y = fixture()
    rows = []
    for i in range(20):
        paid = request(i)
        for cut in CUTS:
            rows.append(dict(i=i, **cell(x[i].tolist(), y[i].tolist(), paid, cut)))
    failures = {
        k: [[r["i"], r["cut"], max(r[k])] for r in rows if max(r[k]) < 19] for k in ("free", "path")
    }
    return dict(schema="tfcd.window-ceiling.1", failures=failures, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = score()
    put(args.output, data)
    print(data["failures"])
