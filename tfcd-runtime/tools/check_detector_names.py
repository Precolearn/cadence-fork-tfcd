"""Rename 0 and 1 on each paid pre-shrink window. Never feed the result forward."""

import argparse
import gzip
import json
from pathlib import Path

from check_local_selection import load
from check_validity import require
from detector_audit import canonical
from local_selection import ARMS, Geometry, Point, detect
from local_selection_eval import inputs
from local_selection_scores import sha

from tfcd.artifacts import digest


def swapped(features, event):
    t, j, _, slots, scores, _, _ = event
    full = [Point(p // 2, features[p // 2], 1 - p % 2) for p in slots]
    require(full[-1].j == j == t - 4, "wrong payment")
    changed = detect(Geometry(), full, t)
    # If the empty prefix is the only tie, the loss changes by exactly
    # one per suffix. A nonempty tie can invalidate this prediction.
    cold = tuple((n, errors + 1 - 2 * (slots[-n] % 2)) for n, errors in scores)
    require(changed.scores == cold, "cold start alone does not predict losses")
    return changed


def audit(har, study):
    source = study / "independent/traces.gz"
    require(digest(source) == load("local-clock")["independent"]["hashes"]["traces.gz"], "raw receipt")
    rows = load("local-selection")["events"]
    out = bytearray()
    summary = {}
    first = None
    with gzip.open(source, "rb") as f:
        for c, r in zip(inputs(har), rows, strict=True):
            for expected in ARMS:
                name, kind, _, events, _, _ = json.loads(f.readline())
                require(name == c.name and kind == expected, "stream order")
            require(
                name == r["name"] == c.name and kind == "Dual" and canonical(events) == r["events"],
                "event log",
            )
            feature = c.x.tolist()
            totals = summary.setdefault(c.track, [0] * 6)
            for old in events:
                s = swapped(feature, old)
                out.append(s.keep)
                totals[0] += len(s.scores)
                totals[1] += s.keep != old[5]
                totals[2] += s.triggered and not old[6]
                totals[3] += old[6] and not s.triggered
                totals[4] += s.keep != old[5] and s.triggered and old[6]
                totals[5] += 1
                if first is None and s.triggered != old[6]:
                    first = (name, s.due, old[4], old[5], s.scores, s.keep)
        require(not f.read(1), "trailing evidence")
    require(len(out) == 24800, "maturity count")
    return summary, first, sha(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("study", type=Path)
    args = p.parse_args()
    summary, first, key = audit(args.har, args.study)
    require(
        key == "db166a7aad31a1ea41a9fdb455422189187e94cf00943a2b51f306c76fb91bdf",
        "independent name check",
    )
    counts = [sum(v) for v in zip(*summary.values(), strict=True)]
    require(counts == [53992, 3716, 2663, 957, 96, 24800], "unexpected coding effects")
    print(
        "Same-bank rename: candidates, changed lengths, added, lost, both shrink with changed lengths, ticks",
        counts,
    )
    print("First trigger change", first, key)
