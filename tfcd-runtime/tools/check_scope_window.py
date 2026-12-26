"""Verify paired windows by minimizing the two losses via a capacity table."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_cohort_alarm import controls, packet, read
from check_context_lock import ROOT, check

from tfcd.artifacts import digest

T = (0, 1, 2, 4, 6, 8, 12)


def costs(visits, miss):
    """Entry j is the least cost when at most j identities may have flipped."""
    costs = [0]
    for total, err in zip(visits, miss, strict=True):
        same = [v + err for v in costs]
        other = [v + total - err for v in costs]
        costs = [
            same[0],
            *[min(a, b) for a, b in zip(same[1:], other[:-1], strict=True)],
            min(same[-1], other[-1]),
        ]
    return costs


def verify_row(people, errors, kinds, result):
    seen = [0] * kinds
    err = [0] * kinds
    sizes = (kinds // 2, kinds - 1)
    dist = []
    for p, e in zip(people, errors, strict=True):
        seen[p] += 1
        err[p] += e
        dist.append(costs(seen, seen))
    g = len(errors) - sum(err)
    check(result[:2] == [len(set(people)), g], "observations")
    allowed = costs(seen, err)
    for m, out in zip(sizes, result[2:], strict=True):
        d = dist[-1][m]
        first = [next((i for i, a in enumerate(dist, 1) if a[m] >= 2 * b + 1), 0) for b in T]
        check(out[:3] == [d, allowed[m], first], "least distance and first decision")
        # Construct the nearest partial path by excluding the least frequent identities.
        gone = set(sorted(range(kinds), key=lambda i: (seen[i], -i))[: kinds - m])
        subset = [int(x not in gone) for x in people]
        w = out[3]
        check(len(w) == len(subset) and set(w) <= {"0", "1"}, "witness format")
        common = list(map(int, w))
        a = w.count("0")
        b = sum(v != x for v, x in zip(common, subset, strict=True))
        check(a + b == d and b == d // 2 and a == d - b, "split disagreement")
        check(
            [v for v, x in zip(common, subset, strict=True) if x == 0] == [1] * b + [0] * a,
            "witness order",
        )
        for tol in T:
            check((a <= tol and b <= tol) == (not first[T.index(tol)]), "shared observations")
    return [g, allowed[sizes[0]], allowed[sizes[1]]]


def table(rows, idx):
    result = []
    for b in T:
        x = [0] * 5
        for row in rows:
            g = row[3]
            d, p = row[4 + idx][:2]
            x[0] += int(d - b > b)
            x[
                {(True, True): 1, (True, False): 2, (False, True): 3, (False, False): 4}[g <= b, p <= b]
            ] += 1
        result.append(x)
    return result


def verify(har, result):
    pools = read(har)
    parent = ROOT / "research/evidence/cohort-alarm.json"
    upstream = json.loads(parent.read_bytes())
    panels = {}
    for i, (group, kinds) in enumerate((("train", 21), ("test", 9))):
        sections = [result["panels"][group + "/" + name] for name in ("out", "back")]
        for batch in range(3):
            start = 2026122601 + batch * 100
            pairs = upstream["cells"][f"{start}/{group}/all"]["pairs"]
            for j in range(20):
                cuts, items = packet(pools, start + j)
                x, y, who, order = items[i]
                check(len(order) == kinds and pairs[j][0] == cuts, "paired cuts")
                guess = controls(items[1 - i], x)[0]
                mismatch = guess != y[24:]
                armed = int(mismatch[:36].sum() <= 12 and 3 <= guess[:36].sum() <= 33)
                check(armed == pairs[j][3][0], "activation")
                for k, t in enumerate(cuts):
                    r = sections[k % 2]["rows"][40 * batch + 2 * j + k // 2]
                    check(r[:2] == [t, armed], "row identity")
                    p = np.searchsorted(np.sort(order), who[t : t + 42]).tolist()
                    errors = (~mismatch[t - 24 : t + 18]).astype(int).tolist()
                    verify_row(p, errors, kinds, r[2:])
        for name, part in zip(("out", "back"), sections, strict=True):
            rows = part["rows"]
            check(
                len(rows) == 120 and all(len(r) == 6 and len(r[4]) == len(r[5]) == 4 for r in rows),
                "all panels",
            )
            panels[group + "/" + name] = dict(rows=rows, summary=[table(rows, 0), table(rows, 1)])
    check(
        result
        == dict(
            schema="tfcd.scope-window.v1",
            protocol=digest(ROOT / "research/SCOPE_WINDOW_PROTOCOL.md"),
            parent=digest(parent),
            har=digest(har),
            budgets=list(T),
            columns=["separate", "both", "all", "partial", "neither"],
            panels=panels,
        ),
        "all fields",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    verify(args.har, json.loads(args.report.read_bytes()))
    print("Verified 480 oracle windows, distances, actual costs, thresholds and midpoint witnesses.")
