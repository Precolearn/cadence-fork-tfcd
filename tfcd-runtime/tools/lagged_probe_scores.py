"""How soon can repeat checks certify a change and then locate it under lag?"""

import argparse
import hashlib
from itertools import product
from pathlib import Path

from fault_eval import demand
from local_witness_scores import ROOT

from tfcd.artifacts import digest, write

PLAN = "92dace97965f092f0bf7b9a584497f84409d00c18fde0d537411df5f9d8ca445"
PARENT = "78cb2b99f13aaa39946c09ba837c3fbf3c8b3e8134dfa236ba983f9364e8d891"
KINDS = ("alarm", "same", "apart")
ROUNDS = 88


def cuts(n, lag, kind):
    """Pairs forcing a distance lower bound. True world changes only the chosen bit."""
    for bit in (1, 2):
        change = tuple(bit if j >= lag else 0 for j in range(n))
        yield change, (0,) * n
        if kind == "alarm":
            continue
        for start in range(lag, n):
            rival = tuple(
                (bit if j >= start else 0)
                | (3 - bit if j >= start + (lag if kind == "apart" else 0) else 0)
                for j in range(n)
            )
            yield change, rival


def masks(n, lag, kind):
    return tuple(tuple(a ^ b for a, b in zip(x, y, strict=True)) for x, y in cuts(n, lag, kind))


def distance(word, patterns):
    return min(sum(bool(a & b) for a, b in zip(word, r, strict=True)) for r in patterns)


def valid(word, patterns, tolerance=1):
    return distance(word, patterns) > 2 * tolerance


def collide(word, lag, kind):
    for x, y in cuts(len(word), lag, kind):
        a = [p & t for p, t in zip(x, word, strict=True)]
        b = [p & t for p, t in zip(y, word, strict=True)]
        mismatch = [i for i in range(len(word)) if a[i] != b[i]]
        if len(mismatch) <= 2:
            merged = a.copy()
            if mismatch:
                merged[mismatch[0]] = b[mismatch[0]]
            demand(
                all(sum(u != v for u, v in zip(merged, row, strict=True)) <= 1 for row in (a, b)),
                "witness",
            )
            return dict(asked=list(word), single=list(x), other=list(y), received=merged)
    raise ValueError("no overlap")


def solve(allowed, n):
    """Find both component minima, plus the number attaining them together."""
    states = {(): (0, 0, 1, 0)}
    for _ in range(n):
        new = {}
        for tail, (q, p, ways, least_dual) in states.items():
            for j in range(4):
                word = (*tail, j)
                if len(word) == 5 and word not in allowed:
                    continue
                suffix = word[-4:]
                pair = (q + j.bit_count(), p + (j == 3))
                a, b, r, m = new.get(suffix, (999, 999, 0, 999))
                best = min(pair, (a, b))
                count = (ways if best == pair else 0) + (r if best == (a, b) else 0)
                new[suffix] = (*best, count, min(m, least_dual + (j == 3)))
        states = new
    if not states:
        return None
    q, p = min((q, p) for q, p, _, _ in states.values())
    demand(p == min(v[-1] for v in states.values()), "cost tradeoff")
    return [q + 6, p, sum(r for a, b, r, _ in states.values() if (a, b) == (q, p))]


def witness(lag, kind):
    if lag == 1 and kind != "apart":
        return (
            0,
            *tuple((2, 1, 3, 3)[j % 4] if kind == "alarm" else (0, 3, 3, 3)[j % 4] for j in range(91)),
        )
    return (0,) * lag + (3,) * (92 - lag)


def price(word):
    return [6 + sum(j.bit_count() for j in word), word.count(3)]


def eight(lag, kind):
    patterns = masks(5, lag, kind)
    allowed = {w for w in product(range(4), repeat=5) if valid(w, patterns)}
    best = solve(allowed, 92)
    # On a clean history at most the answer at the first clock of the
    # window can affect its schedule. All these forcing pairs agree there.
    demand(all(not x[0] and not y[0] for x, y in cuts(5, lag, kind)), "prefix")
    out = dict(
        count=len(allowed),
        stamp=hashlib.sha256(bytes(t for w in sorted(allowed) for t in w)).hexdigest(),
        best=best,
        distance=distance((3,) * 5, patterns),
    )
    if best:
        word = witness(lag, kind)
        demand(
            price(word) == best[:2] and all(word[j : j + 5] in allowed for j in range(ROUNDS)),
            "optimal witness",
        )
        # If the two initial readings of a bit disagree, ask once more.
        # There can be no further corruption on that branch.
        free = tuple(1 + (j % 2) for j in range(92))
        demand(
            all(valid(free[j : j + 5], patterns, 0) for j in range(ROUNDS))
            and 5 + len(free) < best[0] - 2,
            "safety after dispute",
        )
        out.update(adaptive_start=[best[0] - 2, best[1]], word="".join(map(str, word)))
    else:
        out.update(overlap=collide((3,) * 5, lag, kind))
    return out


def separations(word, width, patterns):
    return [distance(word[i : i + width], patterns) for i in range(ROUNDS)]


def tight(lag, kind):
    width = 1
    while not valid((3,) * width, masks(width, lag, kind)):
        width += 1
        demand(width <= 16, "no deadline")
    checks = masks(width, lag, kind)
    plan = (0,) * lag + (3,) * (ROUNDS + width - 1 - lag)
    values = separations(plan, width, checks)
    demand(min(values) >= 3, "full plan")
    vetoes = []
    for pos in range(lag, len(plan)):
        for bit in (1, 2):
            sample = (*plan[:pos], 3 - bit, *plan[pos + 1 :])
            veto = next(
                (
                    i
                    for i in range(max(0, pos - width + 1), min(pos + 1, ROUNDS))
                    if not valid(sample[i : i + width], checks)
                ),
                None,
            )
            demand(veto is not None, "not necessary")
            vetoes.append(veto)
    # Coincident planning must meet the shorter alarm deadline too.
    alarm = separations(plan, lag + 3, masks(lag + 3, lag, "alarm"))
    demand(min(alarm) >= 3, "joint alarm")
    return dict(
        deadline=width + 3,
        cost=price(plan),
        blocked=len(vetoes),
        cuts=hashlib.sha256(bytes(vetoes)).hexdigest(),
        earlier=collide((3,) * (width - 1), lag, kind),
        first=collide((0,) * lag + (2,) + (3,) * (width - lag - 1), lag, kind),
    )


def run():
    folder = ROOT / "research"
    demand(
        digest(folder / "LAGGED_PROBE_PROTOCOL.md") == PLAN
        and digest(folder / "evidence/probe-timing.json") == PARENT,
        "inputs",
    )
    windows = {f"{mode}-{lag}": eight(lag, mode) for lag in range(1, 4) for mode in KINDS}
    limits = {f"{mode}-{lag}": tight(lag, mode) for lag in range(5) for mode in KINDS}
    return dict(
        schema="tfcd.lagged-probe.v1",
        protocol=PLAN,
        parent=PARENT,
        windows=windows,
        tight=limits,
        missing=collide((0, 2, 3, 3, 3), 1, "apart"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    target = p.parse_args().output
    demand(not target.exists(), "output")
    write(target, run())
