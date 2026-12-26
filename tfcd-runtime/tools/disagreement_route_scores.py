"""Audit local fallback decisions only when the two shadow actions disagree."""

import argparse
import gzip
import hashlib
import json
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np
from disagreement_route_eval import ALL, CODE, FOLLOW, KEY, PLAN, PRIOR, STRESS, WIDTH, validate
from fault_eval import demand, save

from tfcd.artifacts import digest

POLICIES = ("two", "last", "two_free", "last_free", "all_cap", "start_a", "blind", "mixture")
ROUTES = ("A", "K48", "K96", "H", *POLICIES)
DETAILS = ("gain", "floor", "switches", "used", "blocked", "exhausted", "next_a", "last_vote", "segment")
BANDS = (("original", 0, 200), ("follow", 200, 264), ("stress", 264, 776), ("fresh", 776, 1032))
WORLDS = ("fixed", "reversing")


def mixture(state, d, bound):
    x, y, z, denom = state
    n = (x + denom) * (4 + d)
    m = (y + denom) * (4 + 2 * d)
    l0 = (z + denom) * (4 + 3 * d)
    step = denom << 2
    return (n, m, l0, step), n + m + l0 >= 3 * bound * step


def run(votes, mode):
    demand(mode in POLICIES, "policy")
    enabled = mode in ("start_a", "all_cap", "blind")
    capped = not mode.endswith("_free")
    simple = mode not in ("blind", "all_cap")
    level = 1 if mode.startswith("last") else 2
    gain = lo = flips = used = blocked = balance = span = 0
    r = (0, 0, 0, 1)
    start = 40
    path = bytearray()
    for v in votes:
        take = enabled and (not capped or gain >= 0)
        path.append(int(enabled) + 2 * int(take))
        gain += v if take else 0
        used += take
        blocked += enabled and not take
        lo = min(lo, gain)
        span += 1
        if mode == "blind":
            enabled = not enabled
            flips += 1
        elif simple:
            d = -v if enabled else v
            balance = max(0, balance + d)
            if mode == "mixture":
                r, flip = mixture(r, d, 20 if enabled else start)
            else:
                flip = balance >= level
            if flip:
                enabled = not enabled
                flips += 1
                if enabled:
                    start *= 2
                span = balance = 0
                r = (0, 0, 0, 1)
    demand(not capped or lo >= -1, "prefix guarantee")
    return bytes(path), [
        gain,
        lo,
        flips,
        used,
        blocked,
        int(capped and lo == -1),
        int(enabled),
        balance,
        span,
    ]


def receipt(a, k, y, path):
    # The scorer sees the issued binary answer and its reward. The unchosen arm
    # is always the other action on these disagreements.
    taken = np.frombuffer(path, "u1") >= 2
    answer = np.where(taken, a, k)
    positive = answer == y
    inferred = np.where(positive, answer, 1 - answer)
    benefit = (inferred == a).astype(np.int8) * 2 - 1
    demand(np.array_equal(inferred, y), "inconsistent label")
    return benefit.tolist()


def decode(raw):
    demand(len(raw) == WIDTH, "width")
    full = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(20, 2, 5, 680)
    demand(not full[:, :, 1:3, :60].any(), "warmup")
    return full[:, :, :, 60:]


def trial(stream):
    a, k, l0, h, y = stream
    conflict = a != k
    tag = conflict.nonzero()[0]
    bits = (a[tag], k[tag], y[tag])
    wins = ((a[tag] == y[tag]).astype(np.int8) * 2 - 1).tolist()
    base = int((k == y).sum())
    scores = [int((a == y).sum()) - base, 0, int((l0 == y).sum()) - base, int((h == y).sum()) - base]
    demand(sum(wins) == scores[0], "net")
    counts = [
        base,
        len(wins),
        int(((a != y) & (k != y)).sum()),
        int(not wins),
        int((a[tag] == y[tag]).sum()),
    ]
    sums = []
    tape = bytearray(struct.pack("<H", len(wins)))
    for mode in POLICIES:
        path, stats = run(wins, mode)
        demand(receipt(*bits, path) == wins, "shadow update")
        tape.extend(path)
        tape.extend(struct.pack("<9i", *stats))
        scores.append(stats[0])
        sums.append(stats)
    blind = Fraction(sum(wins) * sums[0][3], len(wins) or 1)
    return scores, counts, sums, blind, tape


def summarize(starts, rows):
    values = np.array([s for s, _, _, _ in rows])
    pooled = values.sum(1)
    bits = np.array([b for _, b, _, _ in rows])
    cost = np.array([d for _, _, d, _ in rows]).reshape(-1, len(POLICIES), len(DETAILS))
    exact = sum((w for _, _, _, w in rows), Fraction())
    overall = {}
    for j, name in enumerate(ROUTES):
        score = pooled[:, j]
        overall[name] = [
            int(score.sum()),
            int(score.min()),
            starts[int(score.argmin())],
            int((score < 0).sum()),
            int(values[:, :, j].min()),
        ]
    versus = {name: overall["two"][0] - overall[name][0] for name in ("last", "all_cap", "blind", "A")}
    margin = overall["two"][0] - exact
    work = cost.sum(0)
    work[:, 1] = cost[:, :, 1].min(0)
    return dict(
        totals=overall,
        details=work.tolist(),
        inputs=bits.sum((0, 1)).tolist(),
        against=versus,
        blind=[exact.numerator, exact.denominator],
        excess=[margin.numerator, margin.denominator],
        floor=overall["two"][1] >= 0 and int(work[0, 1]) >= -1,
        value=margin > 0 and min(versus[k] for k in ("last", "all_cap", "blind")) > 0,
        groups=pooled.tolist(),
    )


def prior_score(follow, stress, index, world, by_person, counts):
    base = sum(v[0] for v in counts)
    measured = [base + sum(v[j] for v in by_person) for j in (1, 2, 3, 0)]
    if index < 264:
        original = follow["now"][WORLDS[world]][index]
        slot = follow["order"].index(KEY) - 3
        demand(measured == [*original[:3], original[3 + 3 * slot]], "historical scores")
    elif index < 776:
        ref = stress["history"][index - 264]
        demand(
            ref["seed"] == ALL[index]
            and ref["controls"][world] == base
            and ref["paired"][world] == [s[0] for s in by_person],
            "stress scores",
        )


def score(folder, har):
    validate(har)
    info = json.loads((folder / "groups.json").read_bytes())
    path = folder / "proposals.gz"
    demand(
        info
        == dict(
            schema="tfcd.disagreement-route-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            follow=FOLLOW,
            stress=STRESS,
            har=digest(har),
            key=KEY,
            starts=list(ALL),
            orders=info["orders"],
            archive=digest(path),
            trace=info["trace"],
        ),
        "metadata",
    )
    follow = json.loads(PRIOR.read_bytes())
    stress = json.loads(PRIOR.with_name("cut-stress.json").read_bytes())
    panels = {}
    trail = hashlib.sha256()
    choices = hashlib.sha256()
    with gzip.open(path, "rb") as tape:
        for label, begin, stop in BANDS:
            histories = [[], []]
            for index in range(begin, stop):
                raw = tape.read(WIDTH)
                trail.update(raw)
                block = decode(raw)
                for w in range(2):
                    records = [trial(row) for row in block[:, w]]
                    by_person, counts, details, luck, tapes = zip(*records, strict=True)
                    for record in tapes:
                        choices.update(record)
                    prior_score(follow, stress, index, w, by_person, counts)
                    histories[w].append((by_person, counts, details, sum(luck)))
                if index % 64 == 63:
                    print(index + 1, flush=True)
            panels[label] = {
                world: summarize(ALL[begin:stop], histories[w]) for w, world in enumerate(WORLDS)
            }
        demand(not tape.read(1) and trail.hexdigest() == info["trace"], "incomplete stream")
    return dict(
        schema="tfcd.disagreement-route.v1",
        protocol=PLAN,
        tape=info,
        order=list(ROUTES),
        fields=list(DETAILS),
        counts=["control", "different", "both_wrong", "no_vote", "A_only"],
        trace=choices.hexdigest(),
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
