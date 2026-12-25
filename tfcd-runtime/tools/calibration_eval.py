"""Hold the evaluation windows constant while varying the warm-up examples and test order."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from handset_eval import SHA, participants
from return_eval import observe, prefix
from scope_eval import score
from validity_eval import ROOT

from tfcd.artifacts import digest, fixture

PLAN = "317bb538d812faace78f05cc6e525cbcd466c268d07316557c20cc9dfd07362c"
PROTOCOL = ROOT / "research/CALIBRATION_PROTOCOL.md"


def draws(y, p, rep):
    def rng(k):
        return np.random.default_rng([25122527, p, rep, k])

    pools = [np.flatnonzero(y == k) for k in (0, 1)]
    choose = rng(0)
    tail = np.sort(np.concatenate([choose.choice(ids[16:], 36, replace=False) for ids in pools]))
    select = rng(2)
    sit, stand = (select.permutation(v[:16]) for v in pools)
    starts = {"sit": sit, "stand": stand, "both": np.stack((sit[:8], stand[:8]), axis=1).flatten()}
    cuts = rng(3)
    a, b = int(cuts.integers(21, 35)), int(cuts.integers(53, 71))
    noise = rng(4).random(88) < 0.1
    for order, body in (("ordered", tail), ("shuffled", rng(1).permutation(tail))):
        for name, head in starts.items():
            ids = np.r_[head, body]
            demand(len(set(ids)) == 88, "repeated sample")
            yield order, name, ids, a, b, noise


def variants(y, a, b, noise):
    switched = y.copy()
    switched[a:b] ^= 1
    yield "fixed", y, y
    yield "reverse", switched, switched
    yield "noisy", switched, switched ^ noise
    yield "masked", switched, y


def alarm_counts(flag, changes):
    d = Counter(steps=sum(flag[16:]))
    if changes:
        a, b = changes
        seen = not flag[a] and any(flag[a + 1 : a + 9])
        clear = flag[b] and not all(flag[b + 1 : b + 9])
        d.update(
            early=seen,
            clear=clear,
            both=seen and clear,
            already_on=flag[a],
            already_off=not flag[b],
            never_on=not any(flag[a:b]),
            never_off=all(flag[b:]),
        )
    return d


def diagnose(row, cell):
    s = row["scoped"]
    warm = set(row["reported"][:16])
    y = np.array(row["truth"])[16:]
    flags = {"personal": row["warning"], "limited": s["flag"]}
    for name, flag in flags.items():
        cell.setdefault(name, Counter()).update(alarm_counts(flag, row["changes"]))
    unseen = np.array([v not in warm for v in y])
    cell.setdefault("details", Counter()).update(
        streams=1,
        both_bits=len(warm) == 2,
        unknown_steps=int(unseen.sum()),
        flagged_unknown=int((unseen & np.asarray(s["flag"][16:], bool)).sum()),
        personal_right=int((np.asarray(row["history"][16:]) == y).sum()),
        alternative=int((np.asarray(row["alternative"][16:]) == y).sum()),
    )


def evaluate(archive, out):
    demand(digest(PROTOCOL) == PLAN, "calibration plan")
    x, y, people, w, _ = participants(archive)
    models, _, _ = fixture()
    out.mkdir(parents=True, exist_ok=False)
    cells = {}
    events = out / "events.jsonl"
    n = 0
    with events.open("x", encoding="ascii", newline="\n") as f:
        for i, p in enumerate(range(1630, 1651)):
            points = x[people == p]
            bits = y[people == p]
            for rep in range(16):
                for order, start, ids, a, b, noise in draws(bits, p, rep):
                    group = cells.setdefault(order + "/" + start, {})
                    for kind, truth, z in variants(bits[ids], a, b, noise):
                        d = observe(models[i % 20], points[ids], z, w, 16)
                        d["alternative"] = [
                            h if t >= 16 and warn and c == ref else g
                            for t, (c, ref, h, warn, g) in enumerate(
                                zip(
                                    d["candidate"],
                                    d["history"],
                                    d["local"],
                                    d["warning"],
                                    d["gate"],
                                    strict=True,
                                )
                            )
                        ]
                        if kind == "fixed":
                            base = d
                        elif kind == "masked":
                            prefix(base, d, 88)
                        row = dict(
                            person=p,
                            data="phone",
                            repeat=rep,
                            warm=16,
                            order=order,
                            start=start,
                            pick=ids.tolist(),
                            world=kind,
                            changes=[] if kind == "fixed" else [a, b],
                            truth=truth.tolist(),
                            reported=z.tolist(),
                            **d,
                        )
                        if kind == "fixed":
                            fixed = row
                        cell = group.setdefault(kind, {})
                        score(row, cell, fixed)
                        diagnose(row, cell)
                        n += 1
                        print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=f)
            print(p, n, flush=True)
    results = {}
    for source in ("personal", "limited"):
        passed = {}
        for order in ("ordered", "shuffled"):
            group = cells[order + "/both"]
            fixed = group["fixed"][source]
            rev = group["reverse"][source]
            passed[order] = (
                fixed["steps"] / (336 * 72) <= 0.02 and min(rev["early"], rev["clear"]) / 336 >= 0.90
            )
        results[source] = dict(orders=passed, passed=all(passed.values()))
    demand(digest(PROTOCOL) == PLAN and n == 8064, "incomplete comparison")
    save(
        out / "calibration.json",
        dict(
            protocol=PLAN,
            source=SHA,
            trace=digest(events),
            streams=n,
            ticks=n * 88,
            groups=cells,
            checks=results,
        ),
    )
    print("Paired calibration", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    evaluate(args.archive, args.folder)
