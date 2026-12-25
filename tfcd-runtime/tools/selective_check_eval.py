"""Spend a second vote only on four-bit groups that can break an earlier score floor."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from fault_eval import demand
from query_confirmation_eval import history
from query_cost_eval import ARMS, EVIDENCE, ROOT, compatible, extract
from query_tolerance_eval import BUDGETS, impacts, separate

from tfcd.artifacts import digest, write

SHORTFALL = "36f1180d80bece71dc86949877031b691dd1d0765af0ac49a8f8fa9b934e3668"
PLAN = "55da3fb58e961da244dd312275a45d1e832536bcec39040e19b4f8cfca915162"
SOURCE = "679a98102a427cb2bedcdee857f0e3d361be3e92adbdba71242b8b441b09a222"


def options(stages):
    """Recourse levels needed for a clean answer, indexed by key and sign of the correct action."""
    width = len(stages[0].parts[1])
    blocks = []
    for data in stages:
        matrix, sizes, goal, ix = data.parts
        loss = np.zeros((len(goal), width, 2), dtype=matrix.dtype)
        for col, terms in enumerate(data.terms):
            for _, i, value in terms:
                j, win = ix["key"][i], int(ix["delta"][i] > 0)
                loss[col, j, win] = max(loss[col, j, win], value)
        positive = np.bincount(ix["key"][ix["delta"] > 0], minlength=width)
        blocks.append((matrix, goal, loss, sizes, positive))
    return blocks


def upgrade(tags, blocks):
    """Any single bad vote affects just one key. Compute the least sufficient protection per key."""
    demand(tags.ndim == 2 and np.all((tags >= 0) & (tags <= 2)), "abstract table")
    strength = tags.copy()
    paid = tags == 2
    for matrix, goal, loss, _, _ in blocks:
        margin = matrix[0, tags[:, 0]] - goal
        for j in range(1, tags.shape[1]):
            margin += matrix[j, tags[:, j]]
        demand(np.all(margin >= 0), "infeasible clean plan")
        for j in range(tags.shape[1]):
            for sign in range(2):
                idx = np.flatnonzero(loss[:, j, sign])
                if not len(idx):
                    continue
                need = paid[:, j] & (margin[:, idx] < loss[idx, j, sign]).any(axis=1)
                strength[need, j] = np.maximum(strength[need, j], 3 + sign)
    return strength


def possible(blocks):
    matrix = np.concatenate([part[0] for part in blocks], axis=2)
    fees = sum(part[3] for part in blocks)
    goals = np.concatenate([part[1] for part in blocks])
    _, low, _, high, order, masks = compatible(matrix, fees, goals, (0, 1, 2))
    for prefix, valid in zip(low, masks, strict=True):
        while valid:
            first = valid & -valid
            yield int(prefix + high[order[first.bit_length() - 1]])
            valid -= first


def prices(levels, blocks):
    charge = np.zeros(len(levels), dtype=int)
    excess = []
    for _, _, _, sizes, won in blocks:
        due = (levels >= 2) @ sizes + (levels == 3) @ won + (levels == 4) @ sizes
        extra = ((levels == 3) & (sizes > won) | (levels == 4) & (sizes > 0)).any(1)
        charge += due
        excess.append(due + extra - sizes.sum())
    return charge, np.maximum.reduce(excess)


def optimal(blocks, chunk=512):
    width = len(blocks[0][3])
    codes = np.fromiter(possible(blocks), dtype=np.int64)
    choices = dict(permitted=None, restricted=None)
    rescue = dict(permitted=None, restricted=None)
    for start in range(0, len(codes), chunk):
        ids = codes[start : start + chunk]
        tags = (ids[:, None] // (3 ** np.arange(width))) % 3
        levels = upgrade(tags, blocks)
        cost, gap = prices(levels, blocks)
        for key, subset in (
            ("permitted", np.ones(len(tags), dtype=bool)),
            ("restricted", (tags != 1).all(axis=1)),
        ):
            keep = np.flatnonzero(subset)
            if not len(keep):
                continue
            row = keep[np.lexsort((ids[keep], cost[keep], gap[keep]))[0]]
            plan = [int(gap[row]), int(cost[row]), int(ids[row]), levels[row].tolist()]
            if rescue[key] is None or plan < rescue[key]:
                rescue[key] = plan
            keep = keep[gap[keep] <= 0]
            if len(keep):
                row = keep[np.lexsort((ids[keep], cost[keep]))[0]]
                exact = [int(cost[row]), int(ids[row]), levels[row].tolist()]
                if choices[key] is None or exact < choices[key]:
                    choices[key] = exact
    return dict(clean=len(codes), choices=choices), rescue


def score(data, policy):
    matrix, _, goal, ix = data.parts
    rule = np.asarray(policy, dtype=int)
    demand(rule.shape == (16,) and np.all((rule >= 0) & (rule <= 4)), "illegal method")
    active = rule[ix["key"]]
    weighted = matrix[np.arange(16), np.minimum(rule, 2)].sum(0)
    good = ix["delta"] > 0
    direct = (ix["world"] == 3) & (active == 1)
    affected = (active == 2) | ((active == 3) & good)
    longer = ((active == 3) & ~good) | (active == 4)
    charged = (active >= 2).astype(int) + ((active == 3) & good) + (active == 4)
    _, ids = np.unique(data.rows[:, 1:6], axis=0, return_inverse=True)
    overhead = np.bincount(ids, weights=longer) > 0
    count = np.bincount(ids, weights=charged).astype(int)
    views = {}
    for scale, extras in zip(BUDGETS, (np.zeros_like(overhead), overhead, overhead), strict=True):
        due = int(count.sum()) + int(extras.sum() if scale == "stream" else extras.any())
        total = weighted.copy()
        for slot, terms in enumerate(data.terms):
            total[slot] -= sum(v for _, v in impacts(terms, affected, scale))
        surplus = Fraction(int(total[191]), ix["unit"])
        views[scale] = dict(
            votes=due,
            peak=int((count + extras).max()),
            gain=int(total[190]),
            cells=int((total[:160] >= goal[:160]).reshape(32, 5).all(axis=1).sum()),
            protected=int((total[160:190] >= 0).sum()),
            minimum=int(min(total[160:190])),
            above=[surplus.numerator, surplus.denominator],
            score=bool(np.all(total >= goal)),
            passed=bool(np.all(total >= goal) and due <= len(active)),
        )
    return dict(
        events=len(active),
        required=int(goal[190]),
        uses=np.bincount(active, minlength=5).tolist(),
        charges=np.bincount(active, weights=charged, minlength=5).astype(int).tolist(),
        direct=[int(sum(good & direct)), int(sum(~good & direct))],
        risk=views,
    )


def describe(data, plans, *, diagnostic=False):
    reports = {}
    for name, plan in plans["choices"].items():
        if not plan:
            reports[name] = None
            continue
        outcomes = [score(b, plan[-1]) for b in data]
        margins = [m["risk"]["single"]["votes"] - m["events"] for m in outcomes[:6]]
        demand(all(m["risk"]["single"]["score"] for m in outcomes[:6]), "fit score")
        demand(max(margins) == plan[0] if diagnostic else max(margins) <= 0, "fit costs")
        demand(sum(sum(m["charges"]) for m in outcomes[:6]) == plan[-3], "total")
        reports[name] = outcomes
    primary = plans["choices"]["permitted"]
    controls = {}
    if primary:
        for key, mapping in {
            "without": [0, 0, 2, 3, 4],
            "once": [0, 1, 2, 2, 2],
            "confirm": [0, 1, 3, 3, 3],
        }.items():
            fixed = [mapping[a] for a in primary[-1]]
            controls[key] = [score(b, fixed) for b in data[6:]]
    ready = bool(primary and all(s["risk"]["single"]["passed"] for s in reports["permitted"][6:]))
    if diagnostic:
        return dict(outcomes=reports, controls=controls, holdout_only=ready)
    return dict(outcomes=reports, controls=controls, passed=ready)


def run(old, mid, recent, last, prior, har, out):
    ref = EVIDENCE / "query-confirmation.json"
    demand(
        digest(ref) == SOURCE
        and digest(ROOT / "research/SELECTIVE_CHECK_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/VOTE_SHORTFALL_PROTOCOL.md") == SHORTFALL,
        "protocol",
    )
    known, source = history(old, mid, recent, last)
    previous = json.loads(ref.read_bytes())
    demand(source == digest(har) == previous["har"], "HAR")
    with gzip.open(prior) as f:
        past = f.read(previous["events"] * 19 + 1)
    demand(
        len(past) == previous["events"] * 19 and hashlib.sha256(past).hexdigest() == previous["disputes"],
        "stage six",
    )
    rows = np.vstack([known, np.frombuffer(past, "u1").reshape(-1, 19)])
    out.mkdir(parents=True, exist_ok=False)
    choices, extra = {}, {}
    for i, key in enumerate(ARMS):
        choices[key], extra[key] = optimal(options(separate(rows, i, range(6))))
        print("Fit", key, choices[key], flush=True)
    lock = dict(protocol=PLAN, prior=SOURCE, choices=choices)
    write(out / "selection.json", lock)
    print("Locked", digest(out / "selection.json"), flush=True)
    second = dict(protocol=SHORTFALL, prior=SOURCE, choices=extra)
    write(out / "shortfall-lock.json", second)
    print("Diagnostic lock", digest(out / "shortfall-lock.json"), flush=True)
    raw, trace = extract(har, out, range(153, 201))
    with (
        (out / "opportunities.bin.gz").open("xb") as target,
        gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as f,
    ):
        f.write(raw)
    fresh = np.frombuffer(raw, "u1").reshape(-1, 19)
    demand(np.all((fresh[:, 2] >= 153) & (fresh[:, 2] <= 200)), "new batches")
    layouts, relaxed = {}, {}
    for i, key in enumerate(ARMS):
        phases = separate(np.vstack([rows, fresh]), i, range(8))
        layouts[key] = describe(phases, choices[key])
        relaxed[key] = describe(phases, dict(choices=extra[key]), diagnostic=True)
    write(
        out / "selective-check.json",
        dict(
            schema="tfcd.selective-check.v1",
            protocol=PLAN,
            prior=SOURCE,
            selection=lock,
            har=source,
            layouts=layouts,
            trace=trace,
            streams=30720,
            ticks=20889600,
            events=len(fresh),
            disputes=hashlib.sha256(raw).hexdigest(),
            passed=all(v["passed"] for v in layouts.values()),
        ),
    )
    write(out / "vote-shortfall.json", diagnostic_report(second, relaxed, raw))


def diagnostic_report(second, relaxed, raw):
    return dict(
        schema="tfcd.vote-shortfall.v1",
        protocol=SHORTFALL,
        prior=SOURCE,
        selection=second,
        disputes=hashlib.sha256(raw).hexdigest(),
        layouts=relaxed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "mid", "recent", "last", "prior", "har", "out"):
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
