"""Can a longer local history screen a proposed change from H to C? Offline comparison only."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from capacity_build import compile_variant
from fault_eval import demand
from learning_eval import advance
from local_geometry_scores import bits
from validity_eval import ROOT, har_bank
from window_identity_eval import parse

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession

PLAN = "f52184aa19f1e090ae7d1ff5f86e8c745e66245302ee4263c85635716e56d5ee"
PREVIOUS = "c4e7f08e40b4298b69e8e2e1a7e8958697b8fdbcdf37c4b29028c6eab59d7a81"
TREE = "bcdb6247a804b6217cad8fc27bb3f9047a44886b3d9b6076e76381d5c75e15d2"
GROUPS = {
    "har": (86, 16),
    "phone21": (102, 8),
    "watch21": (110, 8),
    "phone30": (118, 8),
    "watch30": (126, 8),
}
WORLDS = ("fixed", "fault", "change", "return")
COLUMNS = (
    "H",
    "C",
    "L",
    "native",
    "knn",
    "recent",
    "agree",
    "shared4",
    "long7",
    "agree7",
    "agree4",
    "choice",
    "oracle",
)


def cohorts(har, wisdm):
    yield "har", har_bank(har)[0]
    raw = parse(wisdm)
    for size in (21, 30):
        for tag in ("phone", "watch"):
            (x, y, p, keep), _ = raw[tag]
            receive = p >= 1630 if size == 21 else p < 1630
            train = ~receive & keep
            test = receive & keep
            source, target, *_ = hard.zscore(x[train], x[test])
            yield tag + str(size), (target, y[test], p[test], hard.ridge_fit(source, y[train]))


def forces(z, k):
    t = np.arange(len(z))
    clean = np.stack((z, z, z ^ (t >= k), z ^ ((t >= k) & (t < k + 20)))).astype("u1")
    shown = clean.copy()
    shown[1, k] ^= 1
    return clean, shown


def recent(correct):
    seen = np.r_[0, np.cumsum(correct, dtype=int)]
    n = np.arange(len(correct))
    return seen[n] - seen[np.maximum(0, n - 8)]


def choices(h, c, long, actual, knn, reported):
    size = len(reported)
    demand(
        all(x.shape == (size,) and np.isin(x, [0, 1]).all() for x in (h, c, long, actual, knn, reported)),
        "votes",
    )
    l7 = recent(long == reported) >= 7
    c4 = recent(c == reported) >= 4
    same = long == c
    qualified = same & l7 & c4
    decisions = np.stack(
        (
            h,
            c,
            long,
            actual,
            knn,
            np.where(recent(c == reported) > recent(h == reported), c, h),
            np.where(same, c, h),
            np.where(c4, c, h),
            np.where(l7, long, h),
            np.where(same & l7, c, h),
            np.where(same & c4, c, h),
            np.where(qualified, c, h),
        )
    ).astype("u1")
    decisions[5:, :24] = h[:24]
    return decisions, np.stack((l7, c4, qualified))


def run_local(lib, model, x, feedback, wire):
    actor = AuditSession(model, guarded=True, library=lib)
    reward = None
    a = []
    for j, point in enumerate(x):
        step = advance(actor, point, reward, j, 0)
        wire.update(step.raw)
        demand(step.local == (j < 2) and len(step.raw) == 128, "forced fallback")
        a.append((step.raw[80], step.action))
        reward = step.action == int(feedback[j])
    return np.asarray(a, dtype="u1").T


def grade(action, ready, people, truth, indices, population):
    h, c = action[:2]
    positive = c == truth
    not_h = h != truth
    picked = action[-1] != h
    disputes = h != c
    times = np.zeros(len(h), bool)
    times[indices] = True
    changes = times & picked
    demand(not np.any(picked & ~disputes), "third answer")
    balance = np.where(changes, np.where(positive, 1, -1), 0)
    profits = np.bincount(people, weights=balance, minlength=population).astype(int)
    gain = int(balance.sum())
    diff = int((times & disputes).sum())
    num = int(changes.sum())
    random = Fraction(num * (2 * int((disputes & times & positive).sum()) - diff), diff or 1)
    hits = (action[:, times] == truth[times]).sum(1)
    oracle = int(np.count_nonzero(times & (~not_h | positive)))
    missed = int((times & not_h & positive & ~picked).sum())
    lost = int((changes & ~positive).sum())
    demand(
        gain == hits[-1] - hits[0] == num - 2 * lost and missed + lost == oracle - hits[-1], "payments"
    )
    return (
        np.r_[
            times.sum(),
            hits,
            oracle,
            diff,
            num,
            num - lost,
            lost,
            missed,
            times.sum() - oracle,
            ready[:, times].sum(1),
            int(gain > 0),
            int(gain == 0),
            int(gain < 0),
            profits,
        ],
        random,
    )


def pack(rows):
    values = np.sum([x for x, _ in rows], axis=0).tolist()
    avg = sum((v for _, v in rows), Fraction())
    net = values[12] - values[1]
    personal = values[26:]
    demand(sum(personal) == net and sum(values[23:26]) == len(rows), "recipients")
    return dict(
        total=values[0],
        scores=dict(zip(COLUMNS, values[1:14], strict=True)),
        counts=values[14:23],
        histories=values[23:26],
        people=personal,
        random=str(avg),
        gain=net,
        above=str(net - avg),
        beats=net > 0 and net > avg,
        long_value=values[12] >= values[9],
        safe=min(personal) >= 0,
        all_paths=not values[25],
    )


def panel(tag, cohort, lib, models):
    x, y, p, w = cohort
    ids, who = np.unique(p, return_inverse=True)
    size = len(ids)
    demand(size == (9 if tag == "har" else int(tag[-2:])), "test subjects")
    start, length = GROUPS[tag]
    wire = hashlib.sha256()
    features = hashlib.sha256()
    ledger = hashlib.sha256()
    groups = {nm: {"all": [], "first": []} for nm in WORLDS}
    groups["return"]["restored"] = []
    for g in range(start, start + length):
        for i, model in enumerate(models):
            rng = np.random.default_rng([20000 * g + 200 + i, 56])
            raw, b, order = hard.draw_balanced(x, y, rng)
            q = raw[:120]
            k = int(np.random.default_rng([25122761, g, i]).integers(40, 78))
            clean, feedback = forces(b[:120], k)
            shared = (q @ w[:-1] + w[-1] > 0.5).astype("u1")
            owner = who[order[:120]]
            features.update(
                bytes((g, i, k))
                + q.astype("<f8").tobytes()
                + owner.astype("u1").tobytes()
                + clean.tobytes()
                + feedback.tobytes()
            )
            branches = []
            for name, truth, shown in zip(WORLDS, clean, feedback, strict=True):
                h, a = run_local(lib, model, q, shown, wire)
                control = bits(q, shown, q[:0], np.zeros(120, int))[0]
                demand(np.array_equal(h, control[0]), "geometry")
                routes, ready = choices(h, shared, control[8], a, control[-1], shown)
                ledger.update(routes.tobytes() + ready.astype("u1").tobytes())
                branches.append(routes)
                for scope, dest in groups[name].items():
                    lo, hi = {"all": (24, 120), "first": (k, k + 20), "restored": (k + 20, k + 40)}[scope]
                    dest.append(grade(routes, ready, owner, truth, slice(lo, hi), size))
            require_prefixes(np.stack(branches), k)
    cases = {nm: {key: pack(rows) for key, rows in v.items()} for nm, v in groups.items()}
    demand(cases["change"]["first"] == cases["return"]["first"], "common phase")
    return dict(
        groups=[start, start + length - 1],
        population=size,
        paths=length * 20,
        wire=wire.hexdigest(),
        inputs=features.hexdigest(),
        decisions=ledger.hexdigest(),
        cases=cases,
    )


def require_prefixes(branches, k):
    for a, b, end in ((0, 1, k + 1), (1, 2, k + 2), (2, 3, k + 21)):
        demand(np.array_equal(branches[a, :, :end], branches[b, :, :end]), "early information")


def score(har, wisdm):
    home = ROOT / "research"
    prior = home / "evidence/local-geometry.json"
    old = home / "evidence/tree-alarm.json"
    demand(
        digest(home / "LOCAL_WITNESS_PROTOCOL.md") == PLAN
        and digest(prior) == PREVIOUS
        and digest(old) == TREE,
        "protocol",
    )
    refs = json.loads(old.read_bytes())["trace"]["selection"]
    demand(digest(har) == refs["har"] and digest(wisdm) == refs["wisdm"], "inputs")
    models = fixture()[0]
    panels = {}
    with TemporaryDirectory() as work:
        lib = compile_variant(Path(work), "native")
        for tag, source in cohorts(har, wisdm):
            panels[tag] = panel(tag, source, lib, models)
            print(tag, [panels[tag]["cases"][nm]["all"]["gain"] for nm in WORLDS], flush=True)
    demand(list(panels) == list(GROUPS), "coverage")
    overall = [c["all"] for item in panels.values() for c in item["cases"].values()]
    passed = {key: sum(r[key] for r in overall) for key in ("beats", "long_value", "safe", "all_paths")}
    passed["timing"] = sum(
        item["cases"][branch][scope]["gain"] >= 0
        for item in panels.values()
        for branch, scope in (("change", "first"), ("return", "restored"))
    )
    return dict(
        schema="tfcd.local-witness.v1",
        protocol=PLAN,
        previous=PREVIOUS,
        tree=TREE,
        panels=panels,
        passed=passed,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("har", "wisdm", "output"):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "existing report")
    write(args.output, score(args.har, args.wisdm))
