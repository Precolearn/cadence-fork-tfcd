"""Post hoc counterexample search on the frozen relay pilot."""

import argparse
import json
import lzma
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from random import Random

import relay_eval as prior
import relay_reference as oracle

from tfcd.artifacts import digest, write
from tfcd.correspondence import translate
from tfcd.play import BUDGET, Map
from tfcd.relay import Contact
from tfcd.relay_book import Library, Walk
from tfcd.relay_space import KIND, Rig
from tfcd.spotcheck import Forecast, challenge, draw, shortest
from tfcd.trace import ensure

SCHEMA = "tfcd.spotcheck.v1"
SIZES = (1, 3, 6)
ARMS = ("tour", "ordered", "nearest")
RUNS = 16


def sources():
    return prior.sources() | {
        p: digest(prior.ROOT / p)
        for p in (
            "src/tfcd/spotcheck.py",
            "formal/Spotcheck.lean",
            "tools/check_spotcheck.py",
            "tools/spotcheck_eval.py",
            "research/SPOTCHECK_PROTOCOL.md",
        )
    }


def distances(model):
    d = [
        [0 if x == y else 1 if y in model[4 * x : 4 * x + 4] else 999 for y in range(8)] for x in range(8)
    ]
    for z in range(8):
        for x in range(8):
            for y in range(8):
                d[x][y] = min(d[x][y], d[x][z] + d[z][y])
    return d


def minimum(t, at, model, d):
    # Ordering the first occurrences in any legal walk supplies the reverse inequality.
    best = 999
    for order in permutations(t):
        cost = len(t)
        x = at
        for edge in order:
            cost += d[x][edge // 4]
            x = model[edge]
        best = min(best, cost)
    return best


def ordered(f, targets):
    x = f.at
    seen = set()
    out = []
    for t in targets:
        if t in seen:
            continue
        path = next(p for p in Map(x, list(f.model)).origins() if p.states[-1] == t // 4)
        for k in (*path.keys, t % 4):
            c = 4 * x + k
            out.append(k)
            seen.add(c)
            x = f.model[c]
    return tuple(out)


def nearest(b, model, cost):
    g = Map(b.at, list(b.evidence))
    out = []
    while len(out) < cost:
        path = g.frontier()
        if not path or len(out) + len(path) > cost:
            break
        for k in path:
            c = 4 * g.here + k
            g.cells[c] = model[c]
            g.here = model[c]
            out.append(k)
    return tuple(out)


def record(w, truth, model, targets, arm, path, contacts):
    oracle.verify(w.contacts + contacts, w.initial, truth)
    ensure(
        len(contacts) <= min(BUDGET, len(path))
        and all(
            c.key == k and c.predicted == model[4 * c.origin + k]
            for c, k in zip(contacts, path[: len(contacts)], strict=True)
        ),
        "wrong prediction",
    )
    hits = [j for j, c in enumerate(contacts) if c.surprise]
    covered = [4 * c.origin + c.key for c in contacts if c.source == "inferred"]
    if not path or len(path) > BUDGET:
        ensure(not contacts, "charged for an incomplete plan")
        state = "skipped"
    elif hits:
        ensure(hits == [len(contacts) - 1], "did not stop on first surprise")
        state = "rejected"
    else:
        ensure(
            len(contacts) == len(path) and (arm == "nearest" or set(targets) <= set(covered)),
            "false claim of completion",
        )
        state = "pass"
    return [path, contacts, state, len(covered), len(set(targets) & set(covered))]


def examine(i, j, k, w, b, f, truth, d):
    seed = 730000 + RUNS * i + j
    targets = draw(f.pool, k, Random(seed))
    route = shortest(f.model, b.at, targets)
    ensure(route and len(route) == minimum(targets, b.at, f.model, d), "not a minimum tour")
    other = ordered(f, targets)
    ensure(len(other) >= len(route), "impossible benchmark")
    paths = (route, other, nearest(b, f.model, min(BUDGET, len(route))))
    result = {}
    for arm, path in zip(ARMS, paths, strict=True):
        rig = w.resume(b.bank)
        if arm == "tour":
            test = challenge(b, rig.press, k, BUDGET, rng=Random(seed))
            end = test.outcome
            ensure(
                test.sample == targets and test.needed == len(route) and test.available == len(f.pool),
                "changed draw",
            )
            after = w.extend(end).graph
            ensure(
                end.belief.at == after.here
                and end.belief.evidence == tuple(after.cells)
                and (end.reason == "rejected") == (not end.belief.count),
                "wrong revision",
            )
            contacts = end.contacts
        else:
            contacts = f.run(path, rig.press, BUDGET) if len(path) <= BUDGET else ()
        entry = record(w, truth, f.model, targets, arm, path, contacts)
        if arm == "tour":
            ensure(
                {"skipped": "inconclusive", "pass": "checked", "rejected": "rejected"}[entry[2]]
                == end.reason,
                "bad verdict",
            )
        result[arm] = entry
    return [seed, k, targets, result]


def calculate(source):
    with lzma.open(source / "trace.xz") as stream:
        raw = json.load(stream)
    lib = Library.initialize(5101)
    bank = lib.bank
    ensure(lib.pack()[0] == raw["library"][0][:3], "different learned library")
    ensure(
        [(r["design"], r["seed"]) for r in raw["cases"]] == [(a, s) for a in KIND for s in prior.SEEDS],
        "changed cohort",
    )
    rows = []
    for i, case in enumerate(raw["cases"]):
        name, seed = case["design"], case["seed"]
        truth = oracle.hidden(Rig.make(name, seed))
        ensure(list(truth) == case["truth"], "changed ground truth")
        item = case["tests"]["initial-active"]
        w = replace(Walk.fresh(name, seed), contacts=tuple(Contact(*c) for c in item["calls"]))
        w.resume(bank, verify=True)
        b = translate(bank, w.graph)
        model = b.projection()
        estimates = [[i, v] for i, v in enumerate(model) if v is not None and b.evidence[i] is None]
        wrong = [i for i, v in estimates if truth[i] != v]
        ensure(
            w.initial == item["origin"]
            and estimates == item["estimates"]
            and wrong == item["wrong"]
            and b.count == item["candidates"],
            "changed starting point",
        )
        row = dict(
            design=name,
            seed=seed,
            decision=item["decision"],
            unknown=len(estimates),
            errors=wrong,
            trials=[],
        )
        if item["decision"] == "predicted":
            f = Forecast.from_belief(b)
            d = distances(f.model)
            for j in range(RUNS):
                for k in SIZES:
                    row["trials"].append(examine(i, j, k, w, b, f, truth, d))
        else:
            ensure(item["decision"] == "rejected" and not b.count, "unregistered exclusion")
        rows.append(row)
        if seed == prior.SEEDS[-1]:
            print("checked", name, flush=True)
    return prior.prev.frozen(rows)


def aggregate(rows):
    totals = defaultdict(Counter)
    start = defaultdict(Counter)
    for i, row in enumerate(rows):
        name = row["design"]
        predicted = row["decision"] == "predicted"
        wrong = bool(row["errors"])
        start[name].update(
            dict(n=1, predicted=int(predicted), bad=int(wrong), rejected=int(not predicted))
        )
        ensure(len(row["trials"]) == (RUNS * len(SIZES) if predicted else 0), "wrong number of tests")
        for n, (seed, k, targets, result) in enumerate(row["trials"]):
            j, index = divmod(n, len(SIZES))
            ensure(
                seed == 730000 + RUNS * i + j
                and k == SIZES[index]
                and len(set(targets)) == len(targets) == min(k, row["unknown"])
                and targets == row["trials"][3 * j + 2][2][:k],
                "different draw pairing",
            )
            direct = bool(set(row["errors"]) & set(targets))
            for arm in ARMS:
                path, contacts, state, n, reached = result[arm]
                hit = state == "rejected"
                skipped = state == "skipped"
                ensure(
                    (not hit or wrong) and (arm == "nearest" or not direct or hit or skipped),
                    "invalid result",
                )
                c = totals[f"{name}-{k}-{arm}"]
                c.update(
                    dict(
                        n=1,
                        errors=int(wrong),
                        detected=int(hit),
                        remaining=int(wrong and not hit),
                        incorrect_pass=int(wrong and state == "pass"),
                        skipped=int(skipped),
                        skipped_bad=int(skipped and wrong),
                        false_alarm=int(not wrong and hit),
                        drawn=int(direct),
                        added=int(hit and not direct),
                        asked=len(targets),
                        visited=reached,
                        new_cells=n,
                        planned=len(path),
                        used=len(contacts),
                    )
                )
                c["maximum"] = max(c["maximum"], len(path))
    return dict(initial=dict(start), groups=dict(totals))


def audit(doc, reference, path=None, source=None, *, replay=False):
    ensure(
        doc["schema"] == SCHEMA and doc["files"] == sources() and doc["source"] == reference["trace"],
        "changed files or input",
    )
    a = doc["result"]
    ensure(
        set(a["initial"]) == set(KIND)
        and set(a["groups"]) == {f"{name}-{k}-{arm}" for name in KIND for k in SIZES for arm in ARMS},
        "wrong groups",
    )
    for key, d in a["groups"].items():
        name, k, arm = key.split("-")
        first = a["initial"][name]
        original = reference["result"]["groups"][f"initial-active-{name}"]
        ensure(
            first
            == dict(
                n=96,
                predicted=original["predictions"],
                bad=original["false"],
                rejected=original["rejected"],
            ),
            "different starting cases",
        )
        ensure(
            d["n"] == first["predicted"] * RUNS
            and 0 <= d["errors"] == first["bad"] * RUNS == d["detected"] + d["remaining"] <= d["n"]
            and 0 <= d["skipped_bad"] <= d["skipped"] <= d["n"]
            and d["skipped_bad"] + d["incorrect_pass"] == d["remaining"]
            and not d["false_alarm"],
            "incorrect accounting",
        )
        ensure(
            0 <= d["visited"] <= d["new_cells"] <= d["used"] <= min(d["planned"], 24 * d["n"])
            and d["visited"] <= d["asked"] <= int(k) * d["n"],
            "incorrect effort",
        )
        opt = a["groups"][f"{name}-{k}-tour"]
        ensure(
            d["drawn"] == opt["drawn"]
            and (d["planned"] >= opt["planned"] if arm == "ordered" else d["planned"] <= opt["planned"]),
            "inconsistent targets or costs",
        )
    if path:
        log = path / "trace.xz"
        ensure(
            digest(log) == doc["trace"] and digest(source / "trace.xz") == doc["source"], "changed steps"
        )
        with lzma.open(log) as f:
            raw = json.load(f)
        ensure(aggregate(raw) == a, "different totals")
        if replay:
            ensure(calculate(source) == raw, "different decisions")


def run(source, folder):
    folder.mkdir(mode=0o700)
    rows = calculate(source)
    log = folder / "trace.xz"
    with lzma.open(log, "xb", preset=2) as f:
        f.write(
            json.dumps(
                rows, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
            ).encode()
        )
    doc = dict(
        schema=SCHEMA,
        files=sources(),
        source=digest(source / "trace.xz"),
        trace=digest(log),
        result=aggregate(rows),
    )
    audit(doc, json.loads((source / "report.json").read_bytes()), folder, source)
    write(folder / "report.json", doc)
    print(doc["trace"], len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    run(a.source, a.folder)
