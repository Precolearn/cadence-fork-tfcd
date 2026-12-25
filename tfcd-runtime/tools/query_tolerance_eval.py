"""Find the cheapest fixed borrowing table that tolerates specified query errors."""

import argparse
import gzip
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from fault_eval import demand
from query_cost_eval import ARMS, EVIDENCE, ROOT, breakdown, extract, partition, previous, solve

from tfcd.artifacts import digest, write

PROTOCOL = "a1ecf93f6249e7323d6d03c66dc37b30365e7dd84254fe4cba625226147b224a"
SOURCE = "4a86da17c62c17e23e23870a1e496f1ae02209b3c127147800d31f15468ecfcd"
BUDGETS = ("clean", "single", "stream")
ACTIONS = (0, 1, 2)


@dataclass
class Batch:
    rows: np.ndarray
    parts: tuple
    terms: list


def batch(records):
    parts = partition(records)
    info = parts[-1]
    terms = [[] for _ in parts[2]]
    for i, record in enumerate(records):
        path = bytes(record[1:6])
        base = int(info["group"][i]) * 5
        world = int(info["world"][i])
        terms[base + world].append((path, i, 1))
        if world == 3:
            if info["aligned"][i]:
                terms[base + 4].append((path, i, 1))
            terms[159 + int(info["p"][i])].append((path, i, 1))
            terms[190].append((path, i, 1))
            edge = abs(int(info["extra"][i]))
            if edge:
                terms[191].append((path, i, edge))
    return Batch(records, parts, terms)


def impacts(rows, billed, budget):
    """For one inequality, pick the most damaging affordable positions."""
    if budget == "clean":
        return []
    demand(budget in BUDGETS, "error budget")
    deductions = {}
    for stream, index, cost in rows:
        if billed[index]:
            unit = stream if budget == "stream" else None
            if unit not in deductions or cost > deductions[unit][1]:
                deductions[unit] = (index, cost)
    return sorted(deductions.values())


def examine(data, code, budget):
    matrix, _, goal, info = data.parts
    tags = np.array([code // 3**j % 3 for j in range(len(matrix))])
    paid = tags[info["key"]] == 2
    good = breakdown(data.parts, code)
    score = matrix[np.arange(len(tags)), tags].sum(0)
    failures = []
    for pos, terms in enumerate(data.terms):
        losses = impacts(terms, paid, budget)
        score[pos] -= sum(amount for _, amount in losses)
        if score[pos] < goal[pos]:
            failures.append((pos, losses))
    cells = (score[:160] >= goal[:160]).reshape(-1, 5)
    scaled = Fraction(int(score[-1]), info["unit"])
    result = dict(
        code=int(code),
        fees=good["fees"],
        events=len(data.rows),
        clean=good["passed"],
        gain=good["gain"],
        required=int(goal[190]),
        guaranteed=int(score[190]),
        cells=int(cells.all(1).sum()),
        protected=int((score[160:190] >= 0).sum()),
        minimum_person=int(min(score[160:190])),
        above=[scaled.numerator, scaled.denominator],
        violated=[i for i, _ in failures],
        passed=not failures,
    )
    return result, failures


def veto(batches):
    """One adverse answer forces H on this key, even allowing Q everywhere else."""
    for stage, data in enumerate(batches):
        scores, _, target, info = data.parts
        possible = scores[:, 2, 190].sum()
        options = []
        for i, terms in enumerate(data.terms[:160]):
            if terms and scores[:, 2, i].sum() == 0:
                for _, position, _ in terms:
                    key = info["key"][position]
                    cap = possible - scores[key, 2, 190]
                    if cap < target[190]:
                        options.append((cap, len(terms), i, position))
        if options:
            _, _, col, index = min(options)
            return [stage, col, [index]]
    return None


def minimize(batches, budget, actions=ACTIONS):
    """Iteratively enforce concrete allowed sets of bad answers, even on previously unseen tables."""
    demand(budget in BUDGETS, "budget")
    if budget != "clean" and (cut := veto(batches)) is not None:
        return dict(best=None, necessary=0, cuts=[cut])
    matrix = np.concatenate([part.parts[0] for part in batches], axis=2)
    price = sum(part.parts[1] for part in batches)
    goal = np.concatenate([part.parts[2] for part in batches])
    witnesses = []
    while True:
        answer = solve(matrix, price, goal, actions)
        solution = answer["best"]
        if solution is None:
            return dict(best=None, necessary=answer["count"], cuts=witnesses)
        additions = []
        limits = []
        for stage, part in enumerate(batches):
            _, failed = examine(part, solution[1], budget)
            mat, _, target, ix = part.parts
            for constraint, losses in failed:
                demand(losses, "violated necessary condition")
                col = mat[:, :, constraint].copy()
                for index, cost in losses:
                    col[ix["key"][index], 2] -= cost
                additions.append(col)
                limits.append(target[constraint])
                witnesses.append([stage, constraint, [i for i, _ in losses]])
        if not additions:
            return dict(best=solution, necessary=answer["count"], cuts=witnesses)
        matrix = np.concatenate([matrix, np.stack(additions, axis=2)], axis=2)
        goal = np.concatenate([goal, np.asarray(limits, dtype=goal.dtype)])


def prior_rows(old, mid, recent):
    report = EVIDENCE / "query-cost.json"
    demand(
        digest(report) == SOURCE and digest(ROOT / "research/QUERY_TOLERANCE_PROTOCOL.md") == PROTOCOL,
        "protocol or prior",
    )
    saved = json.loads(report.read_bytes())
    base, prior = previous(old, mid)
    demand(saved["har"] == base["har"], "previous source")
    with gzip.open(recent, "rb") as stream:
        raw = stream.read(saved["events"] * 19 + 1)
    demand(
        len(raw) == saved["events"] * 19 and hashlib.sha256(raw).hexdigest() == saved["disputes"],
        "prior rows",
    )
    return saved, np.vstack([prior, np.frombuffer(raw, "u1").reshape(-1, 19)])


def separate(rows, arm, stages):
    here = rows[rows[:, 0] == arm]
    bins = (here[:, 2].astype(int) - 9) // 24
    demand(set(bins) == set(stages), "complete stages")
    return [batch(here[bins == z]) for z in stages]


def fit(rows):
    chosen = {}
    for arm, name in enumerate(ARMS):
        batches = separate(rows, arm, range(4))
        fits = {}
        for budget in BUDGETS:
            fits[budget] = minimize(batches, budget)
            print("Joint", name, budget, fits[budget]["best"], len(fits[budget]["cuts"]), flush=True)
        chosen[name] = fits
    return dict(protocol=PROTOCOL, prior=SOURCE, chosen=chosen)


def report(batches, choice, prior):
    results = []
    for j, data in enumerate(batches):
        forms = {}
        for budget in BUDGETS:
            optimal = minimize([data], budget)
            pair = optimal["best"]
            if budget == "clean" and j < 4:
                orig = prior[("fit", "repeat", "previous", "test")[j]]["controls"]["flex"]
                demand(
                    pair == [orig["optimal"]["fees"], orig["optimal"]["code"]]
                    and optimal["necessary"] == orig["count"],
                    "earlier solution",
                )
            selected = choice[budget]["best"]
            fixed = examine(data, selected[1], budget)[0] if selected else None
            outcome = examine(data, pair[1], budget)[0] if pair else None
            if fixed and j < 4:
                demand(fixed["passed"], "joint selection lost a training constraint")
            forms[budget] = dict(solution=optimal, selected=fixed, optimal=outcome)
            print("Stage", j, budget, pair, len(optimal["cuts"]), flush=True)
        results.append(forms)
    for name, found in choice.items():
        if found["best"]:
            demand(sum(v[name]["selected"]["fees"] for v in results[:4]) == found["best"][0], "total fee")
    main = results[4]["single"]["selected"]
    return dict(stages=results, passed=bool(main and main["passed"] and main["fees"] < main["events"]))


def compute(old, mid, recent, har, out):
    saved, rows = prior_rows(old, mid, recent)
    demand(digest(har) == saved["har"], "HAR mismatch")
    out.mkdir(parents=True, exist_ok=False)
    lock = fit(rows)
    write(out / "selection.json", lock)
    print("Locked", digest(out / "selection.json"), flush=True)
    fresh, trace = extract(har, out, range(105, 129))
    with (
        (out / "opportunities.bin.gz").open("xb") as fd,
        gzip.GzipFile(filename="", mode="wb", fileobj=fd, mtime=0) as gz,
    ):
        gz.write(fresh)
    new = np.frombuffer(fresh, "u1").reshape(-1, 19)
    demand(np.all((new[:, 2] >= 105) & (new[:, 2] <= 128)), "new rows")
    all_rows = np.vstack([rows, new])
    layouts = {}
    for arm, name in enumerate(ARMS):
        layouts[name] = report(
            separate(all_rows, arm, range(5)), lock["chosen"][name], saved["layouts"][name]
        )
    write(
        out / "query-tolerance.json",
        dict(
            schema="tfcd.query-tolerance.v1",
            protocol=PROTOCOL,
            prior=SOURCE,
            har=saved["har"],
            selection=lock,
            layouts=layouts,
            trace=trace,
            disputes=hashlib.sha256(fresh).hexdigest(),
            events=len(new),
            streams=15360,
            ticks=15360 * 680,
            passed=all(v["passed"] for v in layouts.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("old", "mid", "recent", "har", "out"):
        p.add_argument(label, type=Path)
    compute(**vars(p.parse_args()))
