"""Check each finite query-error certificate by recounting the events and bounding a ternary tree."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory

from check_borrow_table import history
from check_query_cost import inequalities, prepare, recount, tree
from check_recipient import reconstruct
from check_validity import ROOT, require, sha

PLAN = "a1ecf93f6249e7323d6d03c66dc37b30365e7dd84254fe4cba625226147b224a"
PARENT = "4a86da17c62c17e23e23870a1e496f1ae02209b3c127147800d31f15468ecfcd"
ARMS = ("native", "dual64")
MODES = ("clean", "single", "stream")


def index(row):
    """Translate group-major order to the independent checker's world-major order."""
    require(type(row) is int and 0 <= row < 192, "bad cost constraint")
    if row >= 160:
        return row
    cell, kind = divmod(row, 5)
    return kind * 32 + cell


def penalties(event):
    _, g, w, b, p, _, s = event
    yield g * 5 + w, 1
    if w == 3:
        if b == 1:
            yield g * 5 + 4, 1
        yield 160 + p, 1
        yield 190, 1
        if s:
            yield 191, abs(s)


def make(rows):
    events = prepare(rows, draws=range(9, 129))
    restrictions = inequalities(events)
    unit = lcm(*(e[-1].denominator for e in events))
    return events, [tuple(line[1:6]) for line in rows], restrictions, unit


def constrain(cut, stages, mode):
    n, condition, entries = cut
    require(mode != "clean" and type(n) is int and 0 <= n < len(stages), "batch or budget")
    events, streams, (_, matrix, need), unit = stages[n]
    col = index(condition)
    require(entries and all(type(i) is int and 0 <= i < len(events) for i in entries), "bad location")
    require(mode == "stream" or (mode == "single" and len(entries) == 1), "not a single error")
    require(len({streams[i] for i in entries}) == len(entries), "repeat error in one trajectory")
    weights = [v[:] for v in matrix[col]]
    for i in entries:
        e = events[i]
        penalty = dict(penalties(e)).get(condition)
        require(penalty is not None, "irrelevant location")
        amount = penalty * unit if condition == 191 else penalty
        require(amount == int(amount), "fractional coefficient")
        weights[e[0]][2] -= int(amount)
    return weights, need[col]


def evaluate(stage, code, mode):
    events, streams, (_, _, goal), _ = stage
    require(type(code) is int and 0 <= code < 3**16 and mode in MODES, "invalid code or budget")
    clean = recount(events, code)
    support = (
        [v for group in clean["by_cell"] for v in group]
        + clean["people"]
        + [clean["gain"], Fraction(*clean["above"])]
    )
    losses = defaultdict(lambda: 0)
    if mode != "clean":
        choices = []
        value = code
        for _ in range(16):
            value, letter = divmod(value, 3)
            choices.append(letter)
        for event, path in zip(events, streams, strict=True):
            if choices[event[0]] != 2:
                continue
            for i, loss in penalties(event):
                k = i, path if mode == "stream" else 0
                losses[k] = max(losses[k], loss)
        for (i, _), loss in losses.items():
            support[i] -= loss
    failed = [i for i, x in enumerate(support) if (x <= 0 if i == 191 else x < goal[index(i)])]
    return dict(
        code=code,
        fees=clean["fees"],
        events=len(events),
        clean=clean["passed"],
        gain=clean["gain"],
        required=goal[190],
        guaranteed=support[190],
        cells=32 - len({i // 5 for i in failed if i < 160}),
        protected=sum(v >= 0 for v in support[160:190]),
        minimum_person=min(support[160:190]),
        above=[support[-1].numerator, support[-1].denominator],
        violated=failed,
        passed=not failed,
    )


def confirm(stages, cert, mode):
    require(set(cert) == {"best", "necessary", "cuts"} and mode in MODES, "certificate fields")
    fees = [sum(s[2][0][k] for s in stages) for k in range(16)]
    constraints = [row for s in stages for row in s[2][1]]
    wants = [n for s in stages for n in s[2][2]]
    for cut in cert["cuts"]:
        bound, goal = constrain(cut, stages, mode)
        constraints.append(bound)
        wants.append(goal)
    ans = tree(fees, constraints, wants, (0, 1, 2))
    require(ans == {"count": cert["necessary"], "best": cert["best"]}, "certified lower bound")
    if ans["best"] is None:
        return None
    price, code = ans["best"]
    scores = [evaluate(s, code, mode) for s in stages]
    require(all(s["passed"] for s in scores) and sum(s["fees"] for s in scores) == price, "not robust")
    return code


def checked_inputs(old, mid, recent):
    folder = ROOT / "research/evidence"
    prior = folder / "query-cost.json"
    require(sha(prior) == PARENT and sha(ROOT / "research/QUERY_TOLERANCE_PROTOCOL.md") == PLAN, "source")
    base = json.loads(prior.read_bytes())
    a, source = history(old)
    parent = folder / "borrow-table.json"
    require(sha(parent) == base["prior"] and base["har"] == source, "previous answers")
    blocks = [a]
    for archive, info in [(mid, json.loads(parent.read_bytes())), (recent, base)]:
        with gzip.open(archive, "rb") as f:
            block = f.read(19 * info["events"] + 1)
        require(
            len(block) == 19 * info["events"] and hashlib.sha256(block).hexdigest() == info["disputes"],
            "bad historical file",
        )
        blocks.append(block)
    return base, blocks


def slices(blocks):
    sets = defaultdict(list)
    for block, allowed in zip(blocks, ((0, 1), (2,), (3,), (4,)), strict=True):
        for i in range(0, len(block), 19):
            item = block[i : i + 19]
            key = (item[2] - 9) // 24
            require(len(item) == 19 and key in allowed and item[0] in [0, 1], "record position")
            sets[item[0], key].append(item)
    return sets


def verify(stages, choice, layout, reference):
    require(set(choice) == set(MODES) and len(stages) == len(layout["stages"]) == 5, "stages or choices")
    selected = {k: confirm(stages[:4], choice[k], k) for k in MODES}
    output = []
    for j, stage in enumerate(stages):
        views = {}
        for mode in MODES:
            item = layout["stages"][j][mode]["solution"]
            code = confirm([stage], item, mode)
            fixed = evaluate(stage, selected[mode], mode) if selected[mode] is not None else None
            optimal = evaluate(stage, code, mode) if code is not None else None
            if j < 4 and mode == "clean":
                old = reference[("fit", "repeat", "previous", "test")[j]]["controls"]["flex"]
                require(
                    item["best"] == [old["optimal"]["fees"], old["optimal"]["code"]]
                    and item["necessary"] == old["count"],
                    "old optimum",
                )
            views[mode] = dict(solution=item, optimal=optimal, selected=fixed)
        output.append(views)
        print("Certified", j, [v["solution"]["best"] for v in views.values()], flush=True)
    test = output[-1]["single"]["selected"]
    return dict(stages=output, passed=bool(test and test["passed"] and test["fees"] < test["events"]))


def check(old, mid, recent, har, archive, report):
    base, blocks = checked_inputs(old, mid, recent)
    require(sha(har) == base["har"], "HAR source")
    with TemporaryDirectory() as temp:
        raw, trace = reconstruct(Path(temp), har, range(105, 129))
    with gzip.open(archive, "rb") as f:
        require(f.read(len(raw) + 1) == raw, "new disagreement positions")
    data = json.loads(report.read_bytes())
    grouped = slices([*blocks, raw])
    choice = data["selection"]["chosen"]
    require(set(choice) == set(ARMS), "selection")
    layouts = {}
    for arm, name in enumerate(ARMS):
        stages = [make(grouped[arm, n]) for n in range(5)]
        layouts[name] = verify(stages, choice[name], data["layouts"][name], base["layouts"][name])
    value = dict(
        schema="tfcd.query-tolerance.v1",
        protocol=PLAN,
        prior=PARENT,
        har=base["har"],
        events=len(raw) // 19,
        streams=15360,
        ticks=10444800,
        trace=trace,
        selection=dict(protocol=PLAN, prior=PARENT, chosen=choice),
        disputes=hashlib.sha256(raw).hexdigest(),
        layouts=layouts,
        passed=all(q["passed"] for q in layouts.values()),
    )
    require(data == value, "report mismatch")
    print("Independent query error bounds verified.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "mid", "recent", "har", "archive", "report"):
        cli.add_argument(field, type=Path)
    check(**vars(cli.parse_args()))
