"""Delay at most one duplicate while retaining every truthful single-query time."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import hard_eval as hard
import numpy as np
from early_settlement_scores import operate
from fault_eval import demand, save
from file_order_scores import DRAWS_ALL, matrices, source
from frozen_forecasts import FAMILIES, ROOT, inputs
from matched_order_scores import separate
from settlement_order_scores import predictions, settle

from tfcd.artifacts import digest

PLAN = "c54244166bb880486d1a77551aff461e1910dbd414ba9ae95df743af062ecd9b"
PARENT = "40c590aac0308eb15c2036c9552a1a9646c4916bd9570bab102f1c0249178513"
VARIANTS = ("reserve", "positive")


def answer(disputes, read, mode):
    """Inputs are only current disagreement and a time-gated action receipt."""
    issued = []
    tape = []
    pending = {}
    floor = 0
    spent = False
    debt = None
    n = len(disputes)

    def pay(t, j):
        bit = read(t, j, True)
        tape.append((t, j, bit))
        return bit

    for t, need in enumerate(disputes):
        due = t - 5
        if due in pending:
            won = read(t, due, False)
            floor += 2 * won
            pending.pop(due)
            if debt is not None and debt[0] == due:
                spent |= debt[1] != won
                debt = None
        if not need:
            continue
        start = len(tape)
        if debt is not None:
            j, initial = debt
            vote = pay(t, j)
            if not spent and vote != initial:
                spent = True
                vote = pay(t, j)
            floor += 2 * vote
            pending.pop(j)
            debt = None
        if issued:
            distance = max(0, floor)
            if t + distance < n:
                active = [j for j in pending if j + 5 > t + distance]
                demand(len(active) <= 1, "single-query clock")
                if active:
                    j = active[0]
                    vote = pay(t, j)
                    if not spent:
                        # The answer cannot change this action if the floor is positive.
                        if floor > 0 and (vote or (mode == "reserve" and floor >= 2)):
                            debt = (j, vote)
                        elif pay(t, j) != vote:
                            spent = True
                            if floor > 0:
                                debt = (j, vote)
                            else:
                                vote = pay(t, j)
                    if debt is None:
                        floor += 2 * vote
                        pending.pop(j)
            demand(len(tape) - start <= 3, "peak")
            if floor <= 0:
                demand(not pending, "undecided")
                continue
        pending[t] = None
        floor -= 1
        issued.append(t)
    return issued, tape


def replay(gains, mode, fault=None):
    index = 0

    def read(t, j, paid):
        nonlocal index
        demand(0 < t - j <= 5 and paid == (t - j < 5) and gains[j] != 0, "receipt")
        bit = int((gains[j] > 0) != (paid and fault == index))
        index += int(paid)
        return bit

    return answer([bool(v) for v in gains], read, mode)


def audit(target, tape, plain):
    paid = Counter()
    first = []
    for t, j, _ in tape:
        demand(1 <= t - j <= 4 and j in target, "borrowed action only")
        if not paid[j]:
            first.append((t, j))
        paid[j] += 1
        # The first-query clock agreement below makes this a prefix check.
        demand(sum(paid.values()) <= 2 * len(first) + 1, "one-extra prefix")
    demand(first == [(t, j) for t, j, *_ in plain], "clock drift")
    return paid


def inspect(gains, mark):
    fast, _, used = settle(gains, 1, False)
    target = [i for i, x in enumerate(used) if x]
    truth, raw = operate([bool(x) for x in gains], lambda t, j: int(gains[j] > 0), 1, False)
    demand(target == [i for i, x in enumerate(truth) if x], "reference")
    mark.update(bytes([len(gains), *(x + 1 for x in gains), *truth]))
    totals = dict(
        people=1,
        size=len(gains),
        borrow=len(target),
        fast=fast,
        first_loss=int(bool(target) and gains[target[0]] < 0),
    )
    variants = {}
    for mode in VARIANTS:
        q = len(raw)
        same, clean = replay(gains, mode)
        copies = audit(target, clean, raw)
        demand(same == target and max(copies.values(), default=0) <= 2, "clean prefix")
        clean_cost = len(clean)
        peak = worst = total = late = split = 0
        for fault in range(-1, clean_cost):
            if fault < 0:
                tape = clean
            else:
                issued, tape = replay(gains, mode, fault)
                demand(
                    issued == target
                    and len(tape) > fault
                    and clean[:fault] == tape[:fault]
                    and tape[fault] == (*clean[fault][:2], 1 - clean[fault][2]),
                    "fault trace",
                )
                now = audit(target, tape, raw)
                late += int(now[tape[fault][1]] == 1)
                split += int(now[tape[fault][1]] == 3)
            burst = max(Counter(t for t, _, _ in tape).values(), default=0)
            demand(burst <= 3, "peak")
            peak = max(peak, burst)
            worst = max(worst, len(tape))
            total += len(tape)
            mark.update(len(tape).to_bytes(2, "little"))
            mark.update(bytes(v for row in tape for v in row))
        variants[mode] = dict(
            plain=2 * q,
            plain_worst=2 * q + int(q > 0),
            cases=clean_cost + 1,
            asked=clean_cost,
            worst=worst,
            peak=peak,
            personal=worst,
            all_cost=total,
            later=len({(t, j) for t, j, _ in clean}) - q,
            skipped=2 * q - clean_cost,
            cheaper=int(clean_cost < 2 * q),
            cheaper_worst=int(worst < 2 * q + int(q > 0)),
            third=split,
            unrepeated_fault=late,
        )
    return totals, variants


def score(har, folder):
    prior = ROOT / "research/evidence/fast-receipt.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/OWED_CHECK_PROTOCOL.md") == PLAN,
        "protocol",
    )
    last = json.loads(prior.read_bytes())
    _, groups = inputs(folder)
    ids, y, parts = source(har)
    cases = {}
    for label, rows in groups.items():
        first = DRAWS_ALL[label.split("/")[0]]
        mark = hashlib.sha256()
        table = {}
        for i, row in enumerate(rows):
            rng = np.random.default_rng([i + 200 + first, hard.SEEDS["real_te"]])
            sample = hard.draw_balanced(parts, y, rng)[2]
            owners = ids[sample]
            truth = y[sample].tolist()
            demand(owners.tolist() == row["person"] and truth == list(map(int, row["truth"])), "identity")
            answers = {model: matrices(row, model) for model in FAMILIES}
            for who in sorted(set(row["person"])):
                draw = np.flatnonzero(owners == who).tolist()
                file = sorted(draw, key=sample.__getitem__)
                for name, raw in (("all", file), ("unique", separate(file, parts[sample]))):
                    for order, seq in (("draw", sorted(raw)), ("file", raw)):
                        actual = [truth[t] for t in seq]
                        for model, cols in answers.items():
                            key = model + "/" + name + "/" + order
                            dst = table.setdefault(key, dict(sums=Counter(), paid={}))
                            mark.update(bytes((i, who)))
                            opts = cols[:, seq].tolist()
                            prop = predictions(actual, opts[:-2], opts[-2])[0][1]
                            gains = [
                                int(y != h) - int(y != p)
                                for y, h, p in zip(actual[20:], opts[1][20:], prop, strict=True)
                            ]
                            basic, asked = inspect(gains, mark)
                            dst["sums"].update(basic)
                            for title, row_score in asked.items():
                                agg = dst["paid"].setdefault(title, Counter())
                                for k, v in row_score.items():
                                    agg[k] = max(agg[k], v) if k in ("peak", "personal") else agg[k] + v
        for key, entry in table.items():
            base = last["cells"][label]["groups"][key]
            demand(all(base["sums"][k] == v for k, v in entry["sums"].items()), "parent actions")
            for study in entry["paid"].values():
                demand(
                    study["plain"] == base["paid"]["new3"]["plain"]
                    and study["plain_worst"] == base["paid"]["new3"]["plain_worst"],
                    "baseline",
                )
        cases[label] = dict(trace=mark.hexdigest(), groups=table)
        print(label, table["native/all/file"]["paid"]["reserve"]["asked"], flush=True)
    return dict(
        schema="tfcd.owed-check.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=last["ledger"],
        har=digest(har),
        cells=cases,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    save(args.output, score(args.har, args.folder))
