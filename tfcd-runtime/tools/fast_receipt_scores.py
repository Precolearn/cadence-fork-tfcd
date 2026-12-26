"""Audit next-step credit against delayed confirmations and one bad early answer."""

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

PLAN = "33e5c00a319e0ab54129baa82b3832dd12a5c5a1ac984cf9da2db3c80236f244"
PARENT = "bde2def45c7de1b37c48d8356fdd4f1ee988d575561500bbcc6e8e3f2067632b"
TRIALS = [(b, side) for b in (3, 4, 5, 7, 9) for side in ("new", "old")] + [(3, "fresh")]
PRIORITY = {(): 0, (1, 0): 1, (0, 1): 1, (1,): 2, (0,): 3}


def answer(dispute, read, b, side):
    """No truth inputs except by clocked calls. A positive balance permits the next loan."""
    demand(b >= 3, "no room for a split")
    pending = {}
    issued = []
    tape = []
    balance = 0
    spent = False
    n = len(dispute)
    for t, needed in enumerate(dispute):
        if t - 5 in pending:
            ballots = pending.pop(t - 5)
            won = read(t, t - 5, False)
            balance += 2 * won
            if ballots and won != ballots[0]:
                spent = True
        if not needed:
            continue
        if issued:
            start = len(tape)
            while True:
                if spent:
                    # A split consumes the one lie. Other singletons are now certain.
                    for j in list(pending):
                        if len(pending[j]) == 1:
                            balance += 2 * pending.pop(j)[0]
                yes = sum(v == (1,) for v in pending.values())
                no = sum(v == (0,) for v in pending.values())
                low = balance + 2 * max(0, yes - 1)
                high = balance + 2 * (len(pending) - max(0, no - 1))
                if high <= 0:
                    return issued, tape
                reserve = max(0, low)
                if t + reserve >= n:
                    break
                live = [j for j in pending if j + 5 > t + reserve]
                if reserve:
                    a = 1 if spent else 2
                    work = len(live) if spent else 1 + sum(2 - len(pending[j]) for j in live)
                    # Any single win still constrains the fault, even one due before t+reserve.
                    if side == "fresh" and yes:
                        a = 1
                        work = 1 + sum(pending[j] in ((), (1,)) for j in live)
                    if work <= (b - a) * reserve:
                        break
                demand(live and len(tape) - start < b, "peak or unresolved decision")
                j = live[0] if side == "old" else live[-1]
                if side == "fresh":
                    j = min(live, key=lambda item: (PRIORITY[pending[item]], -item))
                bit = read(t, j, True)
                tape.append((t, j, bit, int(not reserve)))
                last = pending[j]
                if spent or last == (bit,):
                    balance += 2 * bit
                    del pending[j]
                else:
                    pending[j] = (*last, bit)
                    if last:
                        spent = True
        balance -= 1
        pending[t] = ()
        issued.append(t)
    return issued, tape


def replay(gains, b, side, which=None):
    index = 0

    def read(t, j, charged):
        nonlocal index
        demand(j < t and t - j <= 5 and charged == (t - j < 5) and gains[j] != 0, "clock")
        flip = charged and index == which
        index += int(charged)
        return int((gains[j] > 0) != flip)

    return answer([bool(x) for x in gains], read, b, side)


def inspect(gains, mark):
    fast, _, used = settle(gains, 1, False)
    target = [i for i, x in enumerate(used) if x]
    minimum = now = 0
    for i in target:
        now += gains[i]
        minimum = min(now, minimum)
    demand(minimum >= -1 and now == fast, "floor")
    mark.update(bytes([len(gains)]))
    mark.update(bytes(x + 1 for x in gains))
    mark.update(bytes(int(bool(x)) for x in used))
    totals = dict(people=1, size=len(gains), borrow=len(target), fast=fast, first_loss=int(minimum < 0))
    choices = {}
    for b, side in TRIALS:
        name = side + str(b)
        k = (b - 1) // 2
        plain, raw = operate([bool(x) for x in gains], lambda t, j: int(gains[j] > 0), k, side != "old")
        demand([i for i, x in enumerate(plain) if x] == target, "plain")
        whole = len(raw)
        issued, clean = replay(gains, b, side)
        demand(issued == target, "clean")
        cost = len(clean)
        worst = cost
        peak = split = outside = total = 0
        for fault in range(-1, cost):
            if fault == -1:
                rec = clean
            else:
                loan, rec = replay(gains, b, side, fault)
                demand(
                    loan == target
                    and len(rec) > fault
                    and rec[:fault] == clean[:fault]
                    and rec[fault][:2] == clean[fault][:2]
                    and rec[fault][2] != clean[fault][2],
                    "fault address",
                )
            demand(all(j in target and 1 <= t - j <= 4 for t, j, _, _ in rec), "not issued")
            burst = max(Counter(t for t, _, _, _ in rec).values(), default=0)
            demand(burst <= b, "cap")
            peak = max(peak, burst)
            worst = max(worst, len(rec))
            total += len(rec)
            if fault >= 0:
                j = rec[fault][1]
                split += int(sum(x == j for _, x, _, _ in rec) > 1)
                outside += int(len(rec) > 2 * whole + 1)
            mark.update(len(rec).to_bytes(2, "little"))
            mark.update(bytes(v for row in rec for v in row))
        repeated = cost - len({(t, j) for t, j, _, _ in clean})
        choices[name] = dict(
            cases=cost + 1,
            asked=cost,
            worst=worst,
            peak=peak,
            personal=worst,
            earlier=sum(1 - urgent for _, _, _, urgent in clean),
            next=sum(t - j == 1 for t, j, _, _ in clean),
            repeat=repeated,
            all_cost=total,
            split=split,
            above=outside,
            plain=2 * whole,
            plain_worst=2 * whole + int(whole > 0),
            plain_all=2 * whole + 2 * whole * (2 * whole + 1),
            reuse_all=2 * whole + whole * (3 * whole + 3),
            cheaper=int(cost < 2 * whole),
            dearer=int(cost > 2 * whole),
            zero=int(cost == 0),
        )
    return totals, choices


def score(har, folder):
    prior = ROOT / "research/evidence/early-settlement.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/FAST_RECEIPT_PROTOCOL.md") == PLAN,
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
            for b, side in TRIALS:
                old = ("old" if side == "old" else "new") + str((b - 1) // 2)
                demand(entry["paid"][side + str(b)]["plain"] == 2 * base["paid"][old]["asked"], "wrapper")
        cases[label] = dict(trace=mark.hexdigest(), groups=table)
        print(label, table["native/all/file"]["paid"]["new3"]["asked"], flush=True)
    return dict(
        schema="tfcd.fast-receipt.v1",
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
