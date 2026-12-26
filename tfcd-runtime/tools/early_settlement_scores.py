"""Price exact next-step settlement with a separate, slow proposal clock."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from file_order_scores import DRAWS_ALL, matrices, source
from frozen_forecasts import FAMILIES, ROOT, inputs
from matched_order_scores import separate
from settlement_order_scores import predictions, settle

from tfcd.artifacts import digest

PLAN = "1c15664b70ef256320f62ad6ab821c122828ce9bf999475d5aef87b06595c038"
PARENT = "27e55ada836bb9f7e52f38c3a8f476571f8bea671cae2c2404f5cd16ce5fa620"
PAIRS = [(b, s) for b in range(1, 5) for s in ("new", "old")]
METHODS = [f"{s}{b}" for b, s in PAIRS] + ["every", "hindsight"]
MAXIMA = {"peak", "personal", "gap"}
LENS = [
    "asked",
    "age1",
    "age2",
    "age3",
    "age4",
    "priority",
    "positive",
    "same_as_every",
    "missed_min",
    "peak",
    "personal",
    "gap",
    "zero",
    "new_wins",
    "old_wins",
]


def operate(dispute, read, limit, newest):
    """The callback can only be reached on an earlier, actually borrowed question."""
    lower = 0
    pending = []
    tape = []
    moves = []
    borrowed = 0
    for t, needed in enumerate(dispute):
        if pending and t - pending[0] == 5:
            lower += 2 * read(t, pending.pop(0))
        if not needed:
            moves.append(0)
            continue
        start = len(tape)
        if borrowed:
            while True:
                distance = max(lower, 0)
                if t + distance >= len(dispute):
                    break
                live = [j for j in pending if j + 5 > t + distance]
                if len(live) <= (limit - 1) * distance:
                    break
                j = live[-1] if newest else live[0]
                won = read(t, j)
                tape.append((t, j, won, int(lower <= 0)))
                pending.remove(j)
                lower += 2 * won
            demand(len(tape) - start <= limit, "burst")
            demand(lower > 0 or not pending, "unsettled")
        action = int(not borrowed or lower > 0)
        if action:
            pending.append(t)
            borrowed += 1
            lower -= 1
        moves.append(action)
    return moves, tape


def lower_price(gains, moves):
    """Ex post only. Postpone to necessity, then identify a latest actual winner."""
    balance = 0
    open_set = []
    paid = []
    for t, v in enumerate(gains):
        if t >= 5 and t - 5 in open_set:
            balance += 2 * (gains[t - 5] > 0)
            open_set.remove(t - 5)
        if v and balance <= 0 and open_set:
            winners = [j for j in open_set if gains[j] > 0]
            for j in winners[-1:] if winners else open_set.copy():
                win = int(gains[j] > 0)
                balance += win * 2
                paid.append((t, j, win, 1))
                open_set.remove(j)
        if moves[t]:
            open_set.append(t)
            balance -= 1
    return paid


def inspect(gains, mark):
    disputes = [x != 0 for x in gains]
    fast, _, used = settle(gains, 1, False)
    slow, _, regular = settle(gains, 5, False)
    moves = [int(v != 0) for v in used]
    basic = dict(
        people=1,
        size=len(gains),
        fast=fast,
        slow=slow,
        changed=sum(x != y for x, y in zip(used, regular, strict=True)),
        borrow=sum(moves),
        first_loss=int(fast < 0),
    )
    mark.update(bytes([len(gains)]))
    mark.update(bytes(a + 1 for a in gains))
    mark.update(bytes(moves))
    each = []

    def read(t, j):
        demand(0 <= j < t <= j + 5, "reply clock")
        return int(gains[j] > 0)

    for b, side in PAIRS:
        chosen, trace = operate(disputes, read, b, side == "new")
        demand(chosen == moves, "fast action")
        each.append(trace)
    each.append([(j + 1, j, int(gains[j] > 0), 0) for j, x in enumerate(moves[:-1]) if x])
    each.append(lower_price(gains, moves))
    least = len(each[-1])
    paid = {}
    for k, trace in enumerate(each):
        days = Counter(t - j for t, j, _, _ in trace)
        batch = Counter(t for t, _, _, _ in trace)
        count = len(trace)
        demand(
            count >= least
            and count <= len(each[-2])
            and set(days) <= {1, 2, 3, 4}
            and len({q[1] for q in trace}) == count,
            "fees",
        )
        demand(all(moves[j] and t < len(moves) for t, j, _, _ in trace), "issued")
        mark.update(bytes([count]))
        mark.update(bytes(x for rec in trace for x in rec))
        new = old = 0
        if k < 8:
            x, y = map(len, each[2 * (k // 2) : 2 * (k // 2) + 2])
            new = int(x < y)
            old = int(x > y)
        fields = [
            count,
            days[1],
            days[2],
            days[3],
            days[4],
            sum(a[3] for a in trace),
            sum(a[2] for a in trace),
            int(count == len(each[-2])),
            int(count > least),
            max(batch.values(), default=0),
            count,
            count - least,
            int(count == 0),
            new,
            old,
        ]
        paid[METHODS[k]] = dict(zip(LENS, fields, strict=True))
    return basic, paid


def score(har, folder):
    prior = ROOT / "research/evidence/settlement-order.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/EARLY_SETTLEMENT_PROTOCOL.md") == PLAN,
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
                            dst = table.setdefault(
                                key, dict(sums=Counter(), paid={m: Counter() for m in METHODS})
                            )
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
                                agg = dst["paid"][title]
                                for k, v in row_score.items():
                                    agg[k] = max(agg[k], v) if k in MAXIMA else agg[k] + v
        for key, entry in table.items():
            model, name, order = key.split("/")
            base = last["cells"][label]["groups"][model + "/" + name][int(order == "file")]["scores"][1]
            totals = entry["sums"]
            demand(
                [totals[k] for k in ("slow", "fast", "first_loss")] == [base[j] for j in (1, 3, 5)],
                "prior",
            )
        cases[label] = dict(trace=mark.hexdigest(), groups=table)
        print(label, table["native/all/file"]["paid"]["new1"]["asked"], flush=True)
    return dict(
        schema="tfcd.early-settlement.v1",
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
