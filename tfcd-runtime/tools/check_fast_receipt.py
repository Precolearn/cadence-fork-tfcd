"""Enumerate possible true pending outcomes independently of the live ledger."""

import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

from check_early_settlement import indices, perfect, schedule
from check_first_risk import blocks, offers, word
from check_validity import ROOT, require, sha


@lru_cache(maxsize=30000)
def question(wait, base, errors, left, side, b):
    """A slot is absent, waiting without evidence, or has a list of paid witnesses."""
    outcomes = []
    slots = [i for i, x in enumerate(wait) if x is not None]
    for bits in product((0, 1), repeat=len(slots)):
        possible = dict(zip(slots, bits, strict=True))
        bad = errors + sum(answer != possible[i] for i in slots for answer in wait[i])
        if bad <= 1:
            outcomes.append((base + 2 * sum(bits), bad, possible))
    require(outcomes, "conflicting history")
    lo, hi = min(m for m, _, _ in outcomes), max(m for m, _, _ in outcomes)
    if hi <= 0:
        return "stop", False
    if lo >= left:
        return "go", False
    room = max(0, lo)
    known_bad = all(e for _, e, _ in outcomes)
    unknown = [i for i in slots if len({p[i] for _, _, p in outcomes}) > 1]
    # Oldest index 0 is free in one more tick.
    live = [i for i in unknown if i >= room]
    if room:
        if known_bad:
            price = room + len(live)
        elif side == "fresh" and any(wait[i] == (1,) for i in unknown):
            price = 1 + room + sum(wait[i] in ((), (1,)) for i in live)
        else:
            price = 2 * room + 1 + sum(2 - len(wait[i]) for i in live)
        if price <= b * room:
            return "go", False
    require(live, "live receipt")
    if side == "fresh":

        def key(i):
            v = wait[i]
            return (0 if not v else 1 if len(v) == 2 else 2 if v[0] == 1 else 3, -i)

        target = min(live, key=key)
    else:
        target = max(live) if side == "new" else min(live)
    return target, int(lo <= 0)


def follow(n, diff, wins, b, side, error):
    actual = 0
    trace = []
    paid = {}
    spent = 0
    for t in indices(diff):
        if actual:
            for j in list(paid):
                if t - j >= 5:
                    spent += sum(((wins >> j) & 1) != bit for bit in paid.pop(j))
            known = actual & ((1 << max(0, t - 4)) - 1)
            base = 2 * (known & wins).bit_count() - actual.bit_count()
            start = len(trace)
            while True:
                slots = tuple(
                    paid.get(j, ()) if j >= 0 and (actual >> j) & 1 else None for j in range(t - 4, t)
                )
                slot, urgent = question(slots, base, spent, n - t, side, b)
                if slot == "stop":
                    return actual, trace
                if slot == "go":
                    break
                j = t - 4 + slot
                require(len(trace) - start < b and j >= 0 and (actual >> j) & 1, "overspend")
                bit = ((wins >> j) & 1) ^ int(len(trace) == error)
                paid[j] = (*paid.get(j, ()), bit)
                trace.append((t, j, bit, urgent))
        actual |= 1 << t
    return actual, trace


def stats(n, diff, errors, mark):
    target = perfect(diff, errors)
    mark.update(bytes((n,)))
    mark.update(
        bytes(
            2 if v and k else 0 if v else 1 for v, k in zip(word(n, diff), word(n, errors), strict=True)
        )
    )
    mark.update(word(n, target))
    margin = lowest = 0
    for j in indices(target):
        margin += 1 if (errors >> j) & 1 else -1
        lowest = min(lowest, margin)
    require(lowest >= -1, "prefix")
    basic = dict(people=1, size=n, borrow=target.bit_count(), fast=margin, first_loss=int(lowest < 0))
    all_stats = {}
    for b, side in [*((i, s) for i in (3, 4, 5, 7, 9) for s in ("new", "old")), (3, "fresh")]:
        chosen, ref = schedule(n, diff, errors, (b - 1) // 2, "old" if side == "old" else "new")
        require(chosen == target, "unanimity")
        fixed = 2 * len(ref)
        clean = []
        costs = []
        peak = both = over = 0
        while len(costs) <= len(clean):
            fault = len(costs) - 1
            actual, tape = follow(n, diff, errors, b, side, fault)
            require(actual == target, "action")
            if fault < 0:
                clean = tape
            else:
                require(
                    tape[:fault] == clean[:fault] and tape[fault][:2] == clean[fault][:2], "first fault"
                )
                both += int(sum(j == tape[fault][1] for _, j, _, _ in tape) >= 2)
                over += int(len(tape) > fixed + 1)
            require(
                [i for i, (_, j, x, _) in enumerate(tape) if ((errors >> j) & 1) != x]
                == ([] if fault < 0 else [fault]),
                "defect",
            )
            peak = max(peak, max(Counter(x[0] for x in tape).values(), default=0))
            costs.append(len(tape))
            mark.update(len(tape).to_bytes(2, "little"))
            for event in tape:
                mark.update(bytes(event))
        c = costs[0]
        all_stats[side + str(b)] = dict(
            cases=len(costs),
            asked=c,
            worst=max(costs),
            peak=peak,
            personal=max(costs),
            earlier=sum(x[3] == 0 for x in clean),
            next=sum(x[0] == x[1] + 1 for x in clean),
            repeat=c - len({x[:2] for x in clean}),
            all_cost=sum(costs),
            split=both,
            above=over,
            plain=fixed,
            plain_worst=fixed + int(fixed != 0),
            plain_all=fixed + sum(fixed + 1 for _ in range(fixed)),
            reuse_all=fixed + sum(3 + 2 * (i // 2) + len(ref) - 1 - i // 2 for i in range(fixed)),
            cheaper=int(c < fixed),
            dearer=int(c > fixed),
            zero=int(not c),
        )
    return basic, all_stats


def panel(rows, paired):
    mark = hashlib.sha256()
    results = {}
    for i, (src, row) in enumerate(rows):
        owners = row["person"]
        for who in sorted(set(owners)):
            file = sorted([k for k, p in enumerate(owners) if p == who], key=src.__getitem__)
            selected = []
            for k in file:
                if not selected or src[k] not in paired or src[k] != src[selected[-1]] + 1:
                    selected.append(k)
            for name, raw in (("all", file), ("unique", selected)):
                for order, seq in (("draw", sorted(raw)), ("file", raw)):

                    def bits(code, seq=seq):
                        return sum((code[p] == "1") << j for j, p in enumerate(seq))

                    for model in ("native", "dual64"):
                        path = row["paths"][model]
                        extra = list(path["banks"])
                        choices = [extra.pop(path["end"]), row["refs"]["recent24"], *extra]
                        opts = list(map(bits, choices))
                        y = bits(row["truth"])
                        h = opts[1] >> 20
                        diff = offers(len(seq), y, opts) ^ h
                        mark.update(bytes([i, who]))
                        totals, asked = stats(len(seq) - 20, diff, (y >> 20) ^ h, mark)
                        dst = results.setdefault(
                            model + "/" + name + "/" + order, dict(sums=Counter(), paid={})
                        )
                        dst["sums"].update(totals)
                        for tag, fields in asked.items():
                            cell = dst["paid"].setdefault(tag, Counter())
                            for k in ("peak", "personal"):
                                cell[k] = max(cell[k], fields.pop(k))
                            cell.update(fields)
    return dict(trace=mark.hexdigest(), groups=results)


def verify(har, folder, path):
    ref = json.loads(path.read_bytes())
    cells = {}
    for label, rows, paired in blocks(har, folder):
        cells[label] = panel(rows, paired)
        require(cells[label] == ref["cells"][label], label)
        print(label, flush=True)
    require(
        ref
        == dict(
            schema="tfcd.fast-receipt.v1",
            protocol=sha(ROOT / "research/FAST_RECEIPT_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/early-settlement.json"),
            ledger=sha(folder / "contexts.gz"),
            har=sha(har),
            cells=cells,
        ),
        "report",
    )
    print("Verified possible worlds, every clean and faulty action and both query clocks.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
