"""Validate deferred duplicate costs on the calendar of trusted single checks."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from check_early_settlement import indices, perfect, schedule
from check_first_risk import blocks, offers, word
from check_validity import ROOT, require, sha


def offsets(n, diff, errors, items, used):
    """Place the independent single-check appointments on a calendar."""
    require(diff < (1 << n), "horizon")
    schedule = []
    observed = 0
    for t, j, bit, urgent in items:
        before = used & ((1 << t) - 1)
        free = (1 << max(0, t - 4)) - 1
        low = 2 * (before & (free | observed) & errors).bit_count() - before.bit_count()
        require((low <= 0) == bool(urgent) and bit == (errors >> j) & 1 and t < j + 5, "snapshot")
        later = diff & ~((1 << (t + 1)) - 1)
        finish = min(next(indices(later), j + 5), j + 5)
        schedule.append((t, j, bit, low, finish))
        observed |= 1 << j
    return schedule


def calendar(events, wide, error):
    # This verifier knows the oracle appointments and possible next disputes.
    # Only it may look ahead. Place actual payments at decision or expiry.
    history = []
    for t, j, won, reserve, finish in events:
        slot = len(history)
        first = won ^ int(slot == error)
        history.append((t, j, first))
        if 0 <= error < slot:
            continue
        early = reserve <= 0 or (not first and (reserve == 1 or not wide))
        when = t if early else finish
        if when >= j + 5:
            continue
        other = won ^ int(len(history) == error)
        history.append((when, j, other))
        if first != other:
            final = t if reserve <= 0 else finish
            if final < j + 5:
                history.append((final, j, won))
    return history


def prices(events, wide, mark):
    clean = calendar(events, wide, -1)
    costs = []
    peak = third = last = 0
    q = len(events)
    for err in range(-1, len(clean)):
        rows = calendar(events, wide, err)
        if err >= 0:
            require(rows[:err] == clean[:err] and rows[err][-1] != clean[err][-1], "fault")
            repeat = sum(j == rows[err][1] for _, j, _ in rows)
            last += int(repeat == 1)
            third += int(repeat == 3)
        bills = Counter()
        count = 0
        for pos, (at, j, _) in enumerate(rows):
            require(0 < at - j <= 4, "paid time")
            bills[at] += 1
            while count < q and events[count][0] <= at:
                count += 1
            require(pos + 1 <= 2 * count + int(0 <= err <= pos), "prefix cost")
        peak = max(peak, max(bills.values(), default=0))
        require(peak <= 3, "peak")
        costs.append(len(rows))
        mark.update(len(rows).to_bytes(2, "little"))
        for r in rows:
            mark.update(bytes(r))
    base = 2 * q + int(q > 0)
    return dict(
        plain=q * 2,
        plain_worst=base,
        cases=len(costs),
        asked=costs[0],
        worst=max(costs),
        peak=peak,
        personal=max(costs),
        all_cost=sum(costs),
        later=len(set(x[:2] for x in clean)) - q,
        skipped=2 * q - len(clean),
        cheaper=int(costs[0] < 2 * q),
        cheaper_worst=int(max(costs) < base),
        third=third,
        unrepeated_fault=last,
    )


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
    taken, reference = schedule(n, diff, errors, 1, "old")
    require(taken == target, "target")
    timeline = offsets(n, diff, errors, reference, taken)
    return basic, {"reserve": prices(timeline, True, mark), "positive": prices(timeline, False, mark)}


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
            schema="tfcd.owed-check.v1",
            protocol=sha(ROOT / "research/OWED_CHECK_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/fast-receipt.json"),
            ledger=sha(folder / "contexts.gz"),
            har=sha(har),
            cells=cells,
        ),
        "report",
    )
    print("Verified appointments, actions, every bill and prefix with a separate calendar.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
