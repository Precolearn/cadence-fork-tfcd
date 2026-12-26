"""Verify fast settlement by subset search on each pending queue and original HAR rows."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from check_first_risk import blocks, offers, trace, word
from check_validity import ROOT, require, sha


def indices(mask):
    while mask:
        low = mask & -mask
        mask ^= low
        yield low.bit_length() - 1


def subsets(s):
    current = s
    while current:
        yield current
        current = (current - 1) & s
    yield 0


def optimum(diff, errors, taken):
    """Knowing the tape only for pricing: require a certificate at every disagreement.
    With no capacity limit a page paid for between two decisions can wait for
    the next decision, or becomes free. At most four bits are still outstanding.
    """
    states = {0: 0}
    for j in indices(diff):
        issued = taken & ((1 << j) - 1)
        if not issued:
            continue
        ready = issued & ((1 << max(0, j - 4)) - 1)
        open_bits = issued ^ ready
        need = issued.bit_count()
        pick = bool((taken >> j) & 1)
        updated = {}
        for previous, cost in states.items():
            current = previous & open_bits
            for added in subsets(open_bits ^ current):
                paid = current | added
                known = 2 * ((ready | paid) & errors).bit_count()
                best = known + 2 * (open_bits ^ paid).bit_count()
                if known > need if pick else best <= need:
                    new = cost + added.bit_count()
                    if paid not in updated or new < updated[paid]:
                        updated[paid] = new
        require(updated, "no certificate")
        states = updated
    return min(states.values())


def perfect(diff, errors):
    used = margin = 0
    for j in indices(diff):
        if used and margin <= 0:
            break
        used |= 1 << j
        margin += 1 if (errors >> j) & 1 else -1
    return used


def schedule(n, diff, errors, b, side):
    queried = issued = 0
    records = []
    for t in indices(diff):
        picked = 0
        if issued:
            ready = (1 << max(0, t - 4)) - 1
            while True:
                known = issued & (ready | queried)
                waiting = issued ^ known
                reserve = 2 * (known & errors).bit_count() - issued.bit_count()
                urgent = reserve <= 0
                if not waiting:
                    break
                if urgent:
                    candidates = waiting
                else:
                    if side == "best" or t + reserve >= n:
                        break
                    # Debit every possible next action, including this one.
                    # Leave room for new unpaid outcomes as well as those now due.
                    survivors = waiting >> max(0, t + reserve - 4)
                    if survivors.bit_count() + reserve <= b * reserve:
                        break
                    candidates = survivors << max(0, t + reserve - 4)
                if side == "best" and candidates & errors:
                    candidates &= errors
                if side == "old" or (side == "best" and not candidates & errors):
                    j = next(indices(candidates))
                else:
                    j = candidates.bit_length() - 1
                require(1 <= t - j <= 4 and (issued >> j) & 1 and not (queried >> j) & 1, "receipt")
                records.append((t, j, (errors >> j) & 1, int(urgent)))
                queried |= 1 << j
                picked += 1
            require(picked <= b, "capacity")
            if reserve <= 0:
                require(not waiting, "unresolved")
                continue
        issued |= 1 << t
    return issued, records


def stats(n, diff, errors, mark):
    fast = perfect(diff, errors)
    slow = trace(n, diff, errors, "first")

    def reward(bits):
        return 2 * (bits & errors).bit_count() - bits.bit_count()

    mark.update(bytes([n]))
    mark.update(
        bytes(
            2 if v and k else 0 if v else 1 for v, k in zip(word(n, diff), word(n, errors), strict=True)
        )
    )
    mark.update(word(n, fast))
    counts = dict(
        people=1,
        size=n,
        fast=reward(fast),
        slow=reward(slow),
        changed=(fast ^ slow).bit_count(),
        borrow=fast.bit_count(),
        first_loss=int(reward(fast) < 0),
    )
    paths = {}
    for b in range(1, 5):
        for side in ("new", "old"):
            action, path = schedule(n, diff, errors, b, side)
            require(action == fast, "change")
            paths[side + str(b)] = path
    paths["every"] = [(j + 1, j, (errors >> j) & 1, 0) for j in indices(fast) if j + 1 < n]
    action, paths["hindsight"] = schedule(n, diff, errors, 4, "best")
    price = optimum(diff, errors, fast)
    require(action == fast and len(paths["hindsight"]) == price, "minimum")
    out = {}
    for tag, entries in paths.items():
        m = len(entries)
        mark.update(bytes([m]))
        ages = [t - j for t, j, _, _ in entries]
        for entry in entries:
            mark.update(bytes(entry))
        new = old = 0
        if tag not in ("every", "hindsight"):
            a = len(paths["new" + tag[-1]])
            b = len(paths["old" + tag[-1]])
            new = int(a < b)
            old = int(a > b)
        out[tag] = dict(
            asked=m,
            age1=ages.count(1),
            age2=ages.count(2),
            age3=ages.count(3),
            age4=ages.count(4),
            priority=sum(x[-1] for x in entries),
            positive=sum(x[2] for x in entries),
            same_as_every=int(m == len(paths["every"])),
            missed_min=int(m != price),
            peak=max(Counter(x[0] for x in entries).values(), default=0),
            personal=m,
            gap=m - price,
            zero=int(m == 0),
            new_wins=new,
            old_wins=old,
        )
    return counts, out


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
                            for k in ("peak", "personal", "gap"):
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
            schema="tfcd.early-settlement.v1",
            protocol=sha(ROOT / "research/EARLY_SETTLEMENT_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/settlement-order.json"),
            ledger=sha(folder / "contexts.gz"),
            har=sha(har),
            cells=cells,
        ),
        "report",
    )
    print(
        "Verified issued-only questions, slow proposals, fast decisions and subset-optimal hindsight costs."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
