"""Reconstruct all ballots by sorted deadlines, using paired flip sets and cumulative wins."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from check_first_risk import blocks, individuals, word
from check_pivotal_return import masks, resume
from check_validity import ROOT, require, sha


def ranking(e):
    # Encode ties in the low residue. Floor of a pair difference subtracts
    # one from an opponent with a better tie priority, even on equality.
    m = len(e)
    packed = m * e[1:] + np.arange(1, m, dtype=np.int16)[:, None]
    if m == 2:
        lead = packed[0]
        buffer = 255
    else:
        a = np.partition(packed, 1, axis=0)
        lead = a[0]
        buffer = (a[1] - lead) // m
    gap = e[0] - lead // m
    use = gap >= 3
    return np.where(use, lead % m, 0), np.where(use, np.minimum(buffer, gap - 3), 2 - gap)


def allocate(t, b, limits, when, order):
    n = when.shape[1]
    # Rows are distinct observed tapes. Within each row consider the prefix
    # ending at the kth smallest bound, counting ties in receipt order.
    current = np.where(when[:, : limits.shape[1]] == 0, limits, n)
    perm = current.argsort(axis=1, kind="stable")
    days = np.take_along_axis(current, perm, axis=1)
    mandatory = (days == t).sum(1)
    require((days >= t).all() and (mandatory < b).all(), "expired or no spare")
    limit = (b - 1) * (days - t) - 1
    limit[days == t] = 0
    limit[days == n] = n
    deficit = np.arange(1, days.shape[1] + 1, dtype=np.int16) - limit
    count = np.maximum(0, deficit.max(1))
    require((count <= b).all(), "too many queries")
    for j in range(min(b, perm.shape[1])):
        r = np.flatnonzero(count > j)
        ids = perm[r, j]
        when[r, ids] = t
        order[r, ids] = j + 1 + 4 * (mandatory[r] > j)
    # After removing the prefix, every remaining deadline fits. The
    # previous step's invariant is also checked directly on the next call.
    require((deficit <= count[:, None]).all(), "remaining load")


def generate(n, truth, opts):
    flags, index = masks(n)
    end = n - 5
    base = index[: end + 1, 0]
    alt = index[: end + 1, 1 : end + 1]
    answers = np.frombuffer(word(n, truth), dtype=np.uint8) ^ flags
    pred = np.frombuffer(b"".join(word(n, v) for v in opts), dtype=np.uint8).reshape(len(opts), n)
    losses = answers != pred[1]
    unanimous = (pred == pred[1]).all(0)
    errors = np.zeros((len(opts), len(flags)), np.int16)
    used = np.zeros((n, len(flags)), bool)
    plays = np.zeros(len(flags), np.int16)
    wins = plays.copy()
    table = np.zeros((end + 1, 6, n), dtype=np.uint8)
    lower = np.zeros((end + 1, end), np.int16)
    diff = table[:, 1, :end]
    for t in range(5, n):
        c = t - 4
        j = c - 1
        errors += pred[:, j, None] != answers[:, j]
        expert, life = ranking(errors)
        wins += used[j] & losses[:, j]
        if t >= 20:
            used[t] = ((plays == 0) | (plays < 2 * wins)) & (pred[expert, t] != pred[1, t])
            plays += used[t]
        table[:, 0, t] = used[t, base]
        # Deduct all pending actions, including today's. The first contested
        # vote consumes all funds until its own successful receipt.
        liquid = np.where(plays > 0, np.maximum(0, 2 * wins - plays), 1)
        h = alt[:, :c]
        prior = lower[:, :c]
        due = diff[:, :c]
        same = expert[base, None] == expert[h]
        rank_safe = np.where(same, np.minimum(life[base, None], life[h]), 0)
        bought = used[:c, base].T
        money_safe = np.minimum(liquid[base, None], liquid[h])
        fresh = np.where(bought & (expert[base, None] != 1), np.minimum(rank_safe, money_safe), rank_safe)
        unsettled = used[c : t + 1, base]
        next_payment = np.where(unsettled.any(0), t + 1 + unsettled.argmax(0), n)
        pause = np.where(liquid[base] > 0, t + 1, next_payment)
        after = np.maximum(t + 1 + fresh, np.where(bought, t + 1, pause[:, None]))
        after[:, unanimous[:c]] = n
        new = (used[t, base, None] != used[t, h]) & (due == 0)
        require(not np.any(new & (prior > t)), "overestimated deadline")
        due[new] = t
        prior[:] = np.where(due, due, np.minimum(n, np.maximum(prior, np.maximum(after, 20))))
        for b in (2, 3):
            allocate(t, b, prior, table[:, 2 * b - 2], table[:, 2 * b - 1])
    return table


def state(moves, y):
    first = moves.find(b"\x01")
    if first < 0:
        return "never"
    if first + 5 < len(y) and not y[first]:
        return "first_loss"
    if any(moves[-5:]):
        return "open"
    profit = sum((1 if loss else -1) for a, loss in zip(moves, y, strict=True) if a)
    return "open" if profit else "spent"


def check_one(table, n, y, opts, b):
    errors = word(n, y ^ opts[1])
    expected = resume(n, y ^ opts[1], opts, "first")
    require(expected == table[0, 0].tobytes(), "true baseline")
    paths = []
    for row in table:
        time, ticket = row[2 * b - 2 : 2 * b]
        ids = np.flatnonzero(time)
        paths.append(sorted((int(time[j]), int(ticket[j]) % 4, int(j), bool(ticket[j] > 3)) for j in ids))
    clean = paths[0]
    amounts = []
    peak = 0
    carry = [0, 0]
    discovered = 0
    for bad, extra in [(-1, -1), *((i, -1) for i in range(n)), *((-1, j) for _, _, j, _ in clean)]:
        ix = bad + 1 if bad < n - 5 else 0
        lane = table[ix, 0].tobytes()
        last = 0
        count = 0
        cost = 0
        for tick, slot, i, urgent in paths[ix]:
            if tick != last:
                count = 0
                last = tick
            count += 1
            require(
                tick >= i + 5 and count == slot and count <= b and (not urgent or count < b),
                "ticket order",
            )
            peak = max(peak, count)
            cost += 1
            if i in (bad, extra):
                # The first disagreeing extra consumes the entire fault budget.
                # Use the third voter and rebuild from the corrected history.
                postpone = int(slot == b)
                carry[int(i == extra)] += postpone
                discovered += int(bad >= 0)
                close = tick + postpone
                require(close < n, "finish before end")
                peak = max(peak, 1 if postpone else count + 1)
                cost += 1
                incorrect = (y >> i) & 1
                votes = (incorrect ^ (i == bad), incorrect ^ (i == extra), incorrect)
                repaired = int(sum(votes) >= 2)
                require(repaired == incorrect, "vote")
                lane = lane[:close] + expected[close:]
                break
        require(lane == expected, "wrong action")
        amounts.append(cost)
    busy = max((len(list(g)) for _, g in groupby(clean, key=lambda r: r[0])), default=0)
    mandatory = sum(int(request) for _, _, _, request in clean)
    essential = sum(int(t != 0) for t in table[0, 1])
    return state(expected, errors), dict(
        people=1,
        score=sum(int(expected[j] == errors[j]) for j in range(20, n)),
        cases=len(amounts),
        asked=len(clean),
        blind=n - 5,
        pivotal=essential,
        urgent=mandatory,
        early=len(clean) - mandatory,
        unused=sum(int(not table[0, 1, j]) for _, _, j, _ in clean),
        worst=max(amounts),
        burst=peak,
        max_person=max(amounts),
        clean_peak=busy,
        split_ordinary=discovered,
        delay_ordinary=carry[0],
        delay_extra=carry[1],
        no_saving=int(len(clean) == n - 5),
        carry=int(any(carry)),
    )


def verify(har, folder, path):
    ref = json.loads(path.read_bytes())
    cells = {}
    for label, rows, paired in blocks(har, folder):
        entries = {}
        for model in ("native", "dual64"):
            counts = {}
            marks = {}
            for tag, i, who, n, y, opts, _ in individuals(rows, paired, model):
                if not tag.startswith("full/"):
                    continue
                key = model + "/" + tag.split("/")[1]
                result = counts.setdefault(
                    key,
                    {
                        str(b): {g: Counter() for g in ("never", "first_loss", "open", "spent", "all")}
                        for b in (2, 3)
                    },
                )
                mark = marks.setdefault(key, hashlib.sha256())
                data = generate(n, y, opts)
                mark.update(bytes([i, who, n]))
                mark.update(data.tobytes())
                for b in (2, 3):
                    status, fields = check_one(data, n, y, opts, b)
                    for name in ("all", status):
                        dest = result[str(b)][name]
                        peaks = {
                            k: max(dest[k], fields[k]) for k in ("burst", "clean_peak", "max_person")
                        }
                        dest.update(fields)
                        for k, v in peaks.items():
                            dest[k] = v
            for key, sign in marks.items():
                entries[key] = {**counts[key], "trace": sign.hexdigest()}
                require(entries[key] == ref["cells"][label][key], label + key)
                print(label, key, flush=True)
        cells[label] = entries
    require(
        ref
        == dict(
            schema="tfcd.capped-receipt.v1",
            protocol=sha(ROOT / "research/CAPPED_RECEIPT_PROTOCOL.md"),
            parent=sha(ROOT / "research/evidence/pivotal-return.json"),
            ledger=sha(folder / "contexts.gz"),
            har=sha(har),
            program=sha(ROOT / "tools/capped_receipt.c"),
            cells=cells,
        ),
        "report",
    )
    print("Verified paired histories, capacities, splits, deadlines and every issued action.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "report"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    verify(args.har, args.folder, args.report)
