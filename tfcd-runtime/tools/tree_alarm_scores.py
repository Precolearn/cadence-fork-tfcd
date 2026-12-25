"""Causal prefix test, every single receipt corruption and three non-intervening routing contrasts."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from fault_eval import demand
from tree_alarm_eval import ARMS, GROUPS, PLAN, WIDTH, controls, selection

from tfcd.artifacts import digest, write

METHODS = ("protected", "unsupported_allowed", "unprotected")
CASES = ("fixed", "fault", "change")


def edges(x):
    """Kruskal with edge ties determined by the points, never the observation order."""
    n = len(x)
    order = np.lexsort(x.T[::-1])
    u = x[order]
    if np.any(np.all(u[1:] == u[:-1], axis=1)):
        return None
    a, b = np.triu_indices(n, 1)
    d = ((u[a] - u[b]) ** 2).sum(1)
    parent = list(range(n))

    def root(j):
        while j != parent[j]:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    pairs = []
    for i in np.argsort(d, kind="stable"):
        p, q = int(a[i]), int(b[i])
        v, w = root(p), root(q)
        if v != w:
            parent[v] = w
            pairs.append((p, q))
            if len(pairs) == n - 1:
                break
    demand(len(pairs) == n - 1, "disconnected tree")
    return order[np.asarray(pairs)].T


@lru_cache(maxsize=160)
def threshold(n, b):
    demand(0 < b < n <= 119, "time")
    ways = comb(n, b)
    total = 0
    for k in range(n):
        total += 2 * comb(n - 1, k)
        if 3200 * total > ways:
            return k - 1
    raise ValueError("threshold")


def counts(answers, pairs):
    """For each received single flip, maximize conflicts over all possible repairs."""
    m, n = answers.shape
    a, b = pairs
    bad = answers[:, a] != answers[:, b]
    sign = 1 - 2 * bad.astype(np.int16)
    delta = np.zeros((m, n + 1), dtype=np.int16)
    for v in (a, b):
        np.add.at(delta, (np.arange(m)[:, None], v), sign)
    single = bad.sum(1)[:, None] + delta
    # The last row and column denote an unchanged receipt and no repair, respectively.
    extra = np.broadcast_to(delta[:, None, :], (m, n + 1, n + 1)).copy()
    diag = np.arange(n)
    extra[:, diag, diag] = -delta[:, :n]
    extra[:, a, b] -= 2 * sign
    extra[:, b, a] -= 2 * sign
    return single, single + extra.max(2)


def support(answers, split):
    """Require six of each label in both observed segments, recomputed after each fault."""
    m, n = answers.shape
    ready = np.ones((m, n + 1), bool)
    for s in (slice(0, split), slice(split, n)):
        part = answers[:, s]
        total = np.broadcast_to(part.sum(1, dtype=int)[:, None], ready.shape).copy()
        total[:, s] += 1 - 2 * part.astype(int)
        ready &= (total >= 6) & (total <= part.shape[1] - 6)
    return ready


def first(points, receipts):
    """Only completed receipts can affect the next action. A run of L actions has L-1 looks at most."""
    length = len(points)
    demand(
        points.shape == (length, 4)
        and 1 < length <= 120
        and np.isfinite(points).all()
        and np.all(np.abs(points) < 128),
        "observations",
    )
    demand(
        receipts.ndim == 2 and receipts.shape[1] == length and np.isin(receipts, [0, 1]).all(), "receipts"
    )
    hits = np.full((len(receipts), 4, length + 1), length, dtype=np.uint8)
    width = np.zeros((len(receipts), length + 1), dtype=np.uint8)
    for n in range(41, length):
        pairs = edges(points[:n])
        if pairs is None:
            continue
        for b in (28, 42):
            if n <= b:
                continue
            observed = receipts[:, :n]
            ok = support(observed, n - b)
            candidate = observed.astype("u1")
            candidate[:, n - b :] ^= 1
            raw, high = counts(candidate, pairs)
            limit = threshold(n, b)
            possible = np.stack((ok & (high <= limit), high <= limit, ok & (raw <= limit), ok), axis=1)
            # Faults from n onward have not happened yet. The last column is the unaltered prefix.
            mask = np.empty_like(hits, dtype=bool)
            mask[:, :, :n] = possible[:, :, :n]
            mask[:, :, n:] = possible[:, :, n:]
            mask &= hits == length
            width[mask[:, 0]] = b
            hits[mask] = n
    return hits, width


def inspect(points, y, cut, ledger):
    demand(0 < cut < len(y), "cut")
    after = y.copy()
    after[cut:] ^= 1
    t, w = first(points, np.stack((y, after)))
    ledger.update(t.tobytes() + w.tobytes())
    row = [len(y), cut]
    for mode in range(4):
        a, b = t[:, mode]
        row.extend(map(int, (a[-1], a[cut], b[-1], a.min(), b.min(), b.max())))
    row.extend(map(int, (w[0, -1], w[0, cut], w[1, -1])))
    return row


def describe(rows):
    a = np.array(rows, dtype=int)
    length, cut = a[:, :2].T
    table = {}
    for j, label in enumerate((*METHODS, "support")):
        fixed, fault, change, possible, early, late = a[:, 2 + j * 6 : 8 + j * 6].T
        if label == "support":
            table[label] = dict(
                fixed=int((fixed < length).sum()),
                fault=int((fault < length).sum()),
                change=int((change < length).sum()),
            )
            continue
        sure = (early > cut) & (late <= cut + 42) & (late < length)
        fast = (change > cut) & (change <= cut + 42) & (change < length)
        table[label] = dict(
            fixed=int((fixed < length).sum()),
            fault=int((fault < length).sum()),
            change=int((change < length).sum()),
            timely=int(fast.sum()),
            possible_false=int((possible < length).sum()),
            always_timely=int(sure.sum()),
            premature=int((early <= cut).sum()),
            missed=int(((late >= length) | (late > cut + 42)).sum()),
            delays=[int((sure & (late - cut <= k)).sum()) for k in (14, 28, 35, 42)],
        )
    return table


def route(c, history, y, cut, hits):
    h, a = history.transpose(2, 0, 1)
    stats = []
    for case, (branch, clock) in enumerate(zip((y, y.copy(), y.copy()), hits, strict=True)):
        if case == 1:
            branch[cut] ^= 1
        if case == 2:
            branch[cut:] ^= 1
        answers = branch if case != 1 else y
        partial = np.cumsum((c == branch).astype(int) - (h[case] == branch).astype(int))
        before = np.r_[0, partial[:-1]]
        fresh = before.copy()
        if clock < len(y):
            fresh[clock:] -= before[clock]
        use = before > 2
        local = h[case]
        reset = np.where(fresh > 2, c, local)
        hold = np.where(use, c, local)
        retreat = np.where(use & (np.arange(len(y)) < clock), c, local)
        tally = [int((v == answers).sum()) for v in (local, c, a[case], hold, retreat, reset)]
        helped = (reset == answers) & (local != answers)
        hurt = (reset != answers) & (local == answers)
        window = slice(cut + 1, cut + 21)
        tally.extend(
            (
                int(helped.sum()),
                int(hurt.sum()),
                int(tally[-1] < tally[0]),
                int((local[window] == answers[window]).sum()),
                int((reset[window] == answers[window]).sum()),
            )
        )
        stats.append(tally)
    return stats


def panel(records, g):
    ledger = hashlib.sha256()
    cases = []
    routes = np.zeros((2, 2, 3, 11), dtype=int)
    for ix in range(80):
        row = records[0, ix]
        group, model, cut = map(int, row[:3])
        demand((group, model) == (g + ix // 20, ix % 20) and 40 <= cut <= 77, "group")
        demand(np.array_equal(row[:-1440], records[1, ix, :-1440]), "pairing")
        y, c = row[3:243].reshape(2, 120)
        q = np.frombuffer(row[243:-1440].tobytes(), "<f8").reshape(120, 4)
        live = records[:, ix, -1440:].reshape(2, 2, 3, 120, 2)
        demand(np.all(row[3:243] < 2) and np.all(live < 2), "predictions")
        rec = inspect(q, y, cut, ledger)
        cases.append(rec)
        for arm in range(2):
            for initial in range(2):
                routes[arm, initial] += route(c, live[arm, initial], y ^ initial, cut, rec[2:5])
    checks = {}
    for i, arm in enumerate(ARMS):
        checks[arm] = {}
        for j, start in enumerate(("A", "B")):
            out = {}
            for u, world in enumerate(CASES):
                stats = routes[i, j, u].tolist()
                demand(stats[5] - stats[0] == stats[6] - stats[7], "accounting")
                out[world] = dict(totals=stats, passed=stats[8] == 0 and (u < 2 or stats[5] > stats[0]))
            checks[arm][start] = out
    table = describe(cases)
    primary = table["protected"]
    ok = primary["possible_false"] <= 4 and primary["always_timely"] >= 76
    return dict(
        groups=[g, g + 3], clocks=ledger.hexdigest(), rows=cases, summary=table, passed=ok, actions=checks
    )


def score(wisdm, folder):
    refs = selection()
    trace = json.loads((folder / "trace.json").read_bytes())
    demand(
        digest(wisdm) == refs["wisdm"]
        and refs == trace["selection"] == json.loads((folder / "selection.json").read_bytes()),
        "selection",
    )
    demand(trace["blocks"].keys() == GROUPS.keys(), "panels")
    results = {}
    actions = True
    for name, groups in GROUPS.items():
        count = len(groups) * 40
        meta = trace["blocks"][name]
        with gzip.open(folder / (name + ".bin.gz")) as f:
            data = f.read(count * WIDTH + 1)
        demand(
            len(data) == count * WIDTH
            and hashlib.sha256(data).hexdigest() == meta["records"]
            and meta["paths"] == 6 * count,
            "ledger",
        )
        blocks = np.frombuffer(data, "u1").reshape(2, -1, 80, WIDTH)
        results[name] = []
        for j in range(blocks.shape[1]):
            result = panel(blocks[:, j], groups.start + j * 4)
            results[name].append(result)
            actions &= all(
                case["passed"]
                for arm in result["actions"].values()
                for start in arm.values()
                for case in start.values()
            )
            print(name, result["groups"], result["summary"]["protected"], flush=True)
    personal = {}
    ledger = hashlib.sha256()
    for name, who, order, q, y in controls(wisdm):
        group = personal.setdefault(name, {}).setdefault(order, dict(rows=[]))
        demand(who == 1630 + len(group["rows"]), "ordered individuals")
        group["rows"].append(inspect(q, y, (len(y) - 1) // 2, ledger))
    for equipment in personal.values():
        for group in equipment.values():
            demand(len(group["rows"]) == 21, "individuals")
            group["summary"] = describe(group["rows"])
    return dict(
        schema="tfcd.tree-alarm.v1",
        protocol=PLAN,
        trace=trace,
        panels=results,
        individuals=personal,
        personal_clocks=ledger.hexdigest(),
        passed=dict(
            alarms=all(b["passed"] for items in results.values() for b in items), actions=actions
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wisdm", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.folder / "tree-alarm.json", score(args.wisdm, args.folder))
