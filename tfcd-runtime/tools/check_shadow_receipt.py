"""Replay a never-borrowing local path. Use literal assignments and distinct contradiction bins."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from check_local_witness import datasets
from check_outcome_range import original_clock, prepare
from check_validity import ROOT, require, sha

PLAN = "d68284acb68c75df845a8102f5213f85abf1bff8c369d826d76e914e80d1c93a"
PARENT = "0df78db519f18be43fc8a499750347cf8839511af45ed82640e100e570346ed7"
RULES = ["twice", "spent", "paired", "label"]
MODES = ["fixed", "fault", "change", "r20"]


def transfer(counts, shared):
    f, g, m, n, spent = counts
    votes = [0] * f + [1] * g
    claims = [0] * m + [1] * n
    triples = set()
    for h, c in product((0, 1), repeat=2):
        bill = sum(h != r for r in votes) + sum(c != r for r in claims) + spent
        if bill > 1:
            continue
        triples.add((h, c, h, c))
        if bill == 0:
            triples.add((h, c, 1 - h, 1 - c))
            if not shared:
                triples.add((h, c, 1 - h, c))
                triples.add((h, c, h, 1 - c))
    if not triples:
        return None
    benefit = any(c > h for h, c, _, _ in triples)
    works = any(
        all(c >= h and rule[rc] == rh for h, c, rh, rc in triples) for rule in product(range(2), repeat=2)
    )
    return int(benefit), int(benefit and works)


def laws():
    rows = []
    for counts in product(range(4), range(4), range(4), range(4), range(2)):
        a = transfer(counts, False)
        if a is None:
            continue
        b = transfer(counts, True)
        rows.append([*counts, *a, b[1]])
    return dict(
        rows=len(rows),
        sums=np.sum(rows, axis=0).tolist()[-3:],
        trace=hashlib.sha256(bytes(x for z in rows for x in z)).hexdigest(),
    )


def statistics(x, broken):
    h, b, _, mode, filled, shadow, _, scores, baseline, refuse = x
    n, length = scores.shape
    called = mode > 0
    delta = scores.astype(int) - baseline
    losses = np.argwhere(delta.T < 0)
    first, witness = map(int, losses[0]) if len(losses) else (-1, -1)

    def total(mask):
        return int(np.count_nonzero(mask))

    def ever(mask):
        return total(np.any(mask, axis=1))

    values = dict(
        paths=n,
        unstable=total(broken),
        impossible=ever(refuse),
        first=int(np.nonzero(refuse.any(0))[0][0]) if refuse.any() else length,
        invalid_switch=total(called & refuse.astype(bool)),
        loan=total(called),
        used=ever(called),
        wrong_injection=total(called & (filled != shadow)),
        mismatch=ever(filled != shadow),
        proposals=total(h != b),
        different=ever(h != b),
        harm=ever(delta < 0),
        steps_lost=total(delta < 0),
        steps_won=total(delta > 0),
        prefix=ever(np.cumsum(delta, axis=1) < 0),
        ends=total(delta.sum(1) < 0),
        gain=int(scores.sum()) - int(baseline.sum()),
        first_loss=first,
    )
    return dict(
        values=values, trace=hashlib.sha256(x.astype("u1").tobytes()).hexdigest(), witness=witness
    )


def small_run(z, c, d, mode, raw, flip):
    n, T = z.shape
    batch = np.arange(n)
    responses = np.zeros((10, n, T), int)
    h, b, a, code, fill, shadow, seen, win, base, refuse = responses
    # All sixteen functions on (z,a) and an exact allowance of zero or one changed bit.
    hypothesis = np.array(list(product((0, 1), repeat=4))).reshape(16, 2, 2)
    possible = np.array([mode != "label" or np.all(y[:, 0] != y[:, 1]) for y in hypothesis])
    masks = np.array(
        [
            [sum(1 << i for i in np.where(possible & (hypothesis[:, z0, act] == 1))[0]) for act in (0, 1)]
            for z0 in (0, 1)
        ]
    )
    clean = np.full(n, sum(2 ** int(i) for i in np.where(possible)[0]))
    live = clean.copy()
    for t in range(T):
        j = t - d
        if j >= 0:
            match = np.where(seen[:, j], masks[z[:, j], a[:, j]], ~masks[z[:, j], a[:, j]])
            live = (live & match) | clean
            clean = clean & match
        refuse[:, t] = live == 0
        for picked, report in ((b, shadow), (h, fill)):
            stop = max(0, j + 1)
            picked[:, t] = np.sum(picked[:, :stop] == report[:, :stop], axis=1) * 2 > stop
        choice = h[:, t]
        H = masks[z[:, t], choice]
        C = masks[z[:, t], c[:, t]]
        eligible = (live != 0) & (choice != c[:, t])
        known = (live & H) == 0
        if mode == "twice":
            losses = (
                (z[:, :stop] == z[:, t, None]) & (a[:, :stop] == choice[:, None]) & (seen[:, :stop] == 0)
            ).sum(1)
            code[:, t] = eligible & (losses >= 2)
        elif mode == "label":
            code[:, t] = 2 * (eligible & known)
        else:
            code[:, t] = eligible & known & (clean == 0)
            if mode == "paired":
                code[:, t] += 2 * (eligible & known & (clean != 0) & ((live & ~C) == 0))
        a[:, t] = choice ^ (code[:, t] > 0)
        for chosen, pay, label in ((b, base, shadow), (a, win, seen)):
            pay[:, t] = raw[batch, z[:, t], chosen[:, t]]
            label[:, t] = pay[:, t] ^ ((flip[:, 0] == t) & (((flip[:, 1] >> chosen[:, t]) & 1) != 0))
        fill[:, t] = np.select((code[:, t] == 1, code[:, t] == 2), (0, 1 - seen[:, t]), seen[:, t])
    return responses


def toy():
    grid = np.asarray(list(product((0, 1), repeat=7)))
    source = np.asarray(list(product((0, 1), repeat=2)))
    worlds = np.asarray(list(product((0, 1), repeat=4))).reshape(16, 2, 2)
    records = {}
    for mode in RULES:
        codes = [6, 5, 10, 9] if mode == "label" else range(16)
        for category, mask in (("clean", ()), ("both", (3,)), ("single", (1, 2))):
            faults = list(product(range(7), mask)) or [(-1, 0)]
            z, m, g, w, k = np.array(
                [
                    (s, c, q, t, p)
                    for s, c, q in product(range(128), range(4), sorted(codes))
                    for t, p in faults
                ]
            ).T
            events = grid[z]
            frozen = source[m[:, None], events]
            for d in (1, 4):
                trace = small_run(events, frozen, d, mode, worlds[g], np.column_stack((w, k)))
                stat = statistics(trace, [])
                j = stat["witness"]
                if j != -1:
                    stat["event"] = list(map(int, (z[j], m[j], g[j], w[j], k[j])))
                records[f"{mode}-{d}-{category}"] = stat
    return records


def read_world(keys, shared, goal, shown, info, mode):
    n, steps = shared.shape
    idx, weight = info
    row = np.arange(n)
    log = np.zeros((10, n, steps), "i1")
    h, b, a, op, fill, report, actual, paid, other, blocked = log
    # Counterfactual baseline votes come only from the published bit history.
    b[:] = ((2 * shown.astype(float)[row[:, None, None], idx] - 1) * weight).sum(2) > 0
    other[:] = b == goal
    report[:] = b == shown
    ledger = np.zeros((n, 2 * (keys.max() + 1), 2), np.int16)
    for t in range(steps):
        j = t - 4
        if j >= 0:
            cell = 2 * keys[:, j]
            bit = shown[:, j] if mode == "label" else actual[:, j]
            if mode != "label":
                cell = cell + a[:, j]
            ledger[row, cell, bit] += 1
        both = (ledger > 0).all(2)
        several = both.sum(1) > 1
        severe = ((ledger > 1).all(2)).any(1)
        impossible = several | severe
        blocked[:, t] = impossible
        conflict = both.any(1)
        ids = idx[:, t, :]
        stored = h[row[:, None], ids]
        wins = fill[row[:, None], ids]
        h[:, t] = ((2 * (stored == wins).astype(int) - 1) * weight[:, t]).sum(1) > 0
        H = h[:, t]
        C = shared[:, t].astype(int)
        key = keys[:, t] * 2
        if mode == "label":
            negatives = ledger[row, key, C]
            positives = ledger[row, key, H]
        else:
            negatives, positives = ledger[row, key + H].T
        enough = (negatives >= 2) | (conflict & (negatives == 1) & (positives == 0))
        eligible = (t >= 24) & ~impossible & (C != H)
        if mode == "twice":
            op[:, t] = eligible & (negatives > 1)
        elif mode == "label":
            op[:, t] = 2 * (eligible & enough)
        else:
            op[:, t] = eligible & enough & conflict
            if mode == "paired":
                op[:, t] += 2 * (eligible & enough & ~conflict & (ledger[row, key + C, 1] >= 2))
        a[:, t] = np.where(op[:, t] > 0, C, H)
        actual[:, t] = a[:, t] == shown[:, t]
        paid[:, t] = a[:, t] == goal[:, t]
        fill[:, t] = (op[:, t] != 1) & ((op[:, t] == 2) ^ (actual[:, t] > 0))
    return log


def audit(source):
    summary, params = source
    x, _, y, rep, _, shared = params
    n = len(shared)
    modes = (0, 1, 2, 4)
    goal = np.concatenate([y[:, j] for j in modes])
    shown = np.concatenate([rep[:, j] for j in modes])
    c = np.tile(shared, (4, 1))
    lookup = tuple(np.tile(u, (4, 1, 1)) for u in original_clock(x, 4))
    sign = sum((x[:, :, i] > 0).astype(int) << i for i in range(4))
    exact = []
    for sequence in x:
        seen = {}
        exact.append([seen.setdefault(v.tobytes(), len(seen)) for v in sequence])
    results = {}
    for style, z in (
        ("one", np.zeros_like(shared)),
        ("answer", shared),
        ("sign", 16 * shared + sign),
        ("exact", np.array(exact)),
    ):
        keys = np.tile(z.astype(int), (4, 1))
        # Does an input key occur in both target classes on the same path?
        errors = np.array(
            [not set(row[v == 1]).isdisjoint(row[v == 0]) for row, v in zip(keys, goal, strict=True)]
        )
        for policy in RULES:
            raw = read_world(keys, c, goal, shown, lookup, policy)
            report = {
                tag: statistics(block, wrong)
                for tag, block, wrong in zip(
                    MODES, np.split(raw, 4, axis=1), np.split(errors, 4), strict=True
                )
            }
            results[style + "-" + policy] = report
    return dict(inputs=summary, count=n, panels=results)


def verify(har, wisdm, report):
    parent = ROOT / "research/evidence/outcome-range.json"
    require(sha(ROOT / "research/SHADOW_RECEIPT_PROTOCOL.md") == PLAN and sha(parent) == PARENT, "plan")
    require(
        sha(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and sha(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    expected = json.loads(report.read_bytes())
    source = json.loads(parent.read_bytes())["panels"]
    law = laws()
    require(law == expected["support"], "single step mapping")
    finite = toy()
    for k, v in finite.items():
        require(v == expected["finite"][k], "toy " + k)
    print("Verified all finite events and admissible response mappings.", flush=True)
    panels = {}
    for tag, *args in datasets(har, wisdm):
        job = prepare(*args)
        require(job[0] == source[tag]["inputs"], "draw")
        checked = audit(job)
        for key, col in checked["panels"].items():
            for w, values in col.items():
                require(values == expected["panels"][tag]["panels"][key][w], f"{tag} {key} {w}")
        panels[tag] = checked
        print(tag, "verified", flush=True)
    require(
        expected
        == dict(
            schema="tfcd.shadow-receipt.v1",
            protocol=PLAN,
            parent=PARENT,
            support=law,
            finite=finite,
            panels=panels,
        ),
        "report",
    )
    print("Rebuilt every shadow, delivered receipt, H-only comparison and per-step loss.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for path in ("har", "wisdm", "report"):
        p.add_argument(path, type=Path)
    verify(**vars(p.parse_args()))
