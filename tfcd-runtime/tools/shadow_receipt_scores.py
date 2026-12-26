"""Compare actual local memory with the one that never borrowed, including an unobserved wrong report."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from fault_eval import demand
from local_witness_scores import ROOT, cohorts
from outcome_range_scores import geometry, memory, samples

from tfcd.artifacts import digest

PLAN = "d68284acb68c75df845a8102f5213f85abf1bff8c369d826d76e914e80d1c93a"
PARENT = "0df78db519f18be43fc8a499750347cf8839511af45ed82640e100e570346ed7"
METHODS = ("twice", "spent", "paired", "label")
CONTEXT = ("one", "answer", "sign", "exact")
KINDS = ("fixed", "fault", "change", "r20")
FIELDS = [
    "paths",
    "unstable",
    "impossible",
    "first",
    "invalid_switch",
    "loan",
    "used",
    "wrong_injection",
    "mismatch",
    "proposals",
    "different",
    "harm",
    "steps_lost",
    "steps_won",
    "prefix",
    "ends",
    "gain",
    "first_loss",
]


def decide(mode, h, c, counts, total, key):
    row = np.arange(len(h))
    if mode == "label":
        v = counts[row, key]
        cost = total - v.min(1) + v[row, c.astype(int)]
        return 2 * ((h != c) & (total <= 1) & (cost > 1))
    left = counts[row, key * 2 + h]
    right = counts[row, key * 2 + c]
    fail = total - left.min(1) + left[:, 0] > 1
    succeed = total - right.min(1) + right[:, 1] > 1
    if mode == "twice":
        how = left[:, 0] >= 2
    else:
        how = fail & (total == 1)
        if mode == "paired":
            how = how + 2 * (fail & succeed & (total == 0))
    return (h != c) * (total <= 1) * how


def settle(counts, total, key, bit):
    row = np.arange(len(key))
    before = counts[row, key].min(1)
    counts[row, key, bit.astype(int)] += 1
    total += counts[row, key].min(1) - before


def simulate(z, c, rewards, errors, d, method, geo=None):
    """Derive both actions before scoring either. Deliver only at the original due time."""
    n, length = z.shape
    rows = np.arange(n)
    delay = 0 if geo is None else 24
    width = (int(z.max()) + 1) * (1 if method == "label" else 2)
    counts = np.zeros((n, width, 2), dtype=np.int16)
    total = np.zeros(n, int)
    h, h0, a, back, r0, seen, paid, paid0, bad = [np.zeros((n, length), bool) for _ in range(9)]
    operation = np.zeros((n, length), "i1")
    balance = np.zeros((n, 2), int)
    for t in range(length):
        j = t - d
        if j >= 0:
            action = a[:, j]
            if method == "label":
                settle(counts, total, z[:, j], action == seen[:, j])
            else:
                settle(counts, total, 2 * z[:, j] + action, seen[:, j])
            if geo is None:
                for m, (picked, response) in enumerate(((h, back), (h0, r0))):
                    balance[:, m] += (2 * picked[:, j].astype(int) - 1) * np.where(response[:, j], 1, -1)
        if geo is None:
            h[:, t], h0[:, t] = (balance > 0).T
        else:
            for picked, response in ((h, back), (h0, r0)):
                picked[:, t] = memory(picked, response, geo[0][:, t], geo[1][:, t])
        bad[:, t] = total > 1
        if t >= delay:
            operation[:, t] = decide(method, h[:, t], c[:, t], counts, total, z[:, t])
        a[:, t] = np.where(operation[:, t], c[:, t], h[:, t])
        # The scorekeeper alone resolves both reports. The algorithm may only see the issued one.
        for chosen, points, receipt in ((a, paid, seen), (h0, paid0, r0)):
            act = chosen[:, t].astype(int)
            points[:, t] = rewards[rows, t, act]
            receipt[:, t] = points[:, t] ^ errors[rows, t, act]
        back[:, t] = np.where(operation[:, t] == 0, seen[:, t], (operation[:, t] == 2) & ~seen[:, t])
    return np.stack([h, h0, a, operation, back, r0, seen, paid, paid0, bad]).astype("u1")


def summarize(data, violated):
    h, h0, a, code, back, r0, _, actual, other, invalid = data
    wallet = actual.astype(int) - other
    n, length = actual.shape
    touched = code != 0
    demand(np.array_equal(touched, a != h), "choice")
    wrong = back != r0
    diff = h != h0
    harm = wallet < 0
    first = np.where(invalid, np.arange(length), length).min(1)
    loss = np.where(harm, np.arange(length), length).min()
    record = [
        n,
        violated.sum(),
        invalid.any(1).sum(),
        first.min(),
        (touched & invalid.astype(bool)).sum(),
        touched.sum(),
        touched.any(1).sum(),
        (touched & wrong).sum(),
        wrong.any(1).sum(),
        diff.sum(),
        diff.any(1).sum(),
        harm.any(1).sum(),
        harm.sum(),
        (wallet > 0).sum(),
        (wallet.cumsum(1).min(1) < 0).sum(),
        (wallet.sum(1) < 0).sum(),
        wallet.sum(),
        loss if loss < length else -1,
    ]
    demand(not record[4] and record[16] == record[13] - record[12], "ledger")
    digest_ = hashlib.sha256(data.tobytes()).hexdigest()
    seen = np.where(harm.any(1))[0]
    firstrow = int(seen[np.argmin(harm[seen].argmax(1))]) if len(seen) else -1
    return dict(values=dict(zip(FIELDS, map(int, record), strict=True)), trace=digest_, witness=firstrow)


def bit_table(width):
    return np.asarray(list(product((0, 1), repeat=width)), int)


def small():
    panels = {}
    lens = 7
    z0 = bit_table(lens)
    maps = bit_table(2)
    truth = bit_table(4).reshape(16, 2, 2)
    for sole in (False, True):
        allowed = np.flatnonzero((truth.sum(2) == 1).all(1)) if sole else np.arange(16)
        for timing, options in (("clean", [0]), ("both", [3]), ("single", [1, 2])):
            cases = [(-1, 0)] if timing == "clean" else list(product(range(lens), options))
            i, j, k, selection = np.indices((len(z0), 4, len(allowed), len(cases))).reshape(4, -1)
            z = z0[i]
            c = maps[j[:, None], z].astype(bool)
            table = truth[allowed[k, None], z].astype(bool)
            site, targets = np.array(cases)[selection].T
            errors = (np.arange(lens)[None, :, None] == site[:, None, None]) & (
                (targets[:, None, None] & np.array([1, 2])) != 0
            )
            for d in (1, 4):
                for m in ("label",) if sole else METHODS[:3]:
                    run = simulate(z, c, table, errors, d, m)
                    rec = summarize(run, np.zeros(len(i), bool))
                    t = rec["witness"]
                    if t >= 0:
                        rec["event"] = [
                            int(i[t]),
                            int(j[t]),
                            int(allowed[k[t]]),
                            int(site[t]),
                            int(targets[t]),
                        ]
                    values = rec["values"]
                    if m == "spent" or (m in ("paired", "label") and timing != "single"):
                        demand(
                            not (values["mismatch"] or values["steps_lost"] or values["different"]),
                            "safe shadow",
                        )
                    panels[f"{m}-{d}-{timing}"] = rec
    return panels


def context(points, c, method):
    if method == "one":
        return np.zeros_like(c, int)
    if method == "answer":
        return c.astype(int)
    if method == "sign":
        return (points > 0) @ np.array([1, 2, 4, 8]) + 16 * c
    return np.stack([np.unique(x, axis=0, return_inverse=True)[1] for x in points])


def contradiction(z, labels):
    row = np.arange(len(labels))[:, None]
    bank = np.zeros((len(labels), int(z.max()) + 1), np.int8)
    np.bitwise_or.at(bank, (row, z), 1 << labels)
    return (bank == 3).any(1)


def real(tag, data, previous):
    stamp, _, q, c, _, truth, r, _ = samples(tag, data)
    demand(stamp == previous["inputs"], "sample")
    n = len(c)
    ix = (0, 1, 2, 4)
    y = truth[:, ix, :].reshape(-1, 120)
    rep = r[:, ix, :].reshape(-1, 120)
    rewards = y[:, :, None] == np.arange(2)
    errors = np.broadcast_to((y != rep)[:, :, None], rewards.shape)
    kernel = tuple(v.repeat(4, axis=0) for v in geometry(q, 4))
    panels = {}
    for tag_ in CONTEXT:
        z = context(q, c, tag_).repeat(4, axis=0)
        wrong = contradiction(z, y)
        for m in METHODS:
            result = simulate(z, c.repeat(4, axis=0), rewards, errors, 4, m, kernel)
            out = {}
            for j, name in enumerate(KINDS):
                rec = summarize(result[:, j::4], wrong[j::4])
                if not wrong[j::4].any() and m != "twice":
                    demand(
                        not rec["values"]["mismatch"] and not rec["values"]["steps_lost"], "admissible"
                    )
                out[name] = rec
            panels[f"{tag_}-{m}"] = out
    return dict(inputs=stamp, count=n, panels=panels)


def logic():
    # First two entries count votes for H failure/success, second two for C failure/success.
    table = []
    for left, right, u, v, other in product(range(4), range(4), range(4), range(4), range(2)):
        pairs = {
            (h, c): other + (left if h else right) + (u if c else v) for h, c in product((0, 1), repeat=2)
        }
        live = {x: n for x, n in pairs.items() if n <= 1}
        if not live:
            continue
        delta = other + min(left, right) + min(u, v)
        fail = delta + left - min(left, right) > 1
        gain = delta + v - min(u, v) > 1
        improve = (0, 1) in live
        tested = []
        for shared in (False, True):
            possible = [set(), set()]
            for (h, c), cost in live.items():
                for p, q in product((0, 1), repeat=2):
                    if cost + max(p, q) <= 1 and (not shared or p == q):
                        possible[c ^ q].add(h ^ p)
            allowed = improve and (1, 0) not in live and all(len(t) <= 1 for t in possible)
            formula = improve and fail and (delta == 1 or (shared and gain))
            demand(allowed == formula, "admission")
            tested.append(int(allowed))
        table.append([left, right, u, v, other, int(improve), *tested])
    a = np.array(table, dtype="u1")
    return dict(
        rows=len(table), sums=a[:, 5:].sum(0).tolist(), trace=hashlib.sha256(a.tobytes()).hexdigest()
    )


def score(har, wisdm):
    root = ROOT / "research"
    parent = root / "evidence/outcome-range.json"
    demand(digest(root / "SHADOW_RECEIPT_PROTOCOL.md") == PLAN and digest(parent) == PARENT, "plan")
    demand(
        digest(har) == "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
        and digest(wisdm) == "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469",
        "archives",
    )
    prior = json.loads(parent.read_bytes())["panels"]
    law = logic()
    finite = small()
    panels = {}
    for tag, data in cohorts(har, wisdm):
        result = real(tag, data, prior[tag])
        panels[tag] = result
        print(tag, [result["panels"]["sign-spent"][name]["values"]["gain"] for name in KINDS], flush=True)
    return dict(
        schema="tfcd.shadow-receipt.v1",
        protocol=PLAN,
        parent=PARENT,
        support=law,
        finite=finite,
        panels=panels,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for param in ("har", "wisdm", "output"):
        p.add_argument(param, type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "exists")
    data = score(args.har, args.wisdm)
    text = (
        json.dumps(data, sort_keys=True, separators=(",", ":"))
        .replace('{"trace":', '{\n"trace":')
        .replace('{"event":', '{\n"event":')
    )
    with args.output.open("x") as f:
        f.write(text + "\n")
