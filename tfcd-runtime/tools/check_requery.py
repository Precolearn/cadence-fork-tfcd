"""Reconstruct rechecks with a receipt matrix and compare every action, expense and interval."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_personal import unpack
from check_validity import ROOT, require, sha
from personal_eval import subjects

PROTOCOL = "ddea660deddff8c67f5723cd98fbe28d100e8f0afaf3d80517854d438c75cd58"
BASE = "bc23ffcc4c1c1a460cf2193c2f636b0482274f6b1e22992d66bbb6c841d06b37"
WORLDS = ["fixed", "whole", "same", "other", "return", "masked", "stale", "bad_first"]
ORDER = ["C", "M", "L", "G", "Lr", "P", "M_back", "any_back", "scope", "flip_C", "flip_M"]


def observable(n):
    times = np.arange(n)
    odd = times[1::2]
    delivered = (times[:, None] - odd[None, :]) > 4
    return odd, delivered


def table(points, idx, receipts):
    age = np.arange(len(points))[:, None] - idx
    usable = age > 4
    score = np.cumsum(usable[:, ::-1], axis=1)[:, ::-1]
    dist = np.sum(np.square(points[:, None] - points[idx]), axis=-1)

    def nearest(k):
        ready = usable & (score <= k)
        dist_rank = np.where(ready, dist, np.inf)
        nearest = np.lexsort((age, dist_rank), axis=1)[:, :5]
        mask = np.take_along_axis(ready, nearest, axis=1)
        votes = np.sum(mask * (receipts[idx[nearest]].astype(int) * 2 - 1), axis=1)
        last = np.max(np.where(mask, idx[nearest], -1), axis=1)
        return np.where(votes == 0, (last >= 0) & (receipts[last] == 1), votes > 0).astype(int)

    def choose(first, second):
        near = usable & (score <= 3)
        left = (near & (first[idx] == receipts[idx])).sum(axis=1)
        right = (near & (second[idx] == receipts[idx])).sum(axis=1)
        return np.where(left > right, first, second)

    return choose(nearest(16), nearest(64)), choose, usable.sum(axis=1)


def signal(q):
    odd, delivered = observable(len(q))
    which = np.arange(3, len(odd), 2)
    repeats = odd[which]
    samples = q[repeats]
    # Only the last completed agreeing pair determines the current flag.
    ends = which[1:][samples[1:] == samples[:-1]]
    pos = np.searchsorted(ends, delivered.sum(1), side="left")
    old = np.r_[q[1], q[odd[ends]]]
    return old[pos] != q[1]


def observations(fixed, world, errors):
    n = len(fixed)
    tick = np.arange(n)
    current = fixed.copy()
    switching = tick >= n // 2
    if world == "return":
        switching[3 * n // 4 :] = False
    if world in ("fixed", "bad_first"):
        switching[:] = False
    if world == "same":
        switching &= fixed == fixed[1]
    if world == "other":
        switching &= fixed != fixed[1]
    current[switching] = 1 - current[switching]
    majority = errors.sum(axis=1) >= 3
    costs = [
        3 + (sum(row[:3]) != 3) + (sum(row[:4]) < 3) for row in (errors == majority[:, None]).tolist()
    ]
    odd = np.arange(1, n, 2)
    usual = np.zeros(n, dtype=int)
    usual[odd] = (fixed if world == "masked" else current)[odd] ^ majority
    if world == "bad_first":
        usual[1] = 1 - usual[1]
    q = usual.copy()
    for k in range(3, len(odd), 2):
        t = odd[k]
        switched = (
            t >= n // 2 and world in ("whole", "same", "return") and (world != "return" or t < 3 * n // 4)
        )
        q[t] = int(fixed[1]) ^ int(switched) ^ int(majority[k])
    return current, usual, q, sum(costs)


def derive(fixed, x, world, errors, providers):
    n = len(x)
    odd, seen = observable(n)
    current, usual, q, bill = observations(fixed, world, errors)
    local, choose, count = table(x, odd, usual)
    fresh = np.delete(odd, np.arange(3, len(odd), 2))
    limited = table(x, fresh, q)[0]
    alert = signal(q)
    paths = {}
    for past, pair in providers.items():
        c, m = pair["dual"], pair["matched"]
        g = np.where(count >= 5, choose(c, local), c)
        initial = seen[:, 0] & (q[1] == c[1])
        back = alert & initial
        outputs = [c, m, local, g, limited]
        for source, used in ((c, back), (m, alert & (q[1] == m[1])), (c, alert), (c, back & (c == c[1]))):
            value = source.copy()
            value[used] = limited[used]
            outputs.append(value)
        for origin in (c, m):
            outputs.append(np.where(alert, 1 - origin, origin))
        paths[past] = (np.stack(outputs), back)
    return current, usual, q, bill, alert, paths


def check_row(item, key, world, past, n, usual, reply, bill, flag, actions, back):
    require(
        set(item) == {"key", "case", "past", "n", "paid", "usual", "reply", "flags", "back", "actions"},
        "fields",
    )
    require(
        (tuple(item["key"]), item["case"], item["past"], item["n"], item["paid"])
        == (key, world, past, n, bill),
        "record",
    )
    for name, bits in (
        ("usual", usual),
        ("reply", reply),
        ("flags", flag),
        ("back", back),
        ("actions", actions),
    ):
        expected = unpack(item[name], bits.size)
        require(np.array_equal(expected, bits.reshape(-1)), "recomputed " + name)


def add(cell, user, y, fixed, q, bill, flag, decisions, back):
    n = len(y)
    m = n // 2
    stop = 3 * n // 4 if cell["case"] == "return" else n
    match = bool(q[1] == decisions[0, 1])
    x = np.arange(n)
    good = decisions == y
    different = decisions != decisions[0]
    on = x >= m
    changed = fixed != y
    # Count the four possible outcomes of selecting the local source, even ties.
    audit = cell.setdefault("audit", Counter())
    audit.update(
        streams=1,
        queries=n // 2,
        votes=bill,
        repeated=len(range(7, n, 4)),
        matched=int(match),
        flagged=int(sum(flag.tolist())),
        any_flag=int(any(flag)),
        already=int(flag[m - 1]),
        changed_stream=int(any(changed)),
        assigned=int(sum(back[m:].tolist())),
    )
    first = next((j for j in range(m, stop) if flag[j] and not flag[m - 1]), n)
    detected = first < stop and first - m < 24
    if detected:
        cell.setdefault("delays", Counter()).update([str(first - m + 1)])
    audit.update(
        timely=int(detected),
        with_change=int(detected and any(changed)),
        released=int(detected and stop < n and flag[stop - 1] and any(~flag[stop : stop + 24])),
    )
    for label, c, local_hit in (
        ("both_correct", True, True),
        ("both_wrong", False, False),
        ("local_only", False, True),
        ("donor_only", True, False),
    ):
        audit.update({label: int(np.count_nonzero(on & back & (good[0] == c) & (good[4] == local_hit)))})
    for period, ix in (
        ("all", x >= 0),
        ("post", on),
        ("changed", changed),
        ("unchanged", on & ~changed),
        ("matched", on & match),
        ("unmatched", on & (not match)),
    ):
        slots = cell.setdefault("periods", {}).setdefault(
            period,
            dict(
                n=0,
                hits=np.zeros(11, dtype=int),
                changes=np.zeros(11, dtype=int),
                wins=np.zeros(11, dtype=int),
            ),
        )
        slots["n"] += int(np.count_nonzero(ix))
        slots["hits"] += np.count_nonzero(good[:, ix], axis=1)
        slots["changes"] += np.count_nonzero(different[:, ix], axis=1)
        slots["wins"] += np.count_nonzero((different & good)[:, ix], axis=1)
    a = cell.setdefault("people", {}).setdefault(user, np.zeros(12, dtype=int))
    a[:-1] += good[:, m:].sum(axis=1)
    a[-1] += n - m


def finish(cell):
    ids = cell.pop("people")
    require(len(ids) == 15, "person count")
    for col in cell["periods"].values():
        require(
            np.array_equal(col["hits"] - col["hits"][0], 2 * col["wins"] - col["changes"]), "accounting"
        )
        for metric in ("hits", "changes", "wins"):
            col[metric] = col[metric].tolist()
    cell.setdefault("delays", {})
    tests = {}
    for label in ("P-C", "P-G", "P-M_back", "P-L", "Lr-L"):
        i, j = (ORDER.index(k) for k in label.split("-"))
        diffs = [a[i] - a[j] for a in (ids[p] for p in sorted(ids))]
        ratios = [v / ids[p][-1] for v, p in zip(diffs, sorted(ids), strict=True)]
        means = np.random.default_rng(25122609).choice(ratios, (10000, 15)).mean(axis=1)
        tests[label] = dict(
            net=int(sum(diffs)),
            mean=round(float(np.mean(ratios)), 12),
            ci95=np.percentile(means, [2.5, 97.5]).round(12).tolist(),
        )
    cell["tests"] = tests


def certify(groups):
    out = {}
    for key, cell in groups.items():
        if cell["case"] != "fixed":
            continue
        root = key.removesuffix("/fixed")
        flipped = groups[root + "/whole"]

        def lower(item, control):
            return item["tests"]["P-" + control]["ci95"][0]

        detectable = cell["audit"]["flagged"] <= 408 and flipped["audit"]["timely"] >= 882
        passed = lower(cell, "C") > -0.02 and lower(flipped, "C") > 0 and lower(flipped, "G") > 0
        out[root] = dict(
            monitor=detectable,
            relative=passed,
            specific=passed and lower(cell, "M_back") > -0.02 and lower(flipped, "M_back") > 0,
        )
    return out


def verify(har, donor, personal, folder):
    path = folder / "events.jsonl"
    info = json.loads((folder / "requery.json").read_bytes())
    parent = ROOT / "research/evidence/personal.json"
    record = ROOT / "research/evidence/disjoint.json"
    require(
        sha(parent) == BASE == info["source"]
        and sha(ROOT / "research/REQUERY_PROTOCOL.md") == PROTOCOL == info["protocol"],
        "source codebook",
    )
    expected = json.loads(parent.read_bytes())
    require(sha(record) == expected["source"], "lineage")
    src = json.loads(record.read_bytes())
    inputs = {"har": sha(har), "donor": sha(donor), "personal": sha(personal)}
    require(
        inputs
        == info["inputs"]
        == {"har": src["har"], "donor": src["trace"], "personal": expected["trace"]},
        "inputs",
    )
    require(info["methods"] == ORDER and sha(path) == info["trace"], "ledger hash")
    groups = {}
    streams = ticks = 0
    with path.open(encoding="ascii") as events, personal.open(encoding="ascii") as history:
        for key, x, fixed, providers in subjects(har, donor):
            side, rep, i, p, order = key
            n = len(x)
            errors = (
                np.random.default_rng([25122606, p, rep, i]).uniform(size=n * 5).reshape(n, 5)[1::2]
                < 0.01
            )
            initial = {}
            anchors = {}
            for case in WORLDS:
                y, usual, q, bill, flag, paths = derive(fixed, x, case, errors, providers)
                anchors[case] = flag
                for past in ("fixed", "reversing"):
                    a, back = paths[past]
                    item = json.loads(next(events))
                    check_row(item, key, case, past, n, usual, q, bill, flag, a, back)
                    if case in ("fixed", "whole", "masked"):
                        old = json.loads(next(history))
                        require(
                            old["key"] == list(key)
                            and old["past"] == past
                            and old["world"] == ("reversing" if case == "whole" else case),
                            "prior row",
                        )
                        before = unpack(old["decisions"], n * 11).reshape(11, n)
                        require(
                            np.array_equal(a[:4], before[[3, 4, 2, 7]])
                            and np.array_equal(usual, unpack(old["answers"], n))
                            and bill == old["votes"],
                            "changed control",
                        )
                    if case == "fixed":
                        initial[past] = q, a
                    if case == "masked":
                        old_q, old_a = initial[past]
                        require(
                            np.array_equal(old_q, q) and np.array_equal(a, old_a), "matched histories"
                        )
                    group = "/".join([order, str(side), past, case])
                    add(groups.setdefault(group, dict(case=case)), p, y, fixed, q, bill, flag, a, back)
                    ticks += n
                    streams += 1
            for name, base in (
                ("same", "whole"),
                ("other", "fixed"),
                ("masked", "fixed"),
                ("stale", "fixed"),
            ):
                require(np.array_equal(anchors[name], anchors[base]), "observable mismatch")
            if not streams % 19200:
                print("Compared", streams, ticks, flush=True)
        require(
            not events.read()
            and not history.read()
            and streams == 57600 == info["streams"]
            and ticks == 2611200 == info["ticks"],
            "ledger length",
        )
    for name, cell in groups.items():
        finish(cell)
        require(cell == info["groups"][name], "independent totals " + name)
    require(
        len(groups) == 64 and groups == info["groups"] and certify(groups) == info["verdicts"],
        "independent report",
    )
    print("Verified all rechecks, 64 groups and", streams, "streams", ticks, "steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "donor", "personal", "folder"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    verify(args.har, args.donor, args.personal, args.folder)
