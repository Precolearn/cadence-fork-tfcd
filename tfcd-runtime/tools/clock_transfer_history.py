"""Replay costs and inspect compulsory local answers on two fixed, published schedules."""

import gzip
import hashlib
import json
from itertools import combinations

import numpy as np
from check_validity import ROOT, require
from core_ablation_ceiling import CUTS, labels_for_all_actions, mandatory, nearest, request
from single_fault_scores import read_family

from tfcd.artifacts import digest, fixture

BOOK = ROOT / "research/evidence"
RECORD = "d688fc6c2a90a048ea3d40ef51ee2cfbeb6aa1d06ffe4d3e60115d5cfbbae9e4"
SOURCES = {
    "single-fault": "74f45fb04158c522afea0ec58229a0a4c7cf465231141e898e2092e8b1d57a6a",
    "core-ablation-formal": "78ff1d45caa7358a1bdd82e20fa7e965e78644ff572cb0e55612e8e277a51420",
    "dispute-delay": "a06e07895e64df51f4a9c5235d774f55d482ccbb8ddcac25f53dbb115143d0c2",
}


def reference(name):
    path = BOOK / (name + ".json")
    require(digest(path) == SOURCES[name], name)
    return json.loads(path.read_bytes())


def billed(phase, losses):
    ask = np.arange(680) < 64
    ask[phase::4] = True
    for j in losses:
        if ask[j]:
            ask[j + 5 : j + 7] = True
    return ask


def clean_errors(archive):
    """The public extract keeps only indices of wrong answers on the 80 old clean paths."""
    _, x, y = fixture()
    h = hashlib.sha256()
    total = 0
    oracle = reference("dispute-delay")
    costs = reference("single-fault")
    out = []
    with gzip.open(archive, "rb") as stream:
        # 21 immediate native, four delayed native, four delayed dual schedules.
        for group in range(29):
            for i in range(20):
                rows = read_family(stream, h)
                total += len(rows)
                if 21 <= group < 25:
                    phase = group - 21
                    old, mask, frozen = rows[0]
                    errors = np.flatnonzero(old != y[i]).tolist()
                    require(np.array_equal(mask, billed(phase, errors)), "closed-loop requests")
                    target = np.argmax(x[(i + 10) % 20, :, :2], axis=1)
                    base = oracle["panels"][f"native/{phase}"]["base"][i]
                    require(int((target == frozen).sum()) == base[4], "retention recount")
                    out.append(errors)
        require(
            not stream.read(1)
            and h.hexdigest() == costs["trace"] == oracle["parent"] == RECORD
            and total == costs["paths"],
            "old trajectory digest",
        )
    return out


def windows(errors):
    return [sum(t <= e < t + 20 for e in errors) for t in range(43)]


def sustained(errors):
    counts = windows(errors)
    first = next((i for i, n in enumerate(counts) if n <= 1), 43)
    return 0 if first > 22 or max(counts[first:]) > 1 else first + 20


def repairs(errors):
    counts = windows(errors)
    tail = [j for j in errors if j >= 22]
    keep = int(bool(tail)) + int(bool(tail) and tail[-1] - tail[0] >= 20)
    # Any two retained losses in [22,62) must be at least 20 apart.
    # Find an attaining edit also satisfying the stricter early-hit condition.
    before = [j for j in errors if j < 22]
    witness = next((list(c) for c in combinations(tail, keep) if sustained(before + list(c))), None)
    require(witness is not None, "early success failed")
    return [
        max(0, min(counts[:23]) - 1),
        max(0, counts[22] - 1),
        sum(max(0, counts[j] - 1) for j in (22, 42)),
        len(tail) - keep,
    ], witness


def compulsory(x, y, paid):
    ids, weights = nearest(x, np.flatnonzero(paid), 4, 24)
    labels = labels_for_all_actions(y, ids, weights)
    require((labels == labels[:, :1]).all(), "assignment-dependent tie")
    local = mandatory(paid)
    return local, local & (labels[:, 0] != y), ids, weights


def blind():
    _, x, y = fixture()
    rows = reference("core-ablation-formal")["window_bound"]["rows"]
    attribution = np.zeros(3, int)
    totals = np.zeros(4, int)
    edits = []
    for i, row in enumerate(rows):
        paid = request(i)
        _, miss, ids, weights = compulsory(x[i], y[i], paid)
        for s, errors in zip(CUTS, row["offsets"], strict=True):
            require(errors == np.flatnonzero(miss[s : s + 62]).tolist(), "offsets")
            counts, retained = repairs(errors)
            totals += counts
            edits.append([i, s, *counts, retained])
            for offset in errors:
                if offset >= 42:
                    continue
                t = s + offset
                valid = weights[t] > 0
                samples = ids[t, valid]
                require(len(samples) > 0 and np.all(samples < t - 4), "immature neighbour")
                if not paid[s : max(s, t - 4)].any():
                    attribution[0] += 1
                elif np.all(samples < s):
                    attribution[1] += 1
                else:
                    require(np.any(samples < s), "no previous-regime vote")
                    attribution[2] += 1
    return dict(edits=edits, required=totals.tolist(), when=attribution.tolist())


def historical(clean):
    _, x, y = fixture()
    old = reference("dispute-delay")["panels"]
    require(len(clean) == 80, "phase coverage")
    rows = []
    for case, errors in enumerate(clean):
        p, i = divmod(case, 20)
        require(
            errors == sorted(set(errors)) and all(type(t) is int and 0 <= t < 680 for t in errors),
            "old clean errors",
        )
        paid = billed(p, errors)
        fee = int(paid.sum())
        ends = [sustained([t - s for t in errors if s <= t < s + 62]) for s in CUTS]
        base = old[f"native/{p}"]["base"][i]
        require(min(ends) >= 20 and ends == base[:4] and base[5:] == [fee, 0] and fee < 248, "old costs")
        local, miss, _, _ = compulsory(x[i], y[i], paid)
        contrary = np.flatnonzero(local & (miss != np.isin(np.arange(680), errors)))
        # A first absent extra implies a trigger at a paid forced error.
        # Never give subsequent recursive effects of that absent extra credit.
        must = sorted(
            {
                int(t)
                for j in np.flatnonzero(paid & miss)
                for t in (j + 5, j + 6)
                if t < 680 and not paid[t]
            }
        )
        require(all(0 <= d < 680 and not paid[d] for d in must), "missing question")
        best = [min(windows(np.flatnonzero(miss[s : s + 42]).tolist())[:23]) for s in CUTS]
        rows.append(
            [
                i,
                p,
                fee,
                max(ends),
                int(contrary[0]) if len(contrary) else None,
                must[0] if must else None,
                len(must),
                *best,
            ]
        )

    def report(group):
        return dict(
            count=len(group),
            min_cost=min(r[2] for r in group),
            max_cost=max(r[2] for r in group),
            slow=max(r[3] for r in group),
            contrary=sum(r[4] is not None for r in group),
            missing=sum(r[5] is not None for r in group),
            not_excluded=sum(n <= 1 for r in group for n in r[7:]),
        )

    return dict(
        rows=rows,
        all=report(rows),
        matched=report([r for r in rows if r[0] % 4 == r[1]]),
        by_phase=[report([r for r in rows if r[1] == p]) for p in range(4)],
    )
