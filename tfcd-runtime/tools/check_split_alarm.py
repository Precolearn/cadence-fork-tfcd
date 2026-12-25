"""Independently flip each report in turn and recompute every cut likelihood in log space."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from fractions import Fraction
from math import factorial, log
from pathlib import Path

import numpy as np
from check_frozen_alarm import predictor
from check_tree_alarm import actions
from check_validity import ROOT, require, sha
from check_window_identity import read_archive

METHODS = (
    "split-2360",
    "split-500",
    "split-20",
    "error-2360",
    "error-500",
    "error-20",
    "label-2360",
    "label-500",
    "label-20",
)
LEVELS = np.array([2360, 500, 20])
BASE = ("fixed", "fault", "change")


def precompute():
    mix = np.zeros((121, 121))
    maximum = np.zeros_like(mix)
    for a in range(121):
        for b in range(121 - a):
            mix[a, b] = log(factorial(a)) + log(factorial(b)) - log(factorial(a + b + 1))
            maximum[a, b] = a * log(max(1, a)) + b * log(max(1, b)) - (a + b) * log(max(1, a + b))
    return mix, maximum


LOG_PRIOR, LOG_FIT = precompute()


def integer(groups, seq):
    base = Fraction(1)
    parts = []
    for g in set(groups):
        ids = [j for j, i in enumerate(groups) if i == g]
        parts.append(ids)
        n = len(ids)
        m = sum(int(seq[j]) for j in ids)
        base *= Fraction(m**m * (n - m) ** (n - m), n**n)
    total = Fraction()
    for split in range(1, len(seq)):
        p = Fraction(1)
        for ids in parts:
            a = sum(int(seq[j]) != int(j >= split) for j in ids)
            b = len(ids) - a
            p *= Fraction(factorial(a) * factorial(b), factorial(a + b + 1))
        total += p
    return total / base


def timing(groups, seq):
    # Row j contains the whole observed word if receipt j were wrong.
    n = len(seq)
    repaired = np.eye(n + 1, n, dtype="u1") ^ seq
    end, split = np.tril_indices(n - 1, -1)
    end += 1
    split += 1
    val = np.zeros((n + 1, len(end)))
    for key in np.unique(groups):
        pop = groups == key
        a = (repaired * pop).cumsum(axis=1, dtype=int)
        b = ((1 - repaired) * pop).cumsum(axis=1, dtype=int)
        total = a[:, split - 1] + b[:, end - 1] - b[:, split - 1]
        rem = b[:, split - 1] + a[:, end - 1] - a[:, split - 1]
        val += LOG_PRIOR[total, rem] - LOG_FIT[a, b][:, end - 1]
    output = np.full((3, n + 1), n, dtype="u1")
    if len(end):
        starts = np.flatnonzero(split == 1)
        scores = np.add.reduceat(np.exp(val), starts, axis=1)
        for row, threshold in zip(output, LEVELS, strict=True):
            above = scores >= threshold
            for i, t in zip(*np.nonzero(np.abs(scores - threshold) < 1e-8), strict=True):
                above[i, t] = integer(groups[: t + 2], repaired[i, : t + 2]) >= int(threshold)
            hit = above.any(axis=1)
            row[hit] = 2 + above[hit].argmax(axis=1)
    return output


def observe(y, c, cut, stamp):
    labels = y.copy()
    labels[cut:] ^= 1
    both = []
    for bits in (y, labels):
        categories = np.ones_like(bits)
        both.append(
            np.concatenate((timing(c, bits), timing(categories, bits != c), timing(categories, bits)))
        )
    ref, test = both
    stamp.update(bytes(c) + ref.tobytes() + test.tobytes())
    row = [len(y), cut]
    for a, b in zip(ref, test, strict=True):
        row.extend(int(z) for z in (a[-1], a[cut], b[-1], min(a), min(b), max(b)))
    return row


def aggregate(rows):
    out = {}
    for j, k in enumerate(METHODS):
        counts = Counter()
        start = 6 * j + 2
        for case in rows:
            length, t = case[:2]
            a, b, c, f, first, last = case[start : start + 6]
            counts.update(
                dict(
                    fixed=int(a != length),
                    fault=int(b != length),
                    change=int(c != length),
                    possible_false=int(f != length),
                    timely=int(c in range(t + 1, min(length, t + 43))),
                    always_timely=int(t < first and last < min(t + 43, length)),
                    early=int(first <= t),
                    missed=int(last >= min(t + 43, length)),
                )
            )
        out[k] = dict(counts)
    return out


def evaluate(records, start):
    ledger = hashlib.sha256()
    rows = []
    stats = np.zeros((9, 2, 2, 3, 11), dtype=int)
    for ix in range(80):
        first = records[ix]
        second = records[ix + 80]
        g, i, cut = first[:3]
        require((g, i) == (start + ix // 20, ix % 20) and first[:-1440] == second[:-1440], "header")
        y = np.frombuffer(first, "u1", count=120, offset=3)
        c = np.frombuffer(first, "u1", count=120, offset=123)
        values = observe(y, c, cut, ledger)
        rows.append(values)
        for arm, packed in enumerate((first, second)):
            live = np.frombuffer(packed[-1440:], "u1").reshape(2, 3, 120, 2)
            for orientation in (0, 1):
                for j in range(9):
                    vector = [len(y), cut, *values[2 + 6 * j : 5 + 6 * j]]
                    stats[j, arm, orientation] += actions(y ^ orientation, c, live[orientation], vector)
    checks = {}
    for j, k in enumerate(METHODS):
        pair = checks[k] = {}
        for a, arm in enumerate(("native", "dual64")):
            each = pair[arm] = {}
            for b, label in enumerate(("A", "B")):
                per = each[label] = {}
                for w, name in enumerate(BASE):
                    r = stats[j, a, b, w].tolist()
                    per[name] = dict(totals=r, passed=not r[8] and (name != "change" or r[6] > r[7]))
    summary = aggregate(rows)
    main = summary[METHODS[0]]
    return dict(
        groups=[start, start + 3],
        rows=rows,
        clocks=ledger.hexdigest(),
        summary=summary,
        actions=checks,
        passed=max(main["possible_false"], 80 - main["always_timely"]) <= 4,
    )


def verify(wisdm, folder, report):
    ev = ROOT / "research"
    old = ev / "evidence/tree-alarm.json"
    trace = json.loads(old.read_bytes())["trace"]
    require(
        sha(wisdm) == trace["selection"]["wisdm"]
        and json.loads((folder / "trace.json").read_bytes()) == trace,
        "input",
    )
    result = json.loads(report.read_bytes())
    panels = {}
    width = 5523
    for name, first, size in (("har", 54, 320), ("phone", 70, 160), ("watch", 78, 160)):
        with gzip.open(folder / (name + ".bin.gz")) as f:
            data = f.read(2 * size * width + 1)
        require(
            len(data) == size * 2 * width
            and hashlib.sha256(data).hexdigest() == trace["blocks"][name]["records"],
            "sealed source",
        )
        blocks = panels[name] = []
        for offset in range(0, size, 80):
            start = first + offset // 20
            print(name, start, flush=True)
            chunks = [
                data[i * width : (i + 1) * width]
                for a in (offset, size + offset)
                for i in range(a, a + 80)
            ]
            estimate = evaluate(chunks, start)
            require(estimate == result["panels"][name][len(blocks)], f"{name} {start}")
            blocks.append(estimate)
    areas = read_archive(wisdm)
    independent = {}
    ledger = hashlib.sha256()
    for key in ("phone", "watch"):
        print("Control", key, flush=True)
        (inputs, truth, user, unique), _ = areas[key]
        fit = (user <= 1629) & unique
        out = (inputs - inputs[fit].mean(axis=0)) / inputs[fit].std(axis=0)
        w = predictor((out[fit], truth[fit]))
        forecast = (np.column_stack((out, np.ones(len(out)))) @ w > 0.5).astype("u1")
        panel = independent[key] = {"original": {"rows": []}, "shuffled": {"rows": []}}
        for i in range(1630, 1651):
            ids = np.where((user == i) & unique)[0][:120]
            order = np.random.default_rng((25122931, i)).permutation(len(ids))
            for name, j in (("original", ids), ("shuffled", ids[order])):
                panel[name]["rows"].append(
                    observe(truth[j].astype("u1"), forecast[j], (len(j) - 1) // 2, ledger)
                )
        for group in panel.values():
            group["summary"] = aggregate(group["rows"])
    require(
        result
        == dict(
            schema="tfcd.split-alarm.v1",
            protocol=sha(ev / "SPLIT_ALARM_PROTOCOL.md"),
            parent=sha(old),
            primary=METHODS[0],
            methods=list(METHODS),
            panels=panels,
            individuals=independent,
            personal_clocks=ledger.hexdigest(),
        ),
        "complete result",
    )
    print(
        "Verified all report positions, conditional groups, score thresholds and original-order controls."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("wisdm", "folder", "report"):
        p.add_argument(label, type=Path)
    verify(**vars(p.parse_args()))
