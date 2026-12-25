"""Audit order evidence with Prim, explicit received words, all possible repairs and a C replay."""

import argparse
import gzip
import hashlib
import json
from functools import lru_cache
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_context_shift import native
from check_frozen_alarm import example, predictor, sources, tools
from check_validity import ROOT, require, sha
from check_window_identity import read_archive

from tfcd.artifacts import fixture

PLAN = "ccfd12b2de26e38effec7a70675d20ee3aa9fa6a5d0f93eae7597a8064612dad"
PRIOR = "c9e8041a2eeefc10a1c922558d52a84d2b476762c697aa205bc6d3f9a5d86378"
NAMES = ("protected", "unsupported_allowed", "unprotected", "support")
CASES = ("fixed", "fault", "change")


def trees(points, minimum=41):
    """Prim in parallel across prefixes. The relative weight of two old edges cannot change."""
    length = len(points)
    indices = np.arange(length)
    rank = np.empty(length, int)
    rank[sorted(indices, key=lambda i: tuple(points[i]))] = indices
    low = np.minimum.outer(rank, rank)
    high = np.maximum.outer(rank, rank)
    delta = points[:, None, :] - points[None, :, :]
    squared = sum(delta[:, :, i] * delta[:, :, i] for i in range(4))
    edge = np.lexsort((high.ravel(), low.ravel(), squared.ravel()))
    # Opposite orientations of the same edge are adjacent in this order.
    weight = np.empty(length**2, int)
    weight[edge] = np.arange(length**2)
    weight = weight.reshape(length, length)
    weight = np.minimum(weight, weight.T)
    end = length
    seen = set()
    for i, point in enumerate(points):
        if tuple(point) in seen:
            end = i + 1
            break
        seen.add(tuple(point))
    sizes = np.arange(minimum, end)
    if not sizes.size:
        return
    future = indices[None, :] < sizes[:, None]
    future[:, 0] = False
    fringe = np.tile(weight[0], (len(sizes), 1))
    frm = np.zeros_like(fringe)
    rows = np.arange(len(sizes))
    pairs = np.empty((len(rows), end - 2, 2), int)
    for j in range(end - 2):
        v = np.where(future, fringe, length**2 + 1).argmin(1)
        pairs[:, j, 0] = frm[rows, v]
        pairs[:, j, 1] = v
        future[rows, v] = False
        cheap = weight[v] < fringe
        frm[:] = np.where(cheap, v[:, None], frm)
        fringe[:] = np.minimum(fringe, weight[v])
    for i, n in enumerate(sizes):
        yield int(n), pairs[i, : n - 1].T


@lru_cache(maxsize=160)
def budget(n, width):
    limit = comb(n, width) // 6400
    mass = 1
    i = 0
    while mass <= limit:
        i += 1
        mass += comb(n - 1, i)
    return i - 1


def audit_window(labels, pairs, b):
    """Rows are the actual observed words, including each possible corruption."""
    length = labels.shape[1]
    x = labels[:, : length - b]
    y = labels[:, length - b :]
    covered = np.logical_and.reduce([np.sum(v == k, 1) >= 6 for v in (x, y) for k in range(2)])
    labels = labels.copy()
    labels[:, length - b :] ^= 1
    a, c = pairs
    different = labels[:, a] != labels[:, c]
    count = different.sum(1)
    maximum = budget(length, b)
    plain = count <= maximum
    protect = plain.copy()
    if np.any(plain):
        # Flipping a vertex toggles the status of every incident edge, no others.
        degree = np.bincount(pairs.ravel(), minlength=length)
        incident = np.zeros((int(plain.sum()), length), dtype=np.int16)
        r, idx = np.where(different[plain])
        np.add.at(incident, (r, a[idx]), 1)
        np.add.at(incident, (r, c[idx]), 1)
        protect[plain] = np.all(count[plain, None] + degree - 2 * incident <= maximum, 1)
    return np.column_stack((protect & covered, protect, plain & covered, covered))


def timing(points, answers):
    m, size = answers.shape
    require(1 < size <= 120 and points.shape == (size, 4) and np.all(np.isfinite(points)), "window")
    require(set(answers.ravel()) <= {0, 1}, "binary")
    variants = np.bitwise_xor(answers[:, None, :], np.eye(size + 1, size, dtype="u1")).reshape(-1, size)
    stamps = np.full((len(variants), 4), size, dtype="u1")
    spans = np.zeros(len(variants), dtype="u1")
    for n, edges in trees(points):
        for b in [28, 42]:
            if b < n:
                found = audit_window(variants[:, :n], edges, b)
                new = found & (stamps == size)
                spans[new[:, 0]] = b
                stamps[new] = n
    return stamps.reshape(m, size + 1, 4).transpose(0, 2, 1).copy(), spans.reshape(m, size + 1)


def row_for(q, y, k, digest):
    z = np.where(np.arange(len(y)) < k, y, 1 - y).astype("u1")
    hits, which = timing(q, np.array([y, z]))
    digest.update(hits.tobytes())
    digest.update(which.tobytes())
    row = [len(y), k]
    for a, b in zip(*hits, strict=True):
        row.extend(int(t) for t in [a[-1], a[k], b[-1], min(a), min(b), max(b)])
    return [*row, int(which[0, -1]), int(which[0, k]), int(which[1, -1])]


def summarize(rows):
    summary = {}
    for ix, label in enumerate(NAMES):
        start = 2 + 6 * ix
        seen = []
        for row in rows:
            n, k = row[:2]
            fixed, fault, changed, first, beg, end = row[start : start + 6]
            sure = beg > k and end < n and end <= k + 42
            result = dict(fixed=fixed < n, fault=fault < n, change=changed < n)
            if ix < 3:
                result.update(
                    timely=k < changed < n and changed <= k + 42,
                    possible_false=first < n,
                    always_timely=sure,
                    premature=beg <= k,
                    missed=end >= n or end > k + 42,
                )
            seen.append(result)
        block = {key: sum(int(rec[key]) for rec in seen) for key in seen[0]}
        if ix < 3:
            block["delays"] = [
                sum(
                    int(t["always_timely"] and row[start + 5] - row[1] <= bound)
                    for row, t in zip(rows, seen, strict=True)
                )
                for bound in (14, 28, 35, 42)
            ]
        summary[label] = block
    return summary


def actions(y, c, sides, row):
    all_branches = []
    k = row[1]
    for index, records in enumerate(sides):
        totals = [0] * 11
        score = recent = 0
        for t, (local, actual) in enumerate(records):
            correct = int(y[t]) ^ int(index == 2 and t >= k)
            said = correct ^ int(index == 1 and t == k)
            sharing = int(c[t])
            if t == row[2 + index]:
                recent = 0
            hold = sharing if score >= 3 else local
            used = sharing if recent >= 3 else local
            chosen = (local, sharing, actual, hold, local if t >= row[2 + index] else hold, used)
            for j, val in enumerate(chosen):
                totals[j] += int(val == correct)
            if used != local:
                totals[6 + int(used != correct)] += 1
            if k < t <= k + 20:
                totals[9] += int(local == correct)
                totals[10] += int(used == correct)
            change = int(sharing == said) - int(local == said)
            score += change
            recent += change
        totals[8] = int(totals[7] > totals[6])
        all_branches.append(totals)
    return all_branches


def rebuild(name, start, num, source, test, programs, folder):
    coeff = predictor(source)
    founders = fixture()[0]
    wire = hashlib.sha256()
    fingerprint = hashlib.sha256()
    results = []
    with gzip.open(folder / (name + ".bin.gz")) as f:
        for arm, program in programs:
            for i in range(num):
                base = start + 4 * i
                digest = hashlib.sha256()
                panel = []
                totals = np.zeros((2, 3, 11), dtype=int)
                for g in range(base, base + 4):
                    for j, model in enumerate(founders):
                        k, payload, y, c, *_ = example(source, test, model, g, j, coeff)
                        _, live = native(program, payload, y.tobytes(), k, wire)
                        features = payload[-3840:]
                        row = bytes((g, j, k)) + y.tobytes() + c.tobytes() + features + live
                        require(len(row) == 5523 and f.read(5523) == row, "rebuilt record")
                        fingerprint.update(row)
                        if arm == "native":
                            x = np.frombuffer(features, "<f8").reshape(120, 4)
                            clocks = row_for(x, y, k, digest)
                            panel.append(clocks)
                        else:
                            clocks = results[i]["rows"][len(panel)]
                            panel.append(clocks)
                        logs = np.frombuffer(live, "u1").reshape(2, 3, 120, 2)
                        for initial in (0, 1):
                            totals[initial] += actions(y ^ initial, c, logs[initial], clocks)
                if arm == "native":
                    summary = summarize(panel)
                    guard = summary["protected"]
                    results.append(
                        dict(
                            groups=[base, base + 3],
                            clocks=digest.hexdigest(),
                            rows=panel,
                            summary=summary,
                            passed=guard["always_timely"] >= 76 and guard["possible_false"] <= 4,
                            actions={},
                        )
                    )
                details = {}
                for label, worlds in zip(("A", "B"), totals.tolist(), strict=True):
                    details[label] = {
                        key: dict(totals=z, passed=(not z[8] and (key != "change" or z[5] > z[0])))
                        for key, z in zip(CASES, worlds, strict=True)
                    }
                results[i]["actions"][arm] = details
                print("Rebuilt", name, arm, base, flush=True)
        require(not f.read(1), "trailing bytes")
    return dict(records=fingerprint.hexdigest(), wire=wire.hexdigest(), paths=num * 960), results


def personal(wisdm):
    data = read_archive(wisdm)
    digest = hashlib.sha256()
    records = {}
    for tag in ("phone", "watch"):
        (inputs, truth, user, unique), _ = data[tag]
        fit = inputs[(user <= 1629) & unique]
        out = (inputs - fit.mean(axis=0)) / fit.std(axis=0)
        blocks = {"original": {"rows": []}, "shuffled": {"rows": []}}
        for i in range(1630, 1651):
            ix = np.where(user == i)[0][:120]
            require(all(unique[ix]), "repeated control")
            order = np.random.default_rng((25122931, i)).permutation(len(ix))
            for name, ids in (("original", ix), ("shuffled", ix[order])):
                row = row_for(out[ids], truth[ids].astype("u1"), (len(ix) - 1) // 2, digest)
                blocks[name]["rows"].append(row)
        for block in blocks.values():
            block["summary"] = summarize(block["rows"])
        records[tag] = blocks
    return records, digest.hexdigest()


def verify(har, wisdm, folder):
    base = ROOT / "research"
    require(
        sha(base / "TREE_ALARM_PROTOCOL.md") == PLAN
        and sha(base / "evidence/frozen-alarm.json") == PRIOR,
        "protocol",
    )
    ref = json.loads((base / "evidence/frozen-alarm.json").read_bytes())["trace"]["selection"]
    stamp = dict(protocol=PLAN, prior=PRIOR, har=sha(har), wisdm=sha(wisdm))
    require(
        ref["har"] == stamp["har"]
        and ref["wisdm"] == stamp["wisdm"]
        and json.loads((folder / "selection.json").read_bytes()) == stamp,
        "archives",
    )
    panels = {}
    meta = {}
    expected = json.loads((folder / "tree-alarm.json").read_bytes())
    with TemporaryDirectory() as tmp:
        programs = list(tools(Path(tmp)))
        for name, old, count, training, target in sources(har, wisdm):
            meta[name], panels[name] = rebuild(name, old + 32, count, training, target, programs, folder)
            require(panels[name] == expected["panels"][name], "independent analysis: " + name)
    users, clocks = personal(wisdm)
    alarms = all(b["passed"] for cohort in panels.values() for b in cohort)
    routes = all(
        c["passed"]
        for group in panels.values()
        for b in group
        for tag in b["actions"].values()
        for side in tag.values()
        for c in side.values()
    )
    trace = dict(selection=stamp, blocks=meta)
    require(trace == json.loads((folder / "trace.json").read_bytes()), "histories")
    result = dict(
        schema="tfcd.tree-alarm.v1",
        protocol=PLAN,
        trace=trace,
        panels=panels,
        individuals=users,
        personal_clocks=clocks,
        passed=dict(alarms=alarms, actions=routes),
    )
    require(expected == result, "controls or score")
    print("Rebuilt 7,680 paths, all first alarms and 84 participant controls.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        cli.add_argument(key, type=Path)
    verify(**vars(cli.parse_args()))
