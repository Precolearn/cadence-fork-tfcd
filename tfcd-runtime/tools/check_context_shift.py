"""Build paired C branches and recompute each diagnostic by a sequential score table."""

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_uncued import balanced, training
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PARENT = "cf4b2a4e734fa5839932dd423a3b677b2a4203a11f09ca60660edb9830431442"
PLAN = "e9d20ab14323c413bb7967381e1d6e88014fd529a865e6b3107807bc3dd3fc99"
WORLDS = ("fixed", "fault", "change")


def examples(har):
    models, stim, truth = fixture()
    source, target = training(har)
    for g in range(6):
        for i, model in enumerate(models):
            if g:
                train, y = balanced(source, 20000 * (g - 1) + 200 + i, 55)
                test, z = balanced(target, 20000 * (g - 1) + 200 + i, 56)
                y = y.copy()
                y[160:300] = 1 - y[160:300]
            else:
                train, y = stim[i], truth[i]
                test, z = stim[i, -120:], truth[i, -120:]
            occasion = int(np.random.default_rng((25122761, g, i)).integers(40, 78))
            prefix = b"".join(
                [
                    model.astype("<f8").tobytes(),
                    train[:420].astype("<f8").tobytes(),
                    y[:420].astype("u1").tobytes(),
                    test[:120].astype("<f8").tobytes(),
                ]
            )
            yield g, i, occasion, prefix, z[:120].astype("u1").tobytes()


def native(program, prefix, labels, cut, digest):
    routes = {}
    settled = None
    live = []
    for kind in WORLDS:
        shown = bytes(
            y ^ int((kind == "fault" and j == cut) or (kind == "change" and j >= cut))
            for j, y in enumerate(labels)
        )
        tape = subprocess.check_output([program, "--bank"], input=prefix + shown)
        # Skip the first two modes by reading their length-prefixed checkpoints.
        beg = 0
        for mode in range(3):
            offset = beg
            for count in (160, 140, 120):
                offset += 192 * count
                n = int.from_bytes(tape[offset : offset + 4], "little")
                require(48 <= n <= 65536, "checkpoint")
                offset += n + 4
            if mode == 2:
                break
            beg = offset + 195 * 120 + 192 * 120 * 8 + 960
        start = offset + 195 * 120
        require(start + 192 * 120 * 8 + 960 == len(tape), "incomplete C replay")
        before = tape[beg:offset] + tape[-960:]
        if settled is None:
            digest.update(before)
            settled = before
        require(before == settled, "changed history")
        for w in (0, 1):
            here = start + 192 * 120 * 4 * w
            routes[w, kind] = tape[here : here + 192 * 120]
    bank = settled[-960:]
    for w in (0, 1):
        end = (cut + 1) * 192
        require(routes[w, "fixed"][:end] == routes[w, "fault"][:end], "early split")
        require(
            routes[w, "fault"][: end + 192] == routes[w, "change"][: end + 192], "premature separation"
        )
        for kind in WORLDS:
            log = routes[w, kind]
            digest.update(log)
            live.append(bytes(log[t + col] for t in range(0, len(log), 192) for col in (80, 88)))
    return bank, b"".join(live)


def winners(performance, correct=True):
    """A corrected receipt can only transfer a point from one side to the other."""
    row_count, num = performance.shape
    marks = performance.sum(axis=0, dtype=int)
    best = max(marks)
    result = {i for i, value in enumerate(marks) if value == best}
    if correct and row_count:
        # A hypothesis that missed can enter a tie if every contender at least
        # one point ahead hit this same event, and nobody is over two points ahead.
        for j in range(num):
            if j in result or best - marks[j] > 2:
                continue
            stronger = marks > marks[j]
            if np.any((~performance[:, j]) & np.all(performance[:, stronger], axis=1)):
                result.add(j)
    return result


def signals(bank, shown):
    success = bank == shown[:, None]
    anchored = winners(success[:20])
    simple = winners(success[:20], False)
    found = dict(sign=0, raw=0, rank=0)
    for name, ref, minima in (("sign", anchored, 12), ("raw", simple, 11)):
        if min(sum(success[:20, i]) for i in ref) < minima:
            found[name] = -1
    for t in range(40, 120):
        window = success[t - 20 : t]
        hits = window.sum(0)
        if found["sign"] == 0 and max(hits[i] for i in anchored) <= 8:
            found["sign"] = t
        if found["raw"] == 0 and max(hits[i] for i in simple) <= 9:
            found["raw"] = t
        if found["rank"] == 0 and not (anchored & winners(window)):
            found["rank"] = t
    return found


def points(bank, stream, correct, shown, cut):
    guesses = np.column_stack((bank, stream[:, 0]))
    scored = guesses == shown[:, None]
    compare = {}
    for m in ("recent", "raw", "history"):
        values = [0] * 9
        for i, outcome in enumerate(correct):
            history = scored[0 if m == "history" else max(0, i - 20) : i]
            active = winners(history, m != "raw")
            opts = {int(guesses[i, n]) for n in active}
            h = int(stream[i, 0])
            actual = int(stream[i, 1])
            mixed = opts.pop() if len(opts) == 1 else h
            for j, act in enumerate((h, actual, mixed)):
                values[j] += int(outcome == act)
                if cut < i <= cut + 20:
                    values[j + 6] += int(outcome == act)
            if h != mixed:
                values[3 + int(mixed != outcome)] += 1
        values[5] = int(values[2] < values[0])
        compare[m] = values
    return compare


def branch(bank, live, labels, cut, w):
    matrix = np.frombuffer(bank, "u1").reshape(120, 8)
    active = matrix[:, (matrix < 2).all(0)]
    routes = np.frombuffer(live, "u1").reshape(2, 3, 120, 2)[w]
    row = {}
    for idx, kind in enumerate(WORLDS):
        correct = np.frombuffer(labels, "u1") ^ w
        shown = correct.copy()
        if kind == "change":
            shown[cut:] = 1 - shown[cut:]
            correct = shown
        elif kind == "fault":
            shown[cut] = 1 - shown[cut]
        row[kind] = (signals(active, shown), points(active, routes[idx], correct, shown, cut))
    return cut, row


def collect(rows):
    count = len(rows)
    alarms = {}
    for method in ("sign", "raw", "rank"):
        grade = {}
        for kind in WORLDS:
            readings = [(k, values[kind][0][method]) for k, values in rows]
            grade[kind] = dict(
                unsupported=sum(t < 0 for _, t in readings),
                absent=sum(t == 0 for _, t in readings),
                fired=sum(t > 0 for _, t in readings),
                early=sum(0 < t <= k for k, t in readings),
                within=sum(k < t <= k + 42 for k, t in readings),
                late=sum(k + 42 < t for k, t in readings),
                first=[t for _, t in readings],
            )
        ok = (
            max(grade[name]["fired"] for name in ("fixed", "fault")) <= count // 20
            and grade["change"]["within"] >= count - count // 20
        )
        alarms[method] = dict(cases=grade, passed=ok)
    scores = {}
    for style in ("recent", "raw", "history"):
        out = {}
        valid = True
        for kind in WORLDS:
            values = [parts[kind][1][style] for _, parts in rows]
            delta = [v[2] - v[0] for v in values]
            total = list(map(sum, zip(*values, strict=True)))
            out[kind] = dict(total=total, delta=delta)
            valid &= (
                min(delta) >= 0 and total[2] >= total[1] and (kind != "change" or total[8] > total[6])
            )
        scores[style] = dict(cases=out, passed=valid)
    return dict(cuts=[k for k, _ in rows], alerts=alarms, scores=scores)


def check(har, archive, report):
    origin = ROOT / "research/evidence/context-set.json"
    require(
        sha(origin) == PARENT and sha(ROOT / "research/CONTEXT_SHIFT_PROTOCOL.md") == PLAN, "protocol"
    )
    require(sha(har) == json.loads(origin.read_bytes())["trace"]["har"], "corpus")
    sources = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    wire = hashlib.sha256()
    outputs = hashlib.sha256()
    aggregate = {}
    alerts = []
    picks = []
    with TemporaryDirectory() as temp, gzip.open(archive) as saved:
        folder = Path(temp)
        for arm in ("native", "dual64"):
            lib = compile_variant(folder, arm)
            for stem in ("actor", "control"):
                require(sha(folder / arm / "src" / (stem + ".rs")) == sources[arm][stem], "layout")
            program = folder / ("check-" + arm)
            subprocess.run(
                [
                    "gcc",
                    "-O3",
                    "-std=c11",
                    "-fno-fast-math",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    ROOT / "native",
                    ROOT / "tools/uncued.c",
                    lib,
                    "-Wl,-rpath," + str(lib.parent),
                    "-o",
                    program,
                ],
                check=True,
            )
            groups = {x: {"A": [], "B": []} for x in ("founder", "known", "fresh")}
            for g, i, k, source, labels in examples(har):
                bank, live = native(program, source, labels, k, wire)
                full = bytes([g, i, k]) + bank + live
                require(full == saved.read(len(full)), "wrong predictions")
                outputs.update(full)
                category = "fresh" if g > 1 else "founder" if not g else "known"
                for num, tag in enumerate(("A", "B")):
                    groups[category][tag].append(branch(bank, live, labels, k, num))
                if i == 19:
                    print(arm, g, flush=True)
            results = {
                g: {side: collect(values) for side, values in z.items()} for g, z in groups.items()
            }
            for res in results["fresh"].values():
                require(len(res["cuts"]) == 80, "missing returns")
                alerts.append(res["alerts"]["sign"]["passed"])
                picks.append(res["scores"]["recent"]["passed"])
            aggregate[arm] = results
        require(not saved.read(1), "trailing data")
    result = dict(
        schema="tfcd.context-shift.v1",
        protocol=PLAN,
        prior=PARENT,
        layouts=aggregate,
        trace=dict(wire=wire.hexdigest(), records=outputs.hexdigest(), har=sha(har)),
        alert_passed=all(alerts),
        action_passed=all(picks),
    )
    require(result == json.loads(report.read_bytes()), "wrong shift summary")
    print("Verified 1,440 paired return paths, alarm times, rank sets and decisions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("har", "archive", "report"):
        p.add_argument(col, type=Path)
    check(**vars(p.parse_args()))
