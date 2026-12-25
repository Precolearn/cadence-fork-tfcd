"""Check a repeated alarm with C replay, counterfactual winners and individual pair margins."""

import argparse
import gzip
import hashlib
import json
import subprocess
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_context_shift import native, winners
from check_uncued import balanced, training
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PARENT = "478313b4ab5c7d5489f5b0ade0b512f78f1fae9ce72a7aac907a792d0433259f"
PLAN = "73570cd743416067faa8fe33b012ee5d6f871d865e431e5ccce8dd731f7d192c"


def examples(har):
    models, _, _ = fixture()
    source, target = training(har)
    for g in range(6, 22):
        for i, model in enumerate(models):
            train, y = balanced(source, 20000 * (g - 1) + 200 + i, 55)
            test, z = balanced(target, 20000 * (g - 1) + 200 + i, 56)
            y = y.copy()
            y[160:300] = 1 - y[160:300]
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


def reconstruct(bank, labels, cut):
    matrix = np.frombuffer(bank, "u1").reshape(120, 8)
    valid = matrix[:, (matrix < 2).all(0)]
    width = valid.shape[1]
    require(width > 0, "no candidates")
    options = list(combinations(range(width), 2))
    selected = max(options, key=lambda ab: sum(valid[:20, ab[0]] != valid[:20, ab[1]]), default=None)
    clean = valid == labels[:, None]
    old = winners(clean[:20])
    anchor = clean[:20].sum(0).tolist()
    wins = int(max(anchor))
    pbest, ptie = -1, 0
    if selected:
        one, two = selected
        pbest = max(anchor[one], anchor[two])
        ptie = int(len(winners(clean[:20, list(selected)])) > 1)
    clocks = []
    means = []
    for world, end in enumerate((cut, cut + 1, 120)):
        hits = clean.copy()
        hits[cut:end] = ~hits[cut:end]
        when = next((t for t in range(40, 120) if not winners(hits[t - 20 : t]) & old), 0)
        tick = 0
        success = 0
        windows = np.lib.stride_tricks.sliding_window_view(hits, 20, axis=0)[20:100].sum(-1, dtype=int)
        for a, b in options:
            initial = anchor[a] - anchor[b]
            delay = 0
            if abs(initial) > 2:
                sign = 1 if initial > 0 else -1
                flipped = np.flatnonzero(sign * (windows[:, b] - windows[:, a]) > 2)
                if flipped.size:
                    delay = int(flipped[0]) + 40
            if (a, b) == selected:
                tick = delay
            success += int(delay > 0 if world != 2 else cut < delay <= cut + 42)
        clocks.append([when, tick])
        means.append([success, len(options)])
    return dict(
        width=width,
        all_best=wins,
        all_tie=int(len(old) > 1),
        pair_best=pbest,
        pair_tie=ptie,
        positions=list(selected or ()),
        cut=cut,
        times=clocks,
        means=means,
    )


def triggered(row, case, side):
    alarm = row["times"][case][side]
    return (row["cut"] < alarm <= row["cut"] + 42) if case == 2 else alarm != 0


def measure(rows, kind):
    index = int(kind == "pair")
    size = len(rows)
    miss = sum(r[kind + "_best"] == -1 for r in rows)
    tied = sum(r[kind + "_tie"] for r in rows)
    fixed, fault, change = [sum(triggered(row, c, index) for row in rows) for c in range(3)]
    return dict(
        n=size,
        missing=miss,
        ties=tied,
        fixed=fixed,
        fault=fault,
        within=change,
        passed=size > 0 and fixed <= size // 20 and fault <= size // 20 and change >= size - size // 20,
    )


def summarise(rows):
    require(len(rows) == 320, "return count")
    result = {}
    for kind in ("pair", "all"):
        complete = [item for item in rows if item[kind + "_best"] != -1]
        result[kind] = dict(
            total=measure(rows, kind),
            blocks=[measure(rows[80 * n : 80 * (n + 1)], kind) for n in range(4)],
            low=measure([r for r in complete if r[kind + "_best"] <= 15], kind),
            high=measure([r for r in complete if r[kind + "_best"] > 15], kind),
        )
    matches = []
    avg = []
    for c in range(3):
        codes = [int(triggered(r, c, 1)) * 2 + int(triggered(r, c, 0)) for r in rows]
        matches.append([codes.count(i) for i in range(4)])
        total = Fraction()
        for r in rows:
            good, count = r["means"][c]
            if count:
                total += Fraction(good, count)
        avg.append([total.numerator, total.denominator])
    ns = [r["width"] for r in rows]
    result.update(
        paired=matches,
        equal_pairs=avg,
        widths=[ns.count(i) for i in range(1, 9)],
        trace=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    )
    return result


def margins(bank, labels, positions):
    """Post-hoc diagnostics for the fixed rule. Only disagreements change the gap."""
    if not positions:
        return 0, 0, 0, 0, 0, 0
    votes = np.frombuffer(bank, "u1").reshape(120, 8)[:, positions]
    successes = (votes == np.frombuffer(labels, "u1")[:, None]).astype(int)
    advantage = successes[:, 0] - successes[:, 1]
    past = int(advantage[:20].sum())
    rest = int(advantage[20:].sum())
    sign = 1 if past > 0 else -1
    valid = abs(past) > 2
    return (
        int(np.count_nonzero(advantage[:20])),
        int(np.count_nonzero(advantage[20:])),
        int(valid),
        int(valid and past * rest <= 0),
        int(valid) * int(sum(advantage[20:] == sign)),
        int(valid) * int(sum(advantage[20:] == -sign)),
    )


def check(har, archive, report):
    origin = ROOT / "research/evidence/context-shift.json"
    require(sha(origin) == PARENT and sha(ROOT / "research/RANK_REPEAT_PROTOCOL.md") == PLAN, "protocol")
    require(sha(har) == json.loads(origin.read_bytes())["trace"]["har"], "corpus")
    sources = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    wire = hashlib.sha256()
    outputs = hashlib.sha256()
    aggregate = {}
    data = {}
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
            rows = {"A": [], "B": []}
            follow_up = []
            for g, i, k, source, labels in examples(har):
                bank, live = native(program, source, labels, k, wire)
                raw = bytes((g, i, k)) + bank + live
                require(saved.read(len(raw)) == raw, "different C history")
                outputs.update(raw)
                for num, tag in enumerate(rows):
                    rows[tag].append(reconstruct(bank, np.frombuffer(labels, "u1") ^ num, k))
                follow_up.append(margins(bank, labels, rows["A"][-1]["positions"]))
                if i == 19:
                    print(arm, g, flush=True)
            print(
                arm,
                "disputes before/after, stable start, lost lead, leader wins/losses",
                np.sum(follow_up, axis=0).tolist(),
                flush=True,
            )
            data[arm] = rows
            aggregate[arm] = {tag: summarise(items) for tag, items in rows.items()}
        require(not saved.read(1), "trailing data")
    same = {}
    for w in ("A", "B"):
        groups = {"low": [[], []], "high": [[], []]}
        for left, right in zip(data["native"][w], data["dual64"][w], strict=True):
            low, high = sorted((left["pair_best"], right["pair_best"]))
            if low < 0 or low < 16 <= high:
                continue
            first, second = groups["high" if low > 15 else "low"]
            first.append(left)
            second.append(right)
        same[w] = {
            name: dict(native=measure(a, "pair"), dual64=measure(b, "pair"))
            for name, (a, b) in groups.items()
        }
    ok = all(x["passed"] for w in ("A", "B") for x in aggregate["dual64"][w]["all"]["blocks"])
    result = dict(
        schema="tfcd.rank-repeat.v1",
        protocol=PLAN,
        prior=PARENT,
        trace=dict(wire=wire.hexdigest(), records=outputs.hexdigest(), har=sha(har)),
        layouts=aggregate,
        matched=same,
        passed=ok,
    )
    require(result == json.loads(report.read_bytes()), "summary mismatch")
    print("Verified all 3,840 returns, selected pairs, strata and alarm times.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("har", "archive", "report"):
        p.add_argument(col, type=Path)
    check(**vars(p.parse_args()))
