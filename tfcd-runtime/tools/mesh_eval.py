"""Real pen traces, sparse/dense conformance, and held-out personal sign recognition."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import strokes_eval as corpus

from tfcd.artifacts import DATA, HOME, digest
from tfcd.ink import BLANK, connections, pooled, trace
from tfcd.mesh import EPSILON, Mesh, envelope, neighbors
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SIDES = (8, 16, 32, 64)
ORDER = ("dense", "sparse", "sparse", "dense")
MODES = ("input", "isolated", "learned", "full")


def percentiles(values):
    v = sorted(values)
    return dict(
        p50=v[(len(v) - 1) // 2],
        p95=v[(95 * len(v) - 1) // 100],
        p99=v[(99 * len(v) - 1) // 100],
        maximum=v[-1],
    )


def compare(side, frames):
    runs = []
    ref = []
    max_residual = 0.0
    for attempt, mode in enumerate(ORDER):
        grid = Mesh(side, dense=mode == "dense")
        wall = []
        cpu = rounds = evaluations = writes = 0
        output = hashlib.sha256()
        for index, changes in enumerate(frames):
            start = time.thread_time_ns()
            before = time.perf_counter_ns()
            w = grid.step(changes)
            latency = time.perf_counter_ns() - before
            cpu += time.thread_time_ns() - start
            wall.append(latency)
            evaluations += w.evaluations
            writes += w.writes
            rounds += w.rounds
            values = grid.motors().tobytes()
            output.update(values)
            if attempt == 0:
                ref.append((values, w.rounds, w.writes))
                max_residual = max(max_residual, grid.residual())
            else:
                ensure(
                    (values, w.rounds, w.writes) == ref[index], "missed dependency or different schedule"
                )
        runs.append(
            dict(
                policy=mode,
                rounds=rounds,
                writes=writes,
                evaluations=evaluations,
                cpu_ns=cpu,
                wall_ns=percentiles(wall),
                values_sha256=output.hexdigest(),
            )
        )
    ensure(max_residual <= EPSILON + 1e-12, "independent residual")
    return dict(
        events=len(frames), cells=side**2, max_residual=max_residual, runs=runs, buffers=grid.buffer_bytes
    )


def measure(side, people):
    samples = []
    for i in corpus.PEOPLE:
        path = trace(people[i]["arrow"]["medium", 1], side)
        samples.append(compare(side, [{j: data} for j, data in path]))
    rng = np.random.default_rng(20261221 + side)
    flash = compare(
        side,
        [
            {i: tuple(row) for i, row in enumerate(rng.uniform(0, 3, (side * side, 4)).tolist())}
            for _ in range(8)
        ],
    )
    return dict(side=side, people=samples, flash=flash, points=cost(samples), refresh=cost([flash]))


def cost(samples):
    times = {k: 0 for k in set(ORDER)}
    work = {k: 0 for k in times}
    for sample in samples:
        rs = sample["runs"]
        ensure([r["policy"] for r in rs] == list(ORDER), "paired order")
        ensure(
            len({(r["rounds"], r["values_sha256"], r["writes"]) for r in rs}) == 1,
            "diagnostic disagreement",
        )
        for r in rs:
            if r["policy"] == "dense":
                ensure(r["evaluations"] == r["rounds"] * sample["cells"], "full evaluation count")
            times[r["policy"]] += r["cpu_ns"]
            work[r["policy"]] += r["evaluations"]
    return dict(
        steps=sum(s["events"] for s in samples),
        calls=work,
        cpu_ns=times,
        relative_work=work["sparse"] / work["dense"],
        relative_cpu=times["sparse"] / times["dense"],
        worst_ns={
            k: max(r["wall_ns"]["maximum"] for s in samples for r in s["runs"] if r["policy"] == k)
            for k in times
        },
        max_residual=max(s["max_residual"] for s in samples),
    )


def readout(signs, side, mask):
    # A dynamic map needs only the cells set on this or the last stroke.
    # Erase the old stroke and install the new final field in one change.
    grid = Mesh(side, links=mask) if mask is not None else None
    base = grid.motors() if grid else None
    previous = {}
    features = []
    cold = 0.0
    for _, path in signs:
        latest = dict(path)
        if grid and base is not None:
            grid.step(previous | latest)
            previous = dict.fromkeys(latest, BLANK)
            values = grid.motors() - base
            if len(features) % 48 == 0:
                cold = max(cold, grid.residual())
        else:
            values = np.zeros((side * side, 4))
            for k, v in latest.items():
                values[k] = v
        features.append(pooled(values, side))
    ensure(cold <= EPSILON + 1e-12, "probe residual")
    return np.stack(features), cold


def recognize(names, person, side=32):
    train = [(w, trace(line, side)) for w, line in corpus.demos(person, names, 5)]
    test = [(w, trace(line, side)) for w, line in corpus.test_set(person, names)]
    ensure(len(train) == 80 and len(test) == 400, "uneven person split")
    keys = np.array([k for k, _ in train])
    labels = np.array([k for k, _ in test])
    learned = connections(side, (p for _, p in train))
    configs = [None, bytes(side * side), learned, neighbors(side).tobytes()]
    answers = {}
    for k, mask in zip(MODES, configs, strict=True):
        # Start the held-out phase with a fresh blank lattice and frozen gates.
        bank, ra = readout(train, side, mask)
        queries, rb = readout(test, side, mask)
        identity = (queries @ bank.T).argmax(axis=1)
        predicted = keys[identity]
        answers[k] = dict(
            correct=int((predicted == labels).sum()),
            connections=0 if mask is None else sum(x.bit_count() for x in mask),
            max_residual=max(ra, rb),
            predictions=[names.index(w) for w in predicted],
        )
    return dict(
        truth=[names.index(w) for w in labels],
        modes=answers,
        mask_sha256=hashlib.sha256(learned).hexdigest(),
    )


def total(people):
    counts = {}
    for key in MODES:
        rows = []
        for person in people:
            t = np.asarray(person["truth"])
            a = person["modes"][key]
            ensure(len(t) == 400 and np.all(np.bincount(t, minlength=16) == 25), "unbalanced classes")
            seq = np.asarray(a["predictions"])
            ensure(seq.shape == t.shape and (seq >= 0).all() and (seq < 16).all(), "unknown class")
            win = t == seq
            ensure(int(win.sum()) == a["correct"], "recognition count")
            rows.append(win)
        counts[key] = np.stack(rows)
    simple = counts["isolated"]
    return {
        k: dict(
            correct=int(mask.sum()),
            n=int(mask.size),
            gained=int((mask & ~simple).sum()),
            lost=int((simple & ~mask).sum()),
            improved_people=int((mask.sum(1) > simple.sum(1)).sum()),
        )
        for k, mask in counts.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("strokes", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--core", type=int, required=True)
    args = p.parse_args()
    os.sched_setaffinity(0, {args.core})
    ensure(os.sched_getaffinity(0) == {args.core}, "core")
    names, people = corpus.read(args.strokes)
    bounds = envelope()
    scale = []
    for side in SIDES:
        s = measure(side, people)
        scale.append(s)
        print(
            side,
            s["points"]["steps"],
            s["points"]["relative_work"],
            s["points"]["relative_cpu"],
            s["refresh"]["relative_cpu"],
            flush=True,
        )
    tests = []
    for user in corpus.PEOPLE:
        item = recognize(names, people[user])
        tests.append(item)
        print("person", user, [item["modes"][k]["correct"] for k in MODES], flush=True)
    doc = dict(
        schema="tfcd.mesh.v1",
        physical_authority=False,
        joules_measured=False,
        core=args.core,
        order=ORDER,
        source=corpus.SHA,
        models=digest(DATA / "models.bin"),
        native=digest(HOME / "libtfcd_mesh.so"),
        activation=digest(HOME / "libtfcd_s1.so"),
        protocol=digest(ROOT / "research/MESH_PROTOCOL.md"),
        c=str(bounds.reduced),
        q=str(bounds.weighted),
        eps=EPSILON,
        grid=scale,
        labels=names,
        people=tests,
        totals=total(tests),
    )
    print(doc["totals"])
    with args.output.open("x") as f:
        print(json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
