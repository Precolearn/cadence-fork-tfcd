"""Preloaded sensor windows, balanced order, paired matched predictions. No energy estimate."""

import argparse
import hashlib
import io
import json
import os
import statistics
import time
from pathlib import Path
from zipfile import ZipFile

import grounding_eval as body
import har_eval as waist
import numpy as np
import pocket_eval as pocket

from tfcd.activity import WindowReader, compiled, features, read_weights
from tfcd.artifacts import digest, programs
from tfcd.grounding import packaged
from tfcd.trace import ensure

NAMES = ("numpy", "native", "numpy_reduced", "native_reduced")
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
CLOCK = time.CLOCK_MONOTONIC_RAW


def data(uci, motion, dsads):
    for src, sha in ((uci, waist.SHA), (motion, pocket.SHA), (dsads, body.SHA)):
        ensure(digest(src) == sha, "unexpected accelerometer source")
    with ZipFile(uci) as outer, ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z:
        a = np.concatenate([waist.load(z, part)[0] for part in ("train", "test")])
    b = []
    with ZipFile(motion) as z:
        for (person, k, _), name in pocket.files(z).items():
            if person >= 17:
                for i, x in enumerate(pocket.windows(pocket.accel(z, name))):
                    b.append((x, k, i == 0))
    c = []
    with ZipFile(dsads) as z:
        for i in (7, 8):
            for j, name in enumerate(body.LABELS):
                for t in range(60):
                    item = f"data/a{j + 1:02d}/p{i}/s{t + 1:02d}.txt"
                    x = np.loadtxt(
                        io.BytesIO(z.read(item)), delimiter=",", usecols=(0, 1, 2, 9, 10, 11, 27, 28, 29)
                    )
                    y = x.reshape(125, 3, 3).transpose(1, 0, 2)
                    c.append((y, packaged().words.index(name), False))
    ensure(len(a) == 10299 and len(b) == 7369 and len(c) == 2280, "split counts")
    return a, b, c


def compare(rows, weight=None):
    maximum = 0.0
    fallbacks = n = mismatch = 0
    for x in rows:
        v = features(x)
        w, retry = compiled(x)
        maximum = max(maximum, float(np.max(np.abs(v - w))))
        fallbacks += int(retry)
        mismatch += int(weight is not None and np.argmax(v @ weight) != np.argmax(w @ weight))
        n += 1
    return dict(n=n, maximum=maximum, reference_fallbacks=fallbacks, decision_mismatch=mismatch)


def elapsed():
    return time.clock_gettime_ns(CLOCK)


def measure(rows, name, dsads):
    native = name.startswith("native")
    reduced = name.endswith("_reduced")
    weights = read_weights("pocket")
    reader = WindowReader(weights, reduced, native=native)
    vocab = packaged()
    out = []
    samples = []
    wall = elapsed()
    thread = time.thread_time_ns()
    for x, _, reset in rows:
        start = elapsed()
        if dsads:
            a = vocab.consult(x, full=not reduced, native=native)
            item = (vocab.words.index(a["first"]), a["word"] is not None, len(a["used"]))
        else:
            if reset:
                reader.reset()
            k = reader.classify(x)
            item = (k, True, int(not reader.age))
        samples.append(elapsed() - start)
        out.append(item)
    cpu = time.thread_time_ns() - thread
    duration = elapsed() - wall
    ordered = sorted(samples)

    def rank(permille):
        return ordered[(permille * len(ordered) + 999) // 1000 - 1]

    summary = dict(
        correct=sum(int(o[0] == r[1]) for o, r in zip(out, rows, strict=True)),
        answered=sum(o[1] for o in out),
        accepted_correct=sum(int(o[1] and o[0] == r[1]) for o, r in zip(out, rows, strict=True)),
        calls=sum(o[2] for o in out),
        n=len(rows),
        predictions=hashlib.sha256(np.array(out, dtype=np.uint8).tobytes()).hexdigest(),
    )
    timing = dict(
        cpu_ns=cpu, wall_ns=duration, p50=rank(500), p99=rank(990), p999=rank(999), worst=ordered[-1]
    )
    return summary, timing


def series(rows, dsads):
    modes = {name: dict(trials=[]) for name in NAMES}
    for name in NAMES:
        measure(rows[:128], name, dsads)
    for seq in ORDER:
        for idx in seq:
            name = NAMES[idx]
            result, timing = measure(rows, name, dsads)
            arm = modes[name]
            ensure(arm.setdefault("answers", result) == result, "nonrepeatable decisions")
            arm["trials"].append(timing)
        print("DSADS" if dsads else "MotionSense", seq, flush=True)
    for arm in modes.values():
        arm["median_cpu_ns"] = statistics.median(v["cpu_ns"] for v in arm["trials"])
        arm["median_p50_ns"] = statistics.median(v["p50"] for v in arm["trials"])
        arm["max_p999_ns"] = max(v["p999"] for v in arm["trials"])
        arm["max_ns"] = max(v["worst"] for v in arm["trials"])
        arm["relative_cpu"] = arm["median_cpu_ns"] / modes["numpy"]["median_cpu_ns"]
    return dict(
        modes=modes,
        equal=all(
            modes["numpy" + suffix]["answers"] == modes["native" + suffix]["answers"]
            for suffix in ("", "_reduced")
        ),
    )


def run(args):
    ensure(
        os.environ["OPENBLAS_NUM_THREADS"] == "1" and os.environ["OMP_NUM_THREADS"] == "1",
        "thread limits",
    )
    ensure(args.core in os.sched_getaffinity(0), "choose an allowed processor")
    os.sched_setaffinity(0, {args.core})
    a, b, c = data(args.uci, args.motion, args.dsads)
    paired = dict(
        waist=compare(a, read_weights()),
        pocket=compare((r[0] for r in b), read_weights("pocket")),
        dsads=compare(
            (np.pad(w / 9.80665, ((0, 3), (0, 0)), mode="edge") for row, _, _ in c for w in row)
        ),
    )
    print(paired, flush=True)
    tasks = dict(pocket=series(b, False), dsads=series(c, True))
    ok = all(m["equal"] for m in tasks.values()) and all(
        row["maximum"] <= 1.0e-8 and not row["decision_mismatch"] for row in paired.values()
    )
    return dict(
        schema="tfcd.compute.v1",
        protocol="research/COMPUTE_PROTOCOL.md",
        core=args.core,
        clock="CLOCK_MONOTONIC_RAW",
        unit="ns",
        order=ORDER,
        names=NAMES,
        hashes=[waist.SHA, pocket.SHA, body.SHA],
        signal_binary=programs()["libtfcd_signal.so"],
        joules=None,
        matched=ok,
        features=paired,
        tasks=tasks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("uci", "motion", "dsads"):
        p.add_argument(name, type=Path)
    p.add_argument("--core", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = run(a)
    with a.output.open("x") as f:
        json.dump(r, f, indent=2, sort_keys=True)
        f.write("\n")
    print("decisions and features matched", r["matched"])
    for task, t in r["tasks"].items():
        for name, arm in t["modes"].items():
            print(
                task,
                name,
                arm["median_cpu_ns"],
                arm["median_p50_ns"],
                arm["max_p999_ns"],
                arm["relative_cpu"],
                arm["answers"]["correct"],
            )
