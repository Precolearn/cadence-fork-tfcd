"""Meter the exact same decisions. Only the Windows parent opens an energy interface."""

import argparse
import hashlib
import json
import lzma
import os
import time
from pathlib import Path

import host_energy as host
import paired_meter as meter
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "research/evidence/glimpse-1.json"
PLANS = {"batch": ("dense", "range"), "bounds": ("squared", "range"), "pace": ("dense", "range")}
METHODS = {"dense": 0, "squared": 3, "range": 4}
SECONDS = 16033
MOMENTS = 96
REPEAT = 1024
PERIOD = 40000000


def fingerprint(value):
    return hashlib.sha256(value).hexdigest()


def positions():
    return [(2 * j + 1) * SECONDS // (2 * MOMENTS) for j in range(MOMENTS)]


def definition(mode):
    evidence = json.loads(PROOF.read_bytes())
    files = [
        "research/GLIMPSE_ENERGY_PROTOCOL.md",
        "tools/glimpse_energy.py",
        "tools/host_trial.py",
        "tools/motion_trial.py",
        "src/tfcd/glimpse_stream.py",
        "src/tfcd/motion_stream.py",
        "src/tfcd/field.py",
    ]
    info = evidence["comparison"]
    check(
        evidence["files"] == {name: host.sha(ROOT / name) for name in evidence["files"]},
        "different motion implementation",
    )
    return dict(
        task="tfcd.motion.meter.v1",
        clock="CLOCK_MONOTONIC_RAW",
        core=2,
        mode=mode,
        count=MOMENTS if mode == "pace" else SECONDS * REPEAT,
        period=PERIOD if mode == "pace" else 0,
        binary=evidence["binary"],
        raw=info["raw"],
        outcomes=info["outcomes"]["frozen"],
        proof=host.sha(PROOF),
        files={name: host.sha(ROOT / name) for name in files},
    )


def inputs(folder):
    import numpy as np

    from tfcd.glimpse import Glimpse
    from tfcd.motion_data import CAPTIONS, foundation
    from tfcd.scout import Reader

    report = json.loads(PROOF.read_bytes())["comparison"]
    parts = []
    labels = []
    for p in report["people"]:
        path = folder / f"trace-{p['person']}.xz"
        n = p["n"]
        check(p["digest"] == host.sha(path), "wrong motion input")
        with lzma.open(path) as f:
            parts.append(np.frombuffer(f.read(n * 450), dtype="<i2").reshape(n, 25, 3, 3))
            f.read(n)
            labels.append(
                np.frombuffer(f.read(n * 60 * 4), dtype="<i4").reshape(n, 60)[:, 0].astype("i1")
            )
    frames = np.concatenate(parts)
    expected = np.concatenate(labels)
    reader = Reader.build(foundation())
    engine = Glimpse(reader)
    check(
        len(frames) == SECONDS and fingerprint(frames.tobytes()) == report["raw"],
        "motion samples changed",
    )
    decoded = bytes(CAPTIONS.index(engine.words[i]) if i >= 0 else 0 for i in expected)
    check(fingerprint(decoded) == report["outcomes"]["frozen"], "labels changed")
    for mode in METHODS.values():
        check(np.array_equal(engine.labels(frames, mode), expected), "kernel disagreement")
    return reader, engine, frames, expected


def timing(history):
    check(len(history) == MOMENTS * 25, "missing paced samples")
    earlier = 0
    for i, (start, stop) in enumerate(history):
        check(0 <= start <= stop and earlier <= start + i * PERIOD, "bad release")
        earlier = stop + i * PERIOD
    a = sorted(q[1] for q in history)
    return dict(
        late=sum(t > PERIOD for t in a),
        entered_late=sum(q[0] > PERIOD for q in history),
        worst=a[-1],
        p50=a[(len(a) - 1) // 2],
        p999=a[(999 * len(a) - 1) // 1000],
    )


def audit(doc, archive=None):
    mode = doc["mode"]
    cfg = definition(mode)
    hashes = []

    def validate(kind, row, elapsed):
        check(
            row["engine"] == kind
            and row["count"] == cfg["count"]
            and len(row["output"]) == 64
            and row["verified"] == row["count"],
            "different amount of work",
        )
        hashes.append(row["output"])
        if mode == "pace":
            check(
                row["timing"] == timing(row["history"])
                and elapsed >= 25 * MOMENTS * PERIOD
                and elapsed >= row["history"][-1][1] + (25 * MOMENTS - 1) * PERIOD,
                "bad paced window",
            )
        else:
            check(
                5 * 10**9 < elapsed < 250 * 10**9 and not row["history"] and not row["timing"],
                "bad batch",
            )

    result = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(set(hashes)) == 1, "output changed between windows")
    if archive:
        expected = inputs(archive)[-1]
        codes = expected[positions()].tobytes() if mode == "pace" else expected.tobytes() * REPEAT
        check(fingerprint(codes) == hashes[0], "recorded decision sequence changed")
    return result


def submit(reader, engine, frames, expected, kind, mode, index):
    import host_trial
    import motion_trial
    import numpy as np

    from tfcd.glimpse_stream import Listener
    from tfcd.motion_stream import decode

    pace = mode == "pace"
    impl = METHODS[kind]
    check(np.array_equal(engine.labels(frames, impl), expected), "warmup")
    if pace:
        events = list(motion_trial.encoded(frames[positions()]))
        listener = Listener(reader, dense=kind == "dense")
        expected = expected[positions()]
        out = np.zeros((1, MOMENTS), dtype=np.int8)
        history = [[0, 0] for _ in events]
    else:
        out = np.zeros((REPEAT, SECONDS), dtype=np.int8)
        history = []
    clocks = host_trial.boundary(index, kind)
    if not pace:
        for destination in out:
            destination[:] = engine.labels(frames, impl)
    else:
        for j, packet in enumerate(events):
            when = clocks[1] + PERIOD * j
            motion_trial.wait(when)
            history[j][0] = host_trial.raw() - when
            event = listener.accept(decode(packet))
            if j % 25 == 24:
                check(
                    event and event["event"] == "observation" and event["physical_authority"] is False,
                    "missing observation",
                )
                word = event["guess"]
                out[0, j // 25] = engine.words.index(word) if word else -1
            else:
                check(event is None, "unexpected gap")
            history[j][1] = host_trial.raw() - when
        motion_trial.wait(clocks[1] + len(events) * PERIOD)
    cpu = time.thread_time_ns() - clocks[2]
    host_trial.stop(clocks)
    check(np.all(out == expected), "motion labels changed")
    return dict(
        engine=kind,
        count=int(out.size),
        verified=int(out.size),
        cpu_ns=cpu,
        output=fingerprint(out.tobytes()),
        history=history,
        timing=timing(history) if pace else {},
    )


def worker(folder, mode):
    from tfcd.artifacts import HOME

    config = definition(mode)
    core = config["core"]
    check(core in os.sched_getaffinity(0), "requested CPU unavailable")
    os.sched_setaffinity(0, {core})
    lib = HOME / "libtfcd_glimpse.so"
    check(host.sha(lib) == config["binary"], "changed motion binary")
    source = inputs(folder)
    print(json.dumps(config), flush=True)
    for i, kind in enumerate(meter.sequence(*PLANS[mode])):
        out = submit(*source, kind, mode, i)
        print(json.dumps(out, allow_nan=False), flush=True)
    check(
        config == definition(mode)
        and host.sha(lib) == config["binary"]
        and os.sched_getaffinity(0) == {core},
        "window configuration changed",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="operation", required=True)
    c = commands.add_parser("worker")
    c.add_argument("folder", type=Path)
    c.add_argument("mode", choices=PLANS)
    c = commands.add_parser("measure")
    c.add_argument("mode", choices=PLANS)
    c.add_argument("out", type=Path)
    c.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.operation == "worker":
        worker(args.folder, args.mode)
    else:
        meter.collect(args.out, args.mode, args.command, definition(args.mode), PLANS[args.mode], audit)
