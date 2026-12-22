"""Compare the same activity bits, including an inexpensive baseline that waits for sample 25."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import host_energy as host
import paired_meter as meter
from host_energy import check

ROOT = Path(__file__).resolve().parents[1]
CATALOG = "8e1af12f036f3760644e7a8ab7a9555fb7b38b970b95ee51414d21a0946091d9"
PLANS = {"batch": ("full", "early"), "sums": ("direct", "early"), "pace": ("full", "early")}
SECONDS = 45464
MOMENTS = 72
PERIOD = 40000000


def definition(mode):
    files = [
        "research/CUTOFF_ENERGY_PROTOCOL.md",
        "tools/cutoff_energy.py",
        "tools/host_trial.py",
        "tools/motion_trial.py",
        "tools/listen_source.py",
        "src/tfcd/cutoff.py",
        "src/tfcd/movement.py",
        "src/tfcd/field.py",
        "src/tfcd/rhythm.py",
        "src/tfcd/motion_stream.py",
    ]
    return dict(
        task="tfcd.activity.meter.v1",
        clock="CLOCK_MONOTONIC_RAW",
        core=2,
        mode=mode,
        count=MOMENTS if mode == "pace" else SECONDS,
        period=PERIOD if mode == "pace" else 0,
        catalog=CATALOG,
        files={p: host.sha(ROOT / p) for p in files},
    )


def inputs(folder, pace):
    import listen_source as source
    import numpy as np

    check(host.sha(folder / "input.json") == CATALOG, "different activity inputs")
    doc = source.source(folder)
    frames, answers = [], []
    for tag in source.ORDER:
        mask, x = source.read(folder, tag, doc["people"][tag], verify=True)
        frames.append(x)
        answers.append(mask[mask != source.UNSEEN])
    samples = np.concatenate(frames)
    expected = np.concatenate(answers)
    check(len(samples) == SECONDS == len(expected), "incorrect activity count")
    if pace:
        idx = [(2 * j + 1) * SECONDS // (2 * MOMENTS) for j in range(MOMENTS)]
        samples, expected = samples[idx], expected[idx]
    # Compute the counters in modest chunks so the meter worker does not retain the whole proof.
    used = earlier = 0
    for start in range(0, len(samples), 512):
        values, stats = source.measure(samples[start : start + 512])
        check(np.array_equal(values, expected[start : start + 512]), "wrong activity sequence")
        used += stats["used"]
        earlier += stats["earlier"]
    return samples, expected.tobytes(), used, earlier


def packets(x):
    j = 0
    for block in x:
        for u, v, w in (block.astype("f8") / 128).tolist():
            sample = dict(at_ns=j * PERIOD, torso=u, arm=v, leg=w)
            yield (json.dumps(sample, allow_nan=False, separators=(",", ":")) + "\n").encode()
            j += 1


def direct_window():
    from tfcd.field import read_frame
    from tfcd.movement import CHANNELS, SCALE, SECOND

    class Direct:
        def __init__(self):
            self.last = -1
            self.clear()

        def clear(self):
            self.n = 0
            self.sums = [(0, 0, 0, 0)] * 3

        def append(self, row):
            stamp, vectors, gap = read_frame(row, CHANNELS, self.last)
            if gap:
                self.clear()
            self.last = stamp
            self.n += 1
            for i, (x, y, z) in enumerate(vectors):
                u, v, w = round(x * SCALE), round(y * SCALE), round(z * SCALE)
                a, b, c, p = self.sums[i]
                self.sums[i] = a + u, b + v, c + w, p + u * u + v * v + w * w
            if self.n < SECOND:
                return None, gap
            out = 0
            for i, (a, b, c, p) in enumerate(self.sums):
                if SECOND * p - a * a - b * b - c * c >= (SECOND * SCALE) ** 2:
                    out |= 1 << i
            self.clear()
            return out, gap

    return Direct()


def window(kind):
    from tfcd.cutoff import ActivityWindow
    from tfcd.motion_stream import Collector

    if kind == "direct":
        return direct_window()
    return ActivityWindow() if kind == "early" else Collector()


def receive(reader, events, full, out, history, begin):
    import host_trial
    from motion_trial import wait

    from tfcd.motion_stream import decode
    from tfcd.rhythm import pattern

    for j, line in enumerate(events):
        if history:
            due = begin + j * PERIOD
            wait(due)
            history[j][0] = host_trial.raw() - due
        word, gap = reader.append(decode(line))
        if word is not None:
            check(j % 25 == 24 and not gap, "unexpected activity boundary")
            out[j // 25] = pattern(word, relative=False) if full else word
        if history:
            history[j][1] = host_trial.raw() - due
    if history:
        wait(begin + len(events) * PERIOD)


def timing(history):
    check(len(history) == MOMENTS * 25, "missing paced input")
    previous = 0
    for i, (start, end) in enumerate(history):
        check(0 <= start <= end and i * PERIOD + start >= previous, "unordered input")
        previous = i * PERIOD + end
    ordered = sorted(v[1] for v in history)
    return dict(
        late=sum(t > PERIOD for t in ordered),
        entered_late=sum(start > PERIOD for start, _ in history),
        worst=ordered[-1],
        p50=ordered[(len(ordered) - 1) // 2],
        p999=ordered[(999 * len(ordered) - 1) // 1000],
    )


def submit(events, expected, used, earlier, kind, pace, index):
    import host_trial

    warm = bytearray([255]) * 20
    receive(window(kind), events[:500], kind == "full", warm, [], 0)
    check(warm == expected[:20], "bad warmup")
    reader = window(kind)
    out = bytearray([255]) * len(expected)
    history = [[0, 0] for _ in events] if pace else []
    clocks = host_trial.boundary(index, kind)
    receive(reader, events, kind == "full", out, history, clocks[1])
    cpu = time.thread_time_ns() - clocks[2]
    host_trial.stop(clocks)
    check(out == expected and len(events) == len(out) * 25, "changed activity decision")
    if kind == "early":
        check((reader.checked, reader.early) == (used, earlier), "incorrect update count")
    return dict(
        engine=kind,
        count=len(out),
        cpu_ns=cpu,
        output=hashlib.sha256(out).hexdigest(),
        updates=used if kind == "early" else len(out) * 75,
        settled=earlier if kind == "early" else 0,
        history=history,
        timing=timing(history) if pace else {},
    )


def audit(doc, archive=None):
    mode = doc["mode"]
    cfg = definition(mode)
    hashes = set()
    counters = set()

    def validate(kind, row, elapsed):
        check(
            row["engine"] == kind
            and row["count"] == cfg["count"]
            and len(bytes.fromhex(row["output"])) == 32,
            "bad output",
        )
        hashes.add(row["output"])
        pair = row["updates"], row["settled"]
        if kind == "early":
            counters.add(pair)
            check(
                0 < pair[1] <= 3 * cfg["count"]
                and pair[1] <= cfg["count"] * 75 - pair[0] <= 23 * pair[1],
                "update counts",
            )
        else:
            check(pair == (cfg["count"] * 75, 0), "baseline changed")
        if mode == "pace":
            check(
                row["timing"] == timing(row["history"])
                and elapsed >= 25 * MOMENTS * PERIOD
                and elapsed >= row["history"][-1][1] + (25 * MOMENTS - 1) * PERIOD,
                "bad paced measurement",
            )
        else:
            check(
                5 * 10**9 < elapsed < 250 * 10**9 and not row["history"] and not row["timing"],
                "bad batch measurement",
            )

    result = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(hashes) == len(counters) == 1, "different sequences or counts")
    if archive:
        _, expected, used, earlier = inputs(archive, mode == "pace")
        check(
            hashes == {hashlib.sha256(expected).hexdigest()} and counters == {(used, earlier)},
            "different source decisions",
        )
    return result


def worker(folder, mode):
    cfg = definition(mode)
    core = cfg["core"]
    check(core in os.sched_getaffinity(0), "required CPU unavailable")
    os.sched_setaffinity(0, {core})
    pace = mode == "pace"
    x, words, used, early = inputs(folder, pace)
    events = list(packets(x))
    print(json.dumps(cfg), flush=True)
    for i, kind in enumerate(meter.sequence(*PLANS[mode])):
        print(json.dumps(submit(events, words, used, early, kind, pace, i)), flush=True)
    check(cfg == definition(mode) and os.sched_getaffinity(0) == {core}, "different configuration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="operation", required=True)
    child = commands.add_parser("worker")
    child.add_argument("folder", type=Path)
    child.add_argument("mode", choices=PLANS)
    parent = commands.add_parser("measure")
    parent.add_argument("mode", choices=PLANS)
    parent.add_argument("out", type=Path)
    parent.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.operation == "worker":
        worker(args.folder, args.mode)
    else:
        meter.collect(args.out, args.mode, args.command, definition(args.mode), PLANS[args.mode], audit)
