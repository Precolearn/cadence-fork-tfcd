"""One-second and per-frame releases with a paired, measured raw deadline loop."""

import argparse
import json
import lzma
import os
import time
from pathlib import Path

import agent_energy as first
import host_energy as host
import paired_meter as meter
from host_energy import check

PLANS = {"wake": ("whole", "guard"), "cadence": ("prior", "guard")}


def definition(mode):
    cfg = first.definition("clock")
    additions = ("research/PACING_PROTOCOL.md", "src/tfcd/pacing.py", "tools/pacing_energy.py")
    return {
        **cfg,
        "task": "tfcd.pacing.meter.v1",
        "mode": mode,
        "files": {**cfg["files"], **{p: host.sha(first.ROOT / p) for p in additions}},
    }


def timing(history, attempts, kind):
    k = 1 if kind == "prior" else 25
    check(len(attempts) == 3000 // k and len(history) == 120, "wrong number of releases")
    actual = other = count = 0
    prior = 0
    early = 0
    for i, (index, late, calls) in enumerate(attempts, 1):
        check(index == i * k and late >= 0 and prior <= (index - 1) * first.D + late, "invalid due time")
        if calls:
            check(prior <= (index - 1) * first.D - calls[0][0], "noncausal attempt")
        for j, (left, wanted, raw, adjusted) in enumerate(calls):
            expected = left if kind == "whole" or left <= 8_000_000 else left * 7 // 8
            check(0 < wanted == expected and raw >= 0 and adjusted >= 0 and left > 0, "incorrect request")
            next_remaining = calls[j + 1][0] if j + 1 < len(calls) else -late
            check(left - raw == next_remaining, "wrong raw reread")
            actual += raw
            other += adjusted
            count += 1
        prior = (index - 1) * first.D + late
        early += int(late < 0)
        if index % 25 == 0:
            check(history[index // 25 - 1][0] == late, "different last arrival")
    return dict(
        **first.response(history, 120),
        already_late=sum(int(a > first.D) for a, _ in history),
        after=max(b - a for a, b in history),
        early=early,
        wakes=count,
        total_raw=actual,
        total_adjusted=other,
    )


def run(dest, j, kind, blocks):
    import agent_bench as bench

    from tfcd.pacing import release

    class Schedule(bench.Schedule):
        def __init__(self):
            super().__init__(True)
            self.times = []

        def release(self, amount):
            self.n += amount
            due = self.origin + (self.n - 1) * first.D
            log = []
            late = release(due, guard=kind != "whole", log=log)
            self.times.append((self.n, late, log))
            if self.n % 25 == 0:
                self.when = late

    folder = dest / str(j)
    folder.mkdir(mode=0o700)
    p = folder / "private"
    bench.initialize(p)
    with bench.journal(p) as owner, bench.draws():
        lab = bench.Lab(owner, 200)
        schedule = Schedule()
        begin = bench.timer.boundary(j, kind)
        schedule.origin = begin[1]
        bench.execute(lab, kind, blocks, schedule)
        cpu = time.thread_time_ns() - begin[2]
        bench.timer.stop(begin)
        state = owner.current.encode()
    check(state == (p / "state").read_bytes(), "wrong last state")
    (folder / "state.bin").write_bytes(state)
    raw = schedule.out.getvalue()
    path = folder / "raw.xz"
    stamp = folder / "wait.json"
    path.write_bytes(lzma.compress(raw, preset=0))
    stamp.write_text(json.dumps(schedule.times, separators=(",", ":")) + "\n", encoding="ascii")
    return dict(
        engine=kind,
        cpu_ns=cpu,
        history=schedule.latency,
        timing=timing(schedule.latency, schedule.times, kind),
        archive=host.sha(path),
        waits=host.sha(stamp),
        native=host.sha(bench.HOME / "libtfcd_imu.so"),
        **bench.calculation(kind, blocks, state, raw),
    )


def worker(cache, out, mode):
    import agent_bench as bench

    cfg = definition(mode)
    check(
        host.sha(cache / "input.json") == cfg["catalog"] and 2 in os.sched_getaffinity(0),
        "unexpected source or affinity",
    )
    os.sched_setaffinity(0, {2})
    out.mkdir(mode=0o700)
    trials = bench.selected(cache, pace=True)
    warm = bench.selected(cache, warm=True)
    print(json.dumps(cfg), flush=True)
    for j, kind in enumerate(meter.sequence(*PLANS[mode])):
        bench.warmup(kind, warm)
        print(json.dumps(run(out, j, kind, trials)), flush=True)
    check(cfg == definition(mode) and os.sched_getaffinity(0) == {2}, "changed worker")


def audit(doc, cache=None, archive=None):
    cfg = definition(doc["mode"])
    idx = 0
    if cache is not None:
        import agent_bench as bench

        check(host.sha(cache / "input.json") == first.CATALOG and archive, "incomplete metadata")
        blocks = bench.selected(cache, pace=True)
    answers = set()
    formats = {}

    def validate(kind, r, elapsed):
        nonlocal idx
        hist = r["history"]
        stats = r["timing"]
        check(
            r["engine"] == kind
            and r["count"] == 120
            and 120 * 10**9 <= elapsed < 250 * 10**9
            and len(hist) == 120
            and 0 < r["changes"] <= r["commits"] == r["versions"] <= 120
            and r["policy"] == 0
            and not r["actions"]
            and r["lines"] >= 120
            and (kind != "prior" or r["commits"] == 120)
            and 0 <= r["maximum_pending"] < 12,
            "changed learner",
        )
        check(
            first.response(hist, 120).items() <= stats.items()
            and stats["early"] == 0
            and stats["already_late"] == sum(int(x > first.D) for x, _ in hist)
            and stats["after"] == max(b - a for a, b in hist)
            and stats["wakes"] > 0
            and 0 < stats["total_raw"] <= elapsed
            and stats["total_adjusted"] > 0,
            "incorrect latency",
        )
        answers.add((r["model"], r["memory"], r["output"], r["changes"]))
        fmt = "text" if kind == "prior" else "binary"
        work = (r["detail"], r["final"], r["size"], r["commits"], r["native"])
        check(formats.setdefault(fmt, work) == work, "repeated measurement changed outputs")
        if cache:
            folder = archive / str(idx)
            wait = folder / "wait.json"
            path = folder / "raw.xz"
            state = (folder / "state.bin").read_bytes()
            check(
                r["archive"] == host.sha(path)
                and r["waits"] == host.sha(wait)
                and (folder / "private/state").read_bytes() == state
                and stats == timing(hist, json.loads(wait.read_bytes()), kind),
                "lost evidence",
            )
            values = bench.calculation(kind, blocks, state, lzma.decompress(path.read_bytes()))
            check(all(r[k] == v for k, v in values.items()), "replay mismatch")
        idx += 1

    report = meter.analyse(doc, cfg, PLANS[doc["mode"]], validate)
    check(len(answers) == 1 and idx == 8, "not the same task")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    w = sub.add_parser("worker")
    w.add_argument("cache", type=Path)
    w.add_argument("out", type=Path)
    w.add_argument("mode", choices=PLANS)
    m = sub.add_parser("measure")
    m.add_argument("mode", choices=PLANS)
    m.add_argument("path", type=Path)
    m.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.command == "worker":
        worker(a.cache, a.out, a.mode)
    else:
        meter.collect(a.path, a.mode, a.cmd, definition(a.mode), PLANS[a.mode], audit)
