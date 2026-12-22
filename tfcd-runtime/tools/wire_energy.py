"""Host-only and local-conversion energy, counting buffered observations in latency."""

import argparse
import json
import lzma
from pathlib import Path

import agent_energy as baseline
import host_energy as host
import paired_meter as meter
from host_energy import check

PLANS = {
    "host": ("second", "edge"),
    "local": ("second", "local"),
    "seconds": ("second", "edge"),
    "frames": ("frame", "edge"),
}
D = baseline.D
PERIOD = 25 * D
RAW = baseline.ROOT


def definition(mode):
    paced = mode in ("seconds", "frames")
    cfg = baseline.definition("clock" if paced else "learn")
    files = [
        "tools/wire_energy.py",
        "tools/wire_bench.py",
        "tools/edge_reference.py",
        "research/EDGE_PROTOCOL.md",
        "research/EDGE_ENERGY_PROTOCOL.md",
        "research/PACING_PROTOCOL.md",
        "edge/Cargo.toml",
        "edge/window/Cargo.toml",
        "edge/Cargo.lock",
        "edge/build.rs",
        "edge/emit.c",
        "edge/tfcd_edge.h",
        "edge/src/lib.rs",
        "edge/src/device.rs",
    ]
    files += [
        "src/tfcd/" + k + ".py"
        for k in (
            "monitor",
            "edge",
            "lab",
            "pacing",
            "chronicle",
            "timing",
            "life",
            "pages",
            "page_codes",
            "page_room",
            "chronicle_room",
        )
    ]
    return {
        **cfg,
        "mode": mode,
        "task": "tfcd.edge.energy.v1",
        "files": {**cfg["files"], **{p: host.sha(RAW / p) for p in files}},
    }


def schedule(kind, history):
    check(len(history) == 120, "incorrect count")
    stream = []
    ends = []
    order = 0
    for index, (s, first, change, frame, late, complete) in enumerate(history, 1):
        check(
            s == index
            and type(first) is bool
            and type(change) is bool
            and first == (s % 40 == 1)
            and not (first and change)
            and all(type(v) is int for v in (frame, late, complete))
            and late >= 0
            and (frame - 1) * D + late <= complete,
            "invalid completion time",
        )
        if kind == "edge":
            if first or change or index - order == 12 or index % 40 == 0:
                stream.append(index * 25)
                ends.extend([index * 25] * (index - order))
                order = index
        else:
            ends.append(index * 25)
            if kind == "second":
                stream.append(index * 25)
            else:
                stream.extend(range(index * 25 - 24, index * 25 + 1))
    check([item[3] for item in history] == ends, "incorrect buffering interval")
    return stream


def metrics(history):
    last = previous = 0
    groups = {"all": [], "changes": [], "segments": []}
    lag = 0
    for index, first, confirm, frame, offset, finish in history:
        source = (25 * index - 1) * D
        due = (frame - 1) * D
        now = due + offset
        check(
            (last == frame or previous <= now) and previous <= finish and source <= due <= now <= finish,
            "time reversal",
        )
        age = finish - source
        row = (age, (frame - index * 25) // 25, offset, finish - now, finish - due)
        lag += row[1]
        groups["all"].append(row)
        if confirm or first:
            check(row[1] == 0, "event was buffered")
            groups["changes" if confirm else "segments"].append(row)
        last = frame
        previous = finish

    def detail(rows):
        return dict(
            count=len(rows),
            late=sum(r[0] > D for r in rows),
            worst=max(r[0] for r in rows),
            buffered=sum(r[1] > 0 for r in rows),
            longest=max(r[1] for r in rows),
            at_pickup=sum(r[2] > D for r in rows),
            after=max(r[3] for r in rows),
            release_late=sum(r[4] > D for r in rows),
            release_max=max(r[4] for r in rows),
        )

    return dict(groups={k: detail(r) for k, r in groups.items()}, lag=lag)


def timing(kind, history, attempts):
    frames = schedule(kind, history)
    prev = waited = adjusted = wakes = 0
    arrived = {}
    for frame, (index, late, calls) in zip(frames, attempts, strict=True):
        due = (index - 1) * D
        check(frame == index and late >= 0 and prev <= due + late, "incorrect packet release")
        if calls:
            check(prev <= due - calls[0][0], "impossible attempt")
        for i, (remaining, wanted, actual, other) in enumerate(calls):
            goal = remaining if remaining <= 8_000_000 else remaining * 7 // 8
            check(0 < wanted == goal and actual >= 0 and other >= 0, "wrong clock guard")
            following = calls[i + 1][0] if i + 1 < len(calls) else -late
            check(remaining - actual == following, "incorrect clock delta")
            waited += actual
            adjusted += other
            wakes += 1
        prev = due + late
        arrived[index] = late
    check(all(r[4] == arrived[r[3]] for r in history), "replies not aligned with arrivals")
    return dict(**metrics(history), wakes=wakes, elapsed=waited, adjusted=adjusted, releases=len(frames))


def audit(doc, cache=None, archive=None):
    mode = doc["mode"]
    cfg = definition(mode)
    paced = bool(cfg["period"])
    idx = 0
    seen = set()
    if cache:
        import wire_bench as worker

        check(archive and host.sha(cache / "input.json") == cfg["catalog"], "missing data")
        blocks, corpus = worker.prepared(cache, pace=paced)

    def validate(kind, r, elapsed):
        nonlocal idx
        src = r["source"]
        count = cfg["count"]
        check(
            r["engine"] == kind
            and r["count"] == count == sum(src["lengths"])
            and len(src["lengths"]) == len(src["raw"]) == len(src["wire"]) == 3
            and r["size"] == src["raw_bytes"] == count * 700 + 24
            and src["packet_bytes"] == count * 13 + 40 * src["batches"] + 24
            and r["commits"] <= src["batches"] <= r["commits"] + 3
            and 0 < r["changes"] <= r["commits"] <= count
            and 0 <= r["policy"] <= 3 * 48
            and sum(r["actions"].values()) == r["policy"]
            and 0 <= r["maximum_pending"] < 12
            and r["lines"] >= count
            and 0 <= r["child_ns"] <= elapsed + 20_000_000
            and (r["child_ns"] > 0) == (kind == "local"),
            "wrong comparison",
        )
        history = r["history"]
        stats = r["timing"]
        if paced:
            frames = schedule(kind, history)
            check(
                120 * PERIOD <= elapsed < 250 * PERIOD
                and history[-1][-1] <= elapsed
                and metrics(history).items() <= stats.items()
                and stats["wakes"] > 0
                and 0 < stats["elapsed"] <= elapsed
                and stats["adjusted"] > 0
                and stats["releases"] == len(frames)
                and stats["groups"]["changes"]["count"] == r["changes"]
                and stats["groups"]["segments"]["count"] == 3,
                "invalid times",
            )
        else:
            check(history == [] and stats == {}, "unexpected pacing")
        portable = {
            k: v
            for k, v in r.items()
            if k not in {"engine", "cpu_ns", "child_ns", "history", "timing", "waits"}
        }
        seen.add(json.dumps(portable, sort_keys=True))
        if cache:
            folder = archive / str(idx)
            wait = folder / "wait.json"
            packed = folder / "raw.xz"
            state = (folder / "state.bin").read_bytes()
            check(
                host.sha(packed) == r["archive"]
                and host.sha(wait) == r["waits"]
                and state == (folder / "private/state").read_bytes()
                and src == worker.layout(blocks, corpus),
                "missing output",
            )
            answers = lzma.decompress(packed.read_bytes())
            decoded = worker.b.calculation("study", blocks, state, answers)
            check(all(r[k] == v for k, v in decoded.items()), "different computation")
            waits = json.loads(wait.read_bytes())
            if paced:
                replies = [v for line in answers.splitlines() if "second" in (v := json.loads(line))]
                check(
                    stats == timing(kind, history, waits)
                    and [r[:3] for r in history]
                    == [[v["second"], bool(v["segment"]), bool(v["confirmed"])] for v in replies],
                    "alignment changed",
                )
            else:
                check(not waits, "unexpected waiting")
        idx += 1

    result = meter.analyse(doc, cfg, PLANS[mode], validate)
    check(len(seen) == 1 and idx == 8, "answers, source, learner or final storage differ")
    return result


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
        import wire_bench

        wire_bench.worker(a.cache, a.out, a.mode, definition, PLANS, timing)
    else:
        meter.collect(a.path, a.mode, a.cmd, definition(a.mode), PLANS[a.mode], audit)
