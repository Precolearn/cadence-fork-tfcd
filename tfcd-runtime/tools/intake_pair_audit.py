"""Reproduce each journal from independent three-body observations and check both pipes."""

import argparse
import hashlib
import json
import lzma
from collections import Counter
from itertools import pairwise
from pathlib import Path

import intake_pair as trial
import listen_audit as prev
import listen_clock
import listen_source
import numpy as np
import pace_clock
from intake_pair import NS, P

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.life import Mind
from tfcd.life_room import receipt
from tfcd.living import Life
from tfcd.trace import ensure

SCHEMA = "tfcd.intake.comparison.v1"


def read(path):
    return json.loads(path.read_bytes())


def costs(samples):
    times = np.concatenate([x[0] for x in samples])
    release = times[:, 3] - times[:, 0]
    commits = np.concatenate([x[1] - x[0][24::25, 0] for x in samples])
    streaks = []
    for x, _ in samples:
        flag = x[:, 3] - x[:, 0] > P
        borders = np.flatnonzero(np.diff(np.r_[False, flag, False]))
        streaks.extend((borders[1::2] - borders[::2]).tolist())
    return dict(
        release=prev.stats(release),
        commit=prev.stats(commits),
        submitted=prev.stats(times[:, 1] - times[:, 0]),
        after=prev.stats(times[:, 3] - times[:, 1]),
        trains=len(streaks),
        longest=max(streaks, default=0),
    )


def pairing(snaps):
    a = np.concatenate([x["sync"][0] for x in snaps])
    b = np.concatenate([x["queued"][0] for x in snaps])
    ensure(np.array_equal(a[:, 0], b[:, 0]), "different scheduling")

    def counts(first, second):
        return dict(
            both=int((first & second).sum()),
            neither=int((~first & ~second).sum()),
            sync_only=int((first & ~second).sum()),
            queued_only=int((~first & second).sum()),
        )

    return dict(
        release=counts(a[:, 3] - a[:, 0] > P, b[:, 3] - b[:, 0] > P),
        commit=counts(
            np.concatenate([x["sync"][1] for x in snaps]) - a[24::25, 0] > P,
            np.concatenate([x["queued"][1] for x in snaps]) - b[24::25, 0] > P,
        ),
        sent_first=dict(
            sync=int((a[:, 1] < b[:, 1]).sum()),
            queued=int((a[:, 1] > b[:, 1]).sum()),
            tied=int((a[:, 1] == b[:, 1]).sum()),
        ),
    )


def inspect(key, folder, record, prior, base, masks, agent, genesis, previous):
    n = record["rows"]
    ensure(
        record["files"] == {p: digest(folder / p) for p in ("sync.bin", "queued.bin", "trace.xz")}
        and record["before"] == genesis.digest,
        "different files or predecessor",
    )
    with lzma.open(folder / "trace.xz") as f:
        trace = json.load(f)
    ensure(set(trace) == set(trial.MODES), "missing comparison")
    runs = {}
    peak = 0
    for name, row in trace.items():
        queued = name == "queued"
        start = row["start"]
        ensure(
            start["physical_authority"] is False
            and row["before"] == genesis.digest
            and row["after"] == record["after"],
            "changed starting point",
        )
        if queued:
            ensure(
                start
                == dict(
                    kind="start",
                    through=previous,
                    limit=4,
                    revision=genesis.generation,
                    sha256=genesis.digest,
                    physical_authority=False,
                ),
                "did not recover",
            )
        else:
            ensure(
                start == dict(at_ns=previous, pending=0, physical_authority=False) and row["end"] is None,
                "wrong initial time",
            )
        v = np.asarray(row["marks"], dtype=np.int64)
        ensure(
            v.shape == (n, 4)
            and np.array_equal(v[:, 0], np.arange(n) * P)
            and np.all(np.diff(v, axis=1) >= 0)
            and np.all(v[1:, 1] >= v[:-1, 3])
            and v[-1, 3] <= record["elapsed"],
            "inconsistent collection time",
        )
        d = row["durable"]
        times = np.asarray([t for t, _ in d], dtype=np.int64)
        ensure(
            len(times) * 25 == n and (np.diff(times) >= 0).all() and times[-1] <= record["elapsed"],
            "missing or unordered commit",
        )
        ensure(
            (times >= v[24::25, 3]).all() if queued else (times == v[24::25, 3]).all(),
            "bad durable timing",
        )
        runs[name] = (v, times)
        reads = row["volatile"]
        skip = 0
        for i, r in zip((a for a in range(1, n + 1) if queued or a % 25), reads, strict=True):
            common = dict(at_ns=base * NS + (i - 1) * P, pending=i % 25, physical_authority=False)
            if queued:
                depth = r["queued"]
                committed = i // 25 - depth
                ensure(
                    0 <= depth <= 4 and skip <= committed and (i % 25 != 0 or depth),
                    "queue outside limits",
                )
                through = previous if not committed else (base + committed) * NS - P
                ensure(not committed or times[committed - 1] <= v[i - 1, 3], "ahead of actual receipt")
                ensure(
                    committed == len(times) or v[i - 1, 3] <= times[committed], "missing accepted receipt"
                )
                peak = max(peak, depth)
                skip = committed
                common.update(
                    kind="volatile", complete=i % 25 == 0, line=i, through=through, queued=depth
                )
            ensure(common == r, "invalid volatile output")
        if queued:
            t, z = row["end"]
            ensure(
                times[-1] <= t <= record["elapsed"]
                and z
                == dict(
                    kind="end",
                    lines=n,
                    through=base * NS + (n - 1) * P,
                    commits=n // 25,
                    peak=peak,
                    pending=0,
                    discarded=0,
                    segment=False,
                    physical_authority=False,
                ),
                "incorrect terminal time",
            )
    if prior is not None:
        before = prior / key
        with lzma.open(before / "replies.xz") as f:
            sent = [json.loads(line) for line in f]
        ensure(
            [d for t, d in trace["sync"]["durable"]] == sent
            and (folder / "sync.bin").read_bytes() == (before / "state.bin").read_bytes(),
            "not the original synchronous run",
        )
    actions = Counter()
    cursor = genesis
    for j, (code, (_, sync), (_, cached)) in enumerate(
        zip(masks, trace["sync"]["durable"], trace["queued"]["durable"], strict=True)
    ):
        stamp = (base + j + 1) * NS - P
        count = agent.changes
        trip = agent.listen(int(code) | (16 if not j else 0), stamp)
        if trip:
            prev.on_trial(agent, trip, actions)
        cursor = Record(
            cursor.generation + 1,
            0,
            agent.clock,
            bytes.fromhex(cursor.digest),
            Mind(living=agent, clock=agent.clock).pack(),
        )
        study = agent.study
        predict = study.prediction()
        target = dict(
            at_ns=stamp,
            second=study.cursor,
            mask=int(code),
            segment=not j,
            discarded=0,
            stable=study.pulse.stable,
            changes=agent.changes,
            predict=predict.likely if predict else None,
            order=study.ideas.predict() if predict else None,
            trial=receipt(agent, trip) if trip else None,
            tick=cursor.tick,
            revision=cursor.generation,
            sha256=cursor.digest,
            physical_authority=False,
        )
        a = dict(target, confirmed=study.history[-1]._asdict() if agent.changes != count else None)
        b = dict(target, kind="durable", line=25 * (j + 1))
        ensure(
            trial.encode(a) == trial.encode(sync) and trial.encode(b) == trial.encode(cached),
            "different prediction or commit",
        )
    ensure(
        cursor.encode() == (folder / "sync.bin").read_bytes() == (folder / "queued.bin").read_bytes()
        and cursor.digest == record["after"],
        "different terminal files",
    )
    return runs, peak, actions, cursor


def analyse(root, pilot):
    folder = root / ("pair-pilot" if pilot else "pair")
    data = root / "input"
    catalog = listen_source.source(data)
    parent = None if pilot else root / "first"
    run = read(folder / "record.json")
    ensure(
        run["schema"] == trial.SCHEMA
        and run["pilot"] == pilot
        and run["files"] == trial.sources()
        and run["input"] == digest(data / "input.json"),
        "different trial",
    )
    ensure(
        run["snapshot"] == {p.name: digest(p) for p in (folder / "source").glob("*.py")}
        and all(
            run["snapshot"][Path(p).name] == h
            for p, h in run["files"].items()
            if p.startswith("src/tfcd/")
        ),
        "changed source snapshot",
    )
    host, stamp = pace_clock.stamps(folder / "clock-windows.log")
    ensure([v[1] for v in host] == (folder / "output.log").read_text().splitlines(), "different progress")
    stream = iter(host)
    record = prev.GENESIS
    agent = Life.create(live=True)
    totals = Counter()
    peak = 0
    samples = []
    groups = []
    for (key, base, masks, x), part in zip(
        listen_clock.subjects("first", data, catalog), run["parts"], strict=True
    ):
        if pilot:
            masks = masks[: trial.WARMUP]
            x = x[: trial.WARMUP]
        frames = hashlib.sha256()
        for line in listen_clock.packets(x, base, masks):
            frames.update(line)
        n = 25 * len(masks)
        ensure(
            part["key"] == key
            and n == part["rows"]
            and part["elapsed"] >= n * P
            and part["frames"] == frames.hexdigest(),
            "different input",
        )
        observations, width, steps, record = inspect(
            key, folder / key, part, parent, base, masks, agent, record, agent.through
        )
        totals.update(steps)
        samples.append(observations)
        peak = max(peak, width)
        beat = 3 if pilot else 60
        host_steps = []
        for j, (slot, t, a, b) in zip(range(beat, len(masks), beat), part["stamps"], strict=True):
            counter, line = next(stream)
            ensure(
                slot == j and t >= slot * NS and line == f"beat {key} {slot} {t} {a} {b}",
                "inconsistent progress",
            )
            for name, u in zip(trial.MODES, (a, b), strict=True):
                marks = observations[name][0]
                ensure(
                    0 <= u <= n and (not u or marks[u - 1, 3] <= t) and (u == n or marks[u, 3] >= t),
                    "bad heartbeat",
                )
            host_steps.append((counter, t))
        counter, line = next(stream)
        ensure(line == f"end {key} {n} {part['elapsed']} {n} {n}", "wrong terminal timing")
        host_steps.append((counter, part["elapsed"]))
        gap = [(c - a) - (d - b) for (a, b), (c, d) in pairwise(host_steps)]
        groups.append(
            dict(
                key=key,
                peak=width,
                steps=dict(steps),
                sync=costs([observations["sync"]]),
                queued=costs([observations["queued"]]),
                paired=pairing([observations]),
                clock=dict(
                    n=len(gap),
                    over=sum(abs(a) > P for a in gap),
                    largest=max(map(abs, gap)),
                    sum=sum(gap),
                ),
            )
        )
    total = sum(p["rows"] for p in run["parts"])
    _, line = next(stream)
    ensure(
        line == f"complete {len(groups)} {total} {record.digest}" and next(stream, None) is None,
        "unfinished run",
    )
    return dict(
        schema=SCHEMA,
        run=run,
        files={p: digest(folder / p) for p in ("record.json", "clock-windows.log", "output.log")},
        windows=stamp,
        groups=groups,
        peak=peak,
        steps=dict(totals),
        rates=dict(prev.rates(agent)),
        paired=pairing(samples),
        sync=costs([q["sync"] for q in samples]),
        queued=costs([q["queued"] for q in samples]),
    )


def audit(doc, pilot, reference=None, root=None):
    n = 900 if pilot else 206950
    ensure(
        doc["schema"] == SCHEMA
        and doc["run"]["files"] == trial.sources()
        and doc["run"]["pilot"] == pilot
        and [s["key"] for s in doc["groups"]] == ["m1", "m2", "m3"]
        and 1 <= doc["peak"] <= 4,
        "bad comparison",
    )
    ensure(
        sum(doc["paired"]["sent_first"].values()) == n and doc["rates"]["samples"] * 25 == n,
        "bad schedule",
    )
    for metric, count in (("release", n), ("commit", n // 25)):
        paired = doc["paired"][metric]
        ensure(sum(paired.values()) == count and min(paired.values()) >= 0, "bad pairing")
        for mode in trial.MODES:
            d = doc[mode][metric]
            ensure(
                d["n"] == count
                and 0
                <= d["second"]
                <= d["late"]
                == paired["both"] + paired[mode + "_only"]
                == sum(q[mode][metric]["late"] for q in doc["groups"])
                <= count,
                "bad total",
            )
    if not pilot:
        ensure(
            reference
            and reference["stage"] == "first"
            and reference["cumulative"] == doc["rates"]
            and reference["steps"] == doc["steps"]
            and [s["after"] for s in reference["run"]["parts"]]
            == [s["after"] for s in doc["run"]["parts"]],
            "does not match original",
        )
    if root:
        ensure(analyse(root, pilot) == doc, "different replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--first", type=Path)
    args = p.parse_args()
    result = analyse(args.root, args.pilot)
    audit(result, args.pilot, read(args.first) if args.first else None)
    write(args.output, result)
    print(result["peak"], result["paired"])
    print(result["sync"]["release"], result["queued"]["release"])
