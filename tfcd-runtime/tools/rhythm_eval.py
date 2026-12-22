"""Predict the next confirmed change, never granting a point for remaining still."""

import argparse
import json
import lzma
import random
from collections import Counter
from pathlib import Path

import motion_source as ms
import natural_source as ns
import numpy as np
import scout_eval as se
import support_eval

from tfcd.artifacts import digest, write
from tfcd.motion_data import foundation
from tfcd.movement import LIMIT, describe_many, quantize
from tfcd.rhythm import Trail, pattern
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("return_to", "latest", "last_three", "simple", "deepest", "committee", "guess", "supported")
GROUPS = ("development", "relative", "absolute", "pamap", "repeat", "random")
SYNTH = ("repeat", "random")
METRICS = (
    "slots",
    "usable",
    "broken",
    "tail",
    "starts",
    "events",
    "targets",
    "created",
    "retired",
    "used",
    "changed",
    "gain",
    "loss",
    "extra",
    "time_total",
    "time_n",
    "time_error",
    "before",
    "before_simple",
    "after",
    "after_simple",
    "early",
    "late",
)
SEEDS = list(range(200, 220))


def sources():
    return se.files() | {
        k: digest(ROOT / k)
        for k in (
            "tools/rhythm_eval.py",
            "src/tfcd/rhythm.py",
            "research/RHYTHM_PROTOCOL.md",
            "tools/support_eval.py",
        )
    }


def same(a, b, msg):
    ensure(se.dump(a) == se.dump(b), msg)


def synthetic(key, kind):
    rng = random.Random(key)
    names = list(range(8))
    rng.shuffle(names)
    a, b, c, d = names[:4]
    if kind == "repeat":
        items = [a, b, c, b] * 40 + [d, b, c, b] * 40
    else:
        items = [a]
        for _ in range(319):
            items.append(rng.choice([v for v in names if v != items[-1]]))
    return [v for i in items for v in (i, i)]


def raw_input(folder, dev, relative):
    for meta, x, _ in support_eval.read_origin(folder, dev)[0]:
        a = [foundation().values(v) for v in x] if relative else x
        y = [list(v[::10]) for v in a]
        ensure(
            all(pattern(v, relative=relative) == mask(z, relative) for v, z in zip(a, y, strict=True)),
            "wrong mask",
        )
        yield [meta["person"], meta["dropped"], y]


def pamap(path):
    ensure(digest(path) == ns.SHA, "wrong 100 Hz input")
    for r in ns.read(path):
        n, tail = divmod(len(r.y), 100)
        valid = (r.mask[: 25 * n].reshape(n, 25) == ns.ALL).all(axis=1)
        blocks = quantize(r.x[: 25 * n].reshape(n, 25, 3, 3)[valid])
        features = describe_many(blocks)[:, ::10]
        ensure(np.all(features >= 0), "negative amplitude")
        y = [None] * n
        for i, row in zip(np.flatnonzero(valid), features.tolist(), strict=True):
            y[i] = row
        yield [r.info["person"], tail, y]


def mask(vector, relative):
    ensure(len(vector) == 3 and all(type(x) is int and 0 <= x <= LIMIT for x in vector), "bad activity")
    a, b, c = vector
    q = 256 if relative else 128
    return int(a >= q) + 2 * int(b >= q) + 4 * int(c >= q)


def sequence(chunk, group):
    if group in SYNTH:
        return synthetic(chunk[0], group)
    return [None if x is None else mask(x, group in ("relative", "development")) for x in chunk[2]]


def events(signals):
    state = None
    prev = None
    now = 0
    for stamp, v in enumerate(signals, 1):
        if v is None:
            state = None
            prev = None
            continue
        now += 1
        if prev == v and state != v:
            yield [stamp, now, v, state is None]
            state = v
        prev = v


def measured(t, signals):
    active = t.build().active
    t = t.interrupt()
    records = []
    base = t.elapsed
    for slot, v in enumerate(signals, 1):
        if v is None:
            t = t.interrupt()
            continue
        prev = t
        t = t.step(v)
        if t.total == prev.total:
            continue
        model = t.build()
        forecast = model.read(t.events)
        new = model.active
        ensure(Trail.read(t.pack()) == t and forecast.branches == len(new), "failure on reopen")
        marks = [slot, t.elapsed - base, v, t.events[-1].start]
        records.append([marks, forecast._asdict(), sorted(new - active), sorted(active - new)])
        active = new
    same([e[0] for e in records], list(events(signals)), "unstable signal accepted or lost")
    return t, records


def blank():
    return dict.fromkeys(METRICS, 0) | {k: [0, 0] for k in METHODS}


def tally(signals, tail, records, group):
    a = blank()
    a.update(
        slots=len(signals),
        usable=len(signals) - signals.count(None),
        broken=signals.count(None),
        tail=tail,
        events=len(records),
    )
    previous = None
    for i, (event, f, added, dropped) in enumerate(records):
        slot, _, truth, first = event
        a["created"] += len(added)
        a["retired"] += len(dropped)
        a["starts"] += int(first)
        if not first:
            ensure(previous is not None, "missing first observation")
            stamp, old = previous
            ensure(stamp < slot and old["path"][-1] != truth, "duplicate transition")
            a["targets"] += 1
            for key in METHODS:
                a[key][0] += int(old[key] == truth)
                a[key][1] += int(old[key] is None)
            v = old["guess"]
            b = old["committee"]
            a["used"] += int(len(old["path"]) > 1)
            a["changed"] += int(v != b)
            a["gain"] += int(v == truth and b != truth)
            a["loss"] += int(b == truth and v != truth)
            a["extra"] += int(v is not None and b is None)
            a["time_total"] += slot - stamp
            if old["seconds"] is not None:
                a["time_n"] += 1
                a["time_error"] += abs(slot - stamp - old["seconds"])
            if group in SYNTH:
                where = "before" if i < 160 else "after"
                a[where] += int(v == truth)
                a[where + "_simple"] += int(b == truth)
                a["early"] += int(160 <= i < 180 and v == truth)
                a["late"] += int(i >= 300 and v == truth)
        previous = slot, f
    check(a, group)
    return a


def check(a, group):
    size = a["targets"]
    ensure(all(type(a[k]) is int and a[k] >= 0 for k in METRICS), "negative counts")
    ensure(
        size == a["events"] - a["starts"]
        and a["events"] <= a["usable"] // 2
        and a["usable"] + a["broken"] == a["slots"],
        "event count",
    )
    for k in METHODS:
        right, missing = a[k]
        ensure(min(right, missing) >= 0 and right + missing <= size, "invalid prediction score")
    ensure(
        a["guess"][0] - a["committee"][0] == a["gain"] - a["loss"]
        and a["gain"] + a["loss"] <= a["changed"] <= a["used"] <= size,
        "unexplained improvement",
    )
    ensure(a["time_total"] >= size * 2 and a["time_n"] <= size, "timing accounting")
    ensure(
        a["guess"][0] >= a["supported"][0] and a["guess"][1] <= a["supported"][1],
        "abstention increased correct count",
    )
    if group in SYNTH:
        ensure(
            a["before"] + a["after"] == a["guess"][0]
            and a["before_simple"] + a["after_simple"] == a["committee"][0],
            "shift tally",
        )


def totals(parts, group):
    a = blank()
    for p in parts:
        z = p["score"]
        check(z, group)
        for key in METRICS:
            a[key] += z[key]
        for k in METHODS:
            a[k] = [a[k][j] + z[k][j] for j in range(2)]
    check(a, group)
    return a


def independent(window):
    """List-based scorer. Rebuild each historical vote before appending the next outcome."""
    # Each record is [time, mask, cut]. Never read a successor when taking a vote.
    memo = {}
    margin = {}
    tail = ()

    def mode(items):
        if not items:
            return None
        return Counter(reversed(items)).most_common(1)[0][0]

    def poll():
        path = memo.get(tail[-1:], [])
        old = tail[-2] if len(tail) > 1 else None
        newest = path[-1] if path else None
        votes = [mode(path), old, newest, mode(path[-3:])]
        return Counter(x for x in votes if x is not None).most_common(1)[0][0] if path else old

    for _, y, cut in window:
        if cut:
            tail = ()
        if tail:
            basic = poll()
            for length in range(1, len(tail) + 1):
                k = tail[-length:]
                previous = memo.setdefault(k, [])
                if previous and length > 1:
                    value = int(mode(previous) == y) - int(basic == y)
                    margin.setdefault(k, []).append(value)
                previous.append(y)
        tail = (*tail, y)[-6:]
    earned = {
        k: sum(scores[-16:])
        for k, scores in margin.items()
        if len(memo[k]) >= 4 and sum(scores[-16:]) >= 2
    }
    valid = [p for p in earned if tail[-len(p) :] == p]
    k = min(valid, key=lambda a: (-earned[a], len(a))) if valid else tail[-1:]
    simple = memo.get(tail[-1:], [])
    learned = memo.get(k, [])
    winner = mode(learned) if valid else poll()
    strongest = next((mode(memo[a]) for i in range(len(tail)) if (a := tail[i:]) in memo), None)
    votes = [learned.count(i) for i in range(8)]
    counts = sorted(votes)
    supported = (
        winner
        if (
            winner == mode(learned)
            and len(learned) >= 3
            and 3 * counts[-1] >= 2 * len(learned)
            and counts[-1] - counts[-2] >= 2
        )
        else None
    )
    matches = []
    delay = []
    for i, (t, m, cut) in enumerate(window):
        if i < len(k) or cut or m != winner:
            continue
        earlier = window[i - len(k) : i]
        if tuple(e[1] for e in earlier) != k or any(e[2] for e in earlier[1:]):
            continue
        matches.append(t)
        delay.append(t - earlier[-1][0])
    z = dict(
        path=k,
        guess=winner,
        supported=supported,
        votes=votes,
        credit=earned.get(k, 0),
        matched=matches,
        seconds=sorted(delay)[(len(delay) - 1) // 2] if delay else None,
        simple=mode(simple),
        deepest=strongest,
        return_to=tail[-2] if len(tail) > 1 else None,
        latest=simple[-1] if simple else None,
        last_three=mode(simple[-3:]),
        committee=poll(),
        branches=len(earned),
    )
    return z, set(earned)


def verify_records(signals, records, window, offset, active, full):
    expected = list(events(signals))
    same([u[0] for u in records], expected, "event boundaries")
    for i, (event, forecast, grown, lost) in enumerate(records):
        _, s, m, first = event
        window.append([offset + s, m, first])
        if len(window) > 160:
            window.pop(0)
            window[0][2] = True
        if full or i % 23 == 0 or i in (158, 159, 160, 161, len(records) - 1):
            z, new = independent(window)
            same(z, forecast, "independent suffix or waiting time")
            same([sorted(new - active), sorted(active - new)], [grown, lost], "different rule set")
            active = new
        else:
            add = {tuple(t) for t in grown}
            remove = {tuple(t) for t in lost}
            ensure(not active & add and not remove - active, "bad rule update")
            active = active - remove | add
        ensure(forecast["branches"] == len(active) and forecast["path"][-1] == m, "state mismatch")
    return window, offset + len(signals) - signals.count(None), active


def trialparts(group):
    return (
        SEEDS
        if group in SYNTH
        else list(range(1, 10))
        if group == "pamap"
        else list(ms.FIT if group == "development" else ms.HOLD)
    )


def inputs(g, dev, hold, pam):
    if g in SYNTH:
        return [[key, 0, []] for key in SEEDS]
    if g == "pamap":
        return pamap(pam)
    return raw_input(dev if g == "development" else hold, g == "development", g != "absolute")


def part(j, data, records, score):
    return dict(id=j, input=se.code(data), evidence=se.code(records), score=score)


def run(dev, hold, pam, folder):
    folder.mkdir(mode=0o700)
    output = {}
    with lzma.open(folder / "sequence.xz", "xb", preset=3) as z:
        for name in GROUPS:
            t = Trail()
            parts = []
            for row in inputs(name, dev, hold, pam):
                if name in SYNTH:
                    t = Trail()
                key, tail, _ = row
                signals = sequence(row, name)
                t, records = measured(t, signals)
                a = tally(signals, tail, records, name)
                z.write(se.dump([name, row, records]) + b"\n")
                parts.append(part(key, row, records, a))
            numbers = totals(parts, name)
            output[name] = dict(parts=parts, total=numbers)
            print(
                name,
                numbers["targets"],
                *[numbers[k][0] for k in METHODS],
                numbers["gain"],
                numbers["loss"],
                flush=True,
            )
    return dict(
        schema="tfcd.rhythm.v1",
        sources=sources(),
        data=[ms.SHA, ns.SHA],
        scout=[se.read(v / "report.json")["inputs"] for v in (dev, hold)],
        groups=output,
        raw=digest(folder / "sequence.xz"),
    )


def audit(doc, dev, hold, folder=None, full=True):
    same(doc["sources"], sources(), "changed sequence model")
    same(doc["data"], [ms.SHA, ns.SHA], "different recording")
    same(doc["scout"], [dev["inputs"], hold["inputs"]], "different motion features")
    ensure(doc["schema"] == "tfcd.rhythm.v1" and sorted(doc["groups"]) == sorted(GROUPS), "condition")
    for name in GROUPS:
        group = doc["groups"][name]
        same([z["id"] for z in group["parts"]], trialparts(name), "subject coverage")
        same(totals(group["parts"], name), group["total"], "per-person scores")
    if not folder:
        return
    path = folder / "sequence.xz"
    ensure(digest(path) == doc["raw"], "sequence archive")
    same(se.read(folder / "report.json"), doc, "different sequence summary")
    with lzma.open(path) as f:
        for name in GROUPS:
            window, offset, active = [], 0, set()
            original = None
            if name not in (*SYNTH, "pamap"):
                src = folder.parent / ("dev" if name == "development" else folder.name[-1])
                if (src / "trials.xz").exists():
                    original = iter(raw_input(src, name == "development", name != "absolute"))
            for item in doc["groups"][name]["parts"]:
                tag, row, records = json.loads(next(f))
                ensure(tag == name and row[0] == item["id"], "mismatched sequence group")
                if original is not None:
                    same(row, next(original), "different input amplitudes")
                if name in SYNTH:
                    window, offset, active = [], 0, set()
                    same(row, [item["id"], 0, []], "synthetic input")
                signals = sequence(row, name)
                window, offset, active = verify_records(signals, records, window, offset, active, full)
                same(
                    item,
                    part(row[0], row, records, tally(signals, row[1], records, name)),
                    "different transition",
                )
        ensure(f.read() == b"", "trailing evidence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dev", "hold", "pamap", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    report = run(args.dev, args.hold, args.pamap, args.output)
    write(args.output / "report.json", report)
    audit(report, se.read(args.dev / "report.json"), se.read(args.hold / "report.json"), args.output)


if __name__ == "__main__":
    main()
