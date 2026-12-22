"""Measure learned changes on fixed external rooms. Only reward reports can be corrupted."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import lzma
import random
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

import door_change as prior
import door_eval as audit_rooms
import door_gym

from tfcd.artifacts import digest, write
from tfcd.door_adapt import Learner
from tfcd.successor import METHODS as DELAY
from tfcd.successor import Successor
from tfcd.trace import ensure

SCHEMA = "tfcd.successor.v1"
METHODS = ("fresh", "whole", "parts", *DELAY)
NOISE = ("clean", "single", "burst")
LENGTHS = (38, 19, 22, 17, 21, 18, 25, 24)
PERIODS = ("start", "live", "middle", "revisit", "first")
STEPS = {
    "stable": "00000000",
    "links": "00000000",
    "alternate": "01010101",
    "regular": "01234501",
    "irregular": "01435201",
    "mixed": "01102201",
}
TALLY = (
    "episodes",
    "hits",
    "first8",
    "hit8",
    "steps",
    "scans",
    "switched",
    "proposals",
    "spent",
    "suppressed",
    "checked",
    "agreed",
    "changes",
    "flipped",
    "attempts",
    "settled",
    "false_start",
    "saved",
    "peak",
    "plans",
    "miss",
    "moved",
    "at_risk",
)
WINDOW = 12
ALLOCATION = 610000
OFFSET = 2000000
TEST = 90000


def cycle(p):
    x = 0
    for i in range(6):
        x = p[x]
        if x == 0:
            return i == 5
    return False


CYCLES = tuple(p for p in itertools.permutations(range(6)) if cycle(p))


def files():
    return {
        **prior.files(),
        **{
            p: digest(audit_rooms.ROOT / p)
            for p in (
                "research/SUCCESSOR_PROTOCOL.md",
                "src/tfcd/successor.py",
                "tests/test_successor.py",
                "tools/successor_eval.py",
            )
        },
    }


def schedule(route):
    for stage, x in enumerate(STEPS[route]):
        p = int(x)
        if route == "mixed":
            reverse = stage in (2, 3, 4, 7)
        elif route in ("links", "regular", "alternate"):
            reverse = bool(stage % 2)
        else:
            reverse = bool(p % 2)
        yield p, reverse


def faults(h, noise):
    rng = random.Random(ALLOCATION + 441 * h)
    count = dict(clean=0, single=1, burst=3)[noise]
    bad = set()
    for i in range(sum(LENGTHS) // WINDOW):
        first = i * WINDOW + rng.randrange(WINDOW + 1 - count)
        bad.update(range(first, first + count))
    return bad


def encoder(base, h, p, swap):
    # The adapter knows the assignment. The decision maker receives word
    # tokens from this adapter, not the schedule or the next assignment.
    obj = prior.Symbols(base, "D" if swap else "A", h)
    transform = CYCLES[(37 * h + 11) % 120]
    for _ in range(p):
        current = obj.sensors
        obj.sensors = tuple(current[x] for x in transform)
    return obj


def choose(actor):
    if isinstance(actor, Successor):
        return actor.choose()
    selected, label = actor.choose()
    return selected, label, False


def evaluate(h, scenario, noise, method, env, log, history, storage, check, recoded, dev):
    room = audit_rooms.Stream({"four": env}, log, check)
    base = door_gym.Alphabet(recoded)
    extended = method in DELAY
    actor = Successor(method) if extended else Learner(method)
    failures = faults(h, noise)
    start = TEST + 1000 * h if dev else OFFSET + 4000 * h
    time = 0
    metrics = []
    memory = hashlib.sha256()
    decisions = hashlib.sha256()
    for (p, swap), span in zip(schedule(scenario), LENGTHS, strict=True):
        words = encoder(base, h, p, swap)
        c = Counter(dict.fromkeys(TALLY, 0))
        for j in range(span):
            selected, label, suppressed = choose(actor)
            before = actor.state.worlds
            t, _ = room.play(start + time, "four", words, selected, {}, "active")
            # Never expose t.outcome or the fault bit to the observer here.
            observation = t.lesson()
            fault = observation is not None and time in failures
            if fault:
                observation = replace(observation, success=not observation.success)
            agreed = None
            if extended:
                next_actor = actor.observe(observation)
                changed = next_actor.history != actor.history
                projected = actor.prediction()
                if changed and projected is not None:
                    agreed = projected == next_actor.history[-1]
            else:
                next_actor, changed = actor.observe(observation)
            actor = next_actor
            raw = actor.pack()
            memory.update(raw)
            hit = t.outcome == "hit"
            jumped = not bool(actor.state.worlds & before)
            record = audit_rooms.line(
                [
                    time,
                    label,
                    suppressed,
                    before.bit_count(),
                    selected.worlds.bit_count(),
                    observation.success if observation else None,
                    actor.state.worlds.bit_count(),
                    actor.near.bit_count() if extended else None,
                    actor.score if extended else None,
                    jumped,
                    changed,
                    agreed,
                    len(raw),
                    t.outcome,
                    fault,
                ]
            )
            if check:
                ensure(history.readline(512) == record, "different internal decision")
            else:
                history.write(record)
            decisions.update(record)
            c["episodes"] += 1
            c["steps"] += len(t.actions)
            c["scans"] += t.scans
            c["attempts"] += int(observation is not None)
            c["plans"] += int(bool(t.selected))
            c["hits"] += int(hit)
            c["miss"] += int(t.outcome == "miss")
            c["first8"] += int(j < 8)
            c["hit8"] += int(j < 8 and hit)
            c["switched"] += int(jumped)
            c["proposals"] += int(label == "prediction")
            c["spent"] += int(label == "prediction" and hit)
            c["suppressed"] += int(suppressed)
            c["checked"] += int(agreed is not None)
            c["agreed"] += int(agreed is True)
            c["changes"] += int(changed)
            c["flipped"] += int(fault)
            c["settled"] += int(before.bit_count() == 1)
            c["false_start"] += int(before.bit_count() == 1 and not hit)
            c["moved"] += int(actor.state.worlds != before)
            c["at_risk"] += int(selected.worlds.bit_count() == 1 and not hit)
            c["saved"] += len(raw)
            c["peak"] = max(c["peak"], len(raw))
            time += 1
            if time in (92, 184):
                data = audit_rooms.line([raw.hex(), base.seen])
                if check:
                    previous = storage.readline(4096)
                    ensure(data == previous, "stored state differs")
                    code, names = json.loads(previous)
                else:
                    storage.write(data)
                    code, names = json.loads(data)
                actor = type(actor).unpack(bytes.fromhex(code))
                words.seen = base.seen = names
        metrics.append(dict(c))
    return dict(
        h=h,
        scenario=scenario,
        noise=noise,
        method=method,
        stages=metrics,
        rooms=room.room.hexdigest(),
        actions=room.common.hexdigest(),
        states=memory.hexdigest(),
        decisions=decisions.hexdigest(),
    )


def cases(h):
    for scenario, noise, method in itertools.product(STEPS, NOISE, METHODS):
        yield h, scenario, noise, method


def subject(root, h, dev, recoded, env, check):
    path = root / f"{h:02d}"
    if not check:
        path.mkdir()
    mode = "rb" if check else "xb"
    details = bytearray()
    records = []
    with (
        lzma.open(path / "observations.xz", mode, preset=None if check else 1) as instructions,
        lzma.open(path / "decisions.xz", mode, preset=None if check else 1) as history,
        (path / "snapshots.jsonl").open(mode) as saved,
    ):
        for key in cases(h):
            row = evaluate(*key, env, instructions, history, saved, check, recoded, dev)
            details.extend(audit_rooms.line(row))
            records.append(row)
        if check:
            ensure(
                not instructions.read(1) and not history.read(1) and not saved.read(1),
                "unexpected extra episode",
            )
    audit_rooms.store(path / "stages.jsonl", bytes(details), check)
    return {p.name: digest(p) for p in sorted(path.iterdir())}, records


def periods(scenario):
    seen = set()
    groups = {key: [] for key in PERIODS}
    for i, factors in enumerate(schedule(scenario)):
        groups["live" if i else "start"].append(i)
        if i == 1:
            groups["first"].append(i)
        if 2 <= i <= 5:
            groups["middle"].append(i)
        if factors in seen:
            groups["revisit"].append(i)
        seen.add(factors)
    return groups


def merge(stages):
    return {k: (max if k == "peak" else sum)(s[k] for s in stages) for k in TALLY}


def reduce_records(records, dev):
    by_key = {}
    paired = {}
    hashes = hashlib.sha256()
    shared = {}
    for s in records:
        h, r, g, m = (s[x] for x in ("h", "scenario", "noise", "method"))
        rows = s["stages"]
        ensure(len(rows) == 8, "missing stages")
        key = h, r, g, m
        ensure(key not in by_key and len(s["states"]) == 64, "repeated session")
        by_key[key] = rows
        ensure(s["rooms"] == shared.setdefault(("rooms", h), s["rooms"]), "mismatched seed")
        ensure(rows[0] == shared.setdefault(("start", h, g, m), rows[0]), "different initial exposure")
        if r in ("alternate", "regular", "irregular"):
            ensure(
                rows[1] == shared.setdefault(("first", h, g, m), rows[1]),
                "first simultaneous change differs",
            )
        for step, duration in zip(rows, LENGTHS, strict=True):
            ensure(step["episodes"] == duration and step["first8"] == 8, "lost trials")
        ensure(sum(x["flipped"] for x in rows) <= len(faults(h, g)), "wrong corruption count")
        hashes.update(audit_rooms.line([*key, s["rooms"], s["actions"], s["decisions"]]))
    aggregate = {}
    n = 2 if dev else 12
    ensure(len(by_key) == n * len(STEPS) * len(NOISE) * len(METHODS), "missing sessions")
    for route in STEPS:
        aggregate[route] = {}
        for noise in NOISE:
            table = {}
            for method in METHODS:
                runs = [by_key[i, route, noise, method] for i in range(n)]
                table[method] = {}
                for when, indices in periods(route).items():
                    table[method][when] = merge([s[j] for s in runs for j in indices])
                if route in ("regular", "irregular"):
                    paired[route, noise, method] = [
                        [sum(row[i][k] for i in range(2, 6)) for k in ("hits", "hit8", "steps")]
                        for row in runs
                    ]
            aggregate[route][noise] = table
    return dict(
        totals=aggregate,
        paired=[[*k, v] for k, v in sorted(paired.items())],
        behavior=hashes.hexdigest(),
        sessions=len(records),
    )


def run(root, dev, recoded, existing=None):
    check = existing is not None
    if not check:
        root.mkdir(mode=0o700)
    records = []
    inventory = {}
    with nullcontext() if check else closing(door_gym.create("four")) as env:
        for h in range(2 if dev else 12):
            inventory[str(h)], items = subject(root, h, dev, recoded, env, check)
            records.extend(items)
            print(h, len(items), sum(a["hits"] for t in items for a in t["stages"]), flush=True)
    return dict(
        schema=SCHEMA,
        development=dev,
        recoded=recoded,
        files=files(),
        archive=inventory,
        versions=existing["versions"] if check else door_gym.packages(),
        **reduce_records(records, dev),
    )


def audit(doc, root=None, *, replay=False):
    dev = doc["development"]
    n = 2 if dev else 12
    ensure(
        doc["schema"] == SCHEMA
        and type(dev) is bool
        and type(doc["recoded"]) is bool
        and doc["files"] == files()
        and len(CYCLES) == 120,
        "wrong experiment",
    )
    ensure(
        doc["versions"]["minigrid"] == "3.3.0" and doc["versions"]["gymnasium"] == "1.4.0",
        "unrecognized rooms",
    )
    ensure(
        set(doc["archive"]) == {str(i) for i in range(n)}
        and doc["sessions"] == n * 108
        and set(doc["totals"]) == set(STEPS),
        "wrong sessions",
    )
    for route, challenges in doc["totals"].items():
        ensure(set(challenges) == set(NOISE), "missing feedback conditions")
        for noise, agents in challenges.items():
            ensure(set(agents) == set(METHODS), "missing policy")
            for method, blocks in agents.items():
                ensure(set(blocks) == set(PERIODS), "incorrect intervals")
                for when, s in blocks.items():
                    indices = periods(route)[when]
                    size = n * sum(LENGTHS[i] for i in indices)
                    ensure(
                        set(s) == set(TALLY) and all(type(v) is int and v >= 0 for v in s.values()),
                        "bad scores",
                    )
                    ensure(
                        s["episodes"] == size
                        and s["hit8"] <= s["first8"] == 8 * n * len(indices)
                        and s["hit8"] <= s["hits"]
                        and s["hits"] + s["miss"] <= s["plans"] <= size
                        and s["flipped"] <= s["attempts"] <= size
                        and s["scans"] <= 3 * size
                        and s["scans"] <= s["steps"] <= 64 * size
                        and s["switched"] <= s["moved"] <= size
                        and s["spent"] <= s["proposals"]
                        and s["spent"] <= s["hits"]
                        and s["proposals"] + s["suppressed"] <= size
                        and s["agreed"] <= s["checked"] <= s["changes"] <= size
                        and s["false_start"] <= s["settled"] <= size
                        and s["false_start"] <= s["at_risk"] <= size - s["hits"],
                        "invalid scores",
                    )
                    ensure(
                        373 * size <= s["saved"] <= size * s["peak"]
                        and s["peak"] <= (799 if method in DELAY else 434),
                        "size mismatch",
                    )
                    if method not in DELAY or method == "remember":
                        ensure(not s["proposals"], "unexpected prediction")
                    if method != "adaptive":
                        ensure(not s["suppressed"], "unexpected inhibition")
                    if noise == "clean":
                        ensure(not s["flipped"], "wrong noise")
                observed = sum(blocks[k]["flipped"] for k in ("start", "live"))
                ensure(observed <= n * len(faults(0, noise)), "added faulty outcomes")
    pairs = {(route, noise, method): rows for route, noise, method, rows in doc["paired"]}
    ensure(len(pairs) == len(doc["paired"]) == 2 * len(METHODS) * len(NOISE), "wrong paired data")
    for r, g, m in itertools.product(("regular", "irregular"), NOISE, METHODS):
        values = pairs[r, g, m]
        scores = doc["totals"][r][g][m]["middle"]
        ensure(
            len(values) == n
            and all(0 <= y <= 32 and y <= x <= 78 and 0 <= z <= 78 * 64 for x, y, z in values)
            and list(map(sum, zip(*values, strict=True)))
            == [scores[k] for k in ("hits", "hit8", "steps")],
            "bad paired scores",
        )
    if root:
        rows = []
        for h in range(n):
            folder = root / f"{h:02d}"
            ensure(
                doc["archive"][str(h)] == {p.name: digest(p) for p in sorted(folder.iterdir())}
                and len(doc["archive"][str(h)]) == 4,
                "history mismatch",
            )
            rows.extend(json.loads(line) for line in (folder / "stages.jsonl").read_bytes().splitlines())
        ensure(all(doc[k] == v for k, v in reduce_records(rows, dev).items()), "bad totals")
        ensure(json.loads((root / "report.json").read_bytes()) == doc, "archive does not match report")
        if replay:
            ensure(run(root, dev, doc["recoded"], existing=doc) == doc, "could not replay policy")


def agree(a, b):
    def common(doc):
        return {**doc, "archive": {}, "recoded": False}

    ensure(
        not a["recoded"] and b["recoded"] and common(a) == common(b),
        "operation depended on token identities",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    report = args.root / "report.json"
    if args.audit:
        doc = json.loads(report.read_bytes())
    else:
        doc = run(args.root, args.development, args.compare is not None)
        write(report, doc)
    audit(doc, args.root, replay=args.audit)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), doc)
    print("verified", doc["sessions"], "streams")
