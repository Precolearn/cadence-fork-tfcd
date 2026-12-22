"""Unannounced color and word-order changes with no episode clock in the learner."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import lzma
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path

import door_eval as d
import door_gym

from tfcd.artifacts import digest, write
from tfcd.door_adapt import METHODS, Learner
from tfcd.trace import ensure

SCHEMA = "tfcd.door.change.v1"
ROUTES = ("AAAAA", "ABABA", "ADADA", "ACACA", "ABCDA", "ADCBA")
DURATIONS = (32, 17, 29, 21, 32)
SHUFFLES = tuple(p for p in itertools.permutations(range(6)) if all(i != j for i, j in enumerate(p)))
FIELDS = (
    "episodes",
    "hits",
    "steps",
    "turns",
    "scans",
    "early_scan",
    "unanswered",
    "conflicts",
    "first_eight",
    "first_eight_hit",
    "hit",
    "miss",
    "current",
    "one",
    "both",
    "whole",
    "archived",
    "full",
    "uncertain",
)


def files():
    return {
        **d.files(),
        **{
            name: digest(d.ROOT / name)
            for name in (
                "tools/door_change.py",
                "research/DOOR_CHANGE_PROTOCOL.md",
                "src/tfcd/door_adapt.py",
                "tests/test_door_adapt.py",
            )
        },
    }


class Symbols(door_gym.Alphabet):
    def __init__(self, base, regime, h):
        super().__init__(base.recode)
        self.seen = base.seen
        self.swap = regime in ("D", "C")
        if regime in ("B", "C"):
            shuffle = SHUFFLES[(37 * h + 17) % len(SHUFFLES)]
            self.sensors = tuple(base.sensors[j] for j in shuffle)

    def encode(self, mission):
        if self.swap:
            direct = ", then "
            inverse = " after you "
            if direct in mission:
                mission = mission.replace(direct, inverse)
            elif inverse in mission:
                mission = mission.replace(inverse, direct)
        return super().encode(mission)


def perform(root, dev, h, method, route, recoded, env, check):
    folder = root / f"{route}-{h:02d}-{method}"
    if not check:
        folder.mkdir()
    phases = []
    words = door_gym.Alphabet(recoded)
    learner = Learner(method)
    states = hashlib.sha256()
    start = 6000 + 1000 * h if dev else 1000000 + 10000 * h
    t = 0
    dst = folder / "steps.xz"
    note = bytearray()
    with lzma.open(dst, "rb" if check else "xb", preset=None if check else 1) as f:
        io = d.Stream({"four": env}, f, check)
        for regime, length in zip(route, DURATIONS, strict=True):
            encoder = Symbols(words, regime, h)
            c = Counter()
            peak = 0
            last = 0
            for j in range(length):
                # The controller has no route, phase, clock, seed or cue.
                selected, kind = learner.choose()
                trial, _ = io.play(start + t, "four", encoder, selected, {}, "active")
                learner, conflict = learner.observe(trial.lesson())
                raw = learner.pack()
                states.update(raw)
                peak = max(peak, len(raw))
                last = len(raw)
                d.add(c, trial, False)
                c["conflicts"] += int(conflict)
                c[kind] += 1
                c["archived"] += int(bool(learner.recent))
                c["full"] += int(learner.state.worlds.bit_count() == 1)
                c["uncertain"] += int(selected.worlds.bit_count() > 1)
                if j < 8:
                    c["first_eight"] += 1
                    c["first_eight_hit"] += int(trial.outcome == "hit")
                note.extend(
                    d.line(
                        [
                            t,
                            learner.state.worlds.bit_count(),
                            kind,
                            selected.worlds.bit_count(),
                            conflict,
                            len(learner.recent),
                            last,
                            trial.outcome,
                        ]
                    )
                )
                t += 1
                if t == sum(DURATIONS) // 2:
                    # The single save is not aligned to a phase boundary.
                    x = d.store(folder / "memory.bin", raw, check)
                    learner = Learner.unpack(x)
                    words.seen = json.loads(d.store(folder / "vocab.json", d.line(words.seen), check))
                    encoder.seen = words.seen
            phases.append(dict(regime=regime, peak=peak, last=last, counts={k: c[k] for k in FIELDS}))
        if check:
            ensure(f.read(1) == b"", "trailing observations")
    d.store(folder / "choices.jsonl", bytes(note), check)
    d.store(folder / "end.bin", learner.pack(), check)
    return dict(
        h=h,
        route=route,
        method=method,
        stages=phases,
        rooms=io.room.hexdigest(),
        behavior=io.common.hexdigest(),
        states=states.hexdigest(),
        decisions=hashlib.sha256(note).hexdigest(),
        files={x.name: digest(x) for x in sorted(folder.iterdir())},
    )


def configs(dev):
    for h in range(2 if dev else 12):
        for route in ROUTES:
            for method in METHODS:
                yield h, route, method


def run(root, dev, recode, existing=None):
    check = existing is not None
    if not check:
        root.mkdir(mode=0o700)
    records = []
    with nullcontext() if check else closing(door_gym.create("four")) as env:
        for h, route, method in configs(dev):
            r = perform(root, dev, h, method, route, recode, env, check)
            if not check:
                print(h, route, method, [s["counts"]["hits"] for s in r["stages"]], flush=True)
            records.append(r)
    return dict(
        schema=SCHEMA,
        dev=dev,
        recoded=recode,
        files=files(),
        runs=records,
        versions=existing["versions"] if check else door_gym.packages(),
    )


def audit(doc, root=None, *, replay_all=False):
    dev = doc["dev"]
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == files()
        and type(dev) is bool
        and type(doc["recoded"]) is bool
        and len(SHUFFLES) == 265,
        "unexpected stream",
    )
    ensure(
        doc["versions"]["minigrid"] == "3.3.0" and doc["versions"]["gymnasium"] == "1.4.0",
        "wrong package",
    )
    same = {}
    start = {}
    for r, (h, route, method) in zip(doc["runs"], configs(dev), strict=True):
        ensure((r["h"], r["route"], r["method"]) == (h, route, method), "different shift")
        ensure(r["rooms"] == same.setdefault(h, r["rooms"]), "changed room sequence")
        ensure(len(r["files"]) == 5 and r["files"]["choices.jsonl"] == r["decisions"], "wrong evidence")
        initial = r["stages"][0]["counts"]
        ensure(initial == start.setdefault(h, initial), "different initial experience")
        for s, x, n in zip(r["stages"], route, DURATIONS, strict=True):
            c = s["counts"]
            ensure(
                s["regime"] == x
                and n == c["episodes"] == sum(c[p] for p in ("current", "whole", "one", "both"))
                and c["hits"] == c["hit"] <= c["hit"] + c["miss"] <= n
                and c["unanswered"] <= n - c["hits"]
                and c["first_eight_hit"] <= c["first_eight"] == 8
                and c["first_eight_hit"] <= c["hits"]
                and c["conflicts"] <= n
                and c["scans"] <= 3 * n
                and c["scans"] <= c["turns"] <= c["steps"] <= 64 * n
                and c["early_scan"] <= n
                and c["full"] <= n
                and c["archived"] <= n
                and c["uncertain"] <= n
                and 383 <= s["last"] <= s["peak"] <= 434
                and set(c) == set(FIELDS)
                and all(type(v) is int and v >= 0 for v in c.values()),
                "inconsistent shift scores",
            )
            if method != "parts":
                ensure(c["both"] + c["one"] == 0, "part reuse was not allowed")
            if method in ("fixed", "fresh"):
                ensure(c["whole"] + c["archived"] == 0, "backup contexts were not allowed")
        if root:
            folder = root / f"{route}-{h:02d}-{method}"
            ensure(
                r["files"] == {x.name: digest(x) for x in sorted(folder.iterdir())},
                "different archived learner",
            )
    if root:
        ensure(doc == json.loads((root / "report.json").read_bytes()), "report differs")
        if replay_all:
            ensure(doc == run(root, dev, doc["recoded"], existing=doc), "cannot reproduce decisions")


def agree(a, b):
    def common(doc):
        return {
            **doc,
            "recoded": False,
            "runs": [{**r, "files": {}, "states": None} for r in doc["runs"]],
        }

    ensure(
        not a["recoded"] and b["recoded"] and common(a) == common(b), "changed decisions under recoding"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    path = args.root / "report.json"
    if args.audit:
        doc = json.loads(path.read_bytes())
    else:
        doc = run(args.root, args.development, args.compare is not None)
        write(path, doc)
    audit(doc, args.root, replay_all=args.audit)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), doc)
    print("verified", len(doc["runs"]), "sequences")
