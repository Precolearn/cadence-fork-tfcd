"""Blind, time-bounded reviews with imperfect feedback and an unknown early change."""

from __future__ import annotations

import argparse
import itertools
import json
import lzma
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import door_eval as rooms
import door_gym
import reconfirm_eval as original
import successor_eval as previous
from check_reassess import verify_trace

from tfcd.artifacts import digest, write
from tfcd.reassess import CHANGE, LIMIT, METHODS, Review, Tracker
from tfcd.trace import ensure

SCHEMA = "tfcd.reassess.v1"
CORE = tuple(itertools.product((0, 1, 4, CHANGE), ("clean", "run", "twice", "holes")))
STRESS = ((0, "three"), (12, "late"), (CHANGE, "colors"))
VARIANTS = CORE + STRESS
JOINT = ("turn", "separate")
TALLY = (
    *original.TALLY,
    "supported",
    "dwell",
    "possible",
)
META = original.META[1:]


def files():
    return {
        **original.files(),
        **{
            p: digest(rooms.ROOT / p)
            for p in (
                "research/REASSESS_PROTOCOL.md",
                "research/REASSESS_MEASURES.md",
                "research/REASSESS_CORRECTION.md",
                "src/tfcd/reassess.py",
                "tests/test_reassess.py",
                "tools/reassess_eval.py",
                "formal/Reassess.lean",
                "tools/check_reassess.py",
            )
        },
    }


def cases():
    yield from itertools.product(VARIANTS, range(2), range(2), METHODS)


def faults(h, link, noise):
    t = (h * 7 + 3 * link) % 8
    if noise == "holes":
        return {t, t + 2, t + 5, t + 7}
    if noise == "three":
        return {t, t + 4, t + 8}
    return original.faults(h, link, noise)


def assignment(variant, initial, completed):
    t, noise = variant
    active = bool(t) and completed >= t
    colors = 1 + int(active and noise == "colors")
    swap = bool(initial) ^ (active and noise != "colors")
    return colors, swap


def play(h, base_index, origin, prompts, stream, history, variant, initial, link, mode, clocks):
    change, noise = variant
    old = origin.copy()
    requested = old.encode(original.LINKS[link])
    actor = Review(mode)
    corrupt = faults(h, link, noise)
    received = []
    c = Counter(dict.fromkeys(TALLY, 0))
    c["n"] = 1
    planning = total = 0
    for i, missions in enumerate(prompts):
        if not actor.available or actor.orientation(requested) is not None:
            break
        codec = previous.encoder(old, h, *assignment(variant, initial, i))
        tokens = tuple(codec.encode(mission) for mission in missions)
        start = perf_counter_ns()
        pos = actor.pick(tokens, requested)
        at = base_index + 4 * i + pos
        selected = actor.plan
        before = actor.available.bit_count()
        moving = perf_counter_ns()
        t, mission = stream.play(at, "four", codec, selected, {}, "active")
        ensure(mission == missions[pos] and t.words == tokens[pos], "different proposed mission")
        lesson = t.lesson()
        fault = lesson is not None and i in corrupt
        if fault:
            lesson = replace(lesson, success=not lesson.success)
        after = perf_counter_ns()
        actor = actor.observe(lesson)
        decision = actor.orientation(requested)
        stop = perf_counter_ns()
        total += stop - start
        planning += (moving - start) + (stop - after)
        received.append(lesson)
        # Everything below this point is scoring. Only the reported outcome was seen.
        bands = (
            (actor.single.recent.bands,)
            if mode == "one"
            else (actor.track.state.fixed, actor.track.state.changed)
        )
        line = rooms.line(
            [
                *variant,
                initial,
                link,
                mode,
                i,
                pos,
                before,
                selected.worlds.bit_count(),
                lesson.success if lesson else None,
                fault,
                actor.available.bit_count(),
                decision,
                [[x.bit_count() for x in band] for band in bands],
            ]
        )
        if stream.check:
            ensure(history.readline(512) == line, "different intermediate evidence")
        else:
            history.write(line)
        c["rooms"] += 1
        c["moves"] += len(t.actions)
        c["hits"] += int(t.outcome == "hit")
        c["scans"] += t.scans
        c["reports"] += int(lesson is not None)
        c["flipped"] += int(fault)
        wanted = [
            any(seq[j : j + len(requested)] == requested for j in range(len(seq) - len(requested) + 1))
            for seq in tokens
        ]
        c["target"] += int(wanted[pos])
        c["choices"] += int(any(wanted))

    if clocks is not None:
        clocks.write(rooms.line([h, *variant, initial, link, mode, c["rooms"], planning, total]))
    decision = actor.orientation(requested)
    truth = bool(link) ^ assignment(variant, initial, c["rooms"])[1]
    c["switched"] = int(bool(change) and c["rooms"] > change)
    c["empty"] = int(not actor.available)
    c["unknown" if decision is None else "correct" if decision == truth else "wrong"] = 1
    ref = Tracker()
    if mode in JOINT:
        ref = actor.track
    else:
        for lesson in received:
            ref = ref.append(lesson, "turn")
    dwell = verify_trace(ref, requested)
    c["possible"] = int(bool(ref.chart.worlds))
    if decision is not None and ref.chart.orientation(requested) == decision:
        ensure(dwell is not None and 0 <= dwell <= actor.tried - CHANGE, "unverified final stability")
        c["supported"] = 1
        c["dwell"] = dwell
    return [*variant, initial, link, mode, decision, truth, dict(c)]


def subject(path, h, dev, recoded, env, check, clocks):
    if not check:
        path.mkdir()
    start = (250000 if dev else 4700000) + 1000 * h
    prompts = original.proposals(path, start - 100, env, check)
    mode = "rb" if check else "xb"
    source = door_gym.Alphabet(recoded)
    rows = []
    with (
        lzma.open(path / "observations.xz", mode, preset=None if check else 1) as raw,
        lzma.open(path / "decisions.xz", mode, preset=None if check else 1) as log,
    ):
        stream = rooms.Stream({"four": env}, raw, check)
        for condition in cases():
            rows.append(play(h, start, source, prompts, stream, log, *condition, clocks))
        if check:
            ensure(not log.read(1) and not raw.read(1), "extra recorded actions")
    rooms.store(path / "answers.jsonl", b"".join(rooms.line(row) for row in rows), check)
    return (
        {name: digest(path / name) for name in META},
        dict(
            proposals=digest(path / "proposals.json"),
            rooms=stream.room.hexdigest(),
            behavior=stream.common.hexdigest(),
        ),
        rows,
    )


def population(dev):
    return 2 if dev else 32


def encode(rows):
    return [[answer, truth, *[c[k] for k in TALLY]] for *_, answer, truth, c in rows]


def series(doc):
    for h, session in enumerate(doc["answers"]):
        for (variant, initial, link, mode), row in zip(cases(), session, strict=True):
            yield h, variant, initial, link, mode, row[0], row[1], dict(zip(TALLY, row[2:], strict=True))


def summarize(doc):
    totals = {f"{t}-{n}": {m: Counter() for m in METHODS} for t, n in VARIANTS}
    sessions = 0
    for h, variant, initial, link, mode, guess, truth, c in series(doc):
        sessions += 1
        change, noise = variant
        count = c["rooms"]
        ensure(
            all(type(n) is int and n >= 0 for n in c.values())
            and c["n"] == 1
            and (type(guess) is bool or guess is None)
            and type(truth) is bool
            and 1 <= count <= LIMIT
            and (count > CHANGE or c["empty"])
            and c["choices"] <= count
            and c["target"] <= c["choices"]
            and c["reports"] <= count
            and c["hits"] <= count
            and c["scans"] <= count * 3
            and count <= c["moves"] <= count * 64
            and c["flipped"] <= min(c["reports"], sum(i < count for i in faults(h, link, noise)))
            and c["switched"] == int(bool(change) and count > change)
            and truth == (bool(link) ^ assignment(variant, initial, count)[1])
            and c["empty"] <= c["unknown"]
            and c["unknown"] == int(guess is None)
            and c["correct"] == int(guess == truth)
            and c["wrong"] == int(guess is not None and guess != truth)
            and (not c["unknown"] or c["empty"] or count == LIMIT)
            and c["supported"] <= c["possible"] <= 1
            and (0 <= c["dwell"] <= count - CHANGE if c["supported"] else c["dwell"] == 0)
            and c["supported"] + c["unknown"] <= 1
            and (
                mode not in JOINT
                or (c["supported"] + c["unknown"] == 1 and c["possible"] + c["empty"] == 1)
            )
            and (
                variant not in CORE
                or (
                    c["possible"]
                    and c["wrong"] + c["supported"] <= 1
                    and (mode not in JOINT or not c["wrong"])
                )
            ),
            "invalid review or impossible final state",
        )
        totals[f"{change}-{noise}"][mode].update(c)
    return dict(sessions=sessions, totals=totals)


def run(root, dev, recoded, existing=None, clocks=None):
    check = existing is not None
    if not check:
        root.mkdir(mode=0o700)
    archive = []
    identities = []
    answers = []
    with nullcontext() if check else closing(door_gym.create("four")) as env:
        for h in range(population(dev)):
            info, identity, rows = subject(root / f"{h:02d}", h, dev, recoded, env, check, clocks)
            archive.append(info)
            identities.append(identity)
            answers.append(encode(rows))
            print(h, len(rows), sum(s[-1]["rooms"] for s in rows), flush=True)
    doc = dict(
        schema=SCHEMA,
        development=dev,
        recoded=recoded,
        archive=archive,
        versions=existing["versions"] if check else door_gym.packages(),
        files=files(),
        identities=identities,
        answers=answers,
        columns=["decision", "truth", *TALLY],
    )
    return {**doc, **summarize(doc)}


def audit(doc, root=None, *, replay=False):
    dev = doc["development"]
    n = population(dev)
    ensure(
        type(dev) is bool
        and type(doc["recoded"]) is bool
        and doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["columns"] == ["decision", "truth", *TALLY]
        and doc["versions"]["minigrid"] == "3.3.0"
        and doc["versions"]["gymnasium"] == "1.4.0"
        and len(doc["archive"]) == len(doc["identities"]) == len(doc["answers"]) == n
        and doc["sessions"] == n * len(list(cases())),
        "incorrect population",
    )
    totals = summarize(doc)
    ensure(all(v == doc[k] for k, v in totals.items()), "incorrect group totals")
    for h, (listing, identity) in enumerate(zip(doc["archive"], doc["identities"], strict=True)):
        ensure(
            set(listing) == set(META)
            and set(identity) == {"proposals", "rooms", "behavior"}
            and all(len(v) == 64 for v in [*listing.values(), *identity.values()])
            and identity["proposals"] == listing["proposals.json"],
            "missing records",
        )
        if root:
            path = root / f"{h:02d}"
            ensure(listing == {k: digest(path / k) for k in META}, "changed files")
            data = [json.loads(row) for row in (path / "answers.jsonl").read_bytes().splitlines()]
            ensure(
                [((x[0], x[1]), *x[2:5]) for x in data] == list(cases())
                and encode(data) == doc["answers"][h],
                "changed answers",
            )
    if root:
        ensure(json.loads((root / "report.json").read_bytes()) == doc, "changed report")
        if replay:
            ensure(doc == run(root, dev, doc["recoded"], existing=doc), "changed decisions")


def agree(a, b):
    previous.agree(a, b)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("--compare", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--times", type=Path)
    args = p.parse_args()
    if args.audit and args.times:
        p.error("timing is for new trials only")
    report = args.root / "report.json"
    if args.audit:
        doc = json.loads(report.read_bytes())
        ensure(doc["development"] == args.development, "development mismatch")
    else:
        with args.times.open("xb") if args.times else nullcontext() as times:
            doc = run(args.root, args.development, args.compare is not None, clocks=times)
        write(report, doc)
    audit(doc, args.root, replay=args.audit)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), doc)
    print("verified", doc["sessions"], "requests")
