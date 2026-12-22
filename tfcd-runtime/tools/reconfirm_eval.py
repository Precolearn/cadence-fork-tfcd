"""Recheck a requested order on fresh BabyAI rooms without exposing guesses or hidden changes."""

from __future__ import annotations

import argparse
import itertools
import json
import lzma
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

import door_eval as rooms
import door_gym
import successor_eval as previous

from tfcd.artifacts import digest, write
from tfcd.reconfirm import LIMIT, MODES, Inquiry
from tfcd.successor import Successor
from tfcd.trace import ensure

SCHEMA = "tfcd.reconfirm.v1"
SHIFTS = {"same": (0, False), "order": (0, True), "markers": (1, False), "both": (1, True)}
NOISE = ("clean", "isolated", "run", "twice", "during")
LINKS = (", then", "after you")
VALID = NOISE[:3]
TALLY = (
    "n",
    "correct",
    "wrong",
    "unknown",
    "empty",
    "rooms",
    "moves",
    "hits",
    "reports",
    "flipped",
    "target",
    "choices",
    "scans",
    "switched",
)
META = ("warm.bin", "proposals.json", "observations.xz", "decisions.xz", "answers.jsonl")


def files():
    return {
        **previous.files(),
        **{
            p: digest(rooms.ROOT / p)
            for p in (
                "research/RECONFIRM_PROTOCOL.md",
                "src/tfcd/reconfirm.py",
                "src/tfcd/investigation.py",
                "tests/test_reconfirm.py",
                "tools/reconfirm_eval.py",
                "formal/Reconfirm.lean",
                "tools/check_reconfirm.py",
            )
        },
    }


def cases():
    yield from itertools.product(SHIFTS, NOISE, range(2), MODES)


def faults(h, link, noise):
    t = (h * 7 + 3 * link) % 8
    if noise == "isolated":
        return {t}
    if noise == "run":
        return set(range(t, t + 3))
    if noise == "twice":
        return set(range(t, t + 3)) | set(range(t + 5, t + 8))
    return set()


def play(h, base_index, origin, prior, prompts, stream, history, condition, noise, link, mode):
    colors, swap = SHIFTS[condition]
    old = origin.copy()
    requested = old.encode(LINKS[link])
    actor = Inquiry(mode, live=prior if mode == "carry" else Successor())
    corrupt = faults(h, link, noise)
    c = Counter(dict.fromkeys(TALLY, 0))
    c["n"] = 1
    for i, missions in enumerate(prompts):
        if not actor.available or actor.orientation(requested) is not None:
            break
        if noise == "during" and i == 4:
            swap = not swap
            c["switched"] = 1
        # Only the choice of mission is made before seeing the room.
        codec = previous.encoder(old, h, colors, swap)
        tokens = tuple(codec.encode(mission) for mission in missions)
        pos = actor.pick(tokens, requested)
        at = base_index + 100 + 4 * i + pos
        selected = actor.plan
        before = actor.available.bit_count()
        t, mission = stream.play(at, "four", codec, selected, {}, "active")
        ensure(mission == missions[pos] and t.words == tokens[pos], "different proposed mission")
        lesson = t.lesson()
        fault = lesson is not None and i in corrupt
        if fault:
            lesson = replace(lesson, success=not lesson.success)
        actor = actor.observe(lesson)
        # The following belongs to the scorekeeper. No true reward enters the inquiry.
        line = rooms.line(
            [
                condition,
                noise,
                link,
                mode,
                i,
                pos,
                before,
                selected.worlds.bit_count(),
                lesson.success if lesson else None,
                fault,
                actor.available.bit_count(),
                actor.orientation(requested),
                None if actor.prior else [x.bit_count() for x in actor.recent.bands],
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
    decision = actor.orientation(requested)
    truth = bool(link) ^ swap
    c["empty"] = int(not actor.available)
    c["unknown" if decision is None else "correct" if decision == truth else "wrong"] = 1
    return [condition, noise, link, mode, decision, truth, dict(c)]


def proposals(path, start, env, check):
    target = path / "proposals.json"
    if not check:
        # Discard every unchosen observation; only the public mission string is retained.
        items = [
            [env.reset(seed=start + 100 + 4 * i + k)[0]["mission"] for k in range(4)]
            for i in range(LIMIT)
        ]
        write(target, items)
    data = json.loads(target.read_bytes())
    ensure(
        len(data) == LIMIT
        and all(len(x) == 4 and all(isinstance(s, str) and 1 <= len(s) <= 128 for s in x) for x in data),
        "wrong pool",
    )
    return data


def subject(path, h, dev, recoded, env, check):
    if not check:
        path.mkdir()
    start = (150000 if dev else 3200000) + 1000 * h
    prompts = proposals(path, start, env, check)
    mode = "rb" if check else "xb"
    warm = Successor()
    source = door_gym.Alphabet(recoded)
    rows = []
    with (
        lzma.open(path / "observations.xz", mode, preset=None if check else 1) as raw,
        lzma.open(path / "decisions.xz", mode, preset=None if check else 1) as log,
    ):
        stream = rooms.Stream({"four": env}, raw, check)
        for i in range(32):
            episode, _ = stream.play(start + i, "four", source, warm.choose().model, {}, "active")
            warm = warm.observe(episode.lesson())
        warm = Successor.unpack(rooms.store(path / "warm.bin", warm.pack(), check))
        for condition in cases():
            rows.append(play(h, start, source, warm, prompts, stream, log, *condition))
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
    return [[answer, truth, *[c[k] for k in TALLY]] for _, _, _, _, answer, truth, c in rows]


def series(doc):
    for h, session in enumerate(doc["answers"]):
        for (cond, noise, link, mode), row in zip(cases(), session, strict=True):
            yield h, cond, noise, link, mode, row[0], row[1], dict(zip(TALLY, row[2:], strict=True))


def summarize(doc):
    totals = {a: {b: {m: Counter() for m in MODES} for b in NOISE} for a in SHIFTS}
    sessions = 0
    for h, condition, noise, link, mode, guess, truth, c in series(doc):
        sessions += 1
        count = c["rooms"]
        ensure(
            all(type(n) is int and n >= 0 for n in c.values())
            and c["n"] == 1
            and (type(guess) is bool or guess is None)
            and type(truth) is bool
            and 0 <= count <= LIMIT
            and c["choices"] <= count
            and c["target"] <= c["choices"]
            and c["reports"] <= count
            and c["hits"] <= count
            and c["scans"] <= count * 3
            and count <= c["moves"] <= count * 64
            and c["flipped"] <= min(c["reports"], sum(i < count for i in faults(h, link, noise)))
            and c["switched"] == int(noise == "during" and count > 4)
            and truth == (bool(link) ^ SHIFTS[condition][1] ^ bool(c["switched"]))
            and c["empty"] <= c["unknown"]
            and c["unknown"] == int(guess is None)
            and c["correct"] == int(guess == truth)
            and c["wrong"] == int(guess is not None and guess != truth)
            and (not c["unknown"] or c["empty"] or count == LIMIT)
            and (mode == "carry" or count > 0),
            "invalid review or counts",
        )
        totals[condition][noise][mode].update(c)
    return dict(sessions=sessions, totals=totals)


def run(root, dev, recoded, existing=None):
    check = existing is not None
    if not check:
        root.mkdir(mode=0o700)
    archive = []
    identities = []
    answers = []
    with nullcontext() if check else closing(door_gym.create("four")) as env:
        for h in range(population(dev)):
            info, identity, rows = subject(root / f"{h:02d}", h, dev, recoded, env, check)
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
                [tuple(x[:4]) for x in data] == list(cases()) and encode(data) == doc["answers"][h],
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
    args = p.parse_args()
    report = args.root / "report.json"
    if args.audit:
        doc = json.loads(report.read_bytes())
        ensure(doc["development"] == args.development, "development mismatch")
    else:
        doc = run(args.root, args.development, args.compare is not None)
        write(report, doc)
    audit(doc, args.root, replay=args.audit)
    if args.compare:
        agree(json.loads(args.compare.read_bytes()), doc)
    print("verified", doc["sessions"], "requests")
