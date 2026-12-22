"""Run the actual journaled Lab in separate processes and audit both potential routes."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import habitat_eval as base
import numpy as np
from natural_source import pack, unpack

from tfcd.artifacts import digest
from tfcd.camp import Camp, Visit
from tfcd.habitat import RESERVE, choose
from tfcd.journal import Record, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.orchard import condition, reward, room, sample
from tfcd.settlement import advance
from tfcd.trace import ensure
from tfcd.worlds import Plant

BOUNDARIES = (37, 85, 129, 160)
METHODS = ("active", "uniform")


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def child(folder, seed, policy, limit):
    store = folder / "mind"
    if limit == BOUNDARIES[0]:
        initialize(store)
    with journal(store) as owner:
        app = Lab(owner, seed)
        ensure(
            app.mind.live is None and app.mind.trial_budget == 0 and not app.token, "reused authorisation"
        )
        at = app.mind.camp.turn if app.mind.camp is not None else 0
        index = BOUNDARIES.index(limit)
        ensure(at == (0 if not index else BOUNDARIES[index - 1]), "missing earlier session")
        before = owner.current.digest
        log = []
        while at < limit:
            ensure(len(log) < 640, "too many navigation attempts")
            result = advance(app, policy=policy)
            current = app.mind.camp or Camp(seed)
            visit = None
            if result["event"] == "fed":
                ensure(current.turn == at + 1, "wrong arrival count")
                visit = current.visits[-1].pack()
                at = current.turn
            else:
                ensure(current.turn == at, "premature reward")
            log.append([result["event"], result["oriented"], app.mind.clock, visit])
        blob = owner.current.encode()
        record = {"start": before, "log": log, "end": owner.current.digest}
        ensure(blob == (store / "state").read_bytes(), "disk and memory diverged")
        with (folder / f"{limit}.bin").open("xb") as f:
            f.write(blob)
        with (folder / f"{limit}.json").open("xb") as f:
            f.write(encode(record))


def evidence(folder):
    files = {}
    all_rows = []
    prev = None
    for k in BOUNDARIES:
        binary = folder / f"{k}.bin"
        data = folder / f"{k}.json"
        doc = json.loads(data.read_bytes())
        state = Record.decode(binary.read_bytes())
        ensure(
            state.digest == doc["end"] and (prev is None or prev == doc["start"]),
            "checkpoint discontinuity",
        )
        prev = state.digest
        all_rows.extend(doc["log"])
        files[binary.name] = digest(binary)
        files[data.name] = digest(data)
    ensure(digest(folder / "mind" / "state") == files["160.bin"], "final checkpoint changed")
    return files, all_rows


def check_route(plant, site):
    ensure(site.goal == site.path[-1] and len(site.keys) + 1 == len(site.path), "bad route")
    current = site.path[0]
    span = {current}
    for k, y in zip(site.keys, site.path[1:], strict=True):
        ensure(site.goal not in span, "selected a nonminimal route")
        span |= {plant.transition(x, key) for x in span for key in range(4)}
        current = plant.transition(current, k)
        ensure(current == y, "route mismatched simulator")


def replay(seed, policy, rows, folder=None):
    camp = Camp(seed)
    tick = 0
    outcomes = Counter(
        requests=0,
        arrived=0,
        study=0,
        mismatch=0,
        rest=0,
        orientation=0,
        movement=0,
        answers=0,
        errors=0,
        silent=0,
        full=0,
        ties=0,
        empty=0,
        changes=0,
        recall=0,
        net=0,
        examined=0,
        dense=0,
    )
    phases = {}
    worlds = {}
    ensure(160 <= len(rows) <= 640, "unexpected request count")
    for event, ground, end, raw in rows:
        ensure(
            type(ground) is int and 0 <= ground <= 1800 and type(end) is int and tick < end,
            "bad orientation ticks",
        )
        outcomes["requests"] += 1
        outcomes["orientation"] += ground
        if event != "fed":
            ensure(raw is None and event in ("study", "rest", "mismatch"), "invalid unpaid request")
            outcomes[event] += 1
            if event == "rest":
                ensure(ground == 0 and end == tick + 1, "invalid rest")
                camp = camp.rest()
            elif event == "study":
                ensure(ground > 0 and end == tick + ground, "invalid map study")
            else:
                ensure(1 <= end - tick - ground <= 8, "invalid stopped path")
            tick = end
            continue
        i = camp.turn
        ensure(camp.level >= RESERVE, "moved without reserve")
        e = Visit.read(raw)
        ensure(
            end == e.tick == tick + ground + len(e.selected.keys) and e.turn == i + 1, "bad commit tick"
        )
        tick = end
        loc = room(i)
        if loc not in worlds:
            worlds[loc] = Plant(loc, seed)
        for goal in e.destinations:
            check_route(worlds[loc], goal)
        candidates = sample(seed, i, loc)
        hidden = sample(seed, i, loc, held=True)[0]
        answer = base.forecast(camp.preference, policy, hidden)
        rng = np.random.default_rng([10873, seed, i])
        choice = choose(
            camp.preference,
            candidates,
            tuple(len(s.keys) for s in e.destinations),
            camp.level,
            policy=policy,
            random=(int(rng.integers(0, 4)), int(rng.integers(1, 3))),
        )
        ensure(choice == e.choice and candidates[choice.option] == e.pair, "stale or forged decision")
        kind = condition(seed, i)
        target = base.solution(kind, hidden)
        gain = reward(kind, e.pair, e.choice.side)
        camp = camp.finish(choice, e.pair, e.destinations, tick, gain, policy)
        ensure(camp.visits[-1] == e, "inconsistent visit")
        changes = Counter(
            arrived=1,
            movement=len(e.selected.keys),
            answers=int(answer == target),
            errors=int(answer != 3 and answer != target),
            silent=int(answer == 3),
            full=int(gain == 10),
            ties=int(gain == 4),
            empty=int(gain == 0),
            changes=int(e.switched),
            recall=int(e.known > 0),
            net=gain - 3 - len(e.selected.keys),
            examined=e.choice.examined,
            dense=e.choice.dense,
        )
        outcomes.update(changes)
        for phase in base.phases(seed, i):
            phases.setdefault(phase, Counter()).update(changes)
        if folder and camp.turn in BOUNDARIES:
            snapshot = Record.decode((folder / f"{camp.turn}.bin").read_bytes())
            mind = Mind.recover(SimpleNamespace(current=snapshot))
            ensure(
                mind.camp == camp and mind.clock == tick and mind.live is None and not mind.trial_budget,
                "memory not recoverable",
            )
    ensure(
        camp.turn == 160
        and outcomes["full"] == camp.hits
        and camp.rests == outcomes["rest"]
        and outcomes["answers"] + outcomes["errors"] + outcomes["silent"] == 160,
        "incomplete actual journey",
    )
    ensure(Camp.read(json.loads(encode(camp.pack())), tick) == camp, "memory serialisation")
    return dict(
        totals=dict(outcomes), phases=phases, final=hashlib.sha256(encode(camp.pack())).hexdigest()
    )


def header():
    return dict(
        schema="tfcd.habitat.routes.v1",
        protocol=digest(base.PROTOCOL),
        boundaries=list(BOUNDARIES),
        methods=list(METHODS),
        seeds=list(base.SEEDS),
        physical_authority=False,
    )


def check(report, folder=None):
    ensure(report["header"] == header(), "different campaign")
    results = {}
    for seed in base.SEEDS:
        for method in METHODS:
            name = f"{seed}-{method}"
            rec = report["people"][name]
            d = folder / name if folder else None
            ensure(1 <= rec["size"] <= 2000000, "bad history size")
            log = json.loads(unpack(rec["visits"], rec["size"]))
            if d:
                hashes, actual = evidence(d)
                ensure(rec["files"] == hashes and actual == log, "archive mismatch")
            expected = replay(seed, method, log, d)
            ensure(expected == rec["result"], "different simulated decisions")
            results.setdefault(method, Counter()).update(expected["totals"])
    ensure(results == report["totals"] and len(report["people"]) == 40, "incorrect totals")


def run(out):
    out.mkdir(exist_ok=False)
    people = {}
    totals = {}
    for seed in base.SEEDS:
        for method in METHODS:
            folder = out / f"{seed}-{method}"
            folder.mkdir()
            for k in BOUNDARIES:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--segment",
                        str(folder),
                        "--seed",
                        str(seed),
                        "--policy",
                        method,
                        "--until",
                        str(k),
                    ],
                    check=True,
                )
            files, rows = evidence(folder)
            documents = encode(rows)
            stats = replay(seed, method, rows, folder)
            totals.setdefault(method, Counter()).update(stats["totals"])
            people[folder.name] = dict(
                files=files, visits=pack(documents), size=len(documents), result=stats
            )
            print(folder.name, stats["totals"]["full"], stats["totals"]["answers"], len(rows), flush=True)
    result = dict(header=header(), people=people, totals=totals)
    with (out / "routes.json").open("xb") as f:
        f.write(encode(result) + b"\n")
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--archive", type=Path)
    modes.add_argument("--segment", type=Path)
    p.add_argument("--seed", type=int, choices=base.SEEDS)
    p.add_argument("--policy", choices=METHODS)
    p.add_argument("--until", type=int, choices=BOUNDARIES)
    args = p.parse_args()
    if args.segment:
        child(args.segment, args.seed, args.policy, args.until)
    else:
        run(args.archive)
