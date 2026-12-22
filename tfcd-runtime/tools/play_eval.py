"""Measure what changed as a controller discovered opaque controls and tested learned orders."""

import argparse
import hashlib
import json
import lzma
import random
from collections import Counter
from itertools import product
from pathlib import Path

import analogy_eval
import motif_reference
import motifs_eval
import play_oracle as ref

from tfcd.artifacts import digest, write
from tfcd.motifs import Motifs
from tfcd.patterns import SHAPES
from tfcd.play import Attempt, Goal, Map
from tfcd.play_space import INSTRUMENTS, Device
from tfcd.trace import ensure

SEED = 871123
SIZE = 64
CHECKS = (16, 32, 48, 64, 80)
ROOT = analogy_eval.ROOT


def sources():
    return motifs_eval.sources() | {
        k: digest(ROOT / k)
        for k in (
            "src/tfcd/play.py",
            "src/tfcd/play_space.py",
            "tools/play_oracle.py",
            "tools/play_eval.py",
            "research/PLAY_PROTOCOL.md",
        )
    }


def orders(experiment):
    base = experiment["groups"]
    return tuple(
        sorted(
            {
                v
                for name in ("movement", "electric")
                for v in Motifs.read(base[name]["models"]["local"]).qualified()
            }
        )
    )


def ground(kind, words, oracle):
    groups = {}
    for category, rules in (
        ("all", [(s,) for s in SHAPES]),
        ("learned", [*((s,) for s in words), *product(words, repeat=2)]),
    ):
        judge = Counter(examined=0, possible=0, prepare=0, impossible=0)
        checksum = hashlib.sha256()
        for start in range(8):
            graph = Map(start, oracle.table.copy(), 32)
            for parts, avoid in product(rules, (None,) if category == "all" else (None, *range(8))):
                intent = Goal(parts, avoid)
                expected = oracle.lookup(start, intent)
                proposed = graph.route(intent)
                ensure(proposed == expected, "different reachability, route or starting position")
                judge["examined"] += 1
                judge["possible" if proposed else "impossible"] += 1
                if proposed:
                    judge["prepare"] += int(len(proposed.keys) > intent.cost)
                checksum.update(analogy_eval.compact([start, parts, avoid, proposed]))
        groups[category] = dict(judge, sha256=checksum.hexdigest())
    return dict(kind=kind, strings=oracle.strings, **groups)


def student(world, graph, seed=None):
    h = random.Random(seed) if seed is not None else None
    hidden = ref.edges(world)
    log = []
    first = None
    counts = []
    known = set()
    # After a detected change a single fresh cell may be available already.
    for i, x in enumerate(graph.cells):
        if x is not None:
            ensure(hidden[i] == x, "wrong initial evidence")
            known.add(i)
    initial = graph.here
    for j in range(1, CHECKS[-1] + 1):
        if graph.known < 32:
            before = graph.here
            if h:
                step = graph.act(h.randrange(4), world.press)
            else:
                observed = graph.seek(world.press, 1)
                ensure(len(observed) == 1, "unknown action unreachable")
                step = observed[0]
            slot = 4 * before + step.key
            ensure(
                (step.expected is not None) == (slot in known)
                and not step.miss
                and step.seen == hidden[slot] == world.sense(),
                "wrong transition",
            )
            known.add(slot)
            ensure(len(known) == graph.known, "duplicate action learned twice")
            log.append(step)
            if graph.known == 32:
                first = j
        if j in CHECKS:
            counts.append(graph.known)
    ensure(
        graph.here == world.sense() and Map.read(graph.pack()).pack() == graph.pack(),
        "failed graph restart",
    )
    return dict(start=initial, log=log, known=counts, complete=first)


def tasks(words):
    return [
        *(Goal((w,)) for w in words),
        *(Goal((w, words[(i + 1) % len(words)])) for i, w in enumerate(words)),
    ]


def verify_trial(trip, table, possible, switched):
    result = Attempt.read(trip.pack())
    ensure(
        result == trip and result.seen == ref.follow(table, trip.start, [x.key for x in trip.steps]),
        "different button history",
    )
    ensure(not any(s.miss for s in trip.steps[:-1]), "continued after surprise")
    if trip.decision == "done":
        ensure(possible, "impossible route executed")
        cursor = trip.begin
        for name in trip.goal.words:
            ensure(
                motif_reference.shape(trip.seen[cursor : cursor + len(name)]) == name,
                "wrong order in world",
            )
            cursor += len(name) - 1
        ensure(cursor == len(trip.steps), "extra actions")
    if not switched:
        ensure(
            trip.decision != "changed" and (trip.decision != "impossible" or not possible),
            "wrong stable rejection",
        )


def execute(world, graph, options, can, *, changed=False):
    edges = ref.edges(world)
    logs = []
    for goal in options:
        before = graph.pressed
        ensure(graph.here == world.sense(), "unknown starting state")
        attempt = graph.attempt(goal, world.press)
        verify_trial(attempt, edges, can[goal], changed)
        logs.append(attempt)
        ensure(
            graph.pressed == before + len(attempt.steps) and graph.here == world.sense(),
            "unrecorded press",
        )
        if attempt.decision == "changed":
            ensure(graph.known == 1 and graph.revisions == 1, "old evidence survived")
            break
    return logs


def training(row, records):
    for stamp, cells in zip(CHECKS, records["known"], strict=True):
        row[f"at{stamp}"] += cells
        row[f"done{stamp}"] += int(cells == 32)
    row["finished"] += int(records["complete"] is not None)
    row["sum_finish"] += records["complete"] or 0
    row["cost"] += len(records["log"])


def outcomes(counter, entries, can):
    for t in entries:
        counter["tested"] += 1
        counter["possible"] += int(can[t.goal])
        counter[t.decision] += 1
        counter["presses"] += len(t.steps)
        if t.decision == "done":
            counter["preparation"] += t.begin - t.planned
            counter["shown"] += t.goal.cost
        if t.decision == "changed":
            counter["up_to_surprise"] += len(t.steps)
            counter["first_step"] += int(len(t.steps) == 1)
        counter["probes"] += sum(s.expected is None for s in t.steps)


def trial(kind, base, can, sequence, emit):
    stats = {k: Counter() for k in ("active", "random", "before", "switch", "again", "after")}
    for i in range(SIZE):
        seed = base + i
        live = Device.create(kind, seed)
        comparison = Device.read(live.pack())
        graph = Map(live.sense())
        random_policy = Map(comparison.sense())
        focused = student(live, graph)
        baseline = student(comparison, random_policy, seed + 1_000_000)
        training(stats["active"], focused)
        training(stats["random"], baseline)
        before = execute(live, graph, sequence, can)
        outcomes(stats["before"], before, can)
        live.switch()
        change = execute(live, graph, sequence, can, changed=True)
        outcomes(stats["switch"], change, can)
        if graph.revisions:
            revised = student(live, graph)
            training(stats["again"], revised)
            after = execute(live, graph, sequence, can)
            outcomes(stats["after"], after, can)
        else:
            revised = None
            after = []
        ensure(Map.read(graph.pack()).here == Device.read(live.pack()).sense(), "could not restore")
        emit(
            [
                kind,
                seed,
                focused,
                baseline,
                [v.pack() for v in before],
                [v.pack() for v in change],
                revised,
                [v.pack() for v in after],
                live.pack(),
                graph.pack(),
            ]
        )
    return stats


def evaluate(words, *, out=None, read=None):
    signature = hashlib.sha256()

    def emit(row):
        line = analogy_eval.compact(row)
        signature.update(line)
        if out is not None:
            out.write(line)
        if read is not None:
            ensure(next(read, None) == line, "different intervention")

    table = {}
    sequence = tasks(words)
    for j, kind in enumerate(INSTRUMENTS):
        oracle = ref.Enumeration(kind)
        tested = ground(kind, words, oracle)
        can = {q: oracle.lookup(0, q) is not None for q in sequence}
        stats = trial(kind, SEED + 10000 * j, can, sequence, emit)
        table[kind] = dict(checked=tested, possible=sum(can.values()), results=stats)
    if read is not None:
        ensure(next(read, None) is None, "extra world")
    return dict(sha256=signature.hexdigest(), environments=table)


def audit(doc, previous, folder=None, *, replay=False):
    words = orders(previous)
    result = doc["result"]
    ensure(
        doc["schema"] == "tfcd.play.eval.v1"
        and doc["sources"] == sources()
        and doc["seed"] == SEED
        and doc["trials"] == SIZE
        and doc["input"] == previous["raw"]
        and doc["orders"] == list(words)
        and set(result["environments"]) == set(INSTRUMENTS),
        "different environments",
    )
    for key, d in result["environments"].items():
        s = d["checked"]
        ensure(s["kind"] == key and s["strings"] == 8 * sum(4**k for k in range(2, 7)), "wrong oracle")
        for group, count in (
            ("all", 8 * len(SHAPES)),
            ("learned", 8 * 9 * (len(words) + len(words) ** 2)),
        ):
            x = s[group]
            ensure(
                x["examined"] == count == x["possible"] + x["impossible"]
                and 0 <= x["prepare"] <= x["possible"] <= count,
                "incomplete proof",
            )
        a = d["results"]
        changes = a["switch"].get("changed", 0)
        ensure(0 <= changes <= SIZE and 0 <= d["possible"] <= len(words) * 2, "switches")
        for label, qty in (("active", SIZE), ("random", SIZE), ("again", changes)):
            row = Counter(a[label])
            ensure(
                all(
                    0 <= row["at" + str(t)] <= qty * 32 and 0 <= row["done" + str(t)] <= qty
                    for t in CHECKS
                )
                and row["finished"] == row["done80"]
                and row["cost"] == row["sum_finish"] + (qty - row["finished"]) * 80,
                "wrong learning effort",
            )
        for label, qty in (("before", SIZE), ("switch", SIZE), ("after", changes)):
            row = Counter(a[label])
            expected = 2 * len(words) * qty
            if label != "switch":
                ensure(
                    row["tested"] == expected
                    and row["possible"] == d["possible"] * qty
                    and not row["changed"],
                    "wrong test total",
                )
            ensure(
                0 <= row["tested"] <= expected
                and row["tested"]
                == sum(row[k] for k in ("done", "changed", "budget", "impossible", "unknown"))
                and row["done"] <= row["possible"]
                and row["shown"] + row["preparation"] + row["up_to_surprise"]
                <= row["presses"]
                <= row["tested"] * 24,
                "wrong action costs",
            )
    if folder:
        file = folder / "attempts.xz"
        ensure(
            json.loads((folder / "report.json").read_bytes()) == doc and digest(file) == doc["raw"],
            "changed exploration file",
        )
        if replay:
            with lzma.open(file) as f:
                ensure(evaluate(words, read=f) == result, "different planning results")


def run(origin, out):
    previous = json.loads((origin / "report.json").read_bytes())
    ensure(digest(origin / "motifs.xz") == previous["raw"], "missing discovery log")
    before = sources()
    words = orders(previous)
    out.mkdir(mode=0o700)
    with lzma.open(out / "attempts.xz", "xb", preset=1) as f:
        result = evaluate(words, out=f)
    doc = dict(
        schema="tfcd.play.eval.v1",
        sources=before,
        input=previous["raw"],
        seed=SEED,
        trials=SIZE,
        orders=list(words),
        result=result,
        raw=digest(out / "attempts.xz"),
    )
    write(out / "report.json", doc)
    audit(doc, previous, out)
    print(words)
    for k, d in result["environments"].items():
        print(k, d["checked"]["all"]["possible"], d["checked"]["learned"]["possible"], d["possible"])
        for group, a in d["results"].items():
            print(group, dict(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.input, args.output)
