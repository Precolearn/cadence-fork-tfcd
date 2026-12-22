"""Chronological, label-budgeted evaluation on separate, held-out people."""

import argparse
import json
import shutil
import statistics
import struct
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import natural_source as ns
import numpy as np

from tfcd.artifacts import digest
from tfcd.journal import Record, initialize, journal
from tfcd.live import Live
from tfcd.pulse import Memory
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/NATURAL_PROTOCOL.md"
MODES = ("cold_active", "cold_uniform", "transfer_frozen", "transfer_active", "transfer_uniform")
FMT = struct.Struct("<BBBHB")
SEED = 79300


def donors(people, p):
    return [[r["person"], end, k] for r in people if r["person"] != p for end, k in r["donors"]]


def teach_start(store, clips, records):
    initialize(store)
    with journal(store) as tape:
        base = Memory()
        for source, i, k in clips:
            base.teach(ns.NAMES[k], records[source - 1].example(i))
            tape.publish(base.book.lessons, base.pack())
        return tape.current.digest


def run(rec, store, mode, *, updates=None, incremental=False):
    info = rec.info
    p = info["person"]
    sentences = bytearray()
    questions = []
    online = not mode.endswith("frozen")
    seconds, fives = ns.valid_seconds(rec.mask)
    group_index = 0
    with journal(store) as tape:
        start = tape.current.digest
        reader = Live(
            tape,
            learn=online,
            uniform=SEED + p if mode.endswith("uniform") else None,
            incremental=incremental or updates is not None,
        )

        def record_build():
            s = reader.search
            if updates is not None and s is not None:
                s.crosscheck()
                updates.append([s.size, s.setup_pairs, s.full_pairs, s.dirty, s.native_bytes])

        record_build()
        for index in np.flatnonzero(rec.mask == ns.ALL).tolist():
            msg = reader.accept(rec.frame(index))
            if not msg or msg["event"] == "gap":
                continue
            ensure(
                not msg["physical_authority"]
                and msg["sha256"] == tape.current.digest
                and msg["event"] == "observation",
                "unauthorized observation",
            )
            ensure(
                msg["clip"] == group_index + 1
                and seconds[group_index] == index
                and msg["at_ns"] == ns.stamp(info["first"], index),
                "wrong timestamp",
            )
            group_index += 1
            # Commit the decision before asking the evaluator for any label.
            sentences.extend(
                FMT.pack(
                    ns.CODES[msg["observed"]] + 1,
                    msg["strength"],
                    ns.CODES[msg["stable"]] + 1,
                    msg["examined"],
                    int(msg["early"]),
                )
            )
            q = msg.get("question")
            if q is None:
                continue
            end = ((q["end_ns"] // ns.TICK) - info["first"] + 1) // ns.GROUP - 1
            ensure(
                online and end in fives and end <= index and q["end_ns"] == ns.stamp(info["first"], end),
                "question outside recording",
            )
            k = ns.lesson(rec.y, end)
            result = reader.accept(dict(answer=q["token"], word=ns.NAMES[k]))
            record_build()
            ensure(
                result["event"] == "taught"
                and result["end_ns"] == q["end_ns"]
                and result["sha256"] == tape.current.digest
                and not result["physical_authority"],
                "answer changed",
            )
            questions.append([index, end, k, result["sha256"]])
        final = tape.current.digest
    with journal(store) as tape:
        memory = Memory.load(tape)
        ensure(tape.current.digest == final, "lost memory")
        return dict(
            person=p,
            initial=start,
            final=final,
            windows=ns.pack(sentences),
            questions=questions,
            groups=[
                [ns.CODES[w], count] for w, count in zip(memory.book.names, memory.lengths(), strict=True)
            ],
            bytes=len(tape.current.data),
        )


def rows(encoded, n):
    data = ns.unpack(encoded, n * FMT.size)
    for word, power, stable, checked, early in FMT.iter_unpack(data):
        yield word - 1, power, stable - 1, checked, early


def digits(x):
    return type(x) is str and len(x) == 64 and len(bytes.fromhex(x)) == 32


def delay(waits):
    return dict(
        median_ms=statistics.median(waits) if waits else None,
        p95_ms=sorted(waits)[(95 * len(waits) - 1) // 100] if waits else None,
    )


def setup(counter):
    lengths = [min(n, 8) * 5 for n in counter.values()]
    return (sum(lengths) ** 2 - sum(n * n for n in lengths)) // 2


def score(row, info, mode, clips):
    p = info["person"]
    y, mask = ns.recover(info)
    seconds, fives = ns.valid_seconds(mask)
    online = not mode.endswith("frozen")
    selected = row["questions"]
    ensure(p == row["person"] and digits(row["initial"]) and digits(row["final"]), "bad memory address")
    ensure(len(selected) == (len(fives) // 10 if online else 0), "extra or missing teaching")
    ensure(all(q != p for q, _, _ in clips), "self-teaching leak")
    current = Counter(k for _, _, k in clips)
    rng = np.random.default_rng(SEED + p)
    actions = list(ns.intervals(y))
    costs = Counter(
        {
            k: 0
            for k in (
                "ticks",
                "joint",
                "seconds",
                "known",
                "right",
                "wrong",
                "deferred",
                "negative",
                "other",
                "false_other",
                "other_right",
                "other_silent",
                "hits",
                "events",
                "duplicates",
                "wrong_activity",
                "wrong_transition",
                "observed_events",
                "questions",
                "demonstrations",
                "comparisons",
                "full",
                "early",
                "setup",
                "retained",
                "bytes",
                "wrong_wake",
                "missed",
            )
        }
    )
    costs.update(
        ticks=len(y),
        joint=info["joint"],
        events=sum(k > 0 for _, _, k in actions),
        setup=setup(current),
        demonstrations=len(clips),
        questions=len(selected),
        bytes=row["bytes"],
    )
    pointer = 0
    trials = 0
    index = 0
    previous = older = latched = -1
    strength = 0
    pool = []
    hit = set()
    eligible = set()
    waits = []
    confusion = Counter()
    receipt = row["initial"]
    supplied = rows(row["windows"], len(seconds))
    for end, (word, power, stable, checked, early) in zip(seconds, supplied, strict=True):
        if end != index + 25:
            previous = older = latched = -1
            strength = 0
        index = end
        ensure(
            (word == -1 and power == 0) or (word in current and power in (1, 2)), "vote before learning"
        )
        count = sum(min(n, 8) * 5 for n in current.values())
        ensure(
            (checked == count and not early)
            or (early == 1 and 0 < checked <= count and power == 2 and previous == word),
            "invalid search work",
        )
        costs["comparisons"] += checked
        costs["full"] += count
        costs["early"] += early
        expected = (
            word
            if word >= 0 and previous == word and word != latched and (strength == 2 or word == older)
            else -1
        )
        ensure(stable == expected, "invalid wake")
        if stable >= 0:
            latched = stable
        previous, older, strength = word, previous, power
        stop = (end + 1) * ns.GROUP
        while actions[pointer][1] < stop:
            pointer += 1
        i, j, truth = actions[pointer]
        ensure(i < stop <= j and truth >= 0, "outside time labels")
        costs["seconds"] += 1
        confusion[truth, word] += 1
        if truth > 0:
            eligible.add(pointer)
            costs["known"] += 1
            kind = (
                "right"
                if truth == word
                else "deferred"
                if word < 0
                else "negative"
                if word == 0
                else "wrong"
            )
            costs[kind] += 1
        else:
            costs["other"] += 1
            costs["false_other" if word > 0 else "other_right" if word == 0 else "other_silent"] += 1
        if stable > 0:
            if stable != truth:
                costs["wrong_transition" if truth == 0 else "wrong_activity"] += 1
            elif pointer in hit:
                costs["duplicates"] += 1
            else:
                hit.add(pointer)
                waits.append((stop - i) * 10)
        if end in fives and online:
            pool.append(end)
            if len(pool) == 10:
                tick, chosen, k, stamp = selected[trials]
                ensure(
                    tick == end
                    and chosen in pool
                    and k == ns.lesson(y, chosen)
                    and digits(stamp)
                    and stamp != receipt,
                    "different teacher",
                )
                if mode.endswith("uniform"):
                    ensure(chosen == pool[int(rng.integers(10))], "random schedule")
                receipt = stamp
                current[k] += 1
                costs["setup"] += setup(current)
                trials += 1
                previous = older = -1
                strength = 0
                pool.clear()
    ensure(row["final"] == receipt and trials == len(selected), "bad revision")
    ensure(
        row["groups"] == [[k, min(n, 8) * 5] for k, n in current.items()] and 0 <= row["bytes"] <= 262052,
        "unexpected memory",
    )
    costs.update(
        retained=sum(n for _, n in row["groups"]),
        hits=len(hit),
        missed=costs["events"] - len(hit),
        observed_events=len(eligible),
        wrong_wake=costs["wrong_activity"] + costs["wrong_transition"],
    )
    return costs, waits, confusion


def archived(folder):
    """Decode the immutable copy. Opening a live writer would also require POSIX permissions."""
    record = Record.decode((folder / "state").read_bytes())
    return record, Memory.load(SimpleNamespace(current=record))


def summary(rows, source, mode, archive=None):
    totals = Counter()
    times = []
    confusion = Counter()
    individuals = []
    for row, info in zip(rows, source["people"], strict=True):
        p = info["person"]
        other = donors(source["people"], p) if mode.startswith("transfer") else []
        result, waits, cells = score(row, info, mode, other)
        if archive is not None:
            record, state = archived(archive / str(p) / mode)
            ensure(
                record.digest == row["final"]
                and len(record.data) == row["bytes"]
                and state.book.lessons == len(row["questions"]) + len(other)
                and row["groups"]
                == [
                    [ns.CODES[w], count]
                    for w, count in zip(state.book.names, state.lengths(), strict=True)
                ],
                "memory changed",
            )
        totals.update(result)
        confusion.update(cells)
        times.extend(waits)
        individuals.append(dict(person=p, **result, **delay(waits)))
    return dict(
        people=individuals,
        totals=dict(totals, **delay(times)),
        errors=[[a, b, n] for (a, b), n in sorted(confusion.items()) if a != b],
    )


def audit(doc, source, archive=None):
    ns.audit(source)
    ensure(
        doc["schema"] == "tfcd.natural.v1"
        and doc["dataset"] == ns.SHA
        and doc["protocol"] == digest(PROTOCOL)
        and not doc["real_time"]
        and not doc["physical_authority"]
        and set(doc["modes"]) == set(MODES),
        "natural task changed",
    )
    for mode, x in doc["modes"].items():
        ensure(x["summary"] == summary(x["rows"], source, mode, archive), "incorrect time-line scores")
    for i in range(9):
        r = {k: x["rows"][i] for k, x in doc["modes"].items()}
        for prefix in ("cold", "transfer"):
            members = [a for k, a in r.items() if k.startswith(prefix)]
            ensure(len({x["initial"] for x in members}) == 1, "inconsistent initial memories")
            if archive is not None:
                examples = donors(source["people"], i + 1) if prefix == "transfer" else []
                base, memory = archived(archive / str(i + 1) / prefix)
                ensure(
                    base.digest == members[0]["initial"]
                    and base.tick == len(examples) == memory.book.lessons,
                    "changed starting memory",
                )
        a, b = r["cold_uniform"], r["transfer_uniform"]
        ensure(
            [q[:3] for q in a["questions"]] == [q[:3] for q in b["questions"]], "changed question groups"
        )


def trial(records, source, root, *, updates=None):
    doc = dict(
        schema="tfcd.natural.v1",
        dataset=ns.SHA,
        protocol=digest(PROTOCOL),
        real_time=False,
        physical_authority=False,
        modes={k: dict(rows=[]) for k in MODES},
    )
    root.mkdir(mode=0o700)
    for rec in records:
        p = rec.info["person"]
        directory = root / str(p)
        directory.mkdir(mode=0o700)
        for preload in (False, True):
            name = "transfer" if preload else "cold"
            initial = directory / name
            clips = donors(source["people"], p) if preload else []
            revision = teach_start(initial, clips, records)
            for mode in MODES:
                if not mode.startswith(name):
                    continue
                store = shutil.copytree(initial, directory / mode)
                builds = None if updates is None else []
                result = run(rec, store, mode, updates=builds)
                if updates is not None:
                    updates[mode].append(builds)
                ensure(result["initial"] == revision, "session started from wrong memory")
                doc["modes"][mode]["rows"].append(result)
        print("completed", p, flush=True)
    for mode, data in doc["modes"].items():
        data["summary"] = summary(data["rows"], source, mode)
        v = data["summary"]["totals"]
        print(
            mode,
            *[
                v[k]
                for k in (
                    "right",
                    "wrong",
                    "deferred",
                    "negative",
                    "false_other",
                    "hits",
                    "missed",
                    "wrong_wake",
                    "duplicates",
                    "median_ms",
                    "questions",
                    "demonstrations",
                )
            ],
            flush=True,
        )
    audit(doc, source, root)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--quality", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ensure(digest(args.data) == ns.SHA, "different PAMAP2 archive")
    source = json.loads(args.quality.read_bytes())
    ns.audit(source)
    data = list(ns.read(args.data))
    ensure(ns.describe(data) == source, "quality report and signals differ")
    doc = trial(data, source, args.output)
    with (args.output / "natural.json").open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
