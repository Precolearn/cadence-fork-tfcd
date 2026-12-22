"""Record, score and independently replay variable-width active observation streams."""

import argparse
import hashlib
import json
import lzma
import struct
from collections import Counter
from pathlib import Path
from random import Random

import joint_reference as ref
import listen_source as data
import numpy as np
import selective_eval as old

from tfcd.artifacts import digest, write
from tfcd.experience import tape
from tfcd.intervals import GAP, INVALID
from tfcd.joint import METHODS, Joint, Schedule
from tfcd.joint_stream import reading
from tfcd.trace import ensure

SCHEMA = "tfcd.joint.v1.study"
NAMES = (
    "truth",
    "requested",
    "measured",
    "direct",
    "chosen",
    "changed",
    "worlds",
    "implied",
    "promoted",
    "lost",
    "table0",
    "table1",
    "table2",
    "risk0",
    "risk1",
    "risk2",
    "score0",
    "score1",
    "score2",
)
ROW = struct.Struct("<13B6H")
TYPES = np.dtype([(k, "u1" if i < 13 else "<u2") for i, k in enumerate(NAMES)])
BITS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
LENGTHS = (757, 1103, 779, 817)
PHASES = ("initial", "reverse", "return", "noise")
SOURCES = ("circuit", "motion", "electric")


def fingerprint(data_bytes):
    return hashlib.sha256(data_bytes).hexdigest()


def seal():
    return {
        p: digest(data.ROOT / p)
        for p in (
            "research/JOINT_PROTOCOL.md",
            "tools/joint_eval.py",
            "tools/joint_reference.py",
            "tools/listen_source.py",
            "tools/selective_eval.py",
            "src/tfcd/joint.py",
            "src/tfcd/joint_rules.py",
            "src/tfcd/joint_stream.py",
            "src/tfcd/selective.py",
            "src/tfcd/rhythm.py",
            "src/tfcd/experience.py",
            "src/tfcd/intervals.py",
            "src/tfcd/data/electric.bin",
        )
    }


def synthetic(i, u):
    rng = Random(813047 + 10007 * i + 73 * u)
    stream = bytearray()
    other = [x for x in range(3) if x != i]
    for phase, n in enumerate(LENGTHS):
        for _ in range(n):
            a = rng.randrange(8)
            z = a >> 2 if phase == 3 else (((u >> (a % 4)) & 1) ^ int(phase == 1))
            y = (a & 1) << other[0] | (a >> 1 & 1) << other[1] | z << i
            stream.append(y)
    stream[0] |= GAP
    return bytes(stream)


def prepare(stream, invalid):
    packed = bytearray()
    indices = []
    fresh = True
    for j, x in enumerate(stream):
        if x == invalid or x == invalid + GAP:
            fresh = True
            continue
        ensure(x in range(8) or x in range(16, 24), "bad input mask")
        packed.append(x | GAP if fresh else x)
        indices.append(j)
        fresh = False
    return bytes(packed), indices


def inputs(folder):
    circuits = {f"{i}-{u:02}": (synthetic(i, u), None) for i in range(3) for u in range(16)}
    people = old.signals(folder)
    motion = {k: prepare(people[k], data.UNSEEN) for k in data.ORDER}
    original = tape("electric")
    electric = {"meter": (prepare(original, INVALID)[0], None)}
    ensure(len(original) == 2075259 and len(electric["meter"][0]) == 2049280, "changed energy data")
    ensure(sum(len(r) for r, _ in motion.values()) == 45464, "changed movement data")
    return {"circuit": circuits, "motion": motion, "electric": electric}


def account(arr, signal):
    y = arr["truth"]
    m = arr["requested"]
    changed = arr["changed"]
    chosen = arr["chosen"]
    before = arr["direct"] ^ y
    after = chosen ^ y
    seen = BITS[m]

    def bits(row):
        return int(BITS[row].sum(dtype=np.int64))

    def count(test):
        return int(np.count_nonzero(test))

    actual = np.zeros(len(y), dtype=bool)
    actual[1:] = (y[1:] != y[:-1]) & (signal[1:] < GAP)
    proven = (changed > 0) & (changed < 8)
    ensure(not np.any(proven & ~actual), "invented change")
    return dict(
        n=len(y),
        segments=count(signal >= GAP),
        singles=count(seen == 1),
        pairs=count(seen == 2),
        triples=count(seen == 3),
        s0=count(m & 1),
        s1=count(m & 2),
        s2=count(m & 4),
        missed_bits=bits(7 ^ m),
        direct=bits(before),
        errors=bits(after),
        fp=bits(after & chosen),
        fn=bits(after & y),
        whole=count(after),
        rescued=bits(before & ~after),
        damaged=bits(after & ~before),
        forced=bits(arr["implied"]),
        wrong_forced=bits(arr["implied"] & after),
        promoted=bits(arr["promoted"]),
        retired=bits(arr["lost"]),
        changes=count(actual),
        proven=count(proven),
        unproven=count(actual & ~proven),
        connections=count((arr["table0"] < 16) | (arr["table1"] < 16) | (arr["table2"] < 16)),
    )


def phases(arr, key):
    target, func = map(int, key.split("-"))
    code = arr[f"table{target}"]
    start = 0
    summary = {}
    for j, n in enumerate(LENGTHS):
        sl = slice(start, start + n)
        a = arr[sl]
        err = a["truth"] ^ a["chosen"]
        bits = 7 ^ a["requested"]
        result = dict(
            n=n,
            missed_bits=int(BITS[bits].sum()),
            errors=int(BITS[err].sum()),
            target_hidden=int(np.count_nonzero(bits & (1 << target))),
            target_errors=int(np.count_nonzero(err & (1 << target))),
            direct=int(BITS[a["direct"] ^ a["truth"]].sum()),
        )
        if j < 3:
            expected = (15 ^ func) if j == 1 else func
            matches = np.flatnonzero(code[sl] == expected)
            result.update(
                correct_after=int(matches[0]) + 1 if len(matches) else None, correct_steps=len(matches)
            )
            if j:
                old = expected ^ 15
                carried = bool(code[start - 1] == old)
                gone = np.flatnonzero(code[sl] != old)
                result.update(
                    stale_at_start=carried,
                    retired_after=int(gone[0]) + 1 if carried and len(gone) else None,
                )
        summary[PHASES[j]] = result
        start += n
    return summary


def summarize(block, seq, key, kind, state):
    array = np.frombuffer(block, dtype=TYPES)
    signal = np.frombuffer(seq, dtype=np.uint8)
    ensure(
        len(array) == len(seq) and np.array_equal(array["truth"], signal & 7), "different complete data"
    )
    m = array["requested"]
    observed = array["truth"] & m
    ensure(
        np.all((m >= 1) & (m <= 7))
        and np.array_equal(observed, array["measured"])
        and np.array_equal(observed, array["chosen"] & m)
        and np.array_equal(observed, array["direct"] & m),
        "altered visible data",
    )
    encoded = old.canonical(state)
    return dict(
        stats=account(array, signal),
        state=fingerprint(encoded),
        size=len(encoded),
        source=fingerprint(seq),
        trace=fingerprint(block),
        phases=phases(array, key) if kind == "circuit" else None,
    )


def encode_run(g, seq, reverse, indices, comparison):
    rows = bytearray()
    for j, entry in enumerate(seq):
        plan = g.request()
        gap = entry >= GAP
        value = entry & 7
        supplied = value ^ (7 ^ plan.mask) if reverse else value
        row = reading(plan.mask, supplied)
        if comparison is not None:
            site = (7 ^ plan.mask).bit_length() - 1
            a = g.associations
            prev = old.Attention().recent[site] if gap else a.recent[site]
            prior = a.prior(site, prev)
        got = g.receive(row, gap=gap)
        ensure(plan == got.plan, "request race")
        if comparison is not None:
            comparison.update(
                old.ROW.pack(
                    indices[j],
                    value,
                    site,
                    got.measured,
                    prev.bit,
                    got.proposed,
                    255 if gap else got.changed,
                    prior,
                    got.scores[site],
                    *plan.risks,
                )
            )
        info = got.reasoning
        codes = [r.code if r.code is not None else 16 for r in g.rules.tables]
        rows.extend(
            ROW.pack(
                value,
                plan.mask,
                got.measured,
                got.direct,
                got.proposed,
                8 if got.changed is None else got.changed,
                info.compatible,
                info.constrained,
                got.promoted,
                info.conflict,
                *codes,
                *plan.risks,
                *got.scores,
            )
        )
    return rows


def capture(series, kind, mode, out, reverse, earlier):
    base = f"{kind}-{mode}"
    results = {}
    snapshots = {}
    original = hashlib.sha256() if (kind, mode) == ("motion", "pairs") else None
    agent = None
    previous = None
    with lzma.open(out / (base + ".xz"), "xb", preset=1) as target:
        for key, (seq, positions) in series.items():
            if kind == "circuit" or agent is None:
                agent = Joint(Schedule(mode))
            else:
                agent = Joint.read(snapshots[previous])
            raw = encode_run(agent, seq, reverse, positions, original)
            target.write(raw)
            snapshot = agent.pack()
            ensure(Joint.read(snapshot) == agent, "restart")
            snapshots[key] = snapshot
            results[key] = summarize(raw, seq, key, kind, snapshot)
            previous = key
    if original:
        ensure(original.hexdigest() == earlier, "different pair-only learner")
    (out / (base + ".states.xz")).write_bytes(lzma.compress(old.canonical(snapshots), preset=1))
    totals = Counter()
    for entry in results.values():
        totals.update(entry["stats"])
    return dict(
        rows=results,
        total=dict(totals),
        archive=digest(out / (base + ".xz")),
        states=digest(out / (base + ".states.xz")),
        earlier=original.hexdigest() if original else None,
    )


def replay(series, kind, mode, folder, doc, independent):
    base = f"{kind}-{mode}"
    state_path = folder / (base + ".states.xz")
    path = folder / (base + ".xz")
    ensure(doc["archive"] == digest(path) and doc["states"] == digest(state_path), "changed archive")
    snapshots = json.loads(lzma.decompress(state_path.read_bytes()))
    ensure(set(snapshots) == set(series) == set(doc["rows"]), "wrong endpoint list")
    verifier = None
    with lzma.open(path, "rb") as src:
        for name, (seq, _) in series.items():
            block = src.read(len(seq) * ROW.size)
            snap = snapshots[name]
            ensure(doc["rows"][name] == summarize(block, seq, name, kind, snap), "different summary")
            if independent:
                if verifier is None or kind == "circuit":
                    verifier = ref.Ledger(mode)
                for code, row in zip(seq, ROW.iter_unpack(block), strict=True):
                    verifier.accept(row, code >= GAP)
                ensure(verifier.snapshot() == snap, "different final memory")
            ensure(Joint.read(snap).schedule.method == mode, "changed schedule")
        ensure(not src.read(1), "trailing unverified steps")


def check_summary(row, kind, mode):
    total = Counter()
    n = 0
    for item in row["rows"].values():
        s = item["stats"]
        n += s["n"]
        total.update(s)
        ensure(
            all(type(v) is int and v >= 0 for v in s.values())
            and s["n"] == s["singles"] + s["pairs"] + s["triples"]
            and s["missed_bits"]
            == 2 * s["singles"] + s["pairs"]
            == 3 * s["n"] - s["s0"] - s["s1"] - s["s2"]
            and s["whole"]
            <= s["errors"]
            == s["fp"] + s["fn"]
            == s["direct"] + s["damaged"] - s["rescued"]
            <= s["missed_bits"]
            and s["wrong_forced"] <= s["forced"] <= s["missed_bits"]
            and s["proven"] + s["unproven"] == s["changes"] <= s["n"] - s["segments"]
            and all(len(bytes.fromhex(item[f])) == 32 for f in ("trace", "source", "state"))
            and 0 < item["size"] < 4096,
            "invalid joint accounting",
        )
        if kind == "circuit":
            t = item["phases"]
            ensure(
                set(t) == set(PHASES)
                and all(t[p]["n"] == x for p, x in zip(PHASES, LENGTHS, strict=True))
                and all(
                    sum(d[k] for d in t.values()) == s[k]
                    for k in ("n", "errors", "direct", "missed_bits")
                )
                and s["n"] == sum(LENGTHS),
                "missing circuit phase",
            )
    target = {"motion": 45464, "circuit": 48 * sum(LENGTHS), "electric": 2049280}[kind]
    ensure(
        n == target
        and dict(total) == row["total"]
        and n <= total["missed_bits"] <= n + 1
        and total["singles"] - total["triples"] in (0, 1)
        and max(total[k] for k in ("s0", "s1", "s2")) - min(total[k] for k in ("s0", "s1", "s2")) <= 1,
        "incomplete totals",
    )
    if mode == "pairs":
        ensure(
            not total["promoted"]
            and not total["singles"]
            and not total["triples"]
            and total["errors"] == total["direct"] == total["whole"],
            "joint information in control",
        )
    else:
        ensure(
            n // 12 <= total["triples"] <= (n + 11) // 12 and total["retired"] <= total["promoted"],
            "invalid auditing schedule",
        )
    return {k: v["source"] for k, v in row["rows"].items()}


def audit(doc, previous, folder=None, cache=None, *, independent=False):
    ensure(
        doc["sources"] == seal()
        and doc["schema"] == SCHEMA
        and doc["columns"] == list(NAMES)
        and doc["input"] == previous["input"]
        and doc["packing"] == ROW.format
        and set(doc["study"]) == set(SOURCES),
        "different joint protocol",
    )
    if folder:
        ensure(
            cache is not None
            and digest(cache / "input.json") == doc["input"]
            and json.loads((folder / "report.json").read_bytes()) == doc,
            "input or report mismatch",
        )
        sources = inputs(cache)
    for kind in SOURCES:
        methods = doc["study"][kind]
        ensure(set(methods) == set(METHODS), "method missing")
        first = None
        for mode, result in methods.items():
            current = check_summary(result, kind, mode)
            if first is None:
                first = current
            ensure(current == first, "methods received different input")
            expected = (
                previous["methods"]["adaptive"]["trace"] if (kind, mode) == ("motion", "pairs") else None
            )
            ensure(result["earlier"] == expected, "changed reference")
            if folder:
                replay(sources[kind], kind, mode, folder, result, independent)


def study(cache, out, previous, reverse):
    out.mkdir(mode=0o700)
    sources = inputs(cache)
    report = {}
    for kind in SOURCES:
        report[kind] = {}
        for mode in METHODS[::-1] if reverse else METHODS:
            result = capture(
                sources[kind], kind, mode, out, reverse, previous["methods"]["adaptive"]["trace"]
            )
            report[kind][mode] = result
            check_summary(result, kind, mode)
            print(kind, mode, result["total"]["errors"], result["total"]["missed_bits"], flush=True)
    doc = dict(
        schema=SCHEMA,
        sources=seal(),
        columns=list(NAMES),
        packing=ROW.format,
        input=digest(cache / "input.json"),
        study=report,
    )
    audit(doc, previous)
    write(out / "report.json", doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("selective", type=Path)
    op = parser.add_mutually_exclusive_group()
    op.add_argument("--reverse", action="store_true")
    op.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    previous = json.loads(args.selective.read_bytes())
    if args.audit:
        audit(
            json.loads((args.out / "report.json").read_bytes()),
            previous,
            args.out,
            args.cache,
            independent=True,
        )
        print("all decisions, transitions, scores and endpoints replayed")
    else:
        study(args.cache, args.out, previous, args.reverse)
