"""Cross-check all fixed readouts through the C ABI and a stepwise elimination procedure."""

import argparse
import gzip
import hashlib
import io
import json
import struct
import subprocess
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from capacity_build import compile_variant
from check_uncued import MODES, examples, read_branch
from check_validity import ROOT, require, sha

PROTOCOL = "e5fd58787157bc4659fc74ad7b629cb44a98838c8369f99b4a8253f5827350f7"
PARENT = "0796a109703632689a86926624adeeb6445a7b4d1012c6892a8184a673cf9cc4"
DELAYS = (0, 1, 8, 16)


def read(f, mode, y, wire):
    start = f.tell()
    prev = read_branch(f, mode, y)
    record = f.getvalue()[start : f.tell()]
    wire.update(record)
    independent = record[-(195 + 8 * 192) * 120 : -8 * 120 * 192]
    bank = f.read(960)
    require(len(bank) == 960, "short bank")
    packed = bytearray(prev["ids"])
    for t in range(120):
        item = independent[195 * t : 195 * (t + 1)]
        fields = struct.unpack_from("<12Q", item, 3)
        packed.extend(item[:3])
        packed.extend((fields[5], fields[10], fields[11]))
        packed.extend(bank[t * 8 : t * 8 + 8])
    live = record[-8 * 120 * 192 :]
    for i in range(960):
        packed.extend(struct.unpack_from("<2Q", live, i * 192 + 80))
    return bytes(packed)


def partition(record):
    slots = record[:3]
    rows = [record[t : t + 14] for t in range(3, 1683, 14)]
    active = []
    for k in range(8):
        v = bytes(row[k + 6] for row in rows)
        if set(v) != {255}:
            require(set(v) <= {0, 1} and k == len(active), "bank range")
            active.append(v)
    require(active and max(slots) < len(active), "context count")
    require(all(active[r[3]][t] == r[5] for t, r in enumerate(rows)), "decision")
    histories = [record[i : i + 240] for i in range(1683, len(record), 240)]
    require(len(histories) == 8 and all(z[:2] == rows[0][4:6] for z in histories), "branches")
    return slots, rows, active, histories


def distance(bank):
    distinct = sorted(set(bank))
    resolved = []
    pairs = lost = 0
    for left, right in combinations(distinct, 2):
        pairs += 1
        n = 0
        for end, (x, y) in enumerate(zip(left, right, strict=True), 1):
            n += int(x != y)
            if n == 3:
                resolved.append(end)
                break
        else:
            lost += 1
    return [len(bank), len(distinct), pairs, lost, max(resolved, default=0)]


def replay(bank, observed, limit):
    candidates = [(k, 0) for k in set(bank)]
    out = []
    drop = 0
    for t, r in enumerate(observed):
        if candidates:
            options = {word[t] for word, _ in candidates}
            out.append(options.pop() if len(options) == 1 else -1)
            candidates = [(w, n + int(w[t] != r)) for w, n in candidates if n + int(w[t] != r) <= limit]
            if not candidates:
                drop = t + 1
        else:
            out.append(-2)
    return out, drop


def consider(seq, y):
    slots, rows, bank, history = partition(seq)
    detail = {}
    for i, name in enumerate(["A", "B"]):
        truth = bytes(v ^ i for v in y)
        named = bank[slots[i]]
        last = bank[slots[2]]
        inputs = [bytes(row[j] for row in rows) for j in range(6)]

        def hits(guesses, expect=truth):
            return sum(x == z for x, z in zip(guesses, expect, strict=True))

        best = max(map(hits, bank))
        missing = sum(all(w[t] != v for w in bank) for t, v in enumerate(truth))
        row = [
            hits(inputs[i]),
            hits(named),
            hits(inputs[2]),
            hits(last),
            hits(inputs[5]),
            hits(inputs[4]),
            120 - hits(inputs[i], named),
            120 - hits(inputs[2], last),
            best,
            120 - missing,
            120 - hits(inputs[5]) - missing,
            missing,
        ]
        pressure = []
        for error in range(-1, 120):
            fake = [z ^ int(error == t) for t, z in enumerate(truth)]
            votes, finish = replay(bank, fake, 1)
            took = sum(v >= 0 for v in votes)
            errs = took - hits(votes)
            if truth in bank:
                require(not finish and not errs, "lost witness")
            pressure.append((took, errs, int(finish != 0)))
        scores = {}
        for budget in [0, 1]:
            for pos, wrong in enumerate(DELAYS):
                path = history[4 * i + pos]
                h, issued = path[::2], path[1::2]
                reports = [
                    issued[t] if ((issued[t] == z) ^ (t < wrong)) else 1 - issued[t]
                    for t, z in enumerate(truth)
                ]
                pred, end = replay(bank, reports, budget)
                fallback = [v if v >= 0 else h[t] for t, v in enumerate(pred)]
                better = sum(v != h[t] and v == truth[t] for t, v in enumerate(fallback))
                worse = sum(v != h[t] and v != truth[t] for t, v in enumerate(fallback))
                valid = 120 - pred.count(-2) - pred.count(-1)
                scores[f"{budget}/{wrong}"] = [
                    valid,
                    valid - hits(pred),
                    pred.count(-1),
                    pred.count(-2),
                    hits(h),
                    hits(issued),
                    hits(fallback),
                    better,
                    worse,
                    int(better < worse),
                    end,
                ]
        detail[name] = (row, truth in bank, pressure, scores)
    return distance(bank), detail


def collect(rows):
    require(len(rows) == 20, "founders")
    tests = {}
    success = True
    for name in ("A", "B"):
        values = [v[name] for _, v in rows]
        original = list(map(sum, zip(*(x[0] for x in values), strict=True)))
        stress = {}
        for precise, tag in ((False, "approximate"), (True, "exact")):
            cases = [a for _, ok, paths, _ in values if ok == precise for a in paths]
            cover = [v[0] for v in cases]
            errors = [v[1] for v in cases]
            stress[tag] = [
                len(cases) // 121,
                sum(cover),
                sum(errors),
                sum(z > 0 for z in errors),
                min(cover, default=None),
                max(errors, default=None),
                sum(z[2] for z in cases),
            ]
        score = {}
        for k in values[0][3]:
            columns = list(zip(*(entry[3][k] for entry in values), strict=True))
            totals = list(map(sum, columns[:-1]))
            score[k] = dict(sum=totals, empty_after=list(columns[-1]))
            if k in ("1/0", "1/1"):
                success &= (
                    totals[0] >= 1200 and totals[1] == 0 and totals[9] == 0 and totals[6] >= totals[5]
                )
        tests[name] = dict(frozen=original, pressure=stress, rolling=score)
    return dict(separation=[d for d, _ in rows], worlds=tests), success


def verify(har, archive, report):
    ref = ROOT / "research/evidence/uncued.json"
    require(sha(ref) == PARENT and sha(ROOT / "research/CONTEXT_SET_PROTOCOL.md") == PROTOCOL, "inputs")
    original = json.loads(ref.read_bytes())
    require(sha(har) == original["har"], "HAR")
    tables = {}
    fingerprints = {}
    sign = hashlib.sha256()
    success = True
    expected = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    with TemporaryDirectory() as tmp, gzip.open(archive) as ledger:
        folder = Path(tmp)
        for arm in ("native", "dual64"):
            lib = compile_variant(folder, arm)
            require(
                {v: sha(folder / arm / "src" / (v + ".rs")) for v in ("actor", "control")}
                == expected[arm],
                "sources",
            )
            binary = folder / (arm + "-check")
            subprocess.run(
                [
                    "gcc",
                    "-std=c11",
                    "-O3",
                    "-Werror",
                    "-Wall",
                    "-Wextra",
                    "-fno-fast-math",
                    "-I",
                    ROOT / "native",
                    ROOT / "tools/uncued.c",
                    lib,
                    "-Wl,-rpath," + str(lib.parent),
                    "-o",
                    binary,
                ],
                check=True,
            )
            samples = defaultdict(list)
            wire = hashlib.sha256()
            for family, seed, source, y in examples(har):
                f = io.BytesIO(subprocess.check_output([binary, "--bank"], input=source))
                for mode in MODES:
                    seq = read(f, mode, y, wire)
                    require(ledger.read(len(seq)) == seq, "different context or action")
                    sign.update(seq)
                    samples[family, mode].append(consider(seq, y))
                require(not f.read(1), "trailing native data")
                if seed % 5 == 4:
                    print(arm, family, seed, flush=True)
            result = {"founder": {}, "har": {}}
            for family in result:
                for mode in MODES:
                    result[family][mode], ok = collect(samples[family, mode])
                    if mode == "consolidated":
                        success &= ok
            fingerprints[arm] = wire.hexdigest()
            tables[arm] = result
        require(
            not ledger.read(1) and fingerprints["native"] == original["trace"],
            "trailing bytes or original wire",
        )
    trace = dict(har=sha(har), derived=sign.hexdigest(), wire=fingerprints)
    summary = dict(
        schema="tfcd.context-set.v1",
        prior=PARENT,
        protocol=PROTOCOL,
        trace=trace,
        tables=tables,
        passed=success,
    )
    require(summary == json.loads(report.read_bytes()), "different context-set report")
    print("Verified both layouts, 240 histories and 58,080 one-or-no-error sequences.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "archive", "report"):
        parser.add_argument(field, type=Path)
    verify(**vars(parser.parse_args()))
