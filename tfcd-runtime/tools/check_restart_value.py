"""Recompute startup actions directly in C, then match every alternative decision and score."""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_uncued import MODES, SOURCE, examples, frame
from check_validity import ROOT, require, sha

from tfcd.solver import LIBRARY

PARENT = "0796a109703632689a86926624adeeb6445a7b4d1012c6892a8184a673cf9cc4"
PLAN = "e6d1b2f0700bfecb5f3cf64edb38d4cca5cb824ce94cd6da3a66dcc19b93b6b7"
NAMES = ["continued", "fresh", "local", "fresh_local", "knn48", "fresh_knn48", "recent", "robust"]


def nearest(x, records):
    if not records:
        return 0
    v = np.array([point for point, _ in records])
    order = sorted(range(len(records)), key=lambda i: (float(((x - v[i]) ** 2).sum()), -i))[:5]
    total = sum(records[i][1] for i in order)
    if 2 * total == len(order):
        return records[max(order)][1]
    return int(2 * total > len(order))


def packet_fields(wire):
    f = io.BytesIO(wire)
    f.seek(8 * 1346)
    steps = np.frombuffer(f.read(420 * 32), "<f8").reshape(420, 4).copy()
    steps[300:] = np.roll(steps[300:], 2, axis=1)
    labels = list(f.read(420))
    queries = np.frombuffer(f.read(120 * 32), "<f8").reshape(120, 4)
    return steps, labels, queries


def prefix(f, labels):
    prev = deque(maxlen=3)
    for t in range(420):
        d, _ = frame(f, t)
        if d[12]:
            prev.clear()
        else:
            prev.append((d[11] == labels[t]) - (d[10] == labels[t]))
        if t + 1 in (160, 300, 420):
            n = int.from_bytes(f.read(4), "little")
            require(48 <= n <= 8192 * 8 and len(f.read(n)) == n, "invalid checkpoint")
    require(len(f.read(195 * 120)) == 195 * 120, "uncued history")
    return prev


def evaluate(old, new, steps, answers, questions, truth, world, fault, window):
    seen = deque(zip(steps[-48:], answers[-48:], strict=True), maxlen=48)
    clean = deque(maxlen=48)
    history = window.copy()
    hits = [0] * 8
    early = [0] * 8
    later = [0] * 8
    same = [0, 0]
    margin = [[0, 0] for _ in range(7)]
    decisions = bytearray()
    earlier = bytearray()
    for t, x in enumerate(questions):
        s, _ = frame(old, t + 420)
        f, payload = frame(new, t)
        earlier.extend(payload)
        require(s[12] == 0 and f[12] == (t < 2), "fallback")
        native, local = s[11], s[10]
        agree = sum(history)
        a = nearest(x, seen)
        b = nearest(x, clean)
        answers_now = [
            native,
            f[11],
            local,
            f[10],
            a,
            b,
            native if agree >= 1 else local,
            native if agree == 3 else local,
        ]
        decisions.extend((a, b, agree + 3))
        label = truth[t] ^ world
        for i, v in enumerate(answers_now):
            if label == v:
                hits[i] += 1
                if t < 20:
                    early[i] += 1
                if t >= 2:
                    later[i] += 1
        if native == local:
            same[int(local != label)] += 1
        else:
            margin[agree + 3][int(native != label)] += 1
        revealed = label ^ (t < fault)
        history.append((native == revealed) - (local == revealed))
        seen.append((x, revealed))
        clean.append((x, revealed))
    return (hits, early, later, same, margin), bytes(earlier + decisions)


def recount(rows):
    def sum_rows(a):
        return [sum(v) for v in zip(*a, strict=True)]

    hits, early, later, same, splits = zip(*rows, strict=True)
    results, after = sum_rows(hits), sum_rows(later)
    tied = sum_rows(same)
    by_lead = [sum_rows(group) for group in zip(*splits, strict=True)]
    # Visit all 128 choices on the seven lead values, including unobserved cases.
    cap = max(tied[0] + sum(v[(mask >> i) & 1] for i, v in enumerate(by_lead)) for mask in range(128))
    return dict(
        hits=results,
        early=sum_rows(early),
        later=after,
        same=tied,
        splits=by_lead,
        ceiling=cap,
        paired=[
            sum(v[0] > v[1] for v in hits),
            sum(v[0] == v[1] for v in hits),
            sum(v[0] < v[1] for v in hits),
        ],
        continued=results[0] > results[1] and after[0] >= after[1],
        recent=results[6] > results[2] and results[6] >= results[4],
        seeds=list(hits),
    )


def check(har, old_path, new_path, report, library):
    root = ROOT / "research"
    base = root / "evidence/uncued.json"
    require(sha(root / "RESTART_VALUE_PROTOCOL.md") == PLAN and sha(base) == PARENT, "protocol")
    parent = json.loads(base.read_bytes())
    lib = library.resolve(strict=True)
    by_group = {}
    checks = hashlib.sha256()
    ref = hashlib.sha256()
    with (
        TemporaryDirectory() as folder,
        gzip.open(old_path, "rb") as previous,
        gzip.open(new_path, "rb") as fresh,
    ):
        runner = Path(folder) / "fresh"
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O3",
                "-fno-fast-math",
                "-I",
                ROOT / "native",
                ROOT / "tools/uncued.c",
                lib,
                "-Wl,-rpath," + str(lib.parent),
                "-o",
                runner,
            ],
            check=True,
        )
        for family, seed, source, labels in examples(har):
            neutral = io.BytesIO(subprocess.check_output([runner, "--fresh"], input=source))
            xs, ys, query = packet_fields(source)
            for mode in MODES:
                # Decode exactly one stored run, including the three variable-length snapshots.
                stored = bytearray()
                for length in (160, 140, 120):
                    stored.extend(previous.read(length * 192))
                    size = previous.read(4)
                    n = int.from_bytes(size, "little")
                    require(48 <= n <= 65536, "length")
                    stored.extend(size)
                    stored.extend(previous.read(n))
                stored.extend(previous.read(195 * 120 + 192 * 120 * 8))
                require(
                    hashlib.sha256(stored).hexdigest()
                    == parent["tables"][family][mode]["seeds"][seed - 200]["trace"],
                    "previous trace",
                )
                ref.update(stored)
                past = io.BytesIO(stored)
                carry = prefix(past, ys)
                versions = {}
                for w in (0, 1):
                    for d in (0, 1, 8, 16):
                        result, tape = evaluate(past, neutral, xs, ys, query, labels, w, d, carry)
                        require(fresh.read(len(tape)) == tape, "new trial")
                        checks.update(tape)
                        versions[w, d] = tape
                        by_group.setdefault((family, mode, str(w) + "/" + str(d)), []).append(result)
                for (w, d), trial in versions.items():
                    same = versions[1 - w, 0]
                    require(trial[: 192 * (d + 1)] == same[: 192 * (d + 1)], "first shared actions")
                    offset = 120 * 192
                    require(
                        trial[offset : offset + 3 * (d + 1)] == same[offset : offset + 3 * (d + 1)],
                        "first shared alternatives",
                    )
                require(past.read() == b"", "old record overrun")
            require(neutral.read() == b"", "fresh record overrun")
            if seed % 5 == 4:
                print("Checked", family, seed, flush=True)
        require(
            fresh.read(1) == previous.read(1) == b"" and ref.hexdigest() == parent["trace"],
            "archive limits",
        )
    result = {}
    for family in ("founder", "har"):
        table = {mode: {} for mode in MODES}
        cnt = ok = 0
        for (group, mode, name), rows in by_group.items():
            if group != family:
                continue
            require(len(rows) == 20, "missing founder")
            v = recount(rows)
            table[mode][name] = v
            if name.endswith("/0"):
                cnt += v["continued"]
                ok += v["recent"]
        result[family] = dict(modes=table, continued=cnt, recent=ok)
    expected = dict(
        schema="tfcd.restart-value.v1",
        protocol=PLAN,
        parent=PARENT,
        har=SOURCE,
        trace=checks.hexdigest(),
        methods=NAMES,
        tables=result,
    )
    require(expected == json.loads(report.read_bytes()), "restart ledger")
    print("Reconciled 960 pairs, native restarts, previous three reports and seven-lead ceilings.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("old_path", type=Path)
    parser.add_argument("new_path", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    args = parser.parse_args()
    check(args.har, args.old_path, args.new_path, args.summary, args.library)
