"""Continuous, unannounced transitions. Reference labels stay on the evaluation side."""

import argparse
import itertools
import json
import shutil
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from field_eval import LABELS, SHA
from response_eval import MOVES, segment, study_memory
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.field_stream import FieldStream
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.response import Listener
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/CONTINUOUS_PROTOCOL.md"
MODES = ("majority", "confirm")
LENGTHS = (2, 3, 4, 3, 4, 2, 3, 4, 2, 3)


def schedule(p, seed=68591):
    rng = np.random.default_rng([p, seed])
    offset = int(rng.integers(1, 125))
    order, ids, starts = [], [], []
    cut = 30
    for duration in LENGTHS:
        labels = rng.permutation(19).tolist()
        if order and order[-1] == labels[0]:
            labels = labels[1:] + labels[:1]
        for label in labels:
            order.append(label)
            starts.append(len(ids) * 125)
            ids.extend(range(label * 60 + cut, label * 60 + cut + duration))
        cut += duration
    ensure(sorted(ids) == [k for k in range(1140) if k % 60 >= 30], "test partition")
    ensure(not any(a == b for a, b in itertools.pairwise(order)), "merged episodes")
    return offset, order, ids, starts


def run(p, sensor, target, samples, paths, signature, mode):
    codes, outputs = [], []
    with journal(sensor) as source, journal(target) as disk:
        lab = Lab(disk, 200 + p)
        listener = Listener(lab, 128, require_all=mode == "confirm")
        reader = FieldStream(source, triple=True, deferred=True, confirm=listener.needs_arm)
        ensure(source.current.digest == signature and not lab.mind.live, "fresh reader")
        for j, window in enumerate(samples):
            msg = segment(reader, window, 125 * j)
            ensure(msg["clip"] == j + 1 and msg["sha256"] == signature, "memory or clock")
            sites = msg["observations"]

            def code(site, sites=sites):
                if site not in sites:
                    return -2
                value = sites[site]["word"]
                return -1 if value is None else LABELS.index(value)

            vote = msg["agreement"]
            codes.append(
                [
                    code("torso"),
                    code("leg"),
                    code("arm"),
                    -1 if vote is None else LABELS.index(vote),
                    msg["feature_calls"],
                ]
            )
            answer = listener.feed(msg)
            if answer is None or not answer["triggered"]:
                ensure(answer is None or answer["status"] == "unmapped", "exhausted reaction budget")
                continue
            key = answer["word"]
            if answer["moved"]:
                word, d, clip, task = lab.mind.responses[-1]
                ensure(
                    word == key and d == signature and clip == j + 1 and task.source == answer["world"],
                    "cue mismatch",
                )
                ensure(
                    task.moves() == [MOVES[k] for k in paths[key]]
                    and task.path == tuple(answer["executed"]),
                    "bad replay",
                )
            outputs.append(
                dict(clip=j + 1, label=LABELS.index(key), status=answer["status"], world=answer["world"])
            )
        ensure(source.current.digest == signature and reader.filled == 0, "unexpected learning")
        final = disk.current.digest
    with journal(target) as disk:
        restored = Lab(disk, 200 + p)
        ensure(
            disk.current.digest == final
            and len(restored.mind.responses) == min(24, sum(e["status"] == "performed" for e in outputs)),
            "persistence",
        )
    return dict(codes=codes, events=outputs, receipt=final)


def trial(z, p, root):
    x = signals(z, p)
    sensor, world = root / "sensor", root / "world"
    initialize(sensor)
    initialize(world)
    paths, questions, signature = study_memory(x, p, sensor, world)
    offset, order, ids, _ = schedule(p)
    samples = x[ids].reshape(-1, 9)[offset : offset + 125 * 569].reshape(569, 125, 9)
    runs = {}
    for mode in MODES:
        dest = shutil.copytree(world, root / mode)
        runs[mode] = run(p, sensor, dest, samples, paths, signature, mode)
    return dict(
        person=p + 1,
        paths=paths,
        sensor=signature,
        questions=questions,
        offset=offset,
        order=order,
        runs=runs,
    )


def verify_votes(row, mode, known):
    data = row["runs"][mode]
    ensure(len(data["codes"]) == 569, "missing clips")
    expected = []
    last = latched = -1
    for j, (a, b, c, vote, cost) in enumerate(data["codes"], 1):
        ensure(-1 <= a <= 18 and -1 <= b <= 18 and -2 <= c <= 18, "bad label")
        agreed = a if a == b else c if c in (a, b) else -1
        ensure(
            vote == agreed
            and cost in (2, 3, 4)
            and cost >= 2 + (c != -2)
            and (cost == 2 + (c != -2) or j % 10 == 0),
            "bad prediction or cost",
        )
        stable = vote != -1 and vote == last and vote != latched
        confirm = mode == "confirm" and stable and vote in known
        ensure((c == -2) == (a == b and not confirm), "unnecessary extraction or missing arm")
        if stable and (not confirm or a == b == c):
            latched = vote
            if vote in known:
                expected.append((j, vote))
        last = vote
    ensure(
        len(expected) <= 128 and [(e["clip"], e["label"]) for e in data["events"]] == expected,
        "wrong triggers",
    )


def verify_watch(data, known):
    codes = data["codes"]
    ensure(len(codes) == 569 * 5, "missing one-second reads")
    history, expected = [], []
    previous = latched = -1
    for j, (short, a, b, c, cost, candidate, vote, stable) in enumerate(codes, 1):
        history.append(short)
        ensure(0 <= short < 19 and all(-1 <= w <= 18 for w in (a, b, c)), "bad fast vote")
        proposed = short if j >= 5 and history[-5:].count(short) >= 3 and short != latched else -1
        ensure(
            proposed == candidate and cost == 3 * int(proposed != -1),
            "missing or unnecessary calculation",
        )
        if j < 5:
            ensure(a == b == c == -1, "early full window")
        majority = a if a == b else c if c in (a, b) else -1
        ensure(vote == (majority if majority == proposed else -1), "wrong decision")
        label = vote if vote == previous else -1
        ensure(label == stable, "changed detection")
        if label != -1:
            latched = label
            if latched in known:
                expected.append((j, label))
        previous = vote
    ensure(
        len(expected) <= 128 and [(e["clip"], e["label"]) for e in data["events"]] == expected,
        "incorrect wake",
    )


def summarize(rows, seed=68591, modes=MODES):
    totals = {}
    for mode in modes:
        counts = Counter({"false_wake": 0, "wrong_cue": 0, "wrong_move": 0, "duplicate": 0})
        delays = []
        for row in rows:
            offset, order, _, starts = schedule(row["person"] - 1, seed)
            ensure(row["order"] == order and row["offset"] == offset, "changed reference")
            known = {LABELS.index(k) for k in row["paths"]}
            ensure(len(known) == 8, "lesson count")
            data = row["runs"][mode]
            if mode == "watch":
                verify_watch(data, known)
                counts["dense_features"] += 3 * (len(data["codes"]) - 4)
                counts["short_reads"] += len(data["codes"])
                for k in ("cpu_watch_ns", "cpu_dense_ns"):
                    ensure(data[k] > 0, "missing CPU time")
                    counts[k] += data[k]
            else:
                verify_votes(row, mode, known)
                ensure(
                    [v[3] for v in data["codes"]] == [v[3] for v in row["runs"]["majority"]["codes"]],
                    "changed votes",
                )
            counts["clips"] += len(data["codes"])
            counts["features"] += sum(v[4] for v in data["codes"])
            counts["positive"] += sum(y in known for y in order)
            counts["negative"] += sum(y not in known for y in order)
            hit, completed, seen = set(), set(), set()
            for e in data["events"]:
                ensure(
                    e["world"] in ("track", "gear", "tanks")
                    and e["status"] in ("performed", "not_ready", "unavailable", "budget"),
                    "unexpected response",
                )
                end = offset + e["clip"] * (25 if mode == "watch" else 125)
                episode = int(np.searchsorted(starts, end - 1, side="right")) - 1
                name = order[episode]
                moved = e["status"] == "performed"
                counts["wakes"] += 1
                counts["duplicate"] += int(episode in seen)
                seen.add(episode)
                if e["label"] != name:
                    counts["wrong_cue" if name in known else "false_wake"] += 1
                    counts["wrong_move"] += int(moved)
                    continue
                if episode not in hit:
                    hit.add(episode)
                    delays.append((end - starts[episode]) * 40)
                if moved:
                    completed.add(episode)
            counts["hit"] += len(hit)
            counts["completed"] += len(completed)
        counts["wrong_wake"] = counts["wrong_cue"] + counts["false_wake"]
        counts["missed"] = counts["positive"] - counts["hit"]
        counts["median_ms"] = statistics.median(delays)
        counts["p95_ms"] = sorted(delays)[(95 * len(delays) - 1) // 100]
        totals[mode] = dict(counts)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dsads", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ensure(digest(args.dsads) == SHA, "source changed")
    rows = []
    with ZipFile(args.dsads) as z:
        for i in range(8):
            with tempfile.TemporaryDirectory() as folder:
                rows.append(trial(z, i, Path(folder)))
            print(i + 1, summarize(rows), flush=True)
    doc = dict(
        schema="tfcd.continuous.v1",
        protocol=digest(PROTOCOL),
        dataset=SHA,
        real_time=False,
        physical_authority=False,
        rows=rows,
        totals=summarize(rows),
    )
    with args.output.open("x", encoding="utf8") as f:
        print(
            json.dumps(doc, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False),
            file=f,
        )


if __name__ == "__main__":
    main()
