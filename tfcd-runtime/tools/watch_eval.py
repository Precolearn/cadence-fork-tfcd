"""Count causal one-second decisions against a dense computation and disjoint control."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import continuous_eval as disjoint
from field_eval import LABELS, SHA
from response_eval import MOVES, study_memory
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.response import Listener
from tfcd.trace import ensure
from tfcd.watch import Watch

PROTOCOL = Path(__file__).resolve().parents[1] / "research/WATCH_PROTOCOL.md"
SEEDS = (68591, 73699)
MODES = ("majority", "watch")


def label(value):
    return -1 if value is None else LABELS.index(value)


def consume(reader, batch):
    start = time.thread_time_ns()
    event = None
    for row in batch:
        event = reader.accept(row)
    cost = time.thread_time_ns() - start
    ensure(event is not None and event["event"] == "observation", "lost event")
    return event, cost


def compare(sensor, world, samples, p, paths, signature):
    codes, outputs = [], []
    sparse_cpu = dense_cpu = 0
    with journal(sensor) as source, journal(world) as disk:
        learner = Watch(source)
        dense = Watch(source, dense=True)
        lab = Lab(disk, 200 + p)
        listener = Listener(lab, 128)
        ensure(source.current.digest == signature and not lab.mind.live, "changed source")
        for i, chunk in enumerate(samples.reshape(-1, 25, 9)):
            batch = [
                dict(at_ns=(25 * i + t) * 40000000, torso=v[:3], arm=v[3:6], leg=v[6:9])
                for t, v in enumerate(chunk.tolist())
            ]
            if i % 2:
                msg, slow = consume(dense, batch)
                act, fast = consume(learner, batch)
            else:
                act, fast = consume(learner, batch)
                msg, slow = consume(dense, batch)
            sparse_cpu += fast
            dense_cpu += slow
            ensure(
                all(
                    act[k] == msg[k]
                    for k in ("clip", "sha256", "short", "candidate", "stable", "agreement", "at_ns")
                ),
                "dense mismatch",
            )
            ensure(
                msg["feature_calls"] == 3 * (i >= 4)
                and (not act["feature_calls"] or act["observations"] == msg["observations"]),
                "changed values",
            )
            sites = msg["observations"]
            codes.append(
                [
                    label(act["short"]),
                    *[label(sites.get(site, {}).get("word")) for site in ("torso", "leg", "arm")],
                    act["feature_calls"],
                    label(act["candidate"]),
                    label(act["agreement"]),
                    label(act["stable"]),
                ]
            )
            result = listener.feed(act)
            ensure((result is not None) == bool(act["stable"]), "unstable response")
            if result is None or not result["triggered"]:
                ensure(result is None or result["status"] == "unmapped", "limit reached")
                continue
            key = result["word"]
            if result["moved"]:
                word, d, clip, task = lab.mind.responses[-1]
                ensure(
                    word == key and d == signature and clip == i + 1 and task.source == result["world"],
                    "provenance",
                )
                ensure(
                    task.moves() == [MOVES[k] for k in paths[key]]
                    and task.path == tuple(result["executed"]),
                    "path mismatch",
                )
            outputs.append(
                dict(clip=i + 1, label=LABELS.index(key), status=result["status"], world=result["world"])
            )
        ensure(source.current.digest == signature, "learned during test")
        receipt = disk.current.digest
    with journal(world) as disk:
        lab = Lab(disk, 200 + p)
        ensure(
            disk.current.digest == receipt
            and len(lab.mind.responses) == min(24, sum(e["status"] == "performed" for e in outputs)),
            "missing replies",
        )
    return dict(
        events=outputs, codes=codes, receipt=receipt, cpu_watch_ns=sparse_cpu, cpu_dense_ns=dense_cpu
    )


def trial(z, p, root):
    x = signals(z, p)
    sensor, world = root / "sensor", root / "world"
    initialize(sensor)
    initialize(world)
    paths, questions, signature = study_memory(x, p, sensor, world)
    for seed in SEEDS:
        offset, order, ids, _ = disjoint.schedule(p, seed)
        samples = x[ids].reshape(-1, 9)[offset : offset + 569 * 125].reshape(-1, 125, 9)
        dest = shutil.copytree(world, root / f"base-{seed}")
        control = disjoint.run(p, sensor, dest, samples, paths, signature, "majority")
        dest = shutil.copytree(world, root / f"watch-{seed}")
        watch = compare(sensor, dest, samples, p, paths, signature)
        yield dict(
            person=p + 1,
            paths=paths,
            sensor=signature,
            questions=questions,
            offset=offset,
            order=order,
            runs=dict(majority=control, watch=watch),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dsads", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ensure(digest(args.dsads) == SHA, "data changed")
    groups = [dict(seed=k, rows=[]) for k in SEEDS]
    with ZipFile(args.dsads) as z:
        for i in range(8):
            with tempfile.TemporaryDirectory() as folder:
                for group, row in zip(groups, trial(z, i, Path(folder)), strict=True):
                    group["rows"].append(row)
            print("completed", i + 1, flush=True)
    for group in groups:
        group["totals"] = disjoint.summarize(group["rows"], group["seed"], MODES)
        print(group["seed"], group["totals"])
    doc = dict(
        schema="tfcd.watch.v1",
        protocol=digest(PROTOCOL),
        dataset=SHA,
        real_time=False,
        physical_authority=False,
        groups=groups,
    )
    with args.output.open("x", encoding="utf8") as f:
        print(
            json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
            file=f,
        )


if __name__ == "__main__":
    main()
