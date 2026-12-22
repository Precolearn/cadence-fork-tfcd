"""Clocked, interleaved workroom agents. No oracle scoring or hardware outputs here."""

import argparse
import copy
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import station_trace as trace

from tfcd.artifacts import write
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.stations import active, publish, step
from tfcd.trace import ensure
from tfcd.workrooms import ROOMS, VOCAB
from tfcd.workshop import Workshop

LANES = ("R", "F")
PLACE = tuple(ROOMS)
NS = 10**9
CLOCK = time.monotonic_ns
TOOL = Path(__file__).resolve()


def plan(pilot):
    return (
        dict(seed=205, period=10_000_000, seconds=None, span=96, parts=4, beat=24, total=384)
        if pilot
        else dict(seed=61031, period=NS, seconds=28800, span=900, parts=32, beat=60, total=28800)
    )


def seal():
    return trace.sources("research/SEASON_PROTOCOL.md", "tools/season_run.py", "tools/season_eval.py")


def change(n, pilot):
    first, hop, count = (212, 40, 3) if pilot else (600, 450, 60)
    turn, remainder = divmod(n - first, hop)
    return PLACE[turn % 3] if 0 <= turn < count and not remainder else None


def question(n):
    if n % 15:
        return None
    # The public vocabulary is used solely to construct a read-only test,
    # independently of any inferred graph or real material requirements.
    i = n // 15 - 1
    place = PLACE[i % 3]
    target = (i // 3) % 8
    missing = (target + 1 + i // 24 % 7) % 8
    names = VOCAB[place]
    return (place, names[target], names[missing], f"工坊如果沒有{names[missing]}還能做{names[target]}嗎")


def wait_for(deadline):
    while True:
        delta = deadline - CLOCK()
        if delta <= 0:
            return
        time.sleep(delta / NS)


def process(lab, n, pilot, tag):
    if n == 1:
        ensure(lab.owner.current == trace.BLANK, "pretrained agent")
        publish(lab, Workshop(lab.seed, focus=tag == "F"))
    where = change(n, pilot)
    if where:
        # This is an environment update, independent of the learner's present room.
        w = copy.deepcopy(active(lab))
        w.shifts[where] += 1
        publish(lab, w)
    event, orient = step(lab)
    data = lab.mind
    live = data.live if data.live and data.ready(data.live) else None
    utterance = None
    problem = question(n)
    if problem:
        before = lab.owner.current
        utterance = lab.reply(problem[3])
        ensure(
            lab.owner.current == before
            and lab.mind.pack() == before.data
            and not utterance["physical_authority"]
            and not utterance["keys"],
            "non-passive question",
        )
    return dict(
        cost=orient,
        credit=data.trial_budget,
        live=live,
        kind=event.kind if event else None,
        opinion=utterance,
    )


def frame(n, items):
    last = items[-1]
    return "beat {} {} {} {} {} {}".format(
        n,
        last["stored"],
        last["counts"]["R"],
        last["counts"]["F"],
        max(r["elapsed"] for r in items),
        sum(r["late"] for r in items),
    )


def worker(root, index):
    config = json.loads((root / "schedule.json").read_bytes())
    pilot = config["pilot"]
    run = plan(pilot)
    ensure(config["sources"] == seal() and config["runtime"] == trace.runtime(), "changed worker")
    ensure(0 <= index < run["parts"], "unknown worker")
    initial = config["start"]
    first = index * run["span"] + 1
    period = run["period"]
    folder = root / f"part-{index:02}"
    folder.mkdir(mode=0o700)
    started = CLOCK() - initial
    with ExitStack() as stack:
        books = {}
        logs = {}
        resumed = {}
        for key in LANES:
            owner = stack.enter_context(journal(root / key))
            instance = Lab(trace.Tap(owner), run["seed"])
            books[key] = instance
            ensure(not instance.mind.live and not instance.mind.trial_budget, "stale authority")
            resumed[key] = owner.current.digest
            logs[key] = stack.enter_context(lzma.open(folder / f"{key}.xz", "xb", preset=0))
        if index:
            prior = json.loads((root / f"part-{index - 1:02}" / "closed.json").read_bytes())
            ensure(prior["tail"] == resumed, "lost work on resume")
        write(
            folder / "opened.json",
            dict(
                pid=os.getpid(),
                ppid=os.getppid(),
                started=started,
                ready=CLOCK() - initial,
                previous=resumed,
            ),
        )
        history = []
        with (folder / "slots.jsonl").open("xb") as journal_file:
            for n in range(first, first + run["span"]):
                due = (n - 1) * period
                wait_for(initial + due)
                entry = CLOCK() - initial
                cpu = time.process_time_ns()
                order = LANES if n % 2 else LANES[::-1]
                results = {}
                for key in order:
                    item = process(books[key], n, pilot, key)
                    item["finish"] = CLOCK() - initial
                    results[key] = item
                done = results[order[-1]]["finish"]
                counts = {}
                for key in LANES:
                    books[key].owner.dump(logs[key])
                    counts[key] = active(books[key]).total
                cost = time.process_time_ns() - cpu
                stored = CLOCK() - initial
                row = dict(
                    n=n,
                    entry=entry,
                    first=order[0],
                    lanes=results,
                    finish=done,
                    stored=stored,
                    cpu=cost,
                    elapsed=done - due,
                    late=done - due > period,
                    counts=counts,
                )
                history.append(row)
                journal_file.write(trace.canonical(row))
                if n % run["beat"] == 0:
                    journal_file.flush()
                    print(frame(n, history), flush=True)
                    history.clear()
        ensure(not history, "incomplete heartbeat")
        tail = {k: books[k].owner.current.digest for k in LANES}
    write(folder / "closed.json", dict(end=CLOCK() - initial, tail=tail))


def run_experiment(root, pilot):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    config = plan(pilot)
    for key in LANES:
        initialize(root / key)
    runtime = trace.runtime()
    for file in runtime:
        shutil.copyfile(trace.ROOT / file, root / Path(file).name)
    files = seal()
    start = CLOCK() + 2 * NS
    write(
        root / "schedule.json",
        dict(
            schema="tfcd.season.v1",
            pilot=pilot,
            config=config,
            pid=os.getpid(),
            sources=files,
            runtime=runtime,
            start=start,
        ),
    )
    for i in range(config["parts"]):
        subprocess.run([sys.executable, "-u", str(TOOL), str(root), "--part", str(i)], check=True)
    wait_for(start + config["total"] * config["period"])
    total = CLOCK() - start
    ensure(seal() == files and trace.runtime() == runtime, "source changed during experiment")
    write(root / "end.json", dict(elapsed=total))
    print("complete", config["total"], total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--part", type=int)
    group.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if args.part is not None:
        worker(args.folder.resolve(), args.part)
    else:
        run_experiment(args.folder.resolve(), args.pilot)
