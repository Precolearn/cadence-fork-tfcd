"""Learn between observations and freeze every decision before eliciting an answer."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import continuous_eval
import numpy as np
import pulse_eval as pulse
from field_eval import LABELS, SHA, episode
from response_eval import MOVES, teach_lab
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.live import Live, respond
from tfcd.response import Listener
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "research/LIVE_PROTOCOL.md"
POLICIES = ("active", "uniform")


def teach(p, signal, root, policy):
    initialize(root)
    blocks = [batch for rounds, _, _, _ in episode(p, 200) for batch in rounds]
    step = 0
    chosen = []
    online = []
    receipts = []
    rng = np.random.default_rng(52800 + p)
    for k in range(3):
        with journal(root) as tape:
            reader = Live(tape, learn=True)
            if policy == "uniform":
                reader.rng = rng
            for batch in blocks[k * 19 : k * 19 + 19]:
                for i in batch:
                    for t, row in enumerate(pulse.samples(signal[i], step)):
                        observation = reader.accept(row)
                        if (t + 1) % 25 == 0:
                            online.append(pulse.watch_eval.label(observation["observed"]) + 1)
                        else:
                            ensure(observation is None, "unexpected training clock")
                    step += 125
                q = observation["question"]
                which = q["choice"]
                ensure(
                    q["end_ns"] == (step - 1 - (9 - which) * 125) * 40000000,
                    "question from another period",
                )
                key = int(batch[which])
                chosen.append(key)
                answer = reader.accept(dict(answer=q["token"], word=LABELS[key // 60]))
                ensure(answer["lessons"] == len(chosen), "incorrect update count")
            receipts.append(tape.current.digest)
        with journal(root) as disk:
            frozen = Live(disk)
            ensure(frozen.digest == receipts[-1], "changed revision on restart")
    book = frozen.memory.book
    amounts = frozen.memory.lengths()
    return dict(
        person=p + 1,
        sensor=receipts[-1],
        restarts=receipts,
        selected=chosen,
        online=bytes(online).hex(),
        sizes=amounts,
        words=[LABELS.index(w) for w in book.names],
        setup=(sum(amounts) ** 2 - sum(n * n for n in amounts)) // 2,
        questions=hashlib.sha256(np.array(chosen, dtype="<u2").tobytes()).hexdigest(),
        tests={},
    )


def run(name, p, signal, root, world, summary, routes):
    labels = []
    expenses = []
    events = []
    with journal(root) as disk, journal(world) as tape:
        agent = Live(disk)
        lab = Lab(tape, 200 + p)
        listener = Listener(lab, 128)
        for i, second in enumerate(signal.reshape(-1, 25, 9)):
            for row in pulse.samples(second, 25 * i):
                msg = agent.accept(row)
            ensure(
                msg["clip"] == i + 1
                and not msg["physical_authority"]
                and msg["sha256"] == summary["sensor"],
                "clock",
            )
            labels.append((pulse.watch_eval.label(msg["observed"]) + 1, msg["strength"]))
            expenses.append((msg["examined"], int(msg["early"])))
            answer = respond(listener, msg)
            ensure((answer is not None) == bool(msg["stable"]), "different onset")
            if answer is None or answer["status"] == "unmapped":
                continue
            word = answer["word"]
            if answer["moved"]:
                w, d, n, task = lab.mind.responses[-1]
                ensure(
                    w == word
                    and d == msg["sha256"]
                    and n == i + 1
                    and task.moves() == [MOVES[k] for k in routes[w]]
                    and task.path == tuple(answer["executed"]),
                    "wrong simulated path",
                )
            events.append([i + 1, LABELS.index(word), answer["status"]])
        receipt = tape.current.digest
    with journal(world) as tape:
        ensure(
            tape.current.digest == receipt
            and len(Lab(tape, 200 + p).mind.responses)
            == min(24, sum(row[2] == "performed" for row in events)),
            "missing memories",
        )
    return dict(
        raw=pulse.pack(labels),
        cost=pulse.pack(expenses),
        runs={name: dict(events=events, receipt=receipt)},
    )


def triggers(raw, known, mode):
    last = 0
    events = []
    for j, (word, _) in enumerate(raw):
        if (
            word
            and word != last
            and j >= 1
            and word == raw[j - 1, 0]
            and (raw[j - 1, 1] == 2 or (j >= 2 and raw[j - 2, 0] == word))
        ):
            last = word
            if word - 1 in known:
                events.append((j + 1, word - 1))
    return events


def summarize(rows, name, prior, watch):
    correct = unknown = total = 0
    for p, item in enumerate(rows):
        previous = prior["rows"][p]
        blocks = [batch for rounds, _, _, _ in episode(p, 200) for batch in rounds]
        rng = np.random.default_rng(52800 + p)
        ensure(
            item["person"] == p + 1
            and len(item["restarts"]) == 3
            and item["sensor"] == item["restarts"][-1],
            "restore order",
        )
        ensure(all(len(bytes.fromhex(x)) == 32 for x in item["restarts"]), "bad receipt")
        ensure(
            len(item["selected"]) == 57
            and all(v in b for v, b in zip(item["selected"], blocks, strict=True)),
            "label schedule",
        )
        sequence = bytes.fromhex(item["online"])
        ensure(len(sequence) == 2850 and max(sequence) <= 19, "prequential size")
        seen = set()
        labels = []
        for j, (block, chosen) in enumerate(zip(blocks, item["selected"], strict=True)):
            if name == "uniform":
                ensure(chosen == block[int(rng.integers(10))], "random budget")
            for v, y in zip(sequence[50 * j : 50 * j + 50], np.repeat(block // 60, 5), strict=True):
                ensure(v == 0 or v - 1 in seen, "recognition before first teaching")
                total += 1
                correct += int(v - 1 == y)
                unknown += int(not v)
            seen.add(chosen // 60)
            labels.append(chosen // 60)
        sizes = [5 * min(labels.count(j), 8) for j in dict.fromkeys(labels)]
        ensure(
            item["words"] == list(dict.fromkeys(labels))
            and item["sizes"] == sizes
            and item["setup"] == (sum(sizes) ** 2 - sum(n * n for n in sizes)) // 2,
            "changed memory capacity",
        )
        ensure(
            item["questions"]
            == hashlib.sha256(np.array(item["selected"], dtype="<u2").tobytes()).hexdigest(),
            "changed questions",
        )
        if name == "active":
            ensure(
                all(
                    item[k] == previous[k] for k in ("sensor", "questions", "words", "sizes", "selected")
                ),
                "different primary book",
            )
            for seed, trial in previous["tests"].items():
                ensure(
                    all(item["tests"][seed][k] == trial[k] for k in ("raw", "cost")),
                    "changed ordered comparison",
                )
    by = {
        str(s): pulse.summarize(rows, s, watch, modes=(name,), verify=triggers)[name] for s in pulse.SEEDS
    }
    return dict(online=[correct, total - correct - unknown, unknown], frozen=by)


def audit(doc, prior, watch):
    ensure(
        doc["schema"] == "tfcd.live.v1"
        and doc["dataset"] == SHA
        and doc["protocol"] == digest(PROTOCOL)
        and not doc["physical_authority"],
        "changed live settings",
    )
    ensure(set(doc["tests"]) == set(POLICIES), "missing conditions")
    for policy, item in doc["tests"].items():
        ensure(
            len(item["rows"]) == 8 and item["totals"] == summarize(item["rows"], policy, prior, watch),
            "different live totals",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("--pulse", type=Path, default=ROOT / "research/evidence/pulse.json")
    ap.add_argument("--watch", type=Path, default=ROOT / "research/evidence/watch.json")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    ensure(digest(args.source) == SHA, "different DSADS")
    prior, watch = (json.loads(q.read_bytes()) for q in (args.pulse, args.watch))
    pulse.audit(prior, watch)
    doc = dict(
        schema="tfcd.live.v1",
        protocol=digest(PROTOCOL),
        dataset=SHA,
        physical_authority=False,
        tests={k: dict(rows=[]) for k in POLICIES},
    )
    with ZipFile(args.source) as z:
        for p in range(8):
            x = signals(z, p)
            with tempfile.TemporaryDirectory() as temp:
                base = Path(temp)
                initial = base / "original"
                initialize(initial)
                paths = teach_lab(p, initial)
                ensure(
                    {k: list(v) for k, v in paths.items()} == watch["groups"][0]["rows"][p]["paths"],
                    "different routes",
                )
                for policy in POLICIES:
                    folder = base / policy
                    summary = teach(p, x, folder, policy)
                    for seed in pulse.SEEDS:
                        offset, _, ids, _ = continuous_eval.schedule(p, seed)
                        signal = x[ids].reshape(-1, 9)[offset : offset + 569 * 125]
                        world = shutil.copytree(initial, base / f"{policy}-{seed}")
                        summary["tests"][str(seed)] = run(
                            policy, p, signal, folder, world, summary, paths
                        )
                    doc["tests"][policy]["rows"].append(summary)
            print("completed", p + 1, flush=True)
    for name, item in doc["tests"].items():
        item["totals"] = summarize(item["rows"], name, prior, watch)
        print(name, item["totals"]["online"])
        for s, stats in item["totals"]["frozen"].items():
            print(
                s,
                *[
                    stats[k]
                    for k in (
                        "hit",
                        "wrong_wake",
                        "completed",
                        "wrong_move",
                        "median_ms",
                        "p95_ms",
                        "not_taught",
                    )
                ],
            )
    audit(doc, prior, watch)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
