"""Closed simulated loop with held-back 25 Hz data. No commands leave the simulator."""

import argparse
import hashlib
import itertools
import json
import tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from field_eval import LABELS, SHA, episode
from stream_eval import signals

from tfcd.artifacts import digest
from tfcd.field import BATCH
from tfcd.field_stream import FieldStream
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.response import Listener
from tfcd.trace import ensure

MOVES = {"右": (1, 0), "左": (-1, 0), "上": (0, 1), "下": (0, -1)}
PATHS = list(itertools.product(MOVES, repeat=2))


def segment(stream, raw, start):
    for t, row in enumerate(raw.tolist()):
        msg = dict(at_ns=(start + t) * 40000000, torso=row[:3], arm=row[3:6], leg=row[6:9])
        data = stream.accept(msg)
        if t < 124:
            ensure(data is None or (t == 0 and data["event"] == "gap"), "unexpected early output")
    ensure(data is not None and data["event"] == "observation", "expected observation")
    return data


def study_memory(x, p, sensor, mind):
    h = hashlib.sha256()
    with journal(sensor) as disk:
        learner = FieldStream(disk, triple=True, deferred=True)
        n = 0
        for groups, _, _, _ in episode(p, 200):
            for ids in groups:
                for j in ids:
                    data = segment(learner, x[j], 125 * n)
                    n += 1
                q = data["question"]
                chosen = int(ids[(q["clip"] - 1) % BATCH])
                h.update(chosen.to_bytes(2, "little"))
                learner.accept({"answer": q["token"], "word": LABELS[chosen // 60]})
        ensure(learner.book.lessons == 57, "sensor budget")
        signature = disk.current.digest
    return teach_lab(p, mind), h.hexdigest(), signature


def teach_lab(p, mind):
    rng = np.random.default_rng([p, 5009])
    names = rng.permutation(LABELS)[:8].tolist()
    lessons = {k: PATHS[j] for k, j in zip(names, rng.permutation(16)[:8], strict=True)}
    with journal(mind) as disk:
        lab = Lab(disk, 200 + p)
        lab.train("track")
        for word, steps in lessons.items():
            route = lab.reply("如果 " + " ".join(steps))
            done = lab.walk(route["trial"], word)
            ensure(
                done["kind"] == "walk" and lab.mind.routines[word].moves() == [MOVES[d] for d in steps],
                "teaching path",
            )
    return lessons


def trial(z, p, tmp, allow_setup=False):
    x = signals(z, p)
    sensor, mind = tmp / "sensors", tmp / "world"
    initialize(sensor)
    initialize(mind)
    paths, q, signature = study_memory(x, p, sensor, mind)
    groups = np.arange(19 * 60).reshape(19, 60)[:, 30:].reshape(-1, 3)
    rng = np.random.default_rng([p, 3817])
    rows = []
    with journal(sensor) as source, journal(mind) as target:
        receiver = FieldStream(source, triple=True, deferred=True)
        lab = Lab(target, 200 + p)
        listener = Listener(lab, 128, allow_setup=allow_setup)
        ensure(lab.mind.live is None and source.current.digest == signature, "fresh stream")
        for n, idx in enumerate(rng.permutation(len(groups))):
            ids = groups[idx]
            expected = LABELS[ids[0] // 60]
            known = expected in paths
            votes = []
            outputs = []
            for t, j in enumerate(ids):
                msg = segment(receiver, x[j], n * 400 + t * 125)
                if t == 0:
                    listener.reset()
                votes.append(msg["agreement"])
                triggered = listener.feed(msg)
                if triggered is not None and triggered["triggered"]:
                    outputs.append(triggered)
                ensure(not triggered or triggered["status"] != "limit", "session budget exhausted")
            ensure(len(outputs) <= 1, "repeated wake")
            one = next((w for w in votes if w in paths), None)
            double = next((w for a, w in itertools.pairwise(votes) if w == a and w in paths), None)
            outcome = outputs[0] if outputs else {}
            ensure(double == outcome.get("word"), "wake mismatch")
            moved = outcome.get("moved", False)
            identity = outcome.get("world")
            if moved:
                w, d, clip, task = lab.mind.responses[-1]
                ensure(clip in (n * 3 + 2, n * 3 + 3), "wrong observation index")
                ensure(w == double and d == signature and task.source == identity, "wrong provenance")
                ensure(
                    task.moves() == [MOVES[k] for k in paths[w]]
                    and task.path == tuple(outcome["executed"]),
                    "wrong simulation",
                )
            rows.append(
                dict(
                    episode=int(idx),
                    known=known,
                    expected=expected,
                    votes=votes,
                    one=one,
                    selected=double,
                    status=outcome.get("status", "idle"),
                    world=identity,
                    moved=moved,
                    steps=outcome.get("observed", 0),
                    survey=outcome.get("extra", 0),
                    setup=len(outcome.get("setup", [])),
                )
            )
        ensure(source.current.digest == signature, "test trained sensor memory")
        saved = target.current.digest
        peak = len(target.current.encode())
    with journal(mind) as disk:
        reopened = Lab(disk, 200 + p)
        responses = reopened.mind.responses
        ensure(
            len(responses) == min(sum(r["moved"] for r in rows), 24) and disk.current.digest == saved,
            "response persistence",
        )
        if responses:
            text = reopened.reply("上次感應")["text"]
            ensure(responses[-1][0] in text and signature[:12] in text, "recall mismatch")
    return dict(
        person=p + 1,
        paths=paths,
        questions=q,
        sensor=signature,
        events=rows,
        retained=len(responses),
        final_size=peak,
        sha256=saved,
    )


def summary(rows):
    counts = Counter()
    for item in rows:
        bindings = item["paths"]
        ensure(
            len(bindings) == 8 and len({tuple(v) for v in bindings.values()}) == 8, "one-to-one lessons"
        )
        ensure(sorted(r["episode"] for r in item["events"]) == list(range(190)), "all episodes")
        retained = 0
        for event in item["events"]:
            idx = event["episode"]
            name = LABELS[idx // 10]
            votes = event["votes"]
            ensure(
                len(votes) == 3 and event["expected"] == name and event["known"] == (name in bindings),
                "bad reference",
            )
            one = next((w for w in votes if w in bindings), None)
            chosen = next((b for a, b in itertools.pairwise(votes) if a == b and b in bindings), None)
            ensure(event["one"] == one and event["selected"] == chosen, "bad activation")
            moved = event["moved"]
            ensure(
                moved == (event["status"] == "performed")
                and (event["status"] == "idle") == (chosen is None),
                "wrong execution",
            )
            retained += int(moved)
            if name in bindings:
                counts["positive"] += 1
                counts["single_correct"] += int(one == name)
                counts["single_wrong"] += int(one is not None and one != name)
                if chosen is None:
                    counts["missed"] += 1
                elif chosen != name:
                    counts["wrong_cue"] += 1
                    counts["wrong_movement"] += int(moved)
                elif not moved:
                    counts["not_completed"] += 1
                else:
                    counts["completed"] += 1
            else:
                counts["negative"] += 1
                counts["single_false"] += int(one is not None)
                counts["false_wake"] += int(chosen is not None)
                counts["false_move"] += int(moved)
            if chosen:
                ensure(event["world"] in ("track", "gear", "tanks"), "unknown environment")
                counts[event["world"]] += 1
                counts["moves"] += int(moved)
                counts["observed"] += event["steps"]
                counts["survey"] += event["survey"]
                prep = event.get("setup", 0)
                ensure(
                    0 <= prep <= 14 and prep + event["survey"] + 2 * int(moved) <= 16, "reaction budget"
                )
                if prep:
                    counts["repositioned"] += 1
                    counts["setup_steps"] += prep
        ensure(item["retained"] == min(24, retained), "bad response records")
    return dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dsads", type=Path)
    p.add_argument("stream", type=Path)
    p.add_argument("--allow-setup", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ensure(digest(args.dsads) == SHA, "source digest")
    previous = json.loads(args.stream.read_bytes())
    rows = []
    with ZipFile(args.dsads) as z:
        for i in range(8):
            with tempfile.TemporaryDirectory() as folder:
                row = trial(z, i, Path(folder), args.allow_setup)
            earlier = previous["rows"][i]
            ensure(
                row["sensor"] == earlier["journal"] and row["questions"] == earlier["questions"],
                "changed teacher",
            )
            rows.append(row)
            print(i + 1, summary([row]), flush=True)
    doc = dict(
        schema="tfcd.response.v1",
        protocol="RESPONSE_PROTOCOL.md",
        dataset=SHA,
        real_time=False,
        physical_authority=False,
        allow_setup=args.allow_setup,
        rows=rows,
        totals=summary(rows),
    )
    with args.output.open("x", encoding="utf8") as f:
        print(
            json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
            file=f,
        )
    print(doc["totals"])


if __name__ == "__main__":
    main()
