"""Independently replay the clocked decisions, revisions, physical order and both clocks."""

import argparse
import json
import lzma
from pathlib import Path

import motion_trial as trial
import numpy as np
import pace_clock
import scout_eval as study

from tfcd.artifacts import digest, write
from tfcd.grove import CHUNK
from tfcd.journal import Record
from tfcd.motion_data import foundation
from tfcd.motion_stream import packed, unpack
from tfcd.scout import Reader, choose
from tfcd.trace import ensure

P = trial.PERIOD
NS = trial.NS
LABELS = study.NAMES


def read(p):
    return json.loads(p.read_bytes())


def stats(values, bound=P):
    x = sorted(map(int, values))
    ensure(x and x[0] >= 0, "negative or empty timing sample")

    def q(fraction):
        return x[(len(x) * fraction + 999) // 1000 - 1]

    return dict(
        n=len(x),
        total=sum(x),
        p50=q(500),
        p99=q(990),
        p999=q(999),
        high=x[-1],
        over=sum(k > bound for k in x),
    )


def delays(seq):
    return {key: stats(seq[:, j]) for j, key in enumerate(("post", "entry", "return", "finish"))}


def times(path, n):
    m = np.frombuffer(lzma.decompress(path.read_bytes()), dtype="<i8").reshape(n, 4)
    ensure(
        np.all(np.diff(m, axis=1) >= 0)
        and np.all(m[1:, 1] >= m[:-1, 3])
        and np.all(np.diff(m[:, 0]) >= 0),
        "reversed motion timing",
    )
    d = m - np.arange(n, dtype=np.int64).reshape(n, 1) * P
    ensure(np.all(d >= 0), "early motion handling")
    return m, d


def signature(reader, record):
    return dict(
        sha256=record.digest,
        tick=record.tick,
        examples=len(reader.lessons),
        words=list(reader.forest.words),
        transfer=True,
        physical_authority=False,
    )


def load_reference(archive, prior):
    with lzma.open(archive / "trials.xz") as f:
        data = json.loads(f.readline())
        log = json.loads(f.readline())
        ensure(not f.read(1), "extra reference lines")
    ensure(
        prior["inputs"] == study.code(data) and prior["traces"] == study.code(log),
        "different reference archive",
    )
    answers = {row[1]: row[4] for row in log if row[0] == "active" and len(row) == 6}
    return {s["info"]["person"]: (s, answers[s["info"]["person"]]) for s in data["streams"]}


def base():
    r = Reader.build(foundation())
    empty = Record(0, 0, 0, bytes(32), b"")
    return r, Record(1, 0, 1, bytes.fromhex(empty.digest), packed(r))


def replay(path, part, ref, log, m, reader, record, pilot):
    data = json.loads(lzma.decompress((path / "events.xz").read_bytes()))
    rows, answers, submissions = data["events"], data["replies"], data["submissions"]
    names = data["labels"]
    window = slice(80, 120) if pilot else slice(None)
    x = ref["x"][window]
    ensure(part["tag"] == ref["info"] and names == ref["y"][window], "different source records")
    ensure(
        part["seconds"] == len(rows) == len(x) == len(names) and len(m) == len(x) * 25, "motion timeline"
    )
    ensure(
        part["before"] == signature(reader, record) and part["from_tree"] == study.vote_digest(reader),
        "unearned carryover",
    )
    ensure(part["asks"] == len(answers) == len(submissions), "lost reply")
    due = None
    batch = ()
    labels, votes, questions, writes = [], [], [], []
    held = skips = 0

    def switch():
        nonlocal record, reader, due
        _, new_reader, new_record = due
        reader, record = new_reader, new_record
        due = None

    for i, (t, evt) in enumerate(rows):
        last = i * 25 + 24
        ensure(m[last, 1] <= t <= m[last, 2], "observation outside receiving interval")
        if due and due[0] <= t:
            switch()
        item = reader.observe(tuple(x[i]), i * NS)
        y = item.outcome
        labels.append(y.label)
        votes.append([y.certain, y.rival])
        ensure(
            {k: v for k, v in evt.items() if k != "question"}
            == dict(
                event="observation",
                from_ns=i * NS,
                through_ns=i * NS + 24 * P,
                guess=y.label,
                top=y.certain,
                second=y.rival,
                sha256=record.digest,
                physical_authority=False,
            ),
            "unexpected prediction or memory version",
        )
        if due:
            held += 1
        else:
            batch = (*batch, item)
        if len(batch) < CHUNK:
            ensure("question" not in evt, "question before complete block")
            continue
        pos = len(questions)
        receipt = choose(batch, reader.lessons)
        chosen = batch[receipt.slot]
        j = chosen.at_ns // NS
        ensure(
            evt.get("question")
            == dict(
                slot=receipt.slot,
                from_ns=j * NS,
                guess=chosen.outcome.label,
                reasons=dict(
                    difference=receipt.novelty,
                    neighborhood=receipt.spread,
                    margin=receipt.votes,
                    score=receipt.score,
                ),
            ),
            "changed question",
        )
        issue, selected, value, began = submissions[pos]
        end, origin, result = answers[pos]
        ensure(
            last == issue
            and j == origin == selected <= i
            and value == names[j]
            and m[last, 2] <= began <= m[last, 3]
            and began <= end <= part["duration_ns"],
            "invalid reply window",
        )
        batch = ()
        if value > 0:
            word = LABELS[value]
            update = reader.learned(chosen, word)
            new = Record(
                record.generation + 1, 0, record.tick + 1, bytes.fromhex(record.digest), packed(update)
            )
            ensure(
                result
                == dict(
                    event="learned",
                    reset_questions=0,
                    word=word,
                    from_ns=j * NS,
                    prior=chosen.outcome.label,
                    replayed=update.forest.vote(chosen.code).label,
                    **signature(update, new),
                ),
                "wrong teacher or persistent model",
            )
            writes.append(end - began)
            due = (end, update, new)
        else:
            skips += 1
            ensure(
                result == dict(event="skipped", **signature(reader, record)) and end <= m[last, 3],
                "skip became a lesson",
            )
        questions.append([i, j, value, study.vote_digest(due[1] if due else reader)])
    if due:
        switch()
    ensure(
        len(answers) == len(questions)
        and part["after"] == signature(reader, record)
        and part["to_tree"] == study.vote_digest(reader),
        "lost published lesson",
    )
    ensure(
        (path / "memory.bin").read_bytes() == record.data and unpack(record.data) == reader,
        "recovery disagreement",
    )
    delta = None
    if not pilot:
        actual = {row[0]: row[1:] for row in questions}
        expected = {row[0]: row[1:] for row in log["queries"]}
        delta = dict(
            labels=sum(a != b for a, b in zip(labels, log["pred"], strict=True)),
            votes=sum(a != b for a, b in zip(votes, log["votes"], strict=True)),
            questions=sum(actual.get(i) != expected.get(i) for i in actual.keys() | expected.keys()),
        )
    result = dict(
        score=study.count(names, labels), advance=held, skips=skips, lessons=len(writes), changed=delta
    )
    return reader, record, result, writes


def analyze(folder, prior, baseline, pilot):
    run = read(folder / "record.json")
    cfg = trial.settings(pilot, False)
    ensure(
        run["config"] == cfg
        and run["sources"] == trial.files()
        and run["dataset"] == trial.motion_source.SHA,
        "wrong motion trial",
    )
    lookup = load_reference(baseline, prior)
    delay = []
    replies = []
    approvals = []
    clocks = []
    rows, metadata = pace_clock.stamps(folder / "clock-windows.log")
    rows, tail = rows[:-1], rows[-1][1]
    ensure(
        (folder / "motion.log").read_text().splitlines() == [r[1] for r in rows] + [tail],
        "motion logs differ",
    )
    beat = cfg["beat"]
    changes = []
    reader, record = base()
    pos = 0
    for person, part in zip(cfg["people"], run["parts"], strict=True):
        directory = folder / str(person)
        ensure(part["person"] == person and part == read(directory / "run.json"), "wrong subject")
        ensure(
            part["files"]
            == {k: digest(directory / k) for k in ("elapsed.xz", "events.xz", "memory.bin")},
            "archive changed",
        )
        n = part["rows"]
        m, d = times(directory / "elapsed.xz", n)
        ensure(
            int(m[-1, 3]) <= part["duration_ns"]
            and 0 <= part["max_wait_ns"] <= max(m[:, 1] - m[:, 0])
            and 1 <= part["peak"] <= 4,
            "invalid input occupancy",
        )
        prev = None
        local = []
        for limit in range(0, n, beat):
            stop = min(limit + beat, n)
            host, line = rows[pos]
            pos += 1
            prefix, p, done, total, guest, events, q, served = line.split()
            ensure(
                prefix == "beat"
                and (int(p), int(done), int(total), int(guest), int(events))
                == (person, stop, n, int(m[stop - 1, 3]), stop // 25),
                "damaged motion heartbeat",
            )
            ensure(0 <= int(q) - int(served) <= 1 and int(q) <= stop // 500, "clock question count")
            if prev:
                delta = host - prev[0] - (int(guest) - prev[1])
                local.append(delta)
            else:
                first = (host, int(guest))
            prev = (host, int(guest))
        ensure(
            int(q) == part["asks"] and sum(local) == prev[0] - first[0] - (prev[1] - first[1]),
            "clock drift lost",
        )
        clocks.append(
            dict(
                person=person,
                intervals=len(local),
                host_ns=prev[0] - first[0],
                guest_ns=prev[1] - first[1],
                difference_ns=sum(local),
                over=sum(abs(k) > P for k in local),
                max_abs=max(map(abs, local)),
            )
        )
        ref, log = lookup[person]
        reader, record, result, updates = replay(directory, part, ref, log, m, reader, record, pilot)
        if result["changed"] is not None:
            changes.append(result["changed"])
        result["person"] = person
        result["timing"] = delays(d)
        result["over_one_second"] = sum(t > NS for t in updates)
        result["teaching"] = stats(updates) if updates else None
        approvals.append(result)
        delay.append(d)
        replies.extend(updates)
    ensure(Record.decode((folder / "local" / "state").read_bytes()) == record, "final motion memory")
    shots = sum(p["rows"] for p in run["parts"])
    asks = sum(p["asks"] for p in run["parts"])
    ensure(len(rows) == pos and tail == f"complete {shots} {asks}", "missing last heartbeat")
    return dict(
        schema="tfcd.motion.clock.v1",
        run=run,
        pilot=pilot,
        frames=shots,
        questions=asks,
        learned=len(replies),
        timing=delays(np.vstack(delay)),
        switch=stats(replies),
        over_one_second=sum(t > NS for t in replies),
        results=approvals,
        score=study.aggregate([a["score"] for a in approvals]),
        mismatches={key: sum(row[key] for row in changes) for key in ("labels", "votes", "questions")}
        if changes
        else None,
        late_revisions=sum(r["advance"] for r in approvals),
        clocks=clocks,
        windows=metadata,
        source=digest(folder / "record.json"),
        host_log=digest(folder / "clock-windows.log"),
        motion_log=digest(folder / "motion.log"),
    )


def audit(doc, prior, pilot, folder=None, baseline=None):
    ensure(doc["schema"] == "tfcd.motion.clock.v1" and doc["pilot"] == pilot, "wrong mode")
    run = doc["run"]
    expected = trial.settings(pilot, False)
    total = 2000 if pilot else sum(t["seconds"] * 25 for t in prior["tags"])
    ensure(
        run["config"] == expected
        and doc["frames"] == total == sum(p["rows"] for p in run["parts"])
        and run["sources"] == trial.files(),
        "motion source mismatch",
    )
    ensure(
        doc["questions"]
        == sum(p["asks"] for p in run["parts"])
        == doc["learned"] + sum(p["skips"] for p in doc["results"]),
        "missing question",
    )
    ensure(doc["score"] == study.aggregate([p["score"] for p in doc["results"]]), "wrong activity counts")
    ensure(
        doc["learned"] == sum(p["lessons"] for p in doc["results"]) == doc["switch"]["n"],
        "missing revision",
    )
    for k, row in doc["timing"].items():
        ensure(
            row["n"] == total and row["high"] == max(d["timing"][k]["high"] for d in doc["results"]),
            "inconsistent maximum",
        )
        for name in ("total", "over"):
            ensure(
                row[name] == sum(d["timing"][k][name] for d in doc["results"]),
                "inconsistent measured delay",
            )
    for p, t, q, c in zip(expected["people"], run["parts"], doc["results"], doc["clocks"], strict=True):
        ensure(
            p == t["person"] == q["person"] == c["person"]
            and c["difference_ns"] == c["host_ns"] - c["guest_ns"],
            "wrong clock pairing",
        )
        ensure(
            t["after"]["tick"] - t["before"]["tick"] == q["lessons"] and t["rows"] == t["seconds"] * 25,
            "inconsistent lesson count",
        )
    if not pilot and not any(doc["mismatches"].values()):
        reference = prior["online"]["active"]
        ensure(
            doc["score"] == reference["live"]
            and doc["questions"] == reference["questions"]
            and doc["learned"] == reference["taught"],
            "inconsistent offline comparison",
        )
        ensure(
            all(
                p["to_tree"] == r["revision"]
                for p, r in zip(run["parts"], reference["people"], strict=True)
            ),
            "different final memory",
        )
    if folder:
        ensure(doc == analyze(folder, prior, baseline, pilot), "motion record changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prior = read(args.baseline / "report.json")
    study.audit(prior, args.baseline, development=False, replay=False)
    result = analyze(args.trial, prior, args.baseline, args.pilot)
    audit(result, prior, args.pilot)
    print("Motion", result["frames"], result["questions"], result["learned"], result["mismatches"])
    print("Finish", result["timing"]["finish"])
    print("Switch", result["switch"], result["over_one_second"])
    print("Heartbeat max", max(c["max_abs"] for c in result["clocks"]))
    write(args.output, result)
