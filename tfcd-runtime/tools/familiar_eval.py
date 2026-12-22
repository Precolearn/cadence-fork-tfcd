"""Familiarity paired with the same unmodified teaching decisions and notification policy."""

import argparse
import json
from collections import Counter
from pathlib import Path

import delta_eval as delta
import familiar_ref as ref
import natural_eval as ne
import natural_source as ns
import notice_eval
import numpy as np
import optional_eval

from tfcd.artifacts import digest
from tfcd.journal import journal
from tfcd.live import Live
from tfcd.notices import Notices
from tfcd.pulse import Memory, excerpt
from tfcd.trace import ensure

PROTOCOL = Path(__file__).resolve().parents[1] / "research/FAMILIAR_PROTOCOL.md"
MODE = "transfer_active"


def header(short=False):
    return dict(
        schema="tfcd.familiar.short.v1" if short else "tfcd.familiar.v1",
        protocol=digest(PROTOCOL.with_name("SHORT_PROTOCOL.md") if short else PROTOCOL),
        dataset=ns.SHA,
        physical_authority=False,
        real_time=False,
        mode=MODE,
    )


def experiment(rec, folder, old, teach, short):
    secs, _ = ns.valid_seconds(rec.mask)
    p = rec.info["person"]
    notices = Notices("cautious")
    signals = bytearray()
    grades = bytearray()
    history = []
    alerts = []
    number = 0
    with journal(folder) as tape:
        ensure(tape.current.digest == old["initial"], "wrong opening memory")
        reader = Live(tape, learn=teach, familiar=True, incremental=True, short=short)
        oracle = ref.Replay(Memory.load(tape), short=short)
        for i in np.flatnonzero(rec.mask == ns.ALL).tolist():
            item = reader.accept(rec.frame(i))
            if not item:
                continue
            notice = notices.apply(item)
            if item["event"] == "gap":
                oracle.windows.clear()
                continue
            ensure(
                item["at_ns"] == ns.stamp(rec.info["first"], i)
                and item["sha256"] == tape.current.digest
                and secs[number] == i,
                "wrong accepted example",
            )
            code = excerpt(rec.x[i - 24 : i + 1])
            ref.compare(item, oracle.push(code))
            signals.extend(code.astype("<i2").tobytes())
            grades.extend(ref.letter(item["familiarity"], ns.CODES))
            if notice["notice"]:
                alerts.append([(i + 1) * 40, ns.CODES[notice["notice"]]])
            number += 1
            if q := item.get("question"):
                end = ((q["end_ns"] // ns.TICK) - rec.info["first"] + 1) // 4 - 1
                ensure(
                    teach and end <= i and ns.stamp(rec.info["first"], end) == q["end_ns"],
                    "question timing",
                )
                k = ns.lesson(rec.y, end)
                result = reader.accept(dict(answer=q["token"], word=ns.NAMES[k]))
                notices.apply(result)
                history.append([i, end, k, tape.current.digest])
                oracle = ref.Replay(Memory.load(tape), short=short)
        ensure(
            number == len(secs) and history == old["questions"] and tape.current.digest == old["final"],
            "different question set or memory",
        )
    return dict(person=p, codes=ns.pack(signals), decisions=ns.pack(grades), alerts=alerts)


def check_person(record, info, source, base, train, examples, optional, count, reasons, prior_five):
    p = info["person"]
    ensure(p == record["person"] == base["person"], "wrong person")
    y, mask = ns.recover(info, optional=optional)
    secs, _ = ns.valid_seconds(mask)
    n = len(secs)
    codes = np.frombuffer(ns.unpack(record["codes"], n * 72), dtype="<i2").reshape(n, 36)
    ensure(codes.min() >= -1280 and codes.max() <= 1280, "code range")
    decisions = ns.unpack(record["decisions"], 3 * n)
    known, receipt = delta.seed_memory(source, p, MODE, examples)
    ensure(receipt.digest == train["initial"], "training start does not match")

    def add(prior, question):
        _, end, k, sha = question
        check = delta.update(known, prior, ns.NAMES[k], examples[p, end])
        ensure(check.digest == sha, "bad lesson")
        return check

    if optional:
        for q in train["questions"]:
            receipt = add(receipt, q)
        ensure(not base["questions"], "optional received labels")
    ensure(base["initial"] == receipt.digest, "different session")
    short = prior_five is not None
    if short:
        ensure(
            record["codes"] == prior_five["codes"] and record["person"] == prior_five["person"],
            "changed time line",
        )
        full_votes = ns.unpack(prior_five["decisions"], 3 * n)
    oracle = ref.Replay(known, short=short)
    changes = {q[0]: q for q in base["questions"]}
    rows = []
    last = -1
    for j, (t, v, old) in enumerate(zip(secs, codes, ne.rows(base["windows"], n), strict=True)):
        gap = t != last + 25
        if gap:
            oracle.windows.clear()
        outcome = oracle.push(v)
        if short and outcome["seconds"] == 5:
            ensure(
                decisions[3 * j : 3 * j + 3] == full_votes[3 * j : 3 * j + 3],
                "inconsistent mature decision",
            )
        raw = ns.CODES[outcome["primary"]]
        level = outcome["raw_strength"]
        ensure(
            (raw, level) == old[:2] and ref.letter(outcome, ns.CODES) == decisions[3 * j : 3 * j + 3],
            "wrong five-second assessment or different original guess",
        )
        reasons[outcome["reason"]] += 1
        keep = outcome["reason"] == "supported"
        word = raw if keep else -1
        kind = int(y[(t + 1) * 4 - 1])
        if kind > 0:
            for method, k in (("before", raw), ("after", word)):
                value = "right" if k == kind else "silent" if k <= 0 else "wrong"
                count[method + "_" + value] += 1
        rows.append(notice_eval.Sample((t + 1) * 40, word, level if keep else 0, receipt.digest, gap))
        if t in changes:
            q = changes[t]
            end = q[1]
            position = np.searchsorted(secs, end)
            ensure(
                position >= 4
                and position <= j
                and secs[position] == end
                and np.array_equal(examples[p, end][0], codes[position - 4 : position + 1]),
                "different selected signal",
            )
            receipt = add(receipt, q)
            oracle = ref.Replay(known, short=short)
        last = t
    ensure(receipt.digest == base["final"], "different final memory")
    traces = notice_eval.decisions(rows, ns.NAMES)
    ensure(traces["cautious"] == record["alerts"], "different live notices")
    truth = [(a * 10, b * 10, k) for a, b, k in ns.intervals(y)]
    return p, rows, traces, truth, set(ns.NAMES) - {0}


def recompute(doc, quality, training, optional, encoded, prior, five=None):
    ensure(doc["header"] == header(five is not None), "different paired trial")
    if five is not None:
        ensure(five["header"] == header(), "wrong full reference")
    lessons = delta.lessons(encoded, training, quality)
    modes = training["modes"][MODE]["rows"]
    out = {}
    for name in ("natural", "optional"):
        extra = name == "optional"
        count, reasons = Counter(), Counter()
        people = optional["people"] if extra else quality["people"]
        inputs = []
        for idx, (record, part) in enumerate(zip(doc[name], people, strict=True)):
            info = part["info"] if extra else part
            train = modes[info["person"] - 1]
            base = part["modes"][MODE] if extra else train
            inputs.append(
                check_person(
                    record,
                    info,
                    quality,
                    base,
                    train,
                    lessons,
                    extra,
                    count,
                    reasons,
                    five[name][idx] if five is not None else None,
                )
            )
        totals = notice_eval.group(inputs)
        out[name] = dict(
            reasons=dict(reasons),
            classification=dict(count),
            after=totals,
            before=prior[name][MODE]["totals"]["cautious"],
        )
    return out


def audit(doc, *args):
    ensure(doc["summary"] == recompute(doc, *args), "changed familiar results")


def trial(path, root, quality, training, optional, short):
    ensure(digest(path) == ns.SHA, "wrong PAMAP2")
    root.mkdir(mode=0o700)
    records = list(ns.read(path))
    ensure(ns.describe(records) == quality, "source mismatch")
    doc = dict(header=header(short), natural=[], optional=[])
    for rec, base in zip(records, training["modes"][MODE]["rows"], strict=True):
        p = rec.info["person"]
        folder = root / str(p)
        ne.teach_start(folder, ne.donors(quality["people"], p), records)
        doc["natural"].append(experiment(rec, folder, base, True, short))
        print("learned", p, flush=True)
    for rec, part in zip(optional_eval.read(path), optional["people"], strict=True):
        p = rec.info["person"]
        ensure(rec.info == part["info"], "different optional recording")
        doc["optional"].append(experiment(rec, root / str(p), part["modes"][MODE], False, short))
        print("reviewed", p, flush=True)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--compare-five", type=Path)
    for name in ("archive", "quality", "training", "optional", "encoded", "notices"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    inputs = [
        json.loads(a.read_bytes())
        for a in (args.quality, args.training, args.optional, args.encoded, args.notices)
    ]
    if args.compare_five:
        inputs.append(json.loads(args.compare_five.read_bytes()))
    doc = trial(args.source, args.archive, *inputs[:3], args.compare_five is not None)
    doc["summary"] = recompute(doc, *inputs)
    with (args.archive / "familiar.json").open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    for k, v in doc["summary"].items():
        print(k, v["classification"], v["after"]["totals"]["cautious"])
