"""Scores for answers the system chose to make. Unknown means absent from the reader."""

import argparse
import json
import lzma
from collections import Counter
from itertools import pairwise
from pathlib import Path

import motion_source as source
import numpy as np
import scout_eval as se

from tfcd.artifacts import digest, write
from tfcd.grove import CHUNK
from tfcd.motion_data import foundation
from tfcd.scout import Reader, Teacher, choose, combine
from tfcd.support import Repetition, Witnesses
from tfcd.trace import ensure

NAMES = source.NAMES
FOLDS = ((5, 6), (7, 8), (9, 10), (11, 12))
RULES = ("raw", "v6", "v7", "v8", "v9", "repeat", "near", "both", "stable")
COLUMNS = (
    "total",
    "known",
    "unknown",
    "correct",
    "wrong",
    "intrusion",
    "mixed",
    "unmarked",
    "mixed_called",
    "unmarked_called",
    "invalid",
)
ORIGIN = Path(__file__).resolve().parents[1]


def files():
    changed = ["src/tfcd/support.py", "tools/support_eval.py", "research/SUPPORT_PROTOCOL.md"]
    return se.files() | {k: digest(ORIGIN / k) for k in changed}


def middle(indices, n):
    return [indices[(2 * j + 1) * len(indices) // (2 * n)] for j in range(n)] if len(indices) >= n else []


def read_origin(folder, development):
    with lzma.open(folder / "trials.xz") as z:
        data, trace = map(json.loads, z)
    report = se.read(folder / "report.json")
    ensure(
        report["traces"] == se.code(trace)
        and report["inputs"] == se.code(data)
        and report["sources"] == se.files()
        and report["development"] is development,
        "changed original inputs",
    )
    runs = {r[1]: r[4] for r in trace if r[0] == "active" and len(r) == 6}
    return se.timeline(data["streams"], source.FIT if development else source.HOLD), runs, report


def reference(reader, samples, names):
    """Batched distance check, using Python integers to recalculate the coordinate map."""

    def at(v):
        out = []
        for i, j in enumerate(v):
            if i % 10 >= 7:
                out.append(j // 32)
            else:
                n = j + 16
                shift = n.bit_length() - 1
                out.append(8 * shift + (n - (1 << shift)) * 8 // (1 << shift))
        return out

    p = combine(reader.teacher.donors, reader.lessons)
    start = len(p) - len(reader.lessons)
    query = np.asarray([at(c.code) for c in samples], dtype=np.int64)
    if not p:
        return [(None, None, None)] * len(samples)
    table = np.asarray([at(c) for _, c in p], dtype=np.int64)
    # Independent loop over axes using the identity |a-b| = max(a,b) - min(a,b).
    dif = np.zeros((len(samples), len(table)), dtype=np.int64)
    for left, right in zip(query.T, table.T, strict=True):
        a, b = left[:, None], right[None, :]
        dif += np.maximum(a, b) - np.minimum(a, b)
    words = np.asarray([names.index(w) for w, _ in p])
    answers = []
    for r, d in zip(samples, dif, strict=True):
        label = r.outcome.label
        if not label:
            answers.append((None, None, None))
            continue
        match = words == names.index(label)
        local = np.where(match[start:], d[start:], 10**9)
        idx = int(local.argmin()) if local.size and int(local.min()) < 10**9 else None
        rival = d[~match]
        answers.append(
            (int(local[idx]) if idx is not None else None, int(rival.min()) if len(rival) else None, idx)
        )
    return answers


class Session:
    def __init__(self, reader, names):
        self.reader = reader
        self.names = names
        self.witness = Witnesses(reader)
        self.previous = Repetition()
        self.accepted = Repetition()
        self.vocabulary = frozenset(self.names.index(w) for w in reader.forest.words)

    def decide(self, batch):
        expected = reference(self.reader, batch, self.names)
        out = []
        for c, known in zip(batch, expected, strict=True):
            s = self.witness.inspect(c)
            ensure(s[:3] == known, "a cited local example or a distance changed")
            y = c.outcome
            raw = self.names.index(y.label) if y.label else 0
            close = (
                s.nearest is not None
                and s.rival is not None
                and s.nearest < 100
                and 5 * s.nearest < 4 * s.rival
            )
            passed = bool(raw and close and y.certain >= 6)
            ensure(passed == s.accepts, "admission rule disagreement")
            twice = bool(self.previous.next(y.label))
            retained = bool(self.accepted.next(y.label if passed else None))
            allow = [True, *(y.certain >= n for n in range(6, 10)), twice, close, passed, retained]
            out.append(
                [
                    raw,
                    y.certain,
                    y.rival,
                    s.nearest,
                    s.rival,
                    s.lesson,
                    s.reason,
                    [raw if ok else 0 for ok in allow],
                ]
            )
        return out


def counts(rows):
    result = {}
    if not rows:
        return {m: dict.fromkeys(COLUMNS, 0) for m in RULES}
    actual = np.asarray([z[0] for z in rows])
    known = np.asarray([z[1] for z in rows], dtype=np.bool_)
    valid = np.asarray([z[2] for z in rows], dtype=np.bool_)
    answers = np.asarray([r[-1] for r in rows], dtype=int)
    ensure(
        answers.shape == (len(rows), len(RULES)) and not answers[~valid].any(), "invalid motion decisions"
    )
    new = (actual > 0) & ~known
    mixed = actual < 0
    missing = actual == 0
    for rule, v in zip(RULES, answers.T, strict=True):
        given = v > 0
        right = given & (v == actual)
        wrong = given & known & ~right
        ensure(not (right & ~known).any(), "unnamed class returned")
        result[rule] = dict(
            zip(
                COLUMNS,
                map(
                    int,
                    (
                        len(rows),
                        known.sum(),
                        new.sum(),
                        right.sum(),
                        wrong.sum(),
                        (given & new).sum(),
                        mixed.sum(),
                        missing.sum(),
                        (mixed & given).sum(),
                        (missing & given).sum(),
                        (~valid).sum(),
                    ),
                ),
                strict=True,
            )
        )
    return result


def combine_totals(parts):
    return {rule: {k: sum(x[rule][k] for x in parts) for k in COLUMNS} for rule in RULES}


def check(c):
    ensure(set(c) == set(RULES), "wrong answer policies")
    for t in c.values():
        ensure(
            set(t) == set(COLUMNS) and all(type(v) is int and v >= 0 for v in t.values()),
            "invalid counters",
        )
        ensure(
            t["known"] + t["unknown"] + t["mixed"] + t["unmarked"] == t["total"]
            and t["correct"] + t["wrong"] <= t["known"]
            and t["intrusion"] <= t["unknown"]
            and t["mixed_called"] <= t["mixed"]
            and t["unmarked_called"] <= t["unmarked"]
            and sum(
                t[i]
                for i in ("correct", "wrong", "intrusion", "mixed_called", "unmarked_called", "invalid")
            )
            <= t["total"],
            "inconsistent score denominators",
        )
        for i in ("known", "unknown", "unmarked", "mixed", "total", "invalid"):
            ensure(t[i] == c["raw"][i], "different samples between policies")
    for fmt in (
        ("raw", "v6", "v7", "v8", "v9"),
        ("v6", "both", "stable"),
        ("raw", "near", "both"),
        ("raw", "repeat", "stable"),
    ):
        for a, b in pairwise(fmt):
            ensure(
                all(c[b][i] <= c[a][i] for i in COLUMNS),
                "an admission rule changed the original decision",
            )


def trials(reader, info, x, y, previous=None):
    rows = []
    decisions = []
    run = Session(reader, NAMES)
    for j in range(0, len(x), CHUNK):
        batch = tuple(reader.observe(v, j + i) for i, v in enumerate(x[j : j + CHUNK]))
        result = run.decide(batch)
        for c, row, k in zip(batch, result, y[j : j + CHUNK], strict=True):
            rows.append([k, k in run.vocabulary, True, *row])
            if previous:
                ensure(
                    previous["pred"][c.at_ns] == c.outcome.label
                    and previous["votes"][c.at_ns] == row[1:3],
                    "different pre-teaching votes",
                )
        if previous and len(batch) == CHUNK:
            slot = choose(batch, reader.lessons).slot
            idx = j + slot
            k = y[idx]
            if k > 0:
                reader = reader.learned(batch[slot], NAMES[k])
                run = Session(reader, NAMES)
            decisions.append([j + CHUNK - 1, idx, k, se.vote_digest(reader)])
    if previous:
        ensure(decisions == previous["queries"], "different order or contents of teaching")
    summary = dict(
        person=info["person"],
        score=counts(rows),
        trace=se.code(rows),
        asked=len(decisions),
        revised=se.vote_digest(reader),
    )
    check(summary["score"])
    return reader, summary, rows


def training(data, hold):
    anchors = foundation().landmarks
    selected = []
    lessons = []
    for tag, x, y in data:
        for k in range(1, len(NAMES)):
            if k in hold:
                continue
            slots = middle([j for j, v in enumerate(y) if v == k], 4)
            ensure(len(slots) == 4, "missing development examples")
            for t in slots:
                selected.append([tag["person"], t, k])
                lessons.append((NAMES[k], anchors.transform(x[t])))
    return Reader.build(Teacher((), anchors), tuple(lessons)), selected


def evaluate(dev, test, out=None):
    snapshot = files()
    old, questions, first = read_origin(dev, True)
    unseen, retained, second = read_origin(test, False)
    prefix = dict(
        schema="tfcd.motion.support.v1",
        files=snapshot,
        inputs=[first["inputs"], second["inputs"]],
        rules=list(RULES),
    )
    groups = {}
    for mode, streams in (
        ("development", old),
        ("active", unseen),
        *((str(k + 1), unseen) for k in range(len(FOLDS))),
    ):
        live = not mode.isnumeric()
        if live:
            reader, selected = Reader.build(foundation()), []
        else:
            reader, selected = training(old, FOLDS[int(mode) - 1])
        people = []
        path = out / (mode + ".xz") if out else None
        record = []
        for info, x, y in streams:
            query = (
                (questions if mode == "development" else retained).get(info["person"]) if live else None
            )
            ensure(bool(query) == live, "missing teaching reference")
            reader, p, rows = trials(reader, info, x, y, query)
            people.append(p)
            record.append(rows)
        score = combine_totals([p["score"] for p in people])
        check(score)
        groups[mode] = dict(people=people, teaching=selected, score=score, trace=se.code(record))
        if path:
            with lzma.open(path, "xb", preset=0) as file:
                file.write(se.dump(record))
    result = dict(
        **prefix, groups=groups, withheld=combine_totals([groups[str(k + 1)]["score"] for k in range(4)])
    )
    ensure(snapshot == files(), "unexpected source modification")
    return result


def audit(doc, development, earlier, folder=None, replay=False):
    groups = doc["groups"]
    ensure(
        doc["schema"] == "tfcd.motion.support.v1"
        and doc["rules"] == list(RULES)
        and doc["files"] == files()
        and doc["inputs"] == [development["inputs"], earlier["inputs"]]
        and set(groups) == {"development", "active", "1", "2", "3", "4"},
        "wrong motion inputs",
    )
    for mode, item in groups.items():
        record = None
        if folder:
            with lzma.open(folder / (mode + ".xz")) as f:
                record = json.load(f)
            ensure(
                se.code(record) == item["trace"] and len(record) == len(item["people"]),
                "altered prediction trace",
            )
        prior = development if mode == "development" else earlier
        live = not mode.isnumeric()
        if live:
            ensure(not item["teaching"], "unexpected extra teaching")
        else:
            excluded = FOLDS[int(mode) - 1]
            selected = item["teaching"]
            expected = {(p, k): 4 for p in source.FIT for k in range(1, len(NAMES)) if k not in excluded}
            ensure(
                Counter((p, k) for p, _, k in selected) == expected
                and len({(p, j) for p, j, _ in selected}) == 120,
                "changed demonstrations",
            )
        for i, (part, tag, old) in enumerate(
            zip(item["people"], prior["tags"], prior["online"]["active"]["people"], strict=True)
        ):
            check(part["score"])
            raw = part["score"]["raw"]
            ensure(
                part["person"] == tag["person"]
                and raw["total"] == tag["seconds"]
                and raw["invalid"] == 0
                and len(part["trace"]) == len(part["revised"]) == 64,
                "different person or coverage",
            )
            if live:
                ensure(
                    old["live"]["correct"] == raw["correct"]
                    and old["live"]["wrong"] == raw["wrong"] + raw["intrusion"]
                    and old["questions"] == part["asked"]
                    and old["revision"] == part["revised"],
                    "changed active history",
                )
            else:
                ensure(
                    part["asked"] == 0 and part["revised"] == item["people"][0]["revised"],
                    "frozen fold learned",
                )
            if record:
                ensure(
                    se.code(record[i]) == part["trace"] and counts(record[i]) == part["score"],
                    "changed person summary",
                )
        ensure(
            item["score"] == combine_totals([r["score"] for r in item["people"]]), "changed group score"
        )
    check(doc["withheld"])
    ensure(
        doc["withheld"] == combine_totals([groups[str(i)]["score"] for i in range(1, 5)]),
        "wrong fold aggregate",
    )
    if folder:
        ensure(se.read(folder / "report.json") == doc, "wrong report for traces")
        if replay:
            ensure(
                evaluate(folder.parent / "dev", folder.parent / "1") == doc,
                "corroboration replay changed",
            )


def show(report):
    for name, group in (
        ("development", report["groups"]["development"]["score"]),
        ("active", report["groups"]["active"]["score"]),
        ("withheld", report["withheld"]),
    ):
        print(name, group["raw"]["known"], group["raw"]["unknown"])
        for m, row in group.items():
            print(
                m, *(row[k] for k in ("correct", "wrong", "intrusion", "unmarked_called", "mixed_called"))
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("development", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(mode=0o700)
    report = evaluate(args.development, args.previous, args.folder)
    write(args.folder / "report.json", report)
    audit(
        report,
        se.read(args.development / "report.json"),
        se.read(args.previous / "report.json"),
        args.folder,
    )
    show(report)
