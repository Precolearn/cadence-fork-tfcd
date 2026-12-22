"""Apply frozen abstention rules to previously unseen REALDISP subjects and sensors."""

import argparse
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import displacement_source as raw
import numpy as np
import scout_eval as fmt
import support_eval as support

from tfcd.artifacts import digest, write
from tfcd.scout import Reader, Teacher
from tfcd.trace import ensure

KINDS = ("ideal", "self", "mutual")
MODE = ("axes", "neutral")
SLOTS = 4
MATRIX = tuple(layout + "-" + mode for layout in raw.SITES for mode in MODE)
TAGS = ("missing", "mixed", *(str(q) for q in raw.LABELS))
AXES = (7, 8, 9, 17, 18, 19, 27, 28, 29)
NO_ANSWER = [0, 0, 0, None, None, None, "invalid", [0] * len(support.RULES)]


def sources():
    return support.files() | {
        k: digest(support.ORIGIN / k)
        for k in (
            "tools/displacement_eval.py",
            "tools/displacement_source.py",
            "research/DISPLACEMENT_LAYOUT.md",
            "research/DISPLACEMENT_TIME.md",
        )
    }


def features(page, method):
    layout, mode = method.split("-")
    x = page.codes[layout].copy()
    if mode == "neutral":
        x[:, AXES] = 0
    return x, page.problems[layout] == 0


def teaching(pages, method):
    lessons = []
    chosen = []
    shortages = []
    for name in raw.DEVELOPMENT:
        p = pages[name]
        x, ok = features(p, method)
        for k in raw.SUPERVISED:
            valid = np.flatnonzero((p.labels == k) & ok).tolist()
            slots = support.middle(valid, SLOTS)
            if not slots:
                shortages.append([name, k, len(valid)])
            for i in slots:
                chosen.append([name, i, k])
                lessons.append((raw.NAMES[k], tuple(x[i].tolist())))
    reader = Reader.build(Teacher(), tuple(lessons))
    return reader, dict(
        selected=chosen,
        short=shortages,
        digest=fmt.vote_digest(reader),
        words=[raw.NAMES.index(w) for w in reader.forest.words],
    )


def evaluate(reader, page, method):
    # No true label is consulted until all samples in this file have been decided.
    x, valid = features(page, method)
    result = [NO_ANSWER for _ in range(len(x))]
    session = support.Session(reader, raw.NAMES)
    step = 0
    while step < len(x):
        if not valid[step]:
            session.previous.clear()
            session.accepted.clear()
            step += 1
            continue
        end = step + 1
        while end < len(x) and valid[end] and end - step < 128:
            end += 1
        batch = tuple(reader.observe(tuple(x[j].tolist()), j) for j in range(step, end))
        result[step:end] = session.decide(batch)
        step = end
    return result


def scores(page, method, known, decisions):
    _, valid = features(page, method)
    rows = []
    separated = defaultdict(list)
    for i, (target, ok, item) in enumerate(
        zip(page.labels.tolist(), valid.tolist(), decisions, strict=True)
    ):
        label, winner, runner, d, r, idx, reason, accepted = item
        if not ok:
            ensure(item == NO_ANSWER, "invalid input was admitted")
        else:
            ensure(
                (not label or label in known)
                and len(accepted) == len(support.RULES)
                and all(y in (label, 0) for y in accepted)
                and accepted[0] == label
                and 0 <= runner <= winner <= 9
                and winner + runner <= 9,
                "unrecognized vote",
            )
            if label:
                ensure(
                    d is not None and r is not None and idx is not None and d >= 0 and r >= 0,
                    "missing reference",
                )
            previous = decisions[i - 1] if i else NO_ANSWER
            close = bool(label and d < 100 and 5 * d < 4 * r)
            together = bool(close and winner >= 6)
            allow = [
                True,
                *(winner >= q for q in range(6, 10)),
                label == previous[0],
                close,
                together,
                together and label == previous[-1][7],
            ]
            ensure(
                [label if passed else 0 for passed in allow] == accepted
                and (reason == "supported") == together,
                "policy disagreement",
            )
        row = [target, target in known, ok, *item]
        rows.append(row)
        tag = "missing" if target == 0 else "mixed" if target < 0 else str(target)
        separated[tag].append(row)
    combined = support.counts(rows)
    support.check(combined)
    return combined, {tag: support.counts(group) for tag, group in separated.items()}


def compact(counts):
    return [[counts[r][k] for k in support.COLUMNS] for r in support.RULES]


def expand(rows):
    score = {
        r: dict(zip(support.COLUMNS, line, strict=True))
        for r, line in zip(support.RULES, rows, strict=True)
    }
    support.check(score)
    return score


def fold(parts):
    output = support.combine_totals(parts)
    support.check(output)
    return output


class Results:
    def __init__(self):
        self.people = defaultdict(list)
        self.labels = defaultdict(list)
        self.files = {}
        self.quality = {name: Counter() for name in ("development", *KINDS)}

    def add(self, name, quality, page, answers, models):
        person, kind, _ = raw.identity(name)
        self.quality["development" if name in raw.DEVELOPMENT else kind].update(quality["summary"])
        entry = dict(**quality, scores={})
        self.files[name] = entry
        if name in raw.DEVELOPMENT:
            ensure(not answers, "answers leaked to development")
            return
        ensure(person >= 5 and set(answers) == set(MATRIX), "wrong cohort")
        for method in MATRIX:
            all_rows, tagged = scores(page, method, set(models[method]["words"]), answers[method])
            entry["scores"][method] = compact(all_rows)
            self.people[method, kind, person].append(all_rows)
            for label, part in tagged.items():
                self.labels[method, kind, label].append(part)

    def finish(self):
        aggregated = {}
        for method in MATRIX:
            groups = {}
            for kind in KINDS:
                people = {
                    str(person): compact(fold(self.people[method, kind, person]))
                    for person in range(5, 18)
                }
                labels = {label: compact(fold(self.labels[method, kind, label])) for label in TAGS}
                all_rows = fold([expand(p) for p in people.values()])
                ensure(all_rows == fold([expand(p) for p in labels.values()]), "lost activity rows")
                groups[kind] = dict(total=all_rows, people=people, labels=labels)
            aggregated[method] = groups
        return dict(conditions=aggregated, files=self.files, quality=self.quality)


def traces(logs):
    return [
        *raw.DEVELOPMENT,
        *(k for k, v in sorted(logs.items(), key=lambda p: raw.identity(p[0])) if v["person"] >= 5),
    ]


def assess(logs, *, z=None, sink=None, stream=None, replay=False, crosscheck=False):
    development = {}
    models = {}
    readers = {}
    results = Results()
    for name in traces(logs):
        if stream is None:
            with z.open(name) as f:
                page, quality = raw.from_log(f, crosscheck=crosscheck)
            answers = {}
        else:
            source, quality, archive, answers = json.loads(next(stream))
            ensure(name == source, "input out of order")
            page = raw.decode(archive)
            check = quality["summary"]
            ensure(
                len(page.labels) == check["full"]
                and check["rows"] == 50 * check["full"] + check["tail"]
                and 0 <= check["tail"] < 50,
                "invalid length",
            )
            for k in raw.SITES:
                errors = page.problems[k]
                ensure(int((errors == 0).sum()) == check[k + "_valid"], "unrecorded faults")
                for i, reason in enumerate(raw.REASONS):
                    ensure(
                        int(((errors >> i) & 1).sum()) == check[k + "_" + reason],
                        "wrong quality counters",
                    )
            ensure(
                check["both_valid"] == int(((page.problems["uci"] | page.problems["manual"]) == 0).sum()),
                "wrong common validity",
            )
        if name in raw.DEVELOPMENT:
            development[name] = page
            if len(development) == len(raw.DEVELOPMENT):
                for method in MATRIX:
                    readers[method], models[method] = teaching(development, method)
        else:
            for method in MATRIX:
                if stream is None:
                    answers[method] = evaluate(readers[method], page, method)
                elif replay:
                    ensure(
                        answers[method] == evaluate(readers[method], page, method),
                        "different predictions",
                    )
                ensure(fmt.vote_digest(readers[method]) == models[method]["digest"], "test updated model")
        results.add(name, quality, page, answers, models)
        if sink:
            sink.write(fmt.dump([name, quality, page.export(), answers]) + b"\n")
            print(name, quality["summary"]["full"], quality["summary"]["both_valid"], flush=True)
    if stream:
        ensure(next(stream, None) is None, "extra recordings")
    return dict(models=models, **results.finish())


def run(data, out, *, crosscheck=False):
    before = sources()
    source = digest(data)
    logs = raw.inventory(data)
    out.mkdir(mode=0o700)
    with ZipFile(data) as z, lzma.open(out / "decisions.xz", "xb", preset=1) as f:
        # Reading each unused member to the end checks its CRC without using any measurements.
        for name in logs.keys() - set(traces(logs)):
            with z.open(name) as stream:
                while stream.read(1024 * 1024):
                    pass
        report = assess(logs, z=z, sink=f, crosscheck=crosscheck)
    ensure(before == sources() and digest(data) == source, "input changed")
    return dict(
        schema="tfcd.displacement.v1",
        input=source,
        manual=raw.MANUAL,
        sources=before,
        inventory=logs,
        raw=digest(out / "decisions.xz"),
        methods=list(support.RULES),
        columns=list(support.COLUMNS),
        **report,
    )


def audit(doc, folder=None, *, replay=False):
    ensure(
        doc["schema"] == "tfcd.displacement.v1"
        and doc["sources"] == sources()
        and doc["manual"] == raw.MANUAL
        and doc["methods"] == list(support.RULES)
        and doc["columns"] == list(support.COLUMNS),
        "wrong analysis version",
    )
    files = doc["files"]
    ensure(
        set(files) == set(traces(doc["inventory"])) and set(doc["models"]) == set(MATRIX), "missing files"
    )
    for method in MATRIX:
        model = doc["models"][method]
        ensure(
            set(model["words"]) <= set(raw.SUPERVISED)
            and len(model["selected"]) + 4 * len(model["short"]) == 272,
            "different teaching set",
        )
        for name, number, label in model["selected"]:
            ensure(
                name in raw.DEVELOPMENT
                and 0 <= number < files[name]["summary"]["full"]
                and label in raw.SUPERVISED,
                "invalid lesson",
            )
        layout = method.split("-")[0]
        ensure(
            model["selected"] == doc["models"][layout + "-axes"]["selected"], "different training samples"
        )
        for kind in KINDS:
            section = doc["conditions"][method][kind]
            total = section["total"]
            support.check(total)
            ensure(
                set(section["labels"]) == set(TAGS)
                and set(section["people"]) == {str(i) for i in range(5, 18)},
                "missing subject or label",
            )
            for key in ("people", "labels"):
                ensure(fold([expand(r) for r in section[key].values()]) == total, "subgroup denominator")
            quality = doc["quality"][kind]
            ensure(
                total["raw"]["total"] == quality["full"]
                and total["raw"]["invalid"] == quality["full"] - quality[layout + "_valid"],
                "missing invalid blocks",
            )
            selected = [
                expand(row["scores"][method])
                for name, row in files.items()
                if raw.identity(name)[1] == kind and name not in raw.DEVELOPMENT
            ]
            ensure(fold(selected) == total, "missing recording")
    if folder:
        ensure(
            digest(folder / "decisions.xz") == doc["raw"] and fmt.read(folder / "report.json") == doc,
            "different measurement file",
        )
        with lzma.open(folder / "decisions.xz") as f:
            result = assess(doc["inventory"], stream=f, replay=replay)
        ensure(all(v == doc[k] for k, v in result.items()), "displacement counters changed")


def show(doc):
    for method in MATRIX:
        print(method, "missing training", doc["models"][method]["short"])
        for kind in KINDS:
            t = doc["conditions"][method][kind]["total"]
            print(
                kind,
                [t["raw"][c] for c in ("total", "known", "unknown", "mixed", "unmarked", "invalid")],
                [
                    [t[rule][c] for c in ("correct", "wrong", "intrusion")]
                    for rule in ("raw", "v6", "both", "v9", "stable")
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    report = run(opt.source, opt.out, crosscheck=opt.verify)
    write(opt.out / "report.json", report)
    audit(fmt.read(opt.out / "report.json"), opt.out, replay=opt.verify)
    show(report)
