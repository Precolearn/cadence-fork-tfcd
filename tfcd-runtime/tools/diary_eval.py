"""Compare a single CLI replay with one fresh process per observation and an independent scorer."""

import argparse
import base64
import hashlib
import json
import lzma
import shutil
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tfcd.artifacts import digest, write
from tfcd.journal import Record
from tfcd.motion_data import DURATIONS, FILES, foundation, prompt
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
KEYS = (
    "lab",
    "life",
    "motion_book",
    "motion_room",
    "reminisce",
    "daybook",
    "diary",
    "journal",
    "motion_data",
    "attention",
    "scout",
    "landmarks",
)
QUESTIONS = [
    "日誌 " + q + "？"
    for q in ("當時怎麼想", "為什麼提問", "哪次猜錯", "為什麼", "如果沒看過那一段呢", "現在呢")
]


def canon(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def equal(a, b, label):
    ensure(canon(a) == canon(b), label)


def params():
    return {
        p: digest(ROOT / p)
        for p in (
            "tools/diary_eval.py",
            "research/DIARY_PROTOCOL.md",
            "src/tfcd/attention.py",
            "src/tfcd/motion_data.py",
            "src/tfcd/landmarks.py",
            "src/tfcd/journal.py",
        )
    } | FILES


def lv(x):
    e = x.bit_length() - 1
    return 8 * e + 8 * (x - 2**e) // 2**e


@lru_cache(maxsize=3)
def matrix(person):
    teacher = foundation()
    rows = np.asarray(
        [teacher.values(prompt(person, j)[0]) for j in range(DURATIONS[person - 1])], dtype=np.int64
    )
    cum = np.cumsum(np.vstack([np.zeros_like(rows[0]), rows]), axis=0)
    end = np.arange(1, len(cum))
    start = np.maximum(0, end - 5)
    x = (cum[end] - cum[start]) // (end - start)[:, None]
    coarse = np.asarray(
        [[v // 32 if j % 10 >= 7 else lv(v + 16) for j, v in enumerate(row)] for row in x.tolist()],
        dtype=np.int64,
    )
    power = [lv(v + 128) - 48 for v in x[:, ::10].sum(axis=1).tolist()]
    return coarse, power


def point(p, t):
    return matrix(p)[0][t - 1]


def rank(p, t, lessons):
    if not lessons:
        return dict(guess=None, accepted=None, near=None, alt=None, d=None, r=None)
    bases = np.stack([point(x[1], x[2] + 1) for x in lessons])
    distances = np.abs(bases - point(p, t)).sum(axis=1).tolist()
    order = sorted(range(len(lessons)), key=distances.__getitem__)
    i = order[0]
    near = lessons[i]
    j = next((j for j in order if lessons[j][3] != near[3]), None)
    d = distances[i]
    r = distances[j] if j is not None else None
    return dict(
        guess=near[3] if r != d else None,
        accepted=near[3] if r is not None and d < 100 and d * 5 < 4 * r else None,
        near=near,
        alt=lessons[j] if j is not None else None,
        d=d,
        r=r,
    )


@lru_cache(maxsize=1)
def reference():
    rows = []
    pages = []
    events = []
    lessons = []
    questions = []
    counts = Counter()
    shift = 0
    for p, length in enumerate(DURATIONS, 1):
        history = []
        stop = 0
        coarse, activity = matrix(p)
        while stop < length:
            tick = len(rows) + 1
            chosen = None
            until = min(length, stop + 240)
            for t in range(stop + 5, until + 1, 5):
                spent = len(history)
                if (spent + 1) * 60 > t:
                    continue
                wait = t - 60 * (spent + 1)
                dists = [int(abs(coarse[t - 1] - coarse[h - 1]).sum()) for h in history[-12:]]
                before = rank(p, t, lessons)
                if before["near"]:
                    dists.append(before["d"])
                near = min(dists, default=100)
                drift = int(abs(coarse[t - 1] - coarse[t - 3]).sum())
                price = 45 * (40 + drift) * 8 * max(0, 180 - wait)
                score = (near + 10) * activity[t - 1] * 1800
                if score < price:
                    continue
                chosen = tick
                label = prompt(p, t - 1)[1]
                prev = list(lessons)
                if label:
                    lessons.append([tick, p, t - 1, label, True])
                ensure(
                    not any(v > 16 for v in Counter(x[3] for x in lessons).values()),
                    "reference expects no eviction",
                )
                after = rank(p, t, lessons)
                variant = rank(p, t, [x for x in prev if x != before["near"]])
                mismatch = bool(label and before["guess"] and before["guess"] != label)
                if label:
                    counts["lessons"] += 1
                    counts["guesses"] += int(bool(before["guess"]))
                    counts["wrong_guesses"] += int(mismatch)
                    counts["accepted"] += int(bool(before["accepted"]))
                    counts["wrong_accepted"] += int(
                        bool(before["accepted"]) and before["accepted"] != label
                    )
                    counts["revised"] += int(mismatch and after["accepted"] == label)
                    counts["same_second_accepted"] += int(after["accepted"] == label)
                counts["unlabeled"] += int(label is None)
                counts["unlabeled_accepted"] += int(not label and bool(before["accepted"]))
                counts["can_omit"] += int(bool(prev))
                counts["guess_changed_when_omitted"] += int(variant["guess"] != before["guess"])
                event = dict(
                    tick=tick,
                    person=p,
                    stop=t,
                    word=label,
                    before=before,
                    after=after,
                    omit=variant,
                    wrong=mismatch,
                    number=spent + 1,
                    wait=wait,
                    nearest=near,
                    score=score,
                    price=price,
                )
                events = [*events[-31:], event]
                questions.append(event)
                pages = [
                    *pages[-31:],
                    [
                        tick,
                        [1, p, t, spent, history[-12:]],
                        [x[0] for x in prev],
                        "public" if label else "absent",
                        tick,
                        label,
                    ],
                ]
                history.append(t)
                until = t
                break
            stop = until
            last = events[-1]
            wrong = next((e for e in reversed(events) if e["wrong"]), None)
            topic = wrong or last
            known = {k for page in pages for k in page[2]}
            diary = dict(
                source=FILES,
                cursor=[1, p, stop, len(history), history[-12:]],
                lessons=[x for x in lessons if x[0] in known],
                pages=pages,
            )
            rows.append(
                dict(
                    tick=tick,
                    elapsed=shift + stop,
                    entry=chosen,
                    lessons=list(lessons),
                    diary=diary,
                    last=last,
                    topic=topic,
                    wrong=bool(wrong),
                    now=rank(topic["person"], topic["stop"], lessons),
                )
            )
        shift += length
    summary = dict(
        seconds=shift,
        steps=len(rows),
        questions=len(questions),
        words=dict(Counter(x[3] for x in lessons)),
        counts=dict(counts),
        by_person=[sum(e["person"] == p for e in questions) for p in (1, 2, 3)],
        distinct_errors_selected=len({r["topic"]["tick"] for r in rows if r["wrong"]}),
        steps_with_error=sum(r["wrong"] for r in rows),
        answers=6 * (1 + len(rows)),
        question_digest=hashlib.sha256(canon(questions)).hexdigest(),
        errors=[e["tick"] for e in questions if e["wrong"]],
    )
    return rows, summary


def locate(event):
    return f"第 {event['person']} 人第 {event['stop']} 秒"


def status(event):
    return (
        f"資料標記是「{event['word']}」。"
        if event["word"]
        else "這一秒沒有單一公開標記，沒有拿猜測來教自己。"
    )


def claim(text, m):
    if m["near"] is None:
        ensure("沒有本地示範可比" in text, "empty memory")
    elif not m["guess"]:
        ensure("無法區分" in text, "ambiguous demonstration")
    elif m["accepted"]:
        ensure("距離條件支持「" + m["accepted"] + "」" in text, "wrong supported word")
    else:
        ensure("最像「" + m["guess"] + "」" in text and "暫不命名" in text, "guess stated as fact")
        reason = (
            "只有一種名字" if m["r"] is None else "同名示範太遠" if m["d"] >= 100 else "兩個名字太接近"
        )
        ensure(reason in text, "wrong abstention reason")


def answers(row, dialogue, sha):
    ensure(len(dialogue) == len(QUESTIONS), "incomplete dialogue")
    last = row["last"]
    event = row["topic"]
    for j, a in enumerate(dialogue):
        expected = last if j < 2 else event
        equal(
            {k: v for k, v in a.items() if k != "text"},
            dict(
                keys=[],
                path=[],
                tick=expected["tick"],
                physical_authority=False,
                source="公開動作日誌",
                sha256=sha,
                kind="diary",
            ),
            "different subject, action or state",
        )
        txt = a["text"]
        if j == 2 and not row["wrong"]:
            ensure("找不到" in txt, "invented a mistake")
            continue
        if j == 4 and not event["before"]["near"]:
            ensure("沒有可拿掉的示範" in txt, "invented a demonstration")
            continue
        ensure(txt.startswith(locate(expected)), "wrong time or person")
        if j in (0, 2):
            claim(txt, expected["before"])
            ensure(txt.endswith(status(expected)), "incorrect source of label")
        elif j == 1:
            ensure(
                f"第 {last['number']} 次機會，等了 {last['wait']} 秒" in txt
                and f"分數 {last['score']} 達到門檻 {last['price']}。" in txt,
                "different question cause",
            )
            if last["before"]["near"] or last["number"] > 1:
                ensure(f"最小距離為 {last['nearest']}。" in txt, "wrong acquisition distance")
            else:
                ensure("預設距離 100" in txt, "missing initial condition")
        elif j == 3:
            claim(txt, event["before"])
            for key, d in (("near", "d"), ("alt", "r")):
                source = event["before"][key]
                if source:
                    ensure(
                        f"第 {source[1]} 人第 {source[2] + 1} 秒的「{source[3]}」，距離 {event['before'][d]}。"
                        in txt,
                        "unfounded witness",
                    )
        elif j == 4:
            source = event["before"]["near"]
            ensure(
                f"假設當時拿掉第 {source[1]} 人第 {source[2] + 1} 秒那筆「{source[3]}」" in txt
                and "沒有改動記憶" in txt,
                "wrong counterfactual",
            )
            claim(txt, event["omit"])
        else:
            claim(txt, row["now"])
            seen = any(x[1] == event["person"] and x[2] + 1 == event["stop"] for x in row["lessons"])
            ensure(("是複習" in txt) == seen, "same-second leakage")


def run_cli(folder, *args, ask=False):
    cmd = [sys.executable, "-m", "tfcd.lab", "--store", str(folder), *args]
    if ask:
        for q in QUESTIONS:
            cmd.extend(["--ask", q])
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-1200:])
    return [json.loads(v) for v in r.stdout.splitlines()]


def acquire(folder):
    folder.mkdir(mode=0o700)
    src = folder / "source"
    src.mkdir()
    for name in KEYS:
        shutil.copyfile(ROOT / "src/tfcd" / (name + ".py"), src / (name + ".py"))
    with TemporaryDirectory() as tmp, lzma.open(folder / "cli.xz", "xb", preset=3) as z:
        one = Path(tmp) / "single"
        steps = Path(tmp) / "steps"
        single = run_cli(one, "--diary", "256")
        equal(len(single), len(reference()[0]), "unexpected number of continuous commands")
        for k, expected in enumerate(single, 1):
            r = run_cli(steps, "--diary", "1", ask=True)
            equal(r[0], expected, "continuity")
            record = (steps / "state").read_bytes()
            z.write(canon([expected, r, base64.b64encode(record).decode()]) + b"\n")
            if k % 25 == 0:
                print("confirmed", k, flush=True)
        final = (one / "state").read_bytes()
        ensure(final == (steps / "state").read_bytes(), "final journal differs")
        ensure(not run_cli(steps, "--diary", "1"), "not stopped at EOF")
        ensure(final == (steps / "state").read_bytes(), "read past EOF")
        test = run_cli(steps, ask=True)
        ensure(final == (steps / "state").read_bytes(), "question mutated state")
        z.write(canon([test, base64.b64encode(final).decode()]) + b"\n")


def score(folder):
    rows, summary = reference()
    prev = Record(0, 0, 0, bytes(32), b"")
    high = 0
    with lzma.open(folder / "cli.xz") as z:
        for row in rows:
            single, path, encoded = json.loads(next(z))
            tick = row["tick"]
            body = base64.b64decode(encoded, validate=True)
            record = Record.decode(body)
            high = max(high, len(body))
            ensure(
                record.tick == record.generation == tick
                and record.reserved == 0
                and record.parent.hex() == prev.digest,
                "broken commit",
            )
            mind = json.loads(record.data)
            equal(mind["clock"], tick, "clock changed")
            equal(mind["diary"], row["diary"], "wrong payment, page, or saved testimony")
            book = dict(bank=FILES, examples=row["lessons"], links=[]) if row["lessons"] else None
            equal(mind.get("motion"), book, "wrong word memory")
            ensure(not mind["models"] and not mind["lexicon"], "implicit training")
            step = dict(
                kind="diary",
                elapsed=row["elapsed"],
                lessons=len(row["lessons"]),
                entry=row["entry"],
                response=status(row["last"]) if row["entry"] else None,
                sha256=record.digest,
                physical_authority=False,
            )
            equal(single, step, "different continuous state")
            equal(path[0], single, "different resumed state")
            answers(row, path[1:], record.digest)
            prev = record
        final, encoded = json.loads(next(z))
        answers(rows[-1], final, prev.digest)
        ensure(
            base64.b64decode(encoded, validate=True) == prev.encode() and z.read() == b"",
            "unexpected tail",
        )
    return dict(
        schema="tfcd.diary.v1",
        source=params(),
        archive=digest(folder / "cli.xz"),
        snapshot={name: digest(folder / "source" / (name + ".py")) for name in KEYS},
        final=prev.digest,
        record_bytes=high,
        queries=QUESTIONS,
        counters=summary,
        normal_process_starts=len(rows) + 3,
        power_cycles=0,
    )


def audit(doc, folder=None):
    equal(doc["schema"], "tfcd.diary.v1", "record schema")
    equal(doc["source"], params(), "diary verification source")
    equal(doc["queries"], QUESTIONS, "different question script")
    rows, summary = reference()
    equal(doc["counters"], summary, "different diary decisions")
    equal(doc["normal_process_starts"], len(rows) + 3, "counting process starts")
    ensure(
        doc["power_cycles"] == 0
        and len(doc["final"]) == len(doc["archive"]) == 64
        and 0 < doc["record_bytes"] <= 262144,
        "journal bounds",
    )
    ensure(sorted(doc["snapshot"]) == sorted(KEYS), "diary source files")
    if folder:
        equal(doc, score(folder), "different persisted testimony")
        equal(json.loads((folder / "report.json").read_bytes()), doc, "archived report changed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    acquire(args.output)
    report = score(args.output)
    write(args.output / "report.json", report)
    audit(report, args.output)
    print(json.dumps(report["counters"], ensure_ascii=False))


if __name__ == "__main__":
    main()
