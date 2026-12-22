"""Score a limited stream of questions, delayed expenditures, and later recall."""

import argparse
import json
import lzma
import random
from collections import Counter
from pathlib import Path

import numpy as np
import scout_eval as se
import support_eval as support

from tfcd.artifacts import digest, write
from tfcd.attention import Index, Survey
from tfcd.motion_data import foundation
from tfcd.scout import coordinates
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
NAMES = support.NAMES
SEEDS = tuple(range(221, 229))
ORDERS = (
    "observe",
    "minute",
    "amplitude",
    "different",
    "attend",
    "single",
    "fifo",
    *(f"lottery-{n}" for n in SEEDS),
)
LIMIT = 16
GROUPS = ("live", "frozen", "before", "after")
COUNTERS = (
    "length",
    "known",
    "initially_missing",
    "correct",
    "rejected",
    "correct_missing",
    "given",
    "accepted",
    "accepted_missing",
    "reported_missing",
    "accepted_wrong",
    "unmarked",
    "unmarked_named",
    "mixed",
    "mixed_named",
    "funds",
    "asked",
    "taught",
    "new_teaching",
    "first",
    "evicted",
)


def files():
    return support.files() | {
        name: digest(ROOT / name)
        for name in ("tools/attention_eval.py", "src/tfcd/attention.py", "research/ATTENTION_PROTOCOL.md")
    }


def streams(folder, train):
    rows, _, original = support.read_origin(folder, train)
    teacher = foundation()
    out = []
    for meta, raw, y in rows:
        current = [teacher.values(v) for v in raw]
        a = np.asarray(current, dtype=np.int64)
        cum = np.cumsum(np.vstack([np.zeros_like(a[0]), a]), axis=0)
        n = np.arange(1, len(a) + 1)
        start = np.maximum(0, n - 5)
        smooth = (cum[n] - cum[start]) // (n - start)[:, None]
        out.append((meta["person"], current, list(map(tuple, smooth.tolist())), y))
    return original["inputs"], out


def start(data, hold, window):
    memory = []
    for _, now, pooled, y in data:
        for k in range(1, len(NAMES)):
            if k in hold:
                continue
            positions = support.middle([j for j, v in enumerate(y) if v == k], 4)
            for j in positions:
                memory.append((NAMES[k], (now if window == 1 else pooled)[j]))
    ensure(len(memory) == 120 and len({k for k, _ in memory}) == 10, "wrong initial lessons")
    return Index(tuple(memory))


def retire(prior, name, new, fifo):
    choices = [j for j, (w, _) in enumerate(prior.lessons) if w == name]
    if len(choices) < LIMIT:
        return None
    if fifo:
        return choices[0]
    z = np.asarray([prior.positions[i] for i in choices] + [coordinates(new)], dtype=np.int64)
    distance = np.abs(z[:-1, None, :] - z[None, :, :]).sum(axis=-1)
    np.fill_diagonal(distance, 2**60)
    return choices[int(distance.min(axis=1).argmin())]


def verify_example(memory, entry, obs):
    if not memory.positions:
        ensure(obs.match.guess is None and not obs.match.accepted, "empty memory guessed")
        return
    x = np.array(memory.positions, dtype=np.int64) - np.array(coordinates(entry), dtype=np.int64)
    d = np.abs(x).sum(axis=1)
    m = np.asarray([NAMES.index(w) for w, _ in memory.lessons])
    i = int(np.argmin(d))
    v = int(d[i])
    others = np.flatnonzero(m != m[i])
    j = int(others[d[others].argmin()]) if len(others) else None
    rival = None if j is None else int(d[j])
    expected = NAMES[m[i]] if rival is None or rival > v else None
    accepted = expected if v < 100 and rival is not None and v * 5 < rival * 4 else None
    ensure(
        obs.match == (expected, v, i, NAMES[m[j]] if j is not None else None, rival, j)
        and obs.match.accepted == accepted,
        "wrong nearest lesson or admission",
    )


def summary(trace, hold):
    rows = np.asarray(trace["predictions"], dtype=int)
    y, p, r = rows[:, 0:3].T
    given = y > 0
    new = np.isin(y, hold)
    correct = (p == y) & given
    ok = (r == y) & given
    total = Counter()
    total.update(
        length=len(y),
        known=int(given.sum()),
        initially_missing=int(new.sum()),
        correct=int(correct.sum()),
        rejected=int((given & (p == 0)).sum()),
        correct_missing=int((correct & new).sum()),
        given=int((given & (r > 0)).sum()),
        accepted=int(ok.sum()),
        accepted_missing=int((ok & new).sum()),
        reported_missing=int(((r > 0) & new).sum()),
        accepted_wrong=int((given & (r > 0) & ~ok).sum()),
        unmarked=int((y == 0).sum()),
        unmarked_named=int(((y == 0) & (r > 0)).sum()),
        mixed=int((y < 0).sum()),
        mixed_named=int(((y < 0) & (r > 0)).sum()),
        funds=len(y) // 60,
        asked=len(trace["queries"]),
        taught=sum(q[1] > 0 for q in trace["queries"]),
        new_teaching=sum(q[1] in hold for q in trace["queries"]),
        first=sum(q[2] for q in trace["queries"]),
        evicted=sum(q[3] is not None for q in trace["queries"]),
    )
    return dict(total)


def verify_score(c):
    ensure(set(c) == set(COUNTERS) and all(type(i) is int and i >= 0 for i in c.values()), "score fields")
    ensure(
        c["known"] + c["unmarked"] + c["mixed"] == c["length"]
        and c["funds"] >= c["asked"] >= c["taught"] >= c["new_teaching"] >= c["first"]
        and c["evicted"] <= c["taught"],
        "changing denominators",
    )
    ensure(
        c["correct"] + c["rejected"] <= c["known"]
        and c["accepted"] + c["accepted_wrong"] == c["given"]
        and c["given"] + c["rejected"] <= c["known"]
        and c["correct"] >= c["accepted"] >= c["accepted_missing"]
        and c["initially_missing"] >= c["correct_missing"] >= c["accepted_missing"]
        and c["known"] >= c["initially_missing"] >= c["reported_missing"] >= c["accepted_missing"]
        and c["mixed"] >= c["mixed_named"]
        and c["unmarked"] >= c["unmarked_named"],
        "inconsistent abstention accounting",
    )


def add(parts):
    return {k: sum(r[k] for r in parts) for k in COUNTERS}


def experiment(record, initial, window, mode, hold, *, learn):
    person, current, pooled, labels = record
    fifo = mode == "fifo"
    scheduler = "attend" if mode in ("fifo", "single") else mode.split("-")[0]
    slot = 0
    if scheduler == "lottery":
        rng = random.Random(int(mode.split("-")[1]) * 100 + person)
        slot = rng.randrange(12)
    agent = Survey(initial, mode=scheduler if learn else "observe", window=window)
    before = se.code(initial.lessons)
    answers = []
    calls = []
    for i, v in enumerate(current):
        obs = agent.observe(v, slot=slot)
        ensure(obs.context == (v if window == 1 else pooled[i]), "borrowed a future sample")
        p, r = obs.match.guess, obs.match.accepted
        guess = NAMES.index(p) if p else 0
        reply = NAMES.index(r) if r else 0
        answers.append(
            [
                labels[i],
                guess,
                reply,
                obs.match.source,
                obs.match.distance,
                obs.match.opposite,
                obs.match.rival,
            ]
        )
        if obs.request and obs.request.ask:
            ensure(learn and len(calls) < (i + 1) // 60 and i % 5 == 4, "asked early")
            verify_example(agent.memory, obs.context, obs)
            # Only the already selected second can now supply a lesson.
            k = labels[i]
            w = NAMES[k] if k > 0 else None
            missing = bool(w and w not in agent.memory.words)
            old = agent.memory
            gone = retire(old, w, obs.context, fifo) if w else None
            agent.teach(w, fifo=fifo)
            known = old.lessons
            if w:
                known = (*(x for j, x in enumerate(known) if j != gone), (w, obs.context))
            ensure(agent.memory.lessons == known, "wrong eviction")
            calls.append([i, k, int(missing), gone, list(obs.request), se.code(known)])
            if scheduler == "lottery":
                slot = rng.randrange(12)
        elif i % 257 == 0:
            verify_example(agent.memory, obs.context, obs)
    ensure(
        agent.balance.spent == len(calls) and (learn or initial is agent.memory),
        "question budget mismatch",
    )
    trace = dict(predictions=answers, queries=calls)
    score = summary(trace, hold)
    verify_score(score)
    piece = dict(
        person=person,
        score=score,
        begin=before,
        end=se.code(agent.memory.lessons),
        size=len(agent.memory.lessons),
        trace=se.code(trace),
    )
    return agent.memory, piece, trace


def recall(a, b):
    rows, curr = np.asarray(a["predictions"]), np.asarray(b["predictions"])
    y = rows[:, 0].astype(int)
    ensure(np.array_equal(rows[:, 0], curr[:, 0]), "changed recall sample")
    old = (y > 0) & (y == rows[:, 1])
    final = (y > 0) & (y == curr[:, 1])
    return int((old & ~final).sum()), int((~old & final).sum())


def group(fit, test, hold, mode):
    window = 1 if mode == "single" else 5
    memory = start(fit, hold, window)
    logs = {k: [] for k in GROUPS}
    scores = {k: [] for k in GROUPS}

    def one(k, record, m):
        updated, info, trace = experiment(record, m, window, mode, hold, learn=k == "live")
        logs[k].append(trace)
        scores[k].append(info)
        return updated

    for i, record in enumerate(test[:5]):
        memory = one("live", record, memory)
        if not i:
            one("before", test[0], memory)
    for record in test[5:]:
        one("frozen", record, memory)
    one("after", test[0], memory)
    lost, gained = recall(logs["before"][0], logs["after"][0])
    return dict(parts=scores, lost=lost, gained=gained, trace=se.code(logs)), logs


def overall(groups):
    totals = {k: add([r["score"] for g in groups for r in g["parts"][k]]) for k in GROUPS}
    totals.update(lost=sum(g["lost"] for g in groups), gained=sum(g["gained"] for g in groups))
    return totals


def evaluate(dev, prior, folder=None):
    before = files()
    source, fit = streams(dev, True)
    target, test = streams(prior, False)
    methods = {}
    for name in ORDERS:
        folds = []
        for i, hold in enumerate(support.FOLDS, 1):
            part, logs = group(fit, test, hold, name)
            folds.append(part)
            if folder:
                with lzma.open(folder / f"{name}-{i}.xz", "xb", preset=0) as f:
                    f.write(se.dump(logs))
        total = overall(folds)
        methods[name] = dict(folds=folds, total=total)
        if folder:
            t = total["live"]
            print(
                name,
                *[
                    t[k]
                    for k in (
                        "correct",
                        "correct_missing",
                        "accepted",
                        "accepted_wrong",
                        "asked",
                        "taught",
                        "first",
                    )
                ],
                folds[-1]["parts"]["live"][0]["score"]["correct_missing"],
                total["frozen"]["correct"],
                total["frozen"]["correct_missing"],
                total["lost"],
                total["gained"],
                flush=True,
            )
    ensure(files() == before, "source changed")
    return dict(schema="tfcd.attention.v1", methods=methods, sources=before, streams=[source, target])


def check_group(g, hold, test, log=None):
    parts = g["parts"]
    ensure(set(parts) == set(GROUPS), "wrong split")
    if log:
        ensure(se.code(log) == g["trace"], "corrupt learning record")
    for stage, people in (("live", range(4, 9)), ("before", (4,)), ("after", (4,)), ("frozen", (9, 10))):
        expected = None
        if stage != "live":
            expected = parts["live"][0 if stage == "before" else -1]["end"]
        group = parts[stage]
        ensure([p["person"] for p in group] == list(people), "wrong subject order")
        for i, part in enumerate(group):
            score = part["score"]
            verify_score(score)
            tag = test["tags"][part["person"] - 4]
            ensure(
                score["length"] == tag["seconds"]
                and score["funds"] == score["length"] // 60
                and len(part["begin"]) == len(part["end"]) == len(part["trace"]) == 64,
                "different input or identity",
            )
            if expected:
                ensure(part["begin"] == expected, "memory was reset")
            if stage != "live":
                ensure(part["end"] == expected and not score["asked"], "unexpected teaching on replay")
            else:
                prior = 120 if not i else group[i - 1]["size"]
                ensure(prior + score["taught"] - score["evicted"] == part["size"] <= 192, "memory bound")
            expected = part["end"]
            if log:
                trace = log[stage][i]
                ensure(
                    se.code(trace) == part["trace"] and score == summary(trace, hold),
                    "wrong trial counts",
                )
                last = -1
                y = []
                for record in trace["predictions"]:
                    label, guess, reply, src, d, alt, other = record
                    ensure(
                        guess >= 0
                        and (reply == 0 or reply == guess)
                        and src >= 0
                        and alt >= 0
                        and 0 <= d <= other
                        and reply == (guess if d < 100 and 5 * d < 4 * other else 0),
                        "altered decision",
                    )
                    y.append(label)
                ensure(source_code(y) == tag["labels"], "changed labels")
                for n, (pos, k, _, _, data, _) in enumerate(trace["queries"]):
                    due, delay, near, amp, drift, points, cost, selected = data
                    ensure(
                        last < pos < len(y)
                        and pos % 5 == 4
                        and y[pos] == k
                        and (pos + 1) // 60 - n == due > 0
                        and delay == pos + 1 - (n + 1) * 60
                        and min(near, amp, drift, cost) >= 0
                        and selected
                        and points >= cost,
                        "future access or extra teaching",
                    )
                    last = pos
                if trace["queries"]:
                    ensure(trace["queries"][-1][-1] == part["end"], "wrong last memory")
                else:
                    ensure(part["begin"] == part["end"], "unearned lesson")
    ensure(sum(p["score"]["first"] for p in parts["live"]) <= 2, "learned a held-out name twice")
    ensure(
        parts["before"][0]["score"]["correct"] - g["lost"] + g["gained"]
        == parts["after"][0]["score"]["correct"],
        "incorrect recall",
    )
    if log:
        ensure(
            (g["lost"], g["gained"]) == recall(log["before"][0], log["after"][0]),
            "different remembered examples",
        )


def source_code(y):
    return support.source.provenance(np.asarray(y, dtype=np.int16))


def audit(doc, dev, prior, folder=None, *, replay=False):
    ensure(
        doc["schema"] == "tfcd.attention.v1"
        and doc["sources"] == files()
        and doc["streams"] == [dev["inputs"], prior["inputs"]]
        and set(doc["methods"]) == set(ORDERS),
        "wrong experiment inputs",
    )
    initial = None
    for name, part in doc["methods"].items():
        if name != "single":
            identities = [g["parts"]["live"][0]["begin"] for g in part["folds"]]
            if initial is None:
                initial = identities
            ensure(identities == initial, "different starting memory")
        for i, (held, g) in enumerate(zip(support.FOLDS, part["folds"], strict=True), 1):
            logs = None
            if folder:
                with lzma.open(folder / f"{name}-{i}.xz") as f:
                    logs = json.load(f)
            check_group(g, held, prior, logs)
        t = part["total"]
        ensure(t == overall(part["folds"]), "changed totals")
        for k in GROUPS:
            verify_score(t[k])
        if name == "observe":
            ensure(t["live"]["asked"] == t["lost"] == t["gained"] == 0, "frozen baseline changed")
        if name == "minute":
            ensure(t["live"]["asked"] == t["live"]["funds"], "missed a fixed query")
    if folder:
        ensure(doc == se.read(folder / "report.json"), "different archived scores")
        if replay:
            ensure(evaluate(folder.parent / "dev", folder.parent / "1") == doc, "acquisition changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("development", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("folder", type=Path)
    opt = p.parse_args()
    opt.folder.mkdir(mode=0o700)
    result = evaluate(opt.development, opt.target, opt.folder)
    write(opt.folder / "report.json", result)
    audit(
        result, se.read(opt.development / "report.json"), se.read(opt.target / "report.json"), opt.folder
    )
