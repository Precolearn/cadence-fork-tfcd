"""Join an outcome-learned connective with comparison and stored measurements.

No training on held boards. The scorer uses the original transition records.
The search callback takes a cell id and can only return an integer duration.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import memory_scene_eval as lesson

from tfcd.alignment import BANK, calibrate
from tfcd.artifacts import digest, write
from tfcd.detail import Decision, check_duration, decide, navigate
from tfcd.door_words import Lexicon
from tfcd.experience import tape
from tfcd.intervals import changes
from tfcd.memory_scene import LAYOUT, board, extend, transitions
from tfcd.order_recall import Recall, order_by_link
from tfcd.scene_rules import Response, referents
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "tfcd.detail.v1"
LIMIT = lesson.LIMIT
MODES = ("coarse", "first", "two", "adaptive", "all", "shifted", "calibrated")
METHODS = ("fixed", "skip", "active")
CASES = tuple(lesson.questions())
PAIRS = tuple(itertools.combinations(range(len(CASES)), 2))
NAMES = ("motion", "pamap", "electric", "later")
SOURCES = ("wear", "meter")
LINKS = ((",", "then"), ("after", "you"))
SEEDS = (1800000, 2800000)
OFFSETS = (0, 73)
SINGLE = (
    "correct",
    "wrong",
    "declined",
    "abstain",
    "spurious",
    "empty_choice",
    "tied_choice",
    "reads",
    "constant",
    "budget",
    "early",
    "tie",
    "plans",
    "steps",
    "saved",
    "overread",
)
PAIR = (
    "correct",
    "wrong",
    "declined",
    "abstain",
    "spurious",
    "time_reads",
    "successful_order",
    "forward",
    "backward",
    "unsolved",
    "same",
)


def files():
    return {
        **lesson.files(),
        **{
            k: digest(ROOT / k)
            for k in (
                "research/DETAIL_PROTOCOL.md",
                "src/tfcd/detail.py",
                "src/tfcd/alignment.py",
                "src/tfcd/order_recall.py",
                "src/tfcd/door_words.py",
                "tests/test_detail.py",
                "tools/detail_eval.py",
            )
        },
    }


def load_cues(doors):
    folder = doors / "active-00"
    data = folder / "32.bin"
    names = folder / "32.json"
    learner = Lexicon.unpack(data.read_bytes())
    words = json.loads(names.read_bytes())
    links = tuple(tuple(words[k] for k in pair) for pair in LINKS)
    return (
        learner,
        links,
        dict(model=digest(data), words=digest(names), directions=[learner.orientation(v) for v in links]),
    )


def teach(training):
    labels, used = lesson.demonstrate(training)
    ids = sorted({v for s in used.values() for v in s})
    anchors = {i: training[i].axes for i in ids}
    check = {}
    recovered = []
    for method in METHODS:
        trials = []
        for palette in BANK:

            def revisit(idx, p=palette):
                ensure(idx in anchors, "untaught reference")
                return p.apply(training[idx].axes)

            trial = calibrate(anchors, revisit, method)
            if method == "active":
                recovered.append(trial.result)
            test = 0
            anchor = 0
            if trial.result is not None:
                for a, b in itertools.product(range(3), range(4)):
                    test += int(trial.result.apply((a, b)) == palette.apply((a, b)))
                anchor = sum(trial.result.apply(old) == revisit(i) for i, old in anchors.items())
            trials.append(
                dict(
                    count=len(trial.history),
                    choices=[[x.reference, x.remaining] for x in trial.history],
                    remaining=trial.remaining,
                    restored=test,
                    anchors=anchor,
                )
            )
        check[method] = trials
    return labels, recovered, dict(used=used, references=ids, methods=check)


def oracle(rows, x, y, big):
    scored = []
    for loc, t in zip(LAYOUT, rows, strict=True):
        old, new = t.before.state, t.after.state
        kind = sum(bool(old & w) != bool(new & w) for w in (1, 2, 4)) - 1
        tag = int(bool(new & 2)) + 2 * int(bool(new & 4))
        if (x is not None and x != kind) or (y is not None and y != tag):
            continue
        scored.append((loc, t.after.at - t.before.at))
    if not scored:
        return None, "none"
    wanted = (max if big else min)(d for _, d in scored)
    winners = [loc for loc, d in scored if d == wanted]
    return (winners[0], "unique") if len(winners) == 1 else (None, "tie")


def answers(guide, original, swapped, aligned, look):
    # Controls use the same learned motion and names. Only access to detail changes.
    basic = guide.predict(original)
    baseline = Decision(basic, (), "coarse")
    first = baseline
    if basic.status == "ambiguous":
        options = referents(original, guide.describe(original))
        first = Decision(navigate(guide, original, options, options[0]), (), "first")
    precise = decide(guide, original, look)
    two = decide(guide, original, look, limit=2)
    values = {t.cell: check_duration(t, look(t.cell)) for t in original.tiles}
    all_read = decide(guide, original, values.__getitem__)._replace(
        evidence=tuple(values.items()), reason="all"
    )
    unsure = decide(guide, swapped, look)
    if aligned is None:
        corrected = Decision(Response(None, None, "unknown"), (), "mapping")
    else:
        corrected = decide(guide, aligned, look)
    return (baseline, first, two, precise, all_read, unsure, corrected)


def score_single(counts, trial, target, tied, kind):
    response = trial.answer
    pos = lesson.walk(response.actions)
    if pos is None:
        key = "declined" if target is not None else "abstain"
    elif target is None:
        key = "spurious"
    else:
        key = "correct" if target == pos == response.cell else "wrong"
    counts[key] += 1
    if key == "spurious":
        counts["empty_choice" if kind == "none" else "tied_choice"] += 1
    n = len(trial.evidence)
    counts["reads"] += n
    counts["plans"] += int(pos is not None)
    counts["steps"] += len(response.actions or b"")
    if trial.reason in ("early", "budget", "constant", "tie"):
        counts[trial.reason] += 1
    counts["saved"] += int(tied and key == "correct")
    counts["overread"] += int(not tied and n > 0)
    return pos


class Literal:
    @staticmethod
    def orientation(link):
        return False


def ordered(model, links, rows, truth, streams, counters):
    # Repeated resolved pairs can share computation, but timing reads are
    # charged in full for each request. The archive logs the physical targets.
    events = dict(zip(LAYOUT, rows, strict=True))

    def when(cell):
        item = events[cell]
        return item.before.at, item.after.at

    memo = {}
    for mode, positions in streams.items():
        c = counters[mode]
        literal = mode == "literal"
        groups = Counter((truth[i], truth[j], positions[i], positions[j]) for i, j in PAIRS)
        for (a, b, x, y), amount in groups.items():
            answerable = a is not None and b is not None and a != b
            for reverse, link in enumerate(links):
                tag = (literal, reverse, x, y)
                if tag not in memo:
                    memo[tag] = order_by_link(Literal if literal else model, link, x, y, when)
                result = memo[tag]
                emitted = result.status == "ok"
                if emitted:
                    c["time_reads"] += 2 * amount
                if not answerable:
                    c["same" if a is not None and a == b else "unsolved"] += amount
                    c["spurious" if emitted else "abstain"] += amount
                    continue
                u, v = (b, a) if reverse else (a, b)
                ta, tb = events[u].after.at, events[v].after.at
                ensure(ta != tb, "non-distinct events")
                c["forward" if ta < tb else "backward"] += amount
                wanted = Recall("ok", (u, v), (ta, tb), ta < tb)
                if not emitted:
                    c["declined"] += amount
                else:
                    c["successful_order"] += amount * int(wanted.sequence == result.sequence)
                    c["correct" if result == wanted else "wrong"] += amount


def group(learner, words, direction, links, training, sessions, variant, smoke=False):
    names, decoded = training
    guide = extend(learner, names)
    totals = Counter(
        dict.fromkeys(
            (
                "boards",
                "none",
                "unique",
                "tie",
                "coarse_ties",
                "split",
                "resolved",
                "same_extreme",
                "changed",
            ),
            0,
        )
    )
    scores = {k: Counter(dict.fromkeys(SINGLE, 0)) for k in MODES}
    pairs = {k: Counter(dict.fromkeys(PAIR, 0)) for k in (*MODES, "literal")}
    stream = hashlib.sha256()
    for series in sessions:
        for offset in range(0, min(16 if smoke else len(series), len(series)) - 7, 8):
            n = totals["boards"]
            totals["boards"] += 1
            ids = list(range(8))
            random.Random(SEEDS[variant] + n).shuffle(ids)
            rows = tuple(series[offset + i] for i in ids)
            normal = board(rows)
            p = (OFFSETS[variant] + n) % len(BANK)
            shift = BANK[p]
            changed = tuple(t._replace(form=shift.forms[t.form], hue=shift.hues[t.hue]) for t in normal)
            repair = decoded[p]
            canonical = repair.recover(changed) if repair is not None else None
            stream.update(bytes([*ids, p]))
            choices = {key: [] for key in MODES}
            truth = []
            events = dict(zip(LAYOUT, rows, strict=True))

            def lookup(cell, items=events):
                t = items[cell]
                return t.distance

            for x, y, terms, big in CASES:
                target, kind = oracle(rows, x, y, big)
                _, wins, split = lesson.truth(rows, x, y, big)
                tied = len(wins) > 1
                totals[kind] += 1
                totals["coarse_ties"] += int(tied)
                totals["split"] += int(split)
                totals["resolved"] += int(tied and target is not None)
                totals["same_extreme"] += int(split and target is None)
                truth.append(target)
                question = words.query(normal, terms, big)
                shifted = question._replace(tiles=changed)
                restored = question._replace(tiles=canonical) if canonical else None
                outputs = answers(guide, question, shifted, restored, lookup)
                totals["changed"] += int(outputs[3] != outputs[-1])
                for key, trial in zip(MODES, outputs, strict=True):
                    pos = score_single(scores[key], trial, target, tied, kind)
                    choices[key].append(pos)
                    stream.update(lesson.bench.response(trial.answer))
                    stream.update(bytes([len(trial.evidence), *(p for p, _ in trial.evidence)]))
            choices["literal"] = choices["adaptive"]
            ordered(direction, links, rows, truth, choices, pairs)
    return dict(totals=totals, scores=scores, pairs=pairs, outputs=stream.hexdigest())


def run(cache, trace, doors, variant, *, smoke=False):
    model, words, model_hash = lesson.earlier(cache)
    prior, wear, electric = lesson.groups(trace)
    lexicon, links, door = load_cues(doors)
    taught = {}
    settings = {}
    for name, train in zip(
        SOURCES, (tuple(itertools.chain.from_iterable(wear[:3])), electric[:LIMIT]), strict=True
    ):
        labels, decoded, history = teach(train)
        taught[name] = (labels, decoded)
        settings[name] = history
    if smoke:
        groups = (wear[:1], wear[1:2], [electric[:16]], [electric[16:32]])
    else:
        later = tuple(itertools.islice(transitions(changes(tape("electric"))), LIMIT * 2, LIMIT * 4))
        ensure(len(later) == LIMIT * 2, "insufficient extra meter examples")
        groups = (wear[3:10], wear[10:], [electric[LIMIT:]], [later])
    results = {}
    for i, (label, sessions) in enumerate(zip(NAMES, groups, strict=True)):
        item = group(model, words, lexicon, links, taught[SOURCES[i // 2]], sessions, variant, smoke)
        results[label] = item
        print(label, item["totals"], item["scores"]["adaptive"], item["pairs"]["adaptive"], flush=True)
    return dict(
        schema=SCHEMA,
        development=smoke,
        files=files(),
        seed=SEEDS[variant],
        start=OFFSETS[variant],
        earlier=model_hash,
        sources=prior,
        door=door,
        calibration=settings,
        results=results,
    )


def validate(c, method, t, n):
    ensure(set(c) == set(SINGLE) and all(type(v) is int and v >= 0 for v in c.values()), "bad counters")
    ensure(
        c["correct"] + c["wrong"] + c["declined"] == t["unique"]
        and c["abstain"] + c["spurious"] == t["none"] + t["tie"]
        and c["spurious"] == c["empty_choice"] + c["tied_choice"]
        and c["empty_choice"] <= t["none"]
        and c["tied_choice"] <= t["tie"],
        "questions lost",
    )
    ensure(
        c["plans"] == c["correct"] + c["wrong"] + c["spurious"]
        and c["saved"] <= min(c["correct"], t["resolved"])
        and c["reads"] <= 8 * n,
        "wrong paths or reads",
    )
    if method in ("coarse", "first"):
        ensure(c["reads"] == 0, "unexpected extra information")
    if method == "all":
        ensure(c["reads"] == n * 8, "missing reads")
    if method == "two":
        ensure(c["reads"] <= 2 * n, "budget exceeded")
    if method in ("two", "adaptive"):
        ensure(
            not c["overread"] and c["reads"] <= t["coarse_ties"] * (2 if method == "two" else 8),
            "unneeded reads",
        )


def audit(doc, variant, old, doors, roots=None, *, smoke=False):
    ensure(
        doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["development"] is smoke
        and (doc["seed"], doc["start"]) == (SEEDS[variant], OFFSETS[variant]),
        "wrong plan",
    )
    ensure(
        old["model"] == doc["earlier"] and old["sources"] == doc["sources"], "different earlier exposure"
    )
    grammar = doc["door"]
    ref = next(v["files"] for v in doors["runs"] if v["h"] == 0 and v["method"] == "active")
    ensure(
        not doors["dev"]
        and not doors["recoded"]
        and ref["32.bin"] == grammar["model"]
        and ref["32.json"] == grammar["words"],
        "wrong connective lesson",
    )
    ensure(set(doc["calibration"]) == set(SOURCES), "missing calibration")
    for label, first in zip(SOURCES, ("motion", "electric"), strict=True):
        d = doc["calibration"][label]
        ensure(
            d["used"] == old["results"][first]["pointers"]
            and sorted({v for t in d["used"].values() for v in t}) == d["references"],
            "changed reference identities",
        )
        ensure(set(d["methods"]) == set(METHODS), "wrong calibration groups")
        for trials in d["methods"].values():
            ensure(len(trials) == 144, "wrong hypothesis count")
            for s in trials:
                ids = [k for k, _ in s["choices"]]
                hist = [144, *(k for _, k in s["choices"])]
                ensure(
                    s["count"] == len(ids) == len(set(ids))
                    and set(ids) <= set(d["references"])
                    and hist == sorted(hist, reverse=True)
                    and hist[-1] == s["remaining"] > 0,
                    "invalid probe",
                )
                restored = s["remaining"] == 1
                ensure(
                    s["restored"] == (12 if restored else 0)
                    and s["anchors"] == (len(d["references"]) if restored else 0),
                    "unexplained recoding",
                )
    ensure(set(doc["results"]) == set(NAMES), "missing results")
    for name, item in doc["results"].items():
        t = item["totals"]
        base = old["results"].get(name)
        m = t["boards"]
        n = m * 38
        ensure(
            len(CASES) == 38
            and t["unique"] + t["none"] + t["tie"] == n
            and t["coarse_ties"] == t["resolved"] + t["tie"]
            and t["split"] == t["resolved"] + t["same_extreme"],
            "wrong event totals",
        )
        if not smoke and base:
            c = base["counts"]
            ensure(
                (m, t["none"], t["coarse_ties"], t["split"])
                == (c["boards"], c["none"], c["ties"], c["separate_times"]),
                "changed board elements",
            )
        elif not smoke:
            ensure(m == 2048, "missing extra boards")
        ensure(
            set(item["scores"]) == set(MODES) and set(item["pairs"]) == {*MODES, "literal"},
            "missing controls",
        )
        for k, c in item["scores"].items():
            validate(c, k, t, n)
        for p in item["pairs"].values():
            ensure(
                set(p) == set(PAIR) and all(type(v) is int and v >= 0 for v in p.values()),
                "bad pair counters",
            )
            solved = p["correct"] + p["wrong"] + p["declined"]
            ensure(
                solved == 2 * p["forward"] == 2 * p["backward"]
                and p["unsolved"] + p["same"] == p["abstain"] + p["spurious"] == m * 1406 - solved,
                "bad pair accounting",
            )
            ensure(
                p["time_reads"] == 2 * (p["correct"] + p["wrong"] + p["spurious"])
                and p["correct"] <= p["successful_order"] <= p["correct"] + p["wrong"],
                "incorrect pair reads",
            )
        ensure(item["pairs"]["adaptive"] == item["pairs"]["all"], "extra reads changed responses")
    if roots:
        ensure(run(*roots, variant, smoke=smoke) == doc, "replay did not match")


def compare(a, b):
    ensure(
        a["seed"] != b["seed"] and a["calibration"] == b["calibration"],
        "unchanged layout or changed calibration",
    )
    for name, x in a["results"].items():
        y = b["results"][name]
        ensure(x["outputs"] != y["outputs"], "unchanged permutation trace")
        for k in ("none", "unique", "coarse_ties", "resolved", "same_extreme", "split", "tie"):
            ensure(x["totals"][k] == y["totals"][k], "position changed physical truth")
        for m in ("coarse", "adaptive", "two", "all", "calibrated"):
            for key in ("correct", "wrong", "declined", "abstain", "spurious"):
                ensure(x["scores"][m][key] == y["scores"][m][key], "position changed choice quality")
            ensure(x["pairs"][m] == y["pairs"][m], "position changed order quality")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "pages", "doors", "earlier", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--development", action="store_true")
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    ensure(not args.out.exists(), "choose a new result path")
    trial = int(bool(args.compare))
    data = run(args.cache, args.pages, args.doors, trial, smoke=args.development)
    audit(
        data,
        trial,
        lesson.bench.read(args.earlier),
        lesson.bench.read(args.doors / "report.json"),
        smoke=args.development,
    )
    if args.compare:
        compare(lesson.bench.read(args.compare), data)
    write(args.out, data)
