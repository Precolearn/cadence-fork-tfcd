"""Version-space learning on anonymous activity histories. Contains a separate exhaustive checker."""

import argparse
import json
import lzma
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import rhythm_eval
import scout_eval as fmt

from tfcd.artifacts import digest, write
from tfcd.pattern_samples import pool
from tfcd.patterns import DOMAIN, POSITIONS, SHAPES, Meaning, catalogue, shape
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (4, 8, 12, 16, 24)
SEEDS = tuple(range(200, 220))
GROUPS = ("new", "relative", "other", "pamap", "whole", "not_in_pool")
PRACTICE = ("active", "first", "calendar", "flip", "edge", "leg")
RULES = tuple(q.true for q in catalogue())


def sources():
    names = (
        "tools/pattern_eval.py",
        "src/tfcd/patterns.py",
        "src/tfcd/pattern_samples.py",
        "research/PATTERNS_PROTOCOL.md",
    )
    return rhythm_eval.sources() | {k: digest(ROOT / k) for k in names}


def bit(s):
    return 1 << POSITIONS[s]


def verify(s, values):
    ensure(
        all(
            (a == b) == (x == y)
            for a, x in zip(s, values, strict=True)
            for b, y in zip(s, values, strict=True)
        ),
        "wrong equality",
    )
    ensure(s == shape([15 - v for v in values]), "absolute name leaked")


def prepare(origin):
    p = origin / "sequence.xz"
    report = fmt.read(origin / "report.json")
    ensure(digest(p) == report["raw"], "wrong input history")
    counts = {k: Counter() for k in GROUPS}
    legs = {k: Counter() for k in ("relative", "other", "pamap")}
    first = {}
    n = 0
    subjects = {}
    with lzma.open(p) as f:
        for line in f:
            group, row, records = json.loads(line)
            if group not in ("development", "relative", "pamap"):
                continue
            person = row[0]
            train = group == "development" and person == 1
            name = "other" if group == "development" else group
            timeline = rhythm_eval.events(rhythm_eval.sequence(row, group))
            immediate = []
            found = Counter()
            for mark, item in zip(timeline, records, strict=True):
                stamp, _, m, start = mark
                ensure(item[0] == mark, "changed stable series")
                if start:
                    immediate = []
                immediate = [*immediate[-6:], (stamp, m)]
                for size in range(3, len(immediate) + 1):
                    tail = immediate[-size:]
                    x = tuple(a[1] for a in tail)
                    key = shape(x)
                    verify(key, x)
                    found[key] += 1
                    if train:
                        first.setdefault(key, (tuple(a[0] for a in tail), x))
                        n += 1
                    else:
                        counts[name][key] += 1
                        legs[name][key] += int(bool(m & 4))
            subjects[f"{group}-{person}"] = [sum(found.values()), len(found)]
    ensure(n == 1215 and len(first) == 164 and list(first) == list(pool()), "question source mismatch")
    for key, (stamps, masks) in first.items():
        ensure(stamps == pool()[key].stamps and masks == pool()[key].masks, "wrong teaching card")
    counts["whole"].update(SHAPES)
    counts["not_in_pool"].update(s for s in SHAPES if s not in first)
    counts["new"].update(s for s in counts["relative"] if s not in first)
    metadata = dict(
        subjects=subjects,
        n=n,
        counts={k: sum(v.values()) for k, v in counts.items()},
        distinct={k: len(v) for k, v in counts.items()},
        hash=fmt.code([counts, legs, list(first.items())]),
    )
    return first, counts, legs, metadata


def external(s):
    return (
        s == s[::-1],
        len(s) % 2 == 0,
        len(set(s)) == 3,
        s.count(s[0]) == 2,
        s[-1] == s[2],
        all(s.count(v) == 2 for v in s),
    )


EDGES = tuple(sum(bit(s) for s in SHAPES if external(s)[i]) for i in range(6))


def ask(mode, m, questions, rng, j):
    if mode == "calendar":
        return questions[j]
    if mode in ("random", "first"):
        valid = [s for s in questions if m.read(s) is None]
        return (rng.choice(valid) if mode == "random" else valid[0]) if valid else None
    return q.key if (q := m.ask(questions)) else None


def select(first, mode, i, target, seed):
    questions = tuple(first)
    rng = random.Random(seed * 1000 + i)
    labels = []
    m = Meaning.fit(labels)
    for j in range(BUDGETS[-1]):
        if not m.possible:
            break
        s = ask(mode, m, questions, rng, j)
        if s is None:
            break
        yes = bool(first[s][1][-1] & 4) if mode == "leg" else bool(bit(s) & target)
        if mode == "flip" and j == 2:
            yes = not yes
        labels.append((s, yes))
        m = Meaning.fit(labels)
    return labels


@lru_cache(maxsize=32768)
def votes(options):
    both = DOMAIN
    either = 0
    while options:
        b = options & -options
        k = RULES[b.bit_length() - 1]
        both &= k
        either |= k
        options -= b
    return both, DOMAIN ^ either


def response(labels):
    m = Meaning.fit(labels)
    if not m.count or len({y for _, y in labels}) < 2:
        return m, 0, 0
    yes, no = votes(m.possible)
    return m, yes, no


def weighted(counts, mask):
    return sum(n for k, n in counts.items() if bit(k) & mask)


def score(inputs, mode, i, target, labels, masks):
    first, counts, legs, _ = inputs
    rows = {}
    for cap in BUDGETS:
        pairs = labels[:cap]
        m, yes, no = response(pairs)
        z = Counter(
            terms=1,
            queries=len(pairs),
            resolved=int(m.count == 1),
            conflict=int(not m.count),
            ambiguous=int(m.count > 1),
            no_more=int(m.count > 1 and not m.ask(first)),
            both=int(len({a for _, a in pairs}) == 2),
        )
        if mode == "leg":
            for key, positive in legs.items():
                tally = counts[key]
                matched = weighted(positive, yes) + weighted(tally, no) - weighted(positive, no)
                z[key + "_right"] = matched
                z[key + "_wrong"] = weighted(tally, yes | no) - matched
        else:
            if mode not in ("edge", "flip"):
                ensure(m.possible >> i & 1, "truth removed")
            right = (yes & target) | (no & ~target)
            wrong = (no & target) | (yes & ~target)
            for k, c in counts.items():
                if k in ("new", "whole", "not_in_pool"):
                    mask = masks[k]
                    z[k + "_right"] = (mask & right).bit_count()
                    z[k + "_wrong"] = (mask & wrong).bit_count()
                else:
                    z[k + "_right"] = weighted(c, right)
                    z[k + "_wrong"] = weighted(c, wrong) if wrong else 0
        rows[str(cap)] = z
    return rows


def independent(first, pairs, mode, target):
    # Independent implementation: retain a set of original rule indices and count
    # votes on each taught prefix, without Meaning, its bit masks or its tie handler.
    alive = set(range(len(RULES)))
    for j, (s, answer) in enumerate(pairs):
        support = [(max(len(alive & q), len(alive - q)), len(k), k) for k, q in first]
        key = min(support)
        ensure(key[2] == s and key[0] < len(alive), "not a minimax split")
        if mode != "leg":
            ensure(
                answer == (bool(target & bit(s)) ^ (mode == "flip" and j == 2)),
                "teacher saw the wrong answer",
            )
        alive = {i for i in alive if bool(RULES[i] & bit(s)) == answer}
        if j + 1 in BUDGETS or j + 1 == len(pairs):
            m, yes, no = response(pairs[: j + 1])
            ensure(m.count == len(alive), "changed version space")
            if alive and len({r[1] for r in pairs[: j + 1]}) == 2:
                always_yes, always_no = 0, 0
                for key in SHAPES:
                    answers = {bool(RULES[i] & bit(key)) for i in alive}
                    if answers == {True}:
                        always_yes += bit(key)
                    elif answers == {False}:
                        always_no += bit(key)
                ensure((yes, no) == (always_yes, always_no), "not a unanimous answer")
    if len(pairs) < max(BUDGETS):
        ensure(
            all(not (alive & support and alive - support) for _, support in first),
            "stopped while uncertain",
        )


def conditions():
    for mode in PRACTICE:
        yield mode, "-", RULES if mode not in ("leg", "edge") else EDGES if mode == "edge" else [0]
    for seed in SEEDS:
        yield "random", str(seed), RULES


def empty():
    return {str(n): Counter() for n in BUDGETS}


def add(out, more):
    for k, v in more.items():
        out[k].update(v)


def experiment(inputs, *, sink=None, stream=None, verify=False):
    first, counts, _, _ = inputs
    masks = {k: sum(bit(s) for s in counts[k]) for k in ("new", "whole", "not_in_pool")}
    choices = [(s, {i for i, v in enumerate(RULES) if v & bit(s)}) for s in first]
    result = {}
    random_summary = empty()
    for mode, run, targets in conditions():
        total = empty()
        separate = {}
        for i, truth in enumerate(targets):
            if stream is None:
                pairs = select(first, mode, i, truth, int(run) if run != "-" else 0)
                sink.write(fmt.dump([mode, run, i, pairs]) + b"\n")
            else:
                name, seed, index, pairs = json.loads(next(stream))
                ensure((name, seed, index) == (mode, run, i), "archive order")
                if verify or mode not in ("random", "active", "edge", "flip"):
                    expected = select(first, mode, i, truth, int(run) if run != "-" else 0)
                    ensure([tuple(v) for v in pairs] == expected, "nonreproducible choice")
            if verify and mode in ("active", "leg", "flip", "edge"):
                independent(choices, pairs, mode, truth)
            row = score(inputs, mode, i, truth, pairs, masks)
            add(total, row)
            if mode == "edge":
                separate[str(i)] = dict(covered=truth in RULES, tests=row)
        if mode == "random":
            result.setdefault("seeds", {})[run] = total
            add(random_summary, total)
        else:
            result[mode] = total
            if separate:
                result["outside"] = separate
        if sink:
            print(
                mode,
                run,
                "8",
                total["8"]["queries"],
                total["8"]["new_right"],
                total["8"]["new_wrong"],
                flush=True,
            )
    if stream:
        ensure(next(stream, None) is None, "unaccounted teaching")
    result["random"] = random_summary
    return result


def run(origin, out):
    ensure(len(SHAPES) == 277 and len(RULES) == len(set(RULES)) == 594, "unexpected universe")
    sources_before = sources()
    inputs = prepare(origin)
    out.mkdir(mode=0o700)
    with lzma.open(out / "history.xz", "xb", preset=1) as sink:
        trials = experiment(inputs, sink=sink)
    ensure(sources() == sources_before, "program changed while running")
    return dict(
        schema="tfcd.patterns.eval.v1",
        sources=sources_before,
        input=digest(origin / "sequence.xz"),
        raw=digest(out / "history.xz"),
        questions=inputs[3],
        programs=fmt.code(catalogue()),
        trials=trials,
    )


def audit(doc, rhythm, folder=None, origin=None, *, verify=False):
    ensure(
        doc["schema"] == "tfcd.patterns.eval.v1"
        and doc["input"] == rhythm["raw"]
        and doc["sources"] == sources()
        and doc["programs"] == fmt.code(catalogue()),
        "instruction data or symbols changed",
    )
    trials = doc["trials"]
    ensure(set(trials["seeds"]) == {str(i) for i in SEEDS}, "missing draw")
    summary = empty()
    for x in trials["seeds"].values():
        add(summary, x)
    ensure(summary == trials["random"], "different random totals")
    for mode in (*PRACTICE, "random"):
        for cap in BUDGETS:
            r = trials[mode][str(cap)]
            n = (
                len(RULES) * len(SEEDS)
                if mode == "random"
                else len(EDGES)
                if mode == "edge"
                else 1
                if mode == "leg"
                else len(RULES)
            )
            ensure(
                n == r["terms"] == r["resolved"] + r["conflict"] + r["ambiguous"]
                and 0 <= r["queries"] <= cap * n
                and 0 <= r["no_more"] <= r["ambiguous"],
                "incomplete terms",
            )
            for k in ("relative", "other", "pamap") if mode == "leg" else GROUPS:
                right, wrong = r[k + "_right"], r[k + "_wrong"]
                ensure(
                    right >= 0 and wrong >= 0 and right + wrong <= n * doc["questions"]["counts"][k],
                    "incorrect denominator",
                )
                if mode not in ("edge", "flip", "leg"):
                    ensure(not wrong and not r["conflict"], "teacher rule excluded")
    if folder:
        ensure(
            digest(folder / "history.xz") == doc["raw"] and fmt.read(folder / "report.json") == doc,
            "response archive",
        )
        inputs = prepare(origin)
        ensure(inputs[3] == doc["questions"], "different series")
        with lzma.open(folder / "history.xz") as stream:
            result = experiment(inputs, stream=stream, verify=verify)
        ensure(fmt.dump(result) == fmt.dump(trials), "recomputed results differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("origin", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = run(args.origin, args.out)
    write(args.out / "report.json", record)
    audit(
        record,
        fmt.read(args.origin / "report.json"),
        args.out if args.verify else None,
        args.origin,
        verify=args.verify,
    )
    print("review complete", record["questions"]["counts"])
