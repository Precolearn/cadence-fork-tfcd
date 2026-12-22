"""Apply observed directions to previously learned comparisons without looking up missing times."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import detail_eval as d
import reconfirm_eval as r

from tfcd.artifacts import digest, write
from tfcd.detail import decide
from tfcd.experience import tape
from tfcd.intervals import changes
from tfcd.memory_scene import LAYOUT, board, extend, transitions
from tfcd.order_recall import Recall, order_by_link
from tfcd.trace import ensure

SCHEMA = "tfcd.reconfirm-transfer.v1"
SEED = 4300000
BANDS = ("valid", "twice", "during")
COLS = ("n", "eligible", "correct", "wrong", "retained", "spurious", "reads")
ANSWERS = (False, True, None)
KEYS = ("forward", "reverse", "unknown")
read = d.lesson.bench.read


class Direction(NamedTuple):
    """Only the link this learner was asked about has an answer."""

    link: tuple[str, ...]
    result: bool | None

    def orientation(self, link):
        return self.result if self.link == link else None


def files():
    return {
        **r.files(),
        **d.files(),
        **{
            key: digest(d.ROOT / key)
            for key in (
                "research/RECONFIRM_TRANSFER.md",
                "tools/reconfirm_transfer.py",
                "tests/test_reconfirm_transfer.py",
            )
        },
    }


def signature(item):
    return hashlib.sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def arrangement(group, h):
    perm = list(range(8))
    random.Random(SEED + group * 1000 + h).shuffle(perm)
    return perm


def pick(sessions):
    # Board offsets always reset at a participant boundary.
    return [(i, j, seq[j : j + 8]) for i, seq in enumerate(sessions) for j in range(0, len(seq) - 7, 8)]


def clauses(guide, words, rows):
    events = dict(zip(LAYOUT, rows, strict=True))
    visible = board(rows)
    real, found, trials = [], [], []
    for x, y, terms, big in d.CASES:
        query = words.query(visible, terms, big)
        trial = decide(guide, query, lambda cell: events[cell].distance)
        pos = d.lesson.walk(trial.answer.actions)
        ensure(pos == trial.answer.cell, "walk disagrees with named cell")
        target, kind = d.oracle(rows, x, y, big)
        real.append(target)
        found.append(pos)
        trials.append(
            [
                kind,
                target,
                pos,
                trial.reason,
                list(trial.answer.actions or ()),
                [list(pair) for pair in trial.evidence],
            ]
        )
    return real, found, trials


def paired(rows, real, found, link, answer):
    # The actor only receives its direction, resolved positions and a timestamp callback.
    # Score its one return value against both possible true directions outside the learner.
    events = dict(zip(LAYOUT, rows, strict=True))
    model = Direction(link, answer)
    scores = [Counter(dict.fromkeys(COLS, 0)) for _ in range(2)]
    trace = hashlib.sha256()
    for i, j in d.PAIRS:
        visits = []

        def when(cell, visits=visits):
            visits.append(cell)
            t = events[cell]
            return t.before.at, t.after.at

        reply = order_by_link(model, link, found[i], found[j], when)
        ready = reply.status == "ok"
        ensure(
            (answer is not None or not visits)
            and (tuple(visits) == reply.sequence if ready else not visits),
            "unexpected time access",
        )
        trace.update(json.dumps([reply, visits], separators=(",", ":")).encode() + b"\n")
        a, b = real[i], real[j]
        eligible = a is not None and b is not None and a != b
        for reverse, score in enumerate(scores):
            score["n"] += 1
            score["reads"] += len(visits)
            if not eligible:
                score["spurious"] += int(ready)
                continue
            score["eligible"] += 1
            if not ready:
                score["retained"] += 1
                continue
            u, v = (b, a) if reverse else (a, b)
            ta, tb = events[u].after.at, events[v].after.at
            expected = Recall("ok", (u, v), (ta, tb), ta < tb)
            score["correct" if expected == reply else "wrong"] += 1
    return dict(path=trace.hexdigest(), counts=[dict(s) for s in scores])


def panel(guide, words, sessions, g, h):
    blocks = pick(sessions)
    i, j, chosen = blocks[h % len(blocks)]
    perm = arrangement(g, h)
    rows = tuple(chosen[v] for v in perm)
    real, found, trials = clauses(guide, words, rows)
    matrix = {}
    for key, guess in zip(KEYS, ANSWERS, strict=True):
        # Same interface for either named link. Reusing this output never changes its weight.
        left, right = (paired(rows, real, found, link, guess) for link in d.LINKS)
        ensure(left == right, "unexpected dependence on the label of a known direction")
        matrix[key] = left
    return dict(
        boards=len(blocks),
        source=i,
        offset=j,
        permutation=perm,
        clauses=signature(trials),
        positions=real,
        choices=found,
        duration_reads=sum(len(x[-1]) for x in trials),
        matrix=matrix,
    )


def combine(archive, directions):
    totals = {name: {b: {m: Counter() for m in r.MODES} for b in BANDS} for name in d.NAMES}
    for h, _, noise, _, mode, guess, truth, _ in r.series(directions):
        band = "valid" if noise in r.VALID else noise
        key = KEYS[ANSWERS.index(guess)]
        for name, panels in archive.items():
            cells = panels[h]["matrix"][key]["counts"]
            totals[name][band][mode].update(cells[int(truth)])
    return totals


def run(cache, pages, directions):
    learner, words, identity = d.lesson.earlier(cache)
    prior, wear, electric = d.lesson.groups(pages)
    training = (tuple(itertools.chain.from_iterable(wear[:3])), electric[: d.LIMIT])
    labels = [d.lesson.demonstrate(t) for t in training]
    later = tuple(itertools.islice(transitions(changes(tape("electric"))), 2 * d.LIMIT, 4 * d.LIMIT))
    ensure(len(later) == 2 * d.LIMIT, "truncated meter")
    groups = (wear[3:10], wear[10:], [electric[d.LIMIT :]], [later])
    records = {}
    for g, (name, sessions) in enumerate(zip(d.NAMES, groups, strict=True)):
        guide = extend(learner, labels[g // 2][0])
        records[name] = [panel(guide, words, sessions, g, h) for h in range(r.population(False))]
    return dict(
        schema=SCHEMA,
        seed=SEED,
        files=files(),
        model=identity,
        sources=prior,
        labels=[label[1] for label in labels],
        directions=signature(directions),
        recoded=directions["recoded"],
        records=records,
        totals=combine(records, directions),
    )


def counts_for(real, found, answer, truth):
    # Independent check on positions only, ignoring the implementation of time lookup.
    count = dict.fromkeys(COLS, 0)
    for i, j in itertools.combinations(range(38), 2):
        count["n"] += 1
        target = [real[i], real[j]]
        actual = [found[i], found[j]]
        eligible = None not in target and len(set(target)) == 2
        returned = answer is not None and None not in actual and len(set(actual)) == 2
        count["reads"] += 2 * int(returned)
        if not eligible:
            count["spurious"] += int(returned)
        else:
            count["eligible"] += 1
            if not returned:
                count["retained"] += 1
            else:
                if answer:
                    actual.reverse()
                if truth:
                    target.reverse()
                count["correct" if target == actual else "wrong"] += 1
    return count


def audit(doc, directions, detail, *, roots=None):
    r.audit(directions)
    ensure(
        not directions["development"]
        and doc["directions"] == signature(directions)
        and doc["recoded"] is directions["recoded"]
        and doc["seed"] == SEED
        and doc["schema"] == SCHEMA
        and doc["files"] == files()
        and doc["model"] == detail["earlier"]
        and doc["sources"] == detail["sources"]
        and doc["labels"] == [detail["calibration"][n]["used"] for n in d.SOURCES]
        and set(doc["records"]) == set(d.NAMES),
        "different transferred evidence",
    )
    groups = doc["sources"]["groups"]
    lengths = [
        [s["usable"] for s in groups[3:10]],
        [s["usable"] for s in groups[10:]],
        [d.LIMIT],
        [d.LIMIT * 2],
    ]
    for g, name in enumerate(d.NAMES):
        blocks = [(i, j) for i, n in enumerate(lengths[g]) for j in range(0, n - 7, 8)]
        items = doc["records"][name]
        ensure(
            len(items) == 32 and len(blocks) == detail["results"][name]["totals"]["boards"],
            "incorrect board count",
        )
        for h, item in enumerate(items):
            real, found = item["positions"], item["choices"]
            ensure(
                item["boards"] == len(blocks)
                and (item["source"], item["offset"]) == blocks[h % len(blocks)]
                and item["permutation"] == arrangement(g, h)
                and len(item["clauses"]) == 64
                and 0 <= item["duration_reads"] <= 38 * 8
                and len(real) == len(found) == 38
                and all(v is None or (type(v) is int and v in LAYOUT) for v in real + found)
                and set(item["matrix"]) == set(KEYS),
                "invalid panel",
            )
            for guess, key in zip(ANSWERS, KEYS, strict=True):
                cell = item["matrix"][key]
                expected = [counts_for(real, found, guess, v) for v in [False, True]]
                ensure(len(cell["path"]) == 64 and cell["counts"] == expected, "pair count mismatch")
    ensure(doc["totals"] == combine(doc["records"], directions), "transfer totals differ")
    if roots:
        ensure(doc == run(*roots, directions), "transfer replay changed")


def agree(a, b):
    ensure(
        not a["recoded"]
        and b["recoded"]
        and a["directions"] != b["directions"]
        and {**a, "recoded": True, "directions": b["directions"]} == b,
        "recoding changed transfer",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "pages", "directions", "detail", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    ensure(not args.out.exists(), "new report required")
    decisions = read(args.directions)
    ensure(decisions["recoded"] is bool(args.compare) and not decisions["development"], "wrong alphabet")
    result = run(args.cache, args.pages, decisions)
    audit(result, decisions, read(args.detail))
    if args.compare:
        agree(read(args.compare), result)
    write(args.out, result)
    for k, s in result["totals"].items():
        print(k, s["valid"]["focus"], s["twice"]["focus"], flush=True)
