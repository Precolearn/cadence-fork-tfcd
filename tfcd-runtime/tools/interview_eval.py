"""Elicit from an inventory of unheard tokens, with independently sampled meanings."""

import argparse
import itertools
import json
import random
import string
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

import phrases_eval as phrases

from tfcd.artifacts import digest
from tfcd.interview import ask as choose
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.phrases import Grammar
from tfcd.trace import ensure

SIZES = {"unique": 40, "synonym": 40, "same": 10}
POLICIES = ("active", "uniform")
BASE = Path(__file__).resolve().parents[1]
LIMIT = 5


def language(index):
    rng = random.Random(766737 + index)
    group = "unique" if index < 40 else "synonym" if index < 80 else "same"
    names = []
    while len(names) < 7:
        key = "".join(rng.choices(string.ascii_lowercase, k=4))
        if key not in names:
            names.append(key)
    axes = rng.sample(range(4), 4)
    if group == "synonym":
        axes[-1] = axes[0]
        rng.shuffle(axes)
    if group == "same":
        axes = [axes[0]] * 4
    # This interpreter has its own generator, independent of the learner.
    choices = [
        s for length in (2, 3, 4) for s in itertools.product("ab", repeat=length) if "a" in s and "b" in s
    ]
    specs = {name: "".join(rng.choice(choices)) for name in names[4:]}
    return group, dict(zip(names[:4], axes, strict=True)), specs


def teacher(specs):
    def make(pattern):
        def combine(a, b):
            moves = []
            for symbol in pattern:
                moves.extend(a if symbol == "a" else b)
            return moves

        return combine

    return {name: make(p) for name, p in specs.items()}


def experiment(index, policy, folder, explicit=False):
    ask = partial(choose, explicit_limit=explicit)
    group, roles, specs = language(index)
    seed = 200 + index % 20
    combine = teacher(specs)
    words, joins = " ".join(roles), " ".join(specs)
    rng = random.Random(807121 + index)
    initialize(folder)
    lessons = []
    observed = 0
    checks = 0
    snapshot = None
    for end in (2, LIMIT):
        with journal(folder) as j:
            lab = Lab(j, seed)
            if snapshot:
                ensure(
                    snapshot
                    == (j.current.digest, lab.mind.sentences, ask(lab.mind.grammar, words, joins)),
                    "changed after reloading",
                )
                checks += 1
            while len(lessons) < end:
                current = ask(lab.mind.grammar, words, joins)
                if not current.best:
                    break
                if not lab.mind.ready("track") or lab.mind.trial_budget < 4:
                    t = lab.mind.clock
                    lab.train("track")
                    observed += lab.mind.clock - t
                q = current.best if policy == "active" else rng.choice(current.questions)
                a, op, b = q.sentence.split()
                moves = combine[op]([roles[a]], [roles[b]])
                proposal = lab.reply("如果 " + " ".join(phrases.NOUN[k] for k in moves))
                ensure(
                    proposal.get("trial") and proposal["simulator_checked"],
                    "missing verified demonstration",
                )
                reply = lab.walk(proposal["trial"], "", q.sentence)
                ensure(reply["kind"] == "walk", "teaching failed")
                updated = ask(lab.mind.grammar, words, joins)
                ensure(updated.possibilities <= q.worst < current.possibilities, "partition mismatch")
                lessons.append(
                    dict(
                        question=q.sentence,
                        worst=q.worst,
                        candidates=len(current.questions),
                        before=current.possibilities,
                        after=updated.possibilities,
                        answer=moves,
                        models=len(lab.mind.grammar.models),
                    )
                )
            snapshot = (j.current.digest, lab.mind.sentences, ask(lab.mind.grammar, words, joins))
    with journal(folder) as j:
        lab = Lab(j, seed)
        last = ask(lab.mind.grammar, words, joins)
        ensure(snapshot == (j.current.digest, lab.mind.sentences, last), "changed final record")
        checks += 1
        t = lab.mind.clock
        lab.train("gear")
        observed += lab.mind.clock - t
        score = phrases.examine(lab, roles, combine)
        ensure(score["valid"] == score["queries"] == 1152 and score["lookup"] == 0, "nested domain")
        # The evaluator counts an unanswered feasible request as a miss.
        # Recount only a missing translation as a refusal. Wrong motions remain errors.
        refused = 0
        if score["wrong"]:
            for a, b, c in itertools.product(roles, repeat=3):
                for u, v in itertools.product(specs, repeat=2):
                    for text in (f"({a} {u} {b}) {v} {c}", f"{a} {u} ({b} {v} {c})"):
                        refused += int(lab.mind.grammar.translate(text) is None)
        return dict(
            index=index,
            group=group,
            policy=policy,
            lessons=lessons,
            checks=checks,
            remaining=last.possibilities,
            overloaded=last.overloaded,
            observation_steps=observed,
            receipt=snapshot[0],
            queries=score["queries"],
            correct=score["reached"],
            refused=refused,
            wrong=score["wrong"] - refused,
            matched_meanings=score["correct_meaning"],
        )


def replay_questions(rows, explicit):
    """Regenerate the choices from the public inventory and each prior answer only."""
    for row in rows:
        i = row["index"]
        group, roles, specs = language(i)
        ensure(row["group"] == group, "changed teacher group")
        sample = random.Random(807121 + i)
        combine = teacher(specs)
        grammar = Grammar(shared=True)

        next_choice = partial(
            choose, nouns=" ".join(roles), operators=" ".join(specs), explicit_limit=explicit
        )

        menu = next_choice(grammar)
        for turn in row["lessons"]:
            q = menu.best if row["policy"] == "active" else sample.choice(menu.questions)
            ensure(
                q is not None
                and q.sentence == turn["question"]
                and q.worst == turn["worst"]
                and len(menu.questions) == turn["candidates"]
                and menu.possibilities == turn["before"],
                "incorrect question selection",
            )
            a, op, b = q.sentence.split()
            moves = combine[op]([roles[a]], [roles[b]])
            ensure(moves == turn["answer"], "wrong teacher answer")
            grammar = grammar.learn(q.sentence, [phrases.DELTA[j] for j in moves])
            menu = next_choice(grammar)
            ensure(
                len(grammar.models) == turn["models"] and menu.possibilities == turn["after"],
                "changed compatible meanings",
            )
        ensure(
            menu.overloaded == row["overloaded"]
            and menu.possibilities == row["remaining"]
            and (menu.best is None or len(row["lessons"]) == LIMIT),
            "incorrect stopping rule",
        )


def summarize(rows):
    ensure(
        [(r["index"], r["policy"]) for r in rows] == list(itertools.product(range(90), POLICIES)),
        "missing teacher or policy",
    )
    groups = {}
    for group, size in SIZES.items():
        groups[group] = {}
        for policy in POLICIES:
            part = [r for r in rows if r["group"] == group and r["policy"] == policy]
            ensure(len(part) == size, "group size")
            result = Counter(
                {
                    k: 0
                    for k in (
                        "resolved",
                        "questions",
                        "steps",
                        "correct",
                        "refused",
                        "wrong",
                        "queries",
                        "checks",
                        "observation_steps",
                        "overflow_stops",
                    )
                }
            )
            for row in part:
                lessons = row["lessons"]
                ensure(
                    1 <= len(lessons) <= LIMIT
                    and row["correct"] + row["refused"] + row["wrong"] == row["queries"] == 1152
                    and row["wrong"] >= 0
                    and row["checks"] == 2
                    and row["remaining"] == lessons[-1]["after"],
                    "accounting",
                )
                count = 4**4 * 22**3
                for turn in lessons:
                    ensure(
                        turn["before"] == count and 1 <= turn["after"] <= turn["worst"] < count,
                        "unordered version counts",
                    )
                    count = turn["after"]
                result["resolved"] += int(count == 1)
                result["overflow_stops"] += int(bool(row["overloaded"]) and len(lessons) < LIMIT)
                result["steps"] += sum(len(s["answer"]) for s in lessons)
                result["questions"] += len(lessons)
                for k in ("correct", "refused", "wrong", "queries", "checks", "observation_steps"):
                    result[k] += row[k]
            groups[group][policy] = dict(result)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--explicit-limit", action="store_true", help="reproduce the original 512 limit on questions"
    )
    args = p.parse_args()
    out = args.output
    with tempfile.TemporaryDirectory() as location:
        rows = []
        for i in range(90):
            for policy in POLICIES:
                rows.append(experiment(i, policy, Path(location) / f"{i}-{policy}", args.explicit_limit))
            if i % 10 == 9:
                print("finished", i + 1, "teachers", flush=True)
    doc = dict(
        schema="tfcd.interview.v1",
        physical_authority=False,
        protocol=digest(BASE / "research/INTERVIEW_PROTOCOL.md"),
        rows=rows,
        totals=summarize(rows),
    )
    if not args.explicit_limit:
        doc["sharing"] = digest(BASE / "research/FACTORED_PROTOCOL.md")
        doc["schema"] = "tfcd.interview.v2"
    print(doc["totals"])
    with out.open("x", encoding="utf8") as f:
        print(json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    main()
