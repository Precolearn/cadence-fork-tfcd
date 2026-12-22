"""Score compositional semantics across environments using only demonstrated sentences."""

import argparse
import itertools
import json
import string
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.trace import ensure

NOUN = ("右", "左", "上", "下")
DELTA = ((1, 0), (-1, 0), (0, 1), (0, -1))
STARTS = list(itertools.product(range(5), repeat=2))
TARGETS = ("gear", "tanks")


def language(seed):
    rng = np.random.default_rng([seed, 200303])
    symbols = []
    while len(symbols) < 7:
        word = "".join(rng.choice(list(string.ascii_lowercase), 5))
        if word not in symbols:
            symbols.append(word)
    indexes = rng.permutation(4)
    roles = {w: int(i) for w, i in zip(symbols[:4], indexes, strict=True)}
    x, y, z = symbols[4:]
    if seed % 2 == 0:
        join = {x: lambda a, b: a + b, y: lambda a, b: b + a}
    else:
        join = {x: lambda a, b: b + a, y: lambda a, b: a + b}
    join[z] = (lambda a, b: a + b + a) if seed % 4 < 2 else (lambda a, b: b + a + b)
    return roles, join


def teach(lab, roles, join):
    a, b, c, d = roles
    x, y, z = join
    lessons = ((a, x, b), (a, x, c), (a, x, d), (b, y, c), (b, z, d))
    record = []
    ambiguity = False
    for i, (u, t, v) in enumerate(lessons):
        phrase = f"{u} {t} {v}"
        values = join[t]([roles[u]], [roles[v]])
        answer = lab.reply("如果 " + " ".join(NOUN[j] for j in values))
        ensure(answer.get("trial") and answer["simulator_checked"], "unverified lesson")
        result = lab.walk(answer["trial"], "", phrase)
        ensure(result["kind"] == "walk", "not executed")
        g = lab.mind.grammar
        record.append(dict(phrase=phrase, steps=len(values), interpretations=len(g.models)))
        if i == 0:
            ambiguity = lab.reply("新語 " + a)["kind"] == "abstain" and len(g.models) == 2
    unknown = lab.reply("新語 未見")["kind"] == "abstain"
    before = lab.owner.current
    challenge = lab.reply("如果 右 右")
    try:
        lab.walk(challenge["trial"], "", f"{a} {x} {a}" if roles[a] != 0 else f"{b} {x} {b}")
    except ValueError:
        pass
    else:
        raise AssertionError("conflicting lesson accepted")
    ensure(before == lab.owner.current and before.data == lab.mind.pack(), "contradiction mutated memory")
    return dict(
        lessons=record,
        ambiguous=ambiguity,
        unknown=unknown,
        conflicting=True,
        steps=sum(t["steps"] for t in record),
        receipt=lab.owner.current.digest,
    )


def truth(name, start, actions):
    path = [start]
    for j in actions:
        dx, dy = DELTA[j]
        v = path[-1][0] + dx, path[-1][1] + dy
        if name == "tanks" and not all(0 <= n < 5 for n in v):
            return None
        path.append(tuple(n % 5 for n in v))
    return path


def actual(mind, plant, actions):
    route = mind.imagine_effects(plant.name, actions) if actions is not None else None
    if route is None:
        return None
    buttons, forecast = route
    path = [mind.position[plant.name]]
    for k in buttons:
        path.append(plant.transition(path[-1], k))
    ensure(path == forecast, "simulation disagrees with prediction")
    return path


def examine(lab, roles, join):
    name = lab.active
    learner = lab.mind
    plant = lab.worlds[name]
    before = learner.position[name]
    seen = {s for s, _ in learner.sentences}
    score = Counter(
        {
            k: 0
            for k in (
                "queries",
                "literal",
                "valid",
                "reached",
                "blocked",
                "abstained",
                "lookup",
                "wrong",
                "different",
                "sensitive",
                "correct_meaning",
            )
        }
    )
    try:
        for a, b, c in itertools.product(roles, repeat=3):
            for u, v in itertools.product(join, repeat=2):
                aa, bb, cc = [roles[a]], [roles[b]], [roles[c]]
                left = join[v](join[u](aa, bb), cc)
                right = join[u](aa, join[v](bb, cc))
                readings = ((f"({a} {u} {b}) {v} {c}", left), (f"{a} {u} ({b} {v} {c})", right))
                arms = []
                for sentence, outcome in readings:
                    pos = STARTS[score["queries"] % 25]
                    learner.position[name] = pos
                    expected = truth(name, pos, outcome)
                    meaning = learner.grammar.translate(sentence)
                    arms.append(meaning)
                    score["correct_meaning"] += int(meaning == [DELTA[i] for i in outcome])
                    heard = actual(learner, plant, meaning)
                    score["queries"] += 1
                    score["lookup"] += int(sentence in seen)
                    score["wrong"] += int(expected != heard)
                    if expected is None:
                        score["blocked"] += 1
                        score["abstained"] += int(heard is None)
                    else:
                        score["valid"] += 1
                        score["reached"] += int(heard == expected)
                        simple = actual(learner, plant, [DELTA[t] for t in aa + bb + cc])
                        score["literal"] += int(simple == expected)
                score["different"] += int(left != right)
                score["sensitive"] += int(left != right and arms[0] != arms[1])
    finally:
        learner.position[name] = before
    ensure(lab.owner.current.data == learner.pack(), "test leaked into persistence")
    return dict(score)


def trial(seed, root):
    roles, join = language(seed)
    initialize(root)
    with journal(root) as j:
        lab = Lab(j, seed)
        lab.train("track")
        row = teach(lab, roles, join)
    with journal(root) as j:
        lab = Lab(j, seed)
        row.update(
            seed=seed,
            reloaded=(
                j.current.digest == row["receipt"]
                and lab.mind.live is None
                and lab.mind.trial_budget == 0
            ),
        )
        for name in TARGETS:
            lab.train(name)
            row[name] = examine(lab, roles, join)
    return row


def total(rows):
    totals = {}
    for name in TARGETS:
        t = Counter()
        for r in rows:
            t.update(r[name])
        totals[name] = dict(t)
    for k in ("ambiguous", "unknown", "conflicting", "steps", "reloaded"):
        totals[k] = sum(int(r[k]) for r in rows)
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        rows = [trial(seed, Path(d) / str(seed)) for seed in range(200, 220)]
    report = dict(schema="tfcd.phrases.v1", protocol="PHRASE_PROTOCOL.md", rows=rows, totals=total(rows))
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
    print(json.dumps(report["totals"], sort_keys=True))


if __name__ == "__main__":
    main()
