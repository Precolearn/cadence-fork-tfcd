"""Retest the published task divisions and contrast two indistinguishable training histories."""

import argparse
import hashlib
import json
import lzma
import random
import zipfile
from collections import Counter
from itertools import permutations
from pathlib import Path

import scan_eval as original

from tfcd.artifacts import digest, write
from tfcd.ask_phrase import questions
from tfcd.constructions import Syntax
from tfcd.grammar_revision import Revision, attest
from tfcd.trace import ensure

STEPS = ("first", "recut", "project", "revised", "blind", "ask96")
SEEDS = range(9030, 9094)
TEACHERS = ("whole", "last")


def sources():
    return original.sources() | {
        p: digest(original.ROOT / p)
        for p in (
            "src/tfcd/grammar_revision.py",
            "tools/syntax_revision.py",
            "research/SYNTAX_REVIEW_PROTOCOL.md",
        )
    }


def token(rng, pool):
    i = rng.randrange(len(pool))
    return pool.pop(i)


def script(seed):
    gen = random.Random(seed)
    symbols = list("甲乙丙丁戊己庚辛壬癸辰巳午未申")
    nouns = [token(gen, symbols) for _ in range(4)]
    moves = {w: (str(i),) * gen.randint(1, 3) for i, w in enumerate(nouns)}
    tail, alt, link, other = [token(gen, symbols) for _ in range(4)]
    first, second = gen.sample((2, 3), 2)
    order = gen.choice(((0, 1), (1, 0), (0, 1, 0), (1, 0, 1)))
    choice = gen.choice([p for p in ((0, 1), (1, 0), (0, 1, 0), (1, 0, 1)) if p != order])

    def apply(x, rule, y):
        return sum(((moves[x], y)[k] for k in rule), ())

    seen = []
    for x in nouns:
        seen.extend([((x,), moves[x]), ((x, tail), moves[x] * first), ((x, alt), moves[x] * second)])
    variants = {}
    for x, y in permutations(nouns, 2):
        a = apply(x, order, moves[y])
        b = apply(x, choice, moves[y])
        seen.extend(
            [
                ((x, link, y), a),
                ((x, other, y), b),
                ((x, link, y, alt), a * second),
                ((x, other, y, tail), b * first),
                ((x, other, y, alt), b * second),
            ]
        )
        variants[x, link, y, tail] = dict(whole=a * first, last=apply(x, order, moves[y] * first))
    gen.shuffle(seen)
    unseen = list(variants)
    gen.shuffle(unseen)
    ensure(all(y["last"] != y["whole"] for y in variants.values()), "identical answers")
    return seen, unseen[:4], unseen[4:], variants


def twins(seed):
    train, pool, test, hidden = script(seed)
    queries = questions(Syntax(train), pool, 2)
    ensure(len(queries) == 2 and not set(queries) & set(test), "wrong question sequence")
    records = []
    for who in TEACHERS:
        for n in range(3):
            taught = train + [(x, hidden[x][who]) for x in queries[:n]]
            g = Syntax(taught)
            r = Revision(g, repair=False)
            replies = [(x, hidden[x][who], g.interpret(x).output, r.read(x).output) for x in test]
            records.append([who, n, r.outcome, replies])
    return [seed, hashlib.sha256(original.packed(train)).hexdigest(), queries, records]


def summary(rows):
    scores = {
        f"{k}-{n}": [Counter(right=0, wrong=0, held=0) for _ in (0, 1)]
        for k in TEACHERS
        for n in range(3)
    }
    for expected, (seed, identity, queries, records) in zip(SEEDS, rows, strict=True):
        ensure(
            seed == expected and len(identity) == 64 and len(queries) == 2 and len(records) == 6,
            "bad pairs",
        )
        for a, b in zip(records[0][3], records[3][3], strict=True):
            ensure(a[0] == b[0] and a[1] != b[1] and a[2:] == b[2:], "leak across teachers")
        for i, (who, n, outcome, tests) in enumerate(records):
            ensure(
                who == TEACHERS[i // 3]
                and n == i % 3
                and len(tests) == 8
                and outcome in ("adopted", "unchanged", "limit", "contradiction"),
                "different teacher",
            )
            for x, y, one, two in tests:
                ensure(x not in queries and y, "probe used as a test")
                for idx, v in enumerate((one, two)):
                    scores[f"{who}-{n}"][idx]["right" if v == y else "wrong" if v else "held"] += 1
    return {k: list(map(dict, v)) for k, v in scores.items()}


def check_tree(revision, x, ans):
    if not ans.output:
        return
    g = revision.language
    if ans.status == "seen":
        ensure(g.facts[x] == ans.output, "misremembered output")
        return

    def compose(t):
        if not t.children:
            atom = ans.units[t.indices[0]]
            ensure(g.atoms[atom.word] == atom, "different atom")
            return atom.word, atom.result
        r = g.rules[t.frame]
        if not r.supported:
            ensure(
                revision.outcome == "adopted"
                and revision.projections[t.frame] == attest(g.rules, r)
                and revision.projections[t.frame],
                "unsupported borrowed frame",
            )
        ensure(t.order in r.options, "unknown argument order")
        args = [compose(v) for v in t.children]
        index = 0
        form = []
        for s in t.frame:
            if s:
                form.append(s)
            else:
                form.extend(args[index][0])
                index += 1
        ensure(index == len(args), "grammar arity")
        return tuple(form), tuple(sym for k in t.order for sym in args[k][1])

    ensure(ans.trees and all(compose(tree) == (x, ans.output) for tree in ans.trees), "wrong expansion")


def comparison(z, task, prior):
    rows, _ = original.read(z, task, "train")
    items = list(dict(rows).items())
    g = Syntax(items, align=True)
    a = Revision(g, project=False, extend=False)
    b = Revision(g, extend=False)
    c = Revision(g)
    hidden, aliases, mapping = original.opaque(items)
    anon = Revision(hidden)
    fewer = Revision(Syntax((items[i] for i in prior["queried"]["ask96"]), align=True))
    tests, _ = original.read(z, task, "test")
    out = []
    for x, y in tests:
        base = g.interpret(x)
        concealed = anon.read(tuple(aliases.get(w, "unknown") for w in x))
        guess = c.read(x)
        blind = tuple(mapping[k] for k in concealed.output)
        ensure(
            blind == guess.output and concealed.status == guess.status, "word identity changed decision"
        )
        reduced = fewer.read(x)
        cut = a.read(x)
        fill = b.read(x)
        for stage, answer in ((a, cut), (b, fill), (c, guess), (anon, concealed), (fewer, reduced)):
            check_tree(stage, tuple(aliases.get(w, "unknown") for w in x) if stage is anon else x, answer)
        out.append([x, y, [base.output, cut.output, fill.output, guess.output, blind, reduced.output]])
    decisions = [q.outcome for q in (a, b, c, anon, fewer)]
    return out, dict(
        outcomes=decisions, removed=len(c.removed), projected=len(c.projections), extra=len(c.extra)
    )


def score(rows):
    tally = {k: Counter(right=0, held=0, wrong=0) for k in STEPS}
    changes = Counter(gained=0, lost=0, changed=0)
    for x, y, answer in rows:
        ensure(x and y and answer[3] == answer[4], "bad prediction")
        for k, v in zip(STEPS, answer, strict=True):
            tally[k]["right" if y == v else "wrong" if v else "held"] += 1
        changes["changed"] += answer[0] != answer[3]
        changes["gained"] += answer[0] != y and answer[3] == y
        changes["lost"] += answer[0] == y and answer[3] != y
    return dict(results={k: dict(v) for k, v in tally.items()}, change=dict(changes))


def save(folder, name, rows):
    path = folder / (name + ".xz")
    with lzma.open(path, "xb", preset=3) as f:
        f.write(original.packed(rows))
    return digest(path)


def restore(folder, name, checksum):
    path = folder / (name + ".xz")
    ensure(digest(path) == checksum, "changed records")
    with lzma.open(path) as f:
        return [json.loads(line) for line in f]


def audit(doc, prior, folder=None, original_folder=None, archive=None, *, replay=False):
    original.audit(prior)
    ensure(
        doc["schema"] == "tfcd.syntax.revision.v1"
        and doc["files"] == sources()
        and set(doc["tasks"]) == set(original.TASKS)
        and doc["methods"] == list(STEPS),
        "changed experiment",
    )
    for task, v in doc["tasks"].items():
        n = prior["tasks"][task]["test"]["rows"]
        results = v["results"]
        base = prior["tasks"][task]["scores"]["all"]
        ensure(
            set(results) == set(STEPS)
            and results["blind"] == results["revised"]
            and all(base[k] == v for k, v in results["first"].items()),
            "changed reference result",
        )
        for counts in results.values():
            ensure(sum(counts.values()) == n and min(counts.values()) >= 0, "incomplete score")
        delta = v["change"]
        ensure(
            results["first"]["right"] + delta["gained"] - delta["lost"] == results["revised"]["right"]
            and delta["gained"] + delta["lost"] <= delta["changed"] <= n,
            "bad revision count",
        )
    ensure(
        set(doc["twins"]) == {f"{k}-{n}" for k in TEACHERS for n in range(3)}
        and all(
            len(v) == 2 and all(sum(c.values()) == 8 * len(SEEDS) and min(c.values()) >= 0 for c in v)
            for v in doc["twins"].values()
        ),
        "missing paired worlds",
    )
    if not folder:
        return
    pairs = restore(folder, "pairs", doc["paired_log"])
    ensure(summary(pairs) == doc["twins"], "wrong paired summary")
    if replay:
        ensure(original.packed([twins(i) for i in SEEDS]) == original.packed(pairs), "changed decisions")
    ensure(original_folder and archive and digest(archive) == original.ARCHIVE, "missing evidence")
    with zipfile.ZipFile(archive) as z:
        for task in original.TASKS:
            receipt = doc["tasks"][task]
            first = prior["tasks"][task]
            trace = restore(folder, task, receipt["log"])
            ensure(all(receipt[k] == v for k, v in score(trace).items()), "bad re-evaluation")
            other = restore(original_folder, task, first["log"])
            for (x, y, v), (t, a, h) in zip(trace, other, strict=True):
                ensure((x, y, v[0]) == (t, a, h[0][1]), "modified first result")
            if replay:
                out, detail = comparison(z, task, first)
                ensure(
                    original.packed(trace) == original.packed(out) and detail == receipt["edits"],
                    "revised learner changed",
                )


def run(archive, prior_folder, folder):
    ensure(digest(archive) == original.ARCHIVE, "wrong source")
    prior = json.loads((prior_folder / "report.json").read_bytes())
    original.audit(prior, prior_folder, archive)
    folder.mkdir(mode=0o700)
    pairs = [twins(seed) for seed in SEEDS]
    doc = dict(
        schema="tfcd.syntax.revision.v1",
        files=sources(),
        methods=list(STEPS),
        twins=summary(pairs),
        paired_log=save(folder, "pairs", pairs),
        tasks={},
    )
    print(doc["twins"], flush=True)
    with zipfile.ZipFile(archive) as z:
        for task in original.TASKS:
            rows, edits = comparison(z, task, prior["tasks"][task])
            v = dict(**score(rows), edits=edits, log=save(folder, task, rows))
            doc["tasks"][task] = v
            print(task, [m["right"] for m in v["results"].values()], edits["outcomes"], flush=True)
    audit(doc, prior, folder, prior_folder, archive)
    write(folder / "report.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for path in ("archive", "previous", "out"):
        p.add_argument(path, type=Path)
    a = p.parse_args()
    run(a.archive, a.previous, a.out)
