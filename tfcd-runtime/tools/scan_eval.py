"""Induce the form and meaning of navigation expressions without access to any test item."""

import argparse
import hashlib
import json
import lzma
import random
import zipfile
from collections import Counter
from pathlib import Path

from tfcd.artifacts import digest, write
from tfcd.ask_phrase import questions
from tfcd.constructions import Answer, Syntax
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
PIN = "c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f"
ARCHIVE = "a50b4cfcf7fa09d15bc4247e79d6908942f0202e4d64f4719b263c0676dbe202"
TASKS = (
    "simple",
    "length",
    "addprim_jump",
    "addprim_turn_left",
    "template_jump_around_right",
    "template_right",
    "template_opposite_right",
    "template_around_right",
)
METHODS = ("all", "blind", "once", "flat", "table", "swap", "ask32", "ask64", "ask96", "short", "random")
BUDGET = 96


def sources():
    return {
        p: digest(ROOT / p)
        for p in (
            "research/SYNTAX_PROTOCOL.md",
            "src/tfcd/constructions.py",
            "src/tfcd/ask_phrase.py",
            "tools/scan_eval.py",
        )
    }


def read(z, task, stage):
    group = task.split("_")[0].replace("addprim", "add_prim")
    name = f"SCAN-{PIN}/{group}_split/tasks_{stage}_{task}.txt"
    data = z.read(name)
    pairs = []
    for line in data.decode("ascii").splitlines():
        label, command = line.split(":", 1)
        text, result = command.split(" OUT:")
        x, y = tuple(text.split()), tuple(result.split())
        ensure(label == "IN" and x and y, "malformed command")
        pairs.append((x, y))
    return pairs, dict(
        hash=hashlib.sha256(data).hexdigest(), rows=len(pairs), max_output=max(len(v) for _, v in pairs)
    )


def opaque(items):
    a = {}
    b = {}
    cases = []
    for x, y in items:
        sx = tuple(a.setdefault(u, "x" + str(6001 - 7 * len(a))) for u in x)
        sy = tuple(b.setdefault(v, "o" + str(408 - 5 * len(b))) for v in y)
        cases.append((sx, sy))
    return Syntax(cases, align=True), a, {v: k for k, v in b.items()}


def smaller(pool):
    # The chooser receives only the pool keys and the existing ledger of demonstrations.
    names = list(pool)
    indices = {x: i for i, x in enumerate(names)}
    taught = []
    answers = {}
    for _ in range(BUDGET // 8):
        current = Syntax(((x, pool[x]) for x in taught), align=True)
        batch = questions(current, names, 8)
        ensure(len(batch) == 8 and not set(batch).intersection(taught), "repeated question")
        taught.extend(batch)
        if len(taught) % 32 == 0:
            answers["ask" + str(len(taught))] = taught.copy()
    answers["short"] = sorted(names, key=len)[:BUDGET]
    answers["random"] = random.Random(71503).sample(names, BUDGET)
    return {k: Syntax(((x, pool[x]) for x in query), align=True) for k, query in answers.items()}, {
        k: [indices[x] for x in query] for k, query in answers.items()
    }


def swap(g, x):
    replicas = set()
    for i, w in enumerate(x):
        new = g.atoms.get((w,))
        if not new or len(new.result) != 1:
            continue
        for (token,), u in g.atoms.items():
            if len(u.result) != 1 or token == w:
                continue
            prev = (*x[:i], token, *x[i + 1 :])
            if (y := g.facts.get(prev)) and u.result[0] in y:
                replicas.add(tuple(new.result[0] if t == u.result[0] else t for t in y))
    if len(replicas) == 1:
        return Answer("derived", next(iter(replicas)))
    return Answer("ambiguous" if replicas else "unknown", ())


def proof(g, x, answer):
    if not answer.output:
        return
    if answer.status == "seen":
        ensure(g.facts[x] == answer.output, "invalid copy")
        return

    def replay(node):
        if not node.children:
            (idx,) = node.indices
            leaf = answer.units[idx]
            ensure(g.atoms[leaf.word] == leaf, "unknown lexical argument")
            return leaf.word, leaf.result
        rule = g.rules[node.frame]
        ensure(node.order in rule.options and rule.supported, "unlicensed production")
        args = [replay(child) for child in node.children]
        words = iter(a[0] for a in args)
        form = tuple(t for p in rule.frame for t in (next(words) if not p else (p,)))
        ensure(next(words, None) is None, "dropped input")
        action = tuple(q for i in node.order for q in args[i][1])
        return form, action

    ensure(answer.status == "derived" and answer.trees, "missing explanation")
    for tree in answer.trees:
        ensure(replay(tree) == (x, answer.output), "invalid derivation")


def compute(z, task):
    train, start = read(z, task, "train")
    pool = dict(train)
    ensure(all(pool[x] == y for x, y in train), "inconsistent teaching")
    start["unique"] = len(pool)
    items = list(pool.items())
    master = Syntax(items, align=True)
    one = Syntax(items, align=True, minimum=1)
    masked, aliases, meaning = opaque(items)
    little, indices = smaller(pool)
    info = dict(
        units=len(master.atoms),
        tentative=sum(v.inferred for v in master.atoms.values()),
        rules=len(master.rules),
        priorities=len(master.before),
        excess=master.excess,
        active_units=len(little["ask96"].atoms),
        active_rules=len(little["ask96"].rules),
        active_priorities=len(little["ask96"].before),
    )
    test, end = read(z, task, "test")
    end["overlap"] = sum(x in pool for x, _ in test)
    end["unique"] = len({x for x, _ in test})
    rows = []
    for x, y in test:
        all_answers = master.interpret(x)
        anon = masked.interpret(tuple(aliases.get(w, "unknown") for w in x))
        blind = Answer(anon.status, tuple(meaning[t] for t in anon.output))
        ensure(blind[:2] == all_answers[:2], "token substitution changed a decision")
        proof(master, x, all_answers)
        exact = Answer("seen", pool[x]) if x in pool else Answer("unknown", ())
        checks = [
            all_answers,
            blind,
            one.interpret(x),
            master.interpret(x, precedence=False),
            exact,
            swap(master, x),
            *(m.interpret(x) for m in little.values()),
        ]
        proof(little["ask96"], x, checks[METHODS.index("ask96")])
        rows.append([x, y, [(a.status, a.output) for a in checks]])
    return dict(train=start, test=end, model=info, queried=indices), rows


def tally(rows):
    results = {k: Counter(right=0, wrong=0, held=0) for k in METHODS}
    for x, expected, choices in rows:
        ensure(
            len(choices) == len(METHODS) and x and expected and choices[0] == choices[1], "changed row"
        )
        for name, (status, y) in zip(METHODS, choices, strict=True):
            c = results[name]
            ensure(
                status in ("unknown", "derived", "seen", "overlap", "ambiguous", "limit", "conflict")
                and bool(y) == (status in ("seen", "derived")),
                "inconsistent response",
            )
            c["status_" + status] += 1
            c["right" if y == expected else "wrong" if y else "held"] += 1
    return {k: dict(v) for k, v in results.items()}


def packed(rows):
    return b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode("ascii") for r in rows)


def audit(doc, folder=None, archive=None, *, replay=False):
    ensure(
        doc["schema"] == "tfcd.scan.study.v1"
        and doc["files"] == sources()
        and doc["archive"] == ARCHIVE
        and doc["commit"] == PIN
        and doc["methods"] == list(METHODS)
        and set(doc["tasks"]) == set(TASKS),
        "changed study",
    )
    for info in doc["tasks"].values():
        n = info["test"]["rows"]
        m = info["train"]["unique"]
        scores = info["scores"]
        selected = info["queried"]
        ensure(
            n >= 1
            and 96 <= m <= info["train"]["rows"]
            and 0 <= info["test"]["overlap"] <= n
            and set(scores) == set(METHODS)
            and scores["all"] == scores["blind"]
            and set(selected) == set(METHODS[6:]),
            "different task",
        )
        for v in scores.values():
            ensure(
                min(v["right"], v["wrong"], v["held"]) >= 0
                and v["right"] + v["wrong"] + v["held"] == n
                and n == sum(q for j, q in v.items() if j.startswith("status_"))
                and v.get("status_derived", 0) + v.get("status_seen", 0) == n - v["held"],
                "bad score",
            )
        for k, arr in selected.items():
            count = int(k[3:]) if k.startswith("ask") else BUDGET
            ensure(
                len(set(arr)) == len(arr) == count
                and min(arr) >= 0
                and max(arr) < m
                and (not k.startswith("ask") or arr == selected["ask96"][:count]),
                "different label exposure",
            )
    if folder is None:
        return
    ensure(archive and digest(archive) == ARCHIVE, "wrong archive")
    with zipfile.ZipFile(archive) as z:
        for task in TASKS:
            part = doc["tasks"][task]
            path = folder / (task + ".xz")
            ensure(digest(path) == part["log"], "changed record")
            with lzma.open(path, "rb") as f:
                lines = f.read()
                rows = [json.loads(row) for row in lines.splitlines()]
            training, start = read(z, task, "train")
            practice = dict(training)
            start["unique"] = len(practice)
            test, end = read(z, task, "test")
            end["overlap"] = sum(x in practice for x, _ in test)
            end["unique"] = len({x for x, _ in test})
            ensure(
                start == part["train"]
                and end == part["test"]
                and [(tuple(x), tuple(y)) for x, y, _ in rows] == test
                and part["scores"] == tally(rows),
                "wrong source or answer count",
            )
            if replay:
                meta, again = compute(z, task)
                ensure(
                    all(meta[k] == part[k] for k in meta) and packed(again) == lines,
                    "different training or output",
                )


def run(archive, folder):
    ensure(digest(archive) == ARCHIVE, "unexpected source")
    folder.mkdir(mode=0o700)
    doc = dict(
        schema="tfcd.scan.study.v1",
        files=sources(),
        archive=ARCHIVE,
        commit=PIN,
        methods=list(METHODS),
        tasks={},
    )
    with zipfile.ZipFile(archive) as z:
        for task in TASKS:
            receipt, rows = compute(z, task)
            path = folder / (task + ".xz")
            with lzma.open(path, "xb", preset=3) as dst:
                dst.write(packed(rows))
            receipt["scores"] = tally(rows)
            receipt["log"] = digest(path)
            doc["tasks"][task] = receipt
            print(
                task,
                receipt["test"]["rows"],
                [v["right"] for v in receipt["scores"].values()],
                flush=True,
            )
    audit(doc, folder, archive)
    write(folder / "report.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.archive, args.out)
