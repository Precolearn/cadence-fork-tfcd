"""Discovery, prospective confirmation, frozen transfer and independent target learning."""

import argparse
import hashlib
import json
import lzma
import random
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import analogy_eval
import motif_reference as ref

from tfcd.artifacts import digest, write
from tfcd.intervals import Event, changes, movements, together
from tfcd.motifs import Motifs, relation
from tfcd.trace import ensure

GROUPS = ("movement", "electric", "repeating", "reversed", "random")
METHODS = ("frozen", "transfer", "local")


def sources():
    files = (
        "src/tfcd/data/electric.bin",
        "src/tfcd/motifs.py",
        "tools/motif_reference.py",
        "tools/motifs_eval.py",
        "research/MOTIFS_PROTOCOL.md",
    )
    return analogy_eval.sources() | {v: digest(analogy_eval.ROOT / v) for v in files}


def sequences():
    data = analogy_eval.ROOT / "src/tfcd/data/electric.bin"
    yield "movement", changes(together(movements()))
    yield "electric", changes(zlib.decompress(data.read_bytes()))
    # Short, separate bouts, with changing bindings so observations cannot be memorized by ID.
    for mode in ("repeating", "reversed", "random"):
        events = []
        r = random.Random(441817)
        for i in range(400):
            a, b, c, d = r.sample(range(8), 4)
            path = (a, b, c, b, a, b)
            if mode == "reversed" and i >= 200:
                path = (a, b, c, d, c, d)
            elif mode == "random":
                x = [a, b]
                for _ in range(4):
                    x.append((x[-1] + r.randrange(1, 8)) % 8)
                path = tuple(x)
            for j, v in enumerate(path):
                events.append(Event(len(events) + 1, v, j == 0))
        yield mode, iter(events)


def forecast(model, history, event, guess, counts, actions, reference):
    _, y, fresh = event
    if guess:
        v = model.rows[guess[:-1]]
        counts["imported"] += int(not v.born)
        counts["imported_right"] += int(not v.born and y in relation(history[1 - len(guess) :], guess))
    turn = model.push(y, start=fresh)
    ensure(guess == turn.prediction and model.tail == (*history[-5:], y), "different model prediction")
    if guess:
        ensure(
            (y in relation(history[1 - len(guess) :], guess)) == (guess == turn.actual), "wrong successor"
        )
    for c in turn.changes:
        actions[c.event] += 1
    if reference:
        reference.step(model, event, guess, turn.changes)
    return turn


def score(group, events, origin, *, out=None, read=None, verify=False):
    res = defaultdict(Counter)
    changesets = defaultdict(Counter)
    overlap = Counter()
    agents = {"transfer": Motifs(imported=origin), "local": Motifs()}
    others = {k: ref.Reference(v.imported) if verify else None for k, v in agents.items()}
    previous = ()
    examples = []
    first = last = None
    starts = 0
    items = 0
    stamp = hashlib.sha256()
    after = 0
    for e in events:
        at, y, cut = e
        ensure(at > after, "noncausal")
        after = at
        items += 1
        if cut:
            previous = ()
            starts += 1
        frozen = ref.applicable(origin, previous)
        choices = {
            "frozen": frozen,
            **{k: None if cut else agent.predict() for k, agent in agents.items()},
        }
        stamp.update(analogy_eval.compact(e))
        if not cut:
            for k, rule in choices.items():
                ref.hit(res[k], previous, y, rule)
            if choices["transfer"] and choices["local"]:
                overlap["n"] += 1
                for kind in ("transfer", "local"):
                    rule = choices[kind]
                    overlap[kind] += int(rule == ref.shape((*previous[1 - len(rule) :], y)))
        row = [e, frozen]
        for k, agent in agents.items():
            turn = forecast(agent, previous, e, choices[k], res[k], changesets[k], others[k])
            row.append(turn)
            for change in turn.changes:
                if k == "local" and change.event == "enabled":
                    point = [e.at, items, change.name]
                    if first is None:
                        first = point
                    last = point
                if k == "local" and change.event in ("suspended", "withdrawn") and len(examples) < 10:
                    examples.append([at, items, list(change)])
            if verify and (items % 257 == 0 or (items < 80 and turn.changes)):
                reload = Motifs.read(agent.pack())
                ensure(reload.predict() == agent.predict(), "not restored")
                agents[k] = reload
        if out is not None:
            out.write(analogy_eval.compact(row))
        if read is not None:
            ensure(next(read, None) == analogy_eval.compact(row), "changed review order")
        previous = (*previous[-5:], y)
    n = items - starts
    for k in METHODS:
        c = res[k]
        c["wrong"] = c["answered"] - c["correct"]
        c["silent"] = n - c["answered"]
    return dict(
        group=group,
        sequence=stamp.hexdigest(),
        events=items,
        starts=starts,
        total=n,
        scores=dict(res),
        intersect=overlap,
        actions=dict(changesets),
        initial=first,
        final=last,
        cases=examples,
        models={k: agent.pack() for k, agent in agents.items()},
    )


def measure(*, out=None, read=None, verify=False):
    groups = {}
    seed = ()
    for key, values in sequences():
        record = score(key, values, seed if key == "electric" else (), out=out, read=read, verify=verify)
        if key == "movement":
            seed = Motifs.read(record["models"]["local"]).qualified()
        groups[key] = record
    if read is not None:
        ensure(next(read, None) is None, "extra changes")
    return groups


def audit(doc, analogy, folder=None, *, replay=False):
    data = doc["groups"]
    ensure(
        doc["schema"] == "tfcd.motifs.eval.v1"
        and doc["sources"] == sources()
        and set(data) == set(GROUPS),
        "wrong motif evaluation",
    )
    ensure(
        data["electric"]["sequence"] == analogy["result"]["sequence"]
        and data["movement"]["events"] == analogy["result"]["source"]["events"],
        "changed input order",
    )
    seed = Motifs.read(data["movement"]["models"]["local"]).qualified()
    for key, row in data.items():
        n = row["total"]
        named = row["models"]
        origin = seed if key == "electric" else ()
        ensure(
            row["group"] == key
            and set(row["scores"]) == set(METHODS)
            and 0 < n < row["events"] == n + row["starts"],
            "wrong count",
        )
        for method in METHODS:
            stats = Counter(row["scores"][method])
            ensure(
                0 <= stats["imported_right"] <= min(stats["imported"], stats["correct"])
                and stats["imported"] <= stats["answered"]
                and all(0 <= stats[t] <= stats["answered"] for t in ("correct", "wrong", "back", "new"))
                and stats["answered"] + stats["silent"] == n
                and stats["correct"] + stats["wrong"] == stats["answered"]
                and stats["answered"] <= n
                and stats["new"] + stats["back"] <= stats["answered"],
                "impossible order accuracy",
            )
        for k, stored in named.items():
            m = Motifs.read(stored)
            ensure(
                m.total == row["events"] and m.imported == frozenset(origin if k == "transfer" else ()),
                "wrong initial conditions",
            )
            a = Counter(row["actions"][k])
            prior = len(m.imported)
            ensure(
                a["enabled"] - a["suspended"] == len(m.qualified())
                and a["proposed"] + prior - a["withdrawn"] == sum(bool(c.rule) for c in m.rows.values()),
                "rule lifecycle inconsistent",
            )
        common = Counter(row["intersect"])
        for k in ("transfer", "local"):
            ensure(
                0 <= common[k] <= common["n"] <= row["scores"][k].get("answered", 0),
                "inconsistent intersection",
            )
        if not origin:
            ensure(
                named["transfer"] == named["local"]
                and row["scores"]["transfer"] == row["scores"]["local"],
                "unexplained difference",
            )
    if folder:
        stream = folder / "motifs.xz"
        ensure(
            json.loads((folder / "report.json").read_bytes()) == doc and digest(stream) == doc["raw"],
            "altered validation log",
        )
        if replay:
            with lzma.open(stream) as f:
                ensure(measure(read=f, verify=True) == data, "not the same claims")


def run(out, verify):
    before = sources()
    out.mkdir(mode=0o700)
    with lzma.open(out / "motifs.xz", "xb", preset=1) as f:
        groups = measure(out=f, verify=verify)
    doc = dict(schema="tfcd.motifs.eval.v1", sources=before, groups=groups, raw=digest(out / "motifs.xz"))
    write(out / "report.json", doc)
    audit(doc, json.loads((analogy_eval.ROOT / "research/evidence/analogy-1.json").read_bytes()), out)
    for k, r in groups.items():
        print(
            k,
            r["total"],
            [
                list(
                    Counter(r["scores"][j])[x]
                    for x in ("answered", "correct", "back", "new", "imported", "imported_right")
                )
                for j in METHODS
            ],
            dict(r["intersect"]),
            dict(r["actions"]["local"]),
            Motifs.read(r["models"]["local"]).qualified(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.out, a.verify)
