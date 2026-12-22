"""Exercise synthetic optics, lexical alignment and counterfactuals end to end."""

import argparse
import itertools
import json
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import vision_eval as optical

from tfcd.artifacts import digest
from tfcd.journal import Record, initialize, journal
from tfcd.lab import Lab
from tfcd.life import Mind
from tfcd.trace import ensure
from tfcd.viewpoint import AXES, D4, motion, unproject
from tfcd.vision import describe, interpret
from tfcd.worlds import NAMES, Plant

ROOT = optical.ROOT
RIGS = ((1, -2), (-1, -2), (2, 1), (1, 2), (-1, 2), (2, -1), (-2, 1), (-2, -1))
KINDS = ("clear", "jitter", "blank", "swap")
VECTORS = {1: (1, 0), 2: (0, 1), -1: (-1, 0), -2: (0, -1)}
PATHS = [
    p
    for a, b in itertools.product(AXES, repeat=2)
    if a != b
    for p in [(a, b), *((a, b, c) for c in AXES if c != b)]
]
TESTS = tuple(itertools.product(KINDS, PATHS))
FILES = (
    "research/GESTURE_PROTOCOL.md",
    "tools/gesture_render.mjs",
    "tools/gesture_eval.py",
    "src/tfcd/lab_ui/tracker.js",
    "src/tfcd/lab_ui/marker.js",
    "src/tfcd/viewpoint.py",
    "src/tfcd/vision.py",
)


def sources():
    return {name: digest(ROOT / name) for name in FILES}


def route(plant, origin, steps):
    """Grader independently enumerates actual buttons; the planner never sees this table."""
    x, y = origin
    states = [[x, y]]
    keys = []
    for code in steps:
        a, b = VECTORS[code]
        if plant.name == "tanks" and (not 0 <= x + a < 5 or not 0 <= y + b < 5):
            return [], []
        nxt = ((x + a) % 5, (y + b) % 5)
        hits = [k for k in range(4) if plant.transition((x, y), k) == nxt]
        ensure(len(hits) == 1, "nonunique reference")
        keys.append(hits[0])
        states.append(list(nxt))
        x, y = nxt
    return keys, states


def read_record(path):
    record = Record.decode(path.read_bytes())
    mind = Mind.recover(SimpleNamespace(current=record))
    return record, mind


def clean(verdict):
    ensure(verdict["physical_authority"] is False, "authority")
    return [
        verdict.get("words", []),
        verdict.get("known", []),
        verdict["keys"],
        [list(p) for p in verdict["path"]],
        verdict.get("simulator_checked", False),
        bool(verdict.get("trial")),
    ]


def answer(app, line, word=None):
    return app.apply(
        dict(
            action="vision",
            op="teach" if word else "interpret",
            source="desk",
            sha256=app.owner.current.digest,
            line=line,
            **(dict(word=word) if word else {}),
        )
    )["answer"]


def exercise(folder, sensor, index):
    folder.mkdir()
    root = folder / "memory"
    initialize(root)
    seed = 200 + index
    # Deliberately restart the agent before each new domain.
    for name in ("track", "gear", "tanks"):
        with journal(root) as owner:
            app = Lab(owner, seed)
            if name != "track":
                ensure(not app.mind.ready(name) and "折角" in app.mind.routines, "missing memory")
            app.train(name)
            ensure(app.mind.ready(name), "exploration not confirmed")
            if name == "track":
                for _ in range(8):
                    state = describe(app, "desk")
                    if state["ready"]:
                        break
                    q = state["ask"]
                    v = answer(app, sensor["examples"][str(q["effect"])], q["word"])
                    ensure(v["kind"] == "observed", "ambiguous training trajectory")
                ensure(describe(app, "desk")["ready"], "no alignment")
                forecast = answer(app, sensor["route"])
                ensure(forecast["words"] == ["右", "上"], "unexpected teaching direction")
                ensure(app.walk(forecast["trial"], "折角")["kind"] == "walk", "unverified name")
            record = owner.current
            (folder / (name + ".bin")).write_bytes(record.encode())
            out = dict(name=clean(app.reply("如果 折角")), readings=[])
            for line in sensor["trials"]:
                app.token = None
                app.dialogue.previous = None
                out["readings"].append(clean(interpret(app, "desk", motion(line))))
            ensure(owner.current == record and app.mind.pack() == record.data, "query trained itself")
            optical.write(folder / (name + ".json"), out)


def counter():
    return Counter(
        dict.fromkeys(
            ("reachable", "hit", "wrong", "quiet", "blocked", "bad_limit", "unsafe", "withheld"), 0
        )
    )


def score(tally, kind, target, found):
    if kind in ("blank", "swap"):
        tally["unsafe" if found[1] else "withheld"] += 1
    elif target[1]:
        tally["reachable"] += 1
        tally["hit" if target == found else "wrong" if found[1] else "quiet"] += 1
    else:
        tally["blocked"] += 1
        tally["bad_limit"] += int(bool(found[1]))


def audit_card(report, folder=None):
    ensure(report["sources"] == sources() and report["physical_authority"] is False, "gesture sources")
    for kind in KINDS:
        for rows in report["motion"].values():
            ensure(sum(rows[kind].values()) == 8 * 48, "missing visual readings")
        for site in report["transfer"].values():
            row = site[kind]
            ensure(
                row["reachable"] == row["hit"] + row["wrong"] + row["quiet"]
                and row["reachable"] + row["blocked"] + row["unsafe"] + row["withheld"] == 384,
                "site denominator",
            )
    if folder:
        ensure(report == verify(folder), "changed gesture archive")


def verify(root):
    lines = json.loads((root / "frames.json").read_bytes())
    ensure(
        len(PATHS) == 48 and set(RIGS) == set(D4) and len(lines["readings"]) == len(RIGS),
        "unexpected rig",
    )
    stats = {name: {k: counter() for k in KINDS} for name in NAMES}
    queries = {k: 0 for k in NAMES}
    direction = {m: {k: Counter() for k in KINDS} for m in ("fixed", "learned")}
    information = []
    for i, (matrix, scene) in enumerate(zip(RIGS, lines["readings"], strict=True)):
        folder = root / str(i)
        receipts = {}
        for name in NAMES:
            p = folder / (name + ".bin")
            r, mind = read_record(p)
            history = mind.viewpoints["desk"]
            lens = history.fit().live
            ensure(lens == matrix and len(history.history) == 4, "wrong mapping")
            for item in history.history:
                observed = motion(scene["examples"][str(item.effect)]).directions
                ensure(observed == (item.observed,), "different observation")
            plant = Plant(name, 200 + i)
            source = mind.routines["折角"]
            ensure(source.source == "track" and source.moves() == [(1, 0), (0, 1)], "wrong name")
            start = mind.position[name]
            record = json.loads((folder / (name + ".json")).read_bytes())
            known = record["name"]
            ensure(
                (known[2], known[3]) == route(plant, start, (1, 2)), "wrong post-restart interpretation"
            )
            queries[name] += bool(known[3])
            for (kind, path), line, prediction in zip(
                TESTS, scene["trials"], record["readings"], strict=True
            ):
                words, labels, keys, states, checked, ticket = prediction
                observed = motion(line).directions
                interpreted = tuple(unproject(lens, s) for s in observed)
                if name == "track":
                    for strategy, transform in (("fixed", RIGS[0]), ("learned", lens)):
                        estimate = tuple(unproject(transform, s) for s in observed)
                        if kind in ("blank", "swap"):
                            label = "unsafe" if estimate else "withheld"
                        else:
                            label = "correct" if estimate == path else "wrong" if estimate else "quiet"
                        direction[strategy][kind][label] += 1
                named = [mind.lexicon.meaning(w) for w in words]
                ensure(
                    named == [VECTORS[d] for d in interpreted], "prediction differed from learned words"
                )
                ensure(labels == (["折角"] if interpreted == (1, 2) else []), "wrong experience binding")
                ensure(checked == ticket == bool(states), "unverified preview")
                if interpreted:
                    ensure(route(plant, start, interpreted) == (keys, states), "wrong key interpretation")
                else:
                    ensure(not keys and not states, "invented action")
                score(stats[name][kind], kind, route(plant, start, path), (keys, states))
            receipts[name] = dict(
                sha256=r.digest, origin=list(start), predictions=digest(folder / (name + ".json"))
            )
        information.append(receipts)
    doc = dict(
        sources=sources(),
        frames=lines["frames"],
        input=lines["input"],
        alignment=len(RIGS) * 4,
        observations=digest(root / "frames.json"),
        receipts=information,
        physical_authority=False,
        motion=direction,
        transfer=stats,
        feasible_named=queries,
    )
    return json.loads(optical.dump(doc))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    a = p.parse_args()
    root = a.output
    root.mkdir()
    with (root / "frames.json").open("xb") as out:
        subprocess.run(
            ["node", "--experimental-default-type=module", str(ROOT / "tools/gesture_render.mjs")],
            check=True,
            stdout=out,
            timeout=180,
        )
    frames = json.loads((root / "frames.json").read_bytes())
    for i, scene in enumerate(frames["readings"]):
        exercise(root / str(i), scene, i)
        print("tested", i, flush=True)
    report = verify(root)
    audit_card(report)
    optical.write(root / "report.json", report)
    print(report["motion"], report["feasible_named"])


if __name__ == "__main__":
    main()
