"""Run the preregistered knowledge applicability comparisons, entirely outside the native policy."""

import argparse
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import hard_eval as hard
import numpy as np
import pocket_eval as pocket
from applicability_models import Neighbors, Readout
from fault_eval import demand, save
from feedback_eval import Native, holm
from learning_eval import SWITCHES

from tfcd.artifacts import digest, fixture
from tfcd.feedback_trace import TracedSession

ROOT = Path(__file__).resolve().parents[1]
PLAN = "094e96078a40537a8f5033a915ffe316236d3323abb8859256f3a0d243ac13cf"
SEED = 241225
READOUTS = ("single", "forget", "quadratic", "polarity", "multi")
GATES = (
    ("fixed", "knn48", -0.02),
    ("reverse", "knn48", 0.0),
    ("alternate", "knn48", 0.0),
    ("alternate", "forget", 0.0),
    ("alternate", "polarity", 0.0),
)


def motion_bank(path):
    demand(digest(path) == pocket.SHA, "wrong MotionSense ZIP")
    rows, labels, people = [], [], []
    with ZipFile(path) as z:
        for (person, k, _), name in pocket.files(z).items():
            if k in (3, 4):
                windows = list(pocket.windows(pocket.accel(z, name), hop=128))
                rows.extend(windows)
                labels.extend([k - 3] * len(windows))
                people.extend([person] * len(windows))
    features = hard.har_features(rows)
    people = np.array(people)
    demand(set(people) == set(range(1, 25)), "missing subjects")
    _, scaled, _, _ = hard.zscore(features[people <= 12], features[people > 12])
    return hard.finite_inputs(scaled), np.array(labels)[people > 12], people[people > 12]


def worlds(x, a, warm, group, index):
    def rng(purpose):
        return np.random.default_rng([SEED, group, index, purpose])

    n = len(a)
    changes = (32, 60, 88, 116) if group == 1 else SWITCHES
    quarters = tuple(n * i // 4 for i in (1, 2, 3))
    flip = np.searchsorted(changes, np.arange(n), side="right") % 2
    b = (x[:, 3] >= np.median(x[:warm, 3])).astype(int)
    c = (x[:, 0] >= np.median(x[:warm, 0])).astype(int)
    reverse = a ^ flip
    alternate = np.where(flip, b, a)
    partial = a ^ (flip & b)
    revisit = np.concatenate(
        [v[i : i + n // 4] for i, v in zip((0, *quarters), (a, b, c, a), strict=True)]
    )
    random = rng(2).integers(2, size=n)
    yield "fixed", a, a, ()
    yield "reverse", reverse, reverse, changes
    yield "alternate", alternate, alternate, changes
    yield "partial", partial, partial, changes
    yield "revisit", revisit, revisit, quarters
    yield "noisy", reverse, reverse ^ (rng(1).random(n) < 0.1), changes
    yield "masked", reverse, a, changes
    yield "random", random, random, ()


def play(stream, model, x, reported):
    """Make decisions before looking up the current feedback. Never pass in scoring truth."""
    traced = TracedSession(stream, model, guarded=True)
    unfiltered = Native(model, guarded=False)
    controls = {"knn24": Neighbors(24), "knn48": Neighbors(48), **{k: Readout(k) for k in READOUTS}}
    actions = {key: [] for key in ("native_on", "native_off", "local", *controls)}
    contexts = {key: [] for key in ("native_on", "native_off", "polarity", "multi")}
    events = []
    reward = None
    for i in range(len(x) + 1):
        # The extra unscored observation delivers the last reward, as in hard_eval.freeze.
        point = x[i % len(x)]
        t = 1 + i * 1_000_000
        # Logical host ordering, never a physical latency measurement.
        result = traced.step(
            point,
            reward,
            release_ns=t,
            entered_ns=t,
            stamp_ns=t + 10,
            publication_ns=t + 11 if i else None,
        )
        off, ctx = unfiltered.act(point)
        if result.event is not None:
            events.append(asdict(result.event))
        contexts["native_on"].append(result.choice.context)
        contexts["native_off"].append(ctx)
        for key in ("polarity", "multi"):
            contexts[key].append(controls[key].context)
        if i == len(x):
            traced.close("not_executed")
            break
        actions["native_on"].append(result.choice.action)
        actions["native_off"].append(off)
        for key, learner in controls.items():
            actions[key].append(learner.predict(point))
        bit = int(reported[i])
        reward = result.choice.action == bit
        unfiltered.learn(off == bit)
        for key, learner in controls.items():
            prediction = actions[key][-1]
            learner.learn(point, prediction, prediction == bit)
    actions["local"] = [e["local"] for e in events]
    demand(traced.sources == len(x) == len(events), "unmatched feedback")
    return dict(events=events, contexts=contexts, actions=actions)


def measure(actions, truth, changes, warm, revisit):
    correct = np.asarray(actions) == truth
    early = np.zeros(len(correct), dtype=bool)
    recovery = []
    for start, stop in itertools.pairwise((*changes, len(truth))):
        early[start : start + 20] = True
        recovery.append(
            next((i - start for i in range(start + 10, stop + 1) if sum(correct[i - 10 : i]) >= 8), None)
        )
    return dict(
        correct=int(correct[warm:].sum()),
        early=int(correct[early].sum()),
        rest=int(correct[warm:][~early[warm:]].sum()),
        return_hits=int(correct[changes[-1] : changes[-1] + 20].sum()) if revisit else 0,
        recovered=sum(v is not None for v in recovery),
        recovery_steps=sum(v for v in recovery if v is not None),
    )


def summarize(record):
    truth = np.array(record["truth"])
    changes, warm = record["changes"], record["warm"]
    revisit = record["world"] == "revisit"
    counts = {}
    for key, predictions in record["actions"].items():
        row = measure(predictions, truth, changes, warm, revisit)
        if key in record["contexts"]:
            history = record["contexts"][key]
            switches = [b for a, b in itertools.pairwise(history) if a != b]
            row["switches"] = len(switches)
            row["reused"] = len(switches) - (len(set(history)) - 1)
        counts[key] = row
    return counts


def aggregate(rows, size, warm, changes, revisit):
    n = len(rows)
    return dict(
        streams=n,
        scored=n * (size - warm),
        early=n * len(changes) * 20,
        rest=n * (size - warm - len(changes) * 20),
        returns=20 * n if revisit else 0,
        changes=n * len(changes),
        methods={
            key: {
                **{field: sum(row[key][field] for row in rows) for field in rows[0][key]},
                "by_stream": [row[key]["correct"] for row in rows],
            }
            for key in rows[0]
        },
    )


def differences(cell, other):
    counts = cell["methods"]
    return (np.array(counts["multi"]["by_stream"]) - counts[other]["by_stream"]) / (
        cell["scored"] // cell["streams"]
    )


def compare(groups):
    gates = []
    for world, other, bound in GATES:
        delta = differences(groups["person"][world], other)
        demand(len(delta) == 12, "wrong paired unit")
        boot = np.random.default_rng(SEED).choice(delta, (10_000, len(delta))).mean(axis=1)
        signs = 1 - 2 * ((np.arange(2**12)[:, None] >> np.arange(12)) & 1)
        shifted = delta - bound
        p = float(np.mean(signs @ shifted >= shifted.sum() - 1e-12))
        gates.append(
            dict(
                world=world,
                other=other,
                bound=bound,
                delta=float(delta.mean()),
                ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                p=p,
                mixed_delta=float(differences(groups["mixed"][world], other).mean()),
            )
        )
    for gate, adjusted in zip(gates, holm([g["p"] for g in gates]), strict=True):
        gate["p_holm"] = float(adjusted)
        gate["pass"] = (
            gate["ci95"][0] > gate["bound"] and adjusted < 0.05 and gate["mixed_delta"] > gate["bound"]
        )
    return gates


def evaluate(har_path, motion_path, output):
    protocol = ROOT / "research/APPLICABILITY_PROTOCOL.md"
    demand(digest(protocol) == PLAN, "changed protocol")
    models, raw, expected = fixture()
    train, ytr, _, test, yte, _ = hard.load_har(har_path)
    banks = dict(real=hard.real_bank(train, ytr, test, yte))
    original = json.loads((ROOT / "research/evidence/hard.json").read_bytes())["tracks"]
    features, labels, people = motion_bank(motion_path)
    groups = {}
    counters = dict(sources=0, writes=0, negatives=0, replays=0, independent_checks=0)
    trials = {}
    output.mkdir(parents=True, exist_ok=False)
    trace_path = output / "events.jsonl"

    def run(group, world, index, x, truth, reported, changes, warm):
        stream = f"{group}/{world}/{index}"
        data = play(stream, models[index], x, reported)
        record = dict(
            group=group,
            world=world,
            index=index,
            truth=truth.tolist(),
            reported=reported.tolist(),
            changes=changes,
            warm=warm,
            **data,
        )
        for event in data["events"]:
            counters["sources"] += 1
            counters["independent_checks"] += int(event["check"] is not None)
            counters["writes"] += int(event["written"])
            counters["negatives"] += int(event["outcome"] == "failure")
            counters["replays"] += event["replay_steps"]
        counts = summarize(record)
        if group in ("margin", "real"):
            for key, name in (("native_on", "native_on"), ("native_off", "native_off"), ("knn48", "knn")):
                target = original[group][world]["rows"][name][index]["correct_60"]
                demand(counts[key]["correct"] == target, f"{stream} {key} did not reproduce hard_eval")
        trials.setdefault((group, world, len(x), warm, changes), []).append(counts)
        print(json.dumps(record, separators=(",", ":"), sort_keys=True, allow_nan=False), file=out)
        return data["actions"]

    with trace_path.open("x", encoding="utf8", newline="\n") as out:
        for i, x in enumerate(raw):
            run("founders", "reversing", i, x, expected[i], expected[i], SWITCHES, hard.WARM)
            for track in ("margin", "real"):
                for world, reverse in hard.WORLDS:
                    pack = hard.founder_pack(
                        track, i, raw, 200 + i + hard.FORMAL_SEED, banks, reverse, None
                    )
                    stream, truth = pack[:2]
                    run(track, world, i, stream, truth, truth, SWITCHES if reverse else (), hard.WARM)
        for group, name, count, n, warm in ((1, "person", 12, 144, 24), (2, "mixed", 20, 680, 60)):
            for i in range(count):
                mask = people == 13 + i if group == 1 else people > 12
                rng = np.random.default_rng([SEED, group, i, 0])
                x, a, _ = hard.draw_balanced(features[mask], labels[mask], rng, n)
                for world, truth, reported, changes in worlds(x, a, warm, group, i):
                    actions = run(name, world, i, x, truth, reported, changes, warm)
                    if world == "fixed":
                        fixed = actions
                    if world == "masked":
                        demand(actions == fixed, "learner saw hidden truth")
    for (group, world, size, warm, changes), rows in trials.items():
        groups.setdefault(group, {})[world] = aggregate(rows, size, warm, changes, world == "revisit")
    gates = compare(groups)
    demand(digest(protocol) == PLAN, "protocol changed while running")
    save(
        output / "comparison.json",
        dict(
            protocol=PLAN,
            har=hard.har_eval.SHA,
            motion=pocket.SHA,
            trace=digest(trace_path),
            counts=counters,
            groups=groups,
            comparisons=gates,
            eligible=all(g["pass"] for g in gates),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(args.har, args.motion, args.output)
