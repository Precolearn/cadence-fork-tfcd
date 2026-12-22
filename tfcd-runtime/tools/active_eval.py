"""Paired prefix study, learned-graph survey vs random keys, unannounced reversal."""

import argparse
import copy
import itertools
import json
import random
from pathlib import Path

from tfcd.continuity import PaidWindow
from tfcd.curiosity import coverage, survey
from tfcd.intervention import Interventions
from tfcd.life import Mind
from tfcd.trace import ensure
from tfcd.worlds import NAMES, Plant

CAP = 1800
STATES = list(itertools.product(range(5), repeat=2))


def study(mind, plant, base, adaptive):
    agent = copy.deepcopy(mind)
    w = PaidWindow(base, base + CAP, seed=plant.seed, null_windows=True)
    w.gate = Interventions(plant.seed, spent=base, null_windows=True, randomize=False)
    agent.study(plant, w, CAP, adaptive=adaptive)
    m = agent.models[plant.name]
    ready = agent.ready(plant.name)
    correct = (
        sum(m.infer(x, k) == plant.transition(x, k) for x in STATES for k in range(4)) if ready else 0
    )
    return agent, dict(
        ready=int(ready),
        correct=correct,
        steps=w.used,
        observed=coverage(m)[0],
        seen_twice=coverage(m)[1],
        confirmed=agent.stats.confirmed,
        stable=int(agent.stats.stable),
    )


def compare(agent, plant, trial):
    name = plant.name
    m = agent.models[name]
    before = coverage(m)
    plan = survey(agent, name)
    result = dict(possible=0, steps=0, new=0, repeated=0, random_new=0, random_repeated=0, stopped=0)
    if plan is None:
        return result
    tested = copy.deepcopy(agent)
    ok = tested.demonstrate(plant, plan.keys, plan.path, "", "")
    ensure(ok, "failed predicted survey")
    gains = coverage(tested.models[name])
    ensure(gains == (before[0] + plan.new, before[1] + plan.repeated), "wrong predicted gain")
    random_model = copy.deepcopy(m)
    rng = random.Random(plant.seed * 119 + trial)
    x = agent.position[name]
    for i in range(len(plan.keys)):
        k = rng.randrange(4)
        y = plant.transition(x, k)
        random_model.ingest(x, k, y, agent.clock + i + 1)
        x = y
    random_gain = coverage(random_model)
    swapped = Plant(name, plant.seed, reverse=not plant.reverse)
    surprised = copy.deepcopy(agent)
    survived = surprised.demonstrate(swapped, plan.keys, plan.path, "", "")
    return dict(
        possible=1,
        steps=len(plan.keys),
        new=plan.new,
        repeated=plan.repeated,
        random_new=random_gain[0] - before[0],
        random_repeated=random_gain[1] - before[1],
        stopped=int(
            not survived
            and surprised.trial_budget == 0
            and not surprised.ready(name)
            and surprised.clock == agent.clock + 1
        ),
    )


def run():
    rows = []
    for seed in range(200, 220):
        agent = Mind()
        i = 0
        for name in NAMES:
            for phase in ("initial", "reversed", "recheck"):
                p = Plant(name, seed, reverse=phase != "initial")
                _, fixed = study(agent, p, i * CAP, False)
                agent, reduced = study(agent, p, i * CAP, True)
                result = compare(agent, p, i)
                rows.append(
                    dict(seed=seed, world=name, phase=phase, fixed=fixed, adaptive=reduced, survey=result)
                )
                i += 1

    def totals(group):
        result = {}
        for arm in ("fixed", "adaptive", "survey"):
            result[arm] = {k: sum(r[arm][k] for r in group) for k in rows[0][arm]}
        result["trials"] = len(group)
        return result

    return dict(
        schema="tfcd.active.v1",
        maximum=CAP,
        states_per_trial=100,
        seeded_offline_only=True,
        protocol="research/ACTIVE_PROTOCOL.md",
        totals=totals(rows),
        phases={
            p: totals([r for r in rows if r["phase"] == p]) for p in ("initial", "reversed", "recheck")
        },
        trials=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    receipt = run()
    with args.output.open("x") as f:
        json.dump(receipt, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(receipt["totals"]))
