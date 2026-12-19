"""Evaluate two-action learners as claim filters behind the same extractive interface."""

import argparse
import importlib.util
import itertools
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("duel", Path(__file__).with_name("duel.py"))
duel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(duel)
life = duel.life
grounding = life.load("tcfd/grounding.py")
PAIRS = tuple(itertools.product((2, 3), (0, 1)))


def examples(seed):
    """Balanced identification task. Never see any of the test texts during training."""
    rng = np.random.default_rng([seed, 743])
    for _ in range(7):
        yield [
            (a, b, int(a == 3 and b == 1)) for a, b in (PAIRS[i] for i in rng.permutation(96) % 4)
        ]


def decide(agent):
    """Cache all four possible deterministic probes, each from an empty history."""
    work = {}
    decisions = {}
    for pair in PAIRS:
        if agent.lm is not None:
            choice = agent.lm._choose(pair)
            work["forward_tokens"] = work.get("forward_tokens", 0) + len(pair)
        else:
            work.setdefault("private_sweeps", 0)
            choice = int(life.simulate(agent.brain, pair, work)[-1].argmax())
        decisions[pair] = choice
    return decisions, work


def answer(prompts, gate):
    """Offer both polarities per citation. The learner sees only two agreement bits."""
    answers = {}
    for case, prompt in prompts.items():
        accepted = []
        for line in prompt.splitlines()[1:]:
            source, subject, item, actual = line.split()
            for proposal in grounding.STATUS:
                pair = 2 + int(case == subject), int(proposal == actual)
                if gate[pair]:
                    accepted.append(f"{source} {subject} {item} {proposal}")
        answers[case] = "\n".join(accepted) or grounding.ABSTAIN
    return answers


def run(seeds=tuple(range(12, 18))):
    prompts = grounding.prompts()
    answers = {"rule": answer(prompts, {p: p == (3, 1) for p in PAIRS})}
    trials = []
    for seed in seeds:
        for arm in ("raw", "lm"):
            agent = duel.Participant(arm, seed)
            episodes = [agent.cycle(batch) for batch in examples(seed)]
            gate, work = decide(agent)
            name = f"{arm}_{seed}"
            answers[name] = answer(prompts, gate)
            trials.append(
                dict(
                    seed=seed,
                    arm=arm,
                    name=name,
                    gate=[gate[p] for p in PAIRS],
                    probe_cost=work,
                    episodes=episodes,
                )
            )
    report = grounding.run(answers)
    return dict(pairs=PAIRS, trials=trials, report=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    with args.out.open("x", encoding="utf8") as f:
        f.write(life.cd.canonical_json(result) + "\n")
