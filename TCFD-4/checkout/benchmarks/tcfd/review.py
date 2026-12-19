"""Does uncertainty-triggered review shorten recovery on the original binary task?"""

import argparse
import importlib.util
import time
from collections import deque
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("duel", Path(__file__).with_name("duel.py"))
duel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(duel)
life = duel.life
ARMS = ("raw", "adaptive", "always", "lm")


class Review(duel.Participant):
    """Spend extra private solves on repeated contexts with recent negative outcomes."""

    def __init__(self, mode, seed):
        super().__init__("raw", seed)
        if mode not in ("adaptive", "always"):
            raise ValueError(mode)
        self.mode = mode
        self.cue = None
        self.previous = None
        self.memory = {}
        self.losses = deque(maxlen=4)

    def sense(self, token):
        super().sense(token)
        self.cue = token

    def _propose(self, token, reward, owner, terminal):
        # Only the outcome of the previous real choice is visible here.
        if reward and self.previous is not None:
            key, act = self.previous
            self.memory[key] = act if reward > 0 else 1 - act
            self.losses.append(reward < 0)

        cue = self.cue
        self.cue = token if token in (2, 3) else None
        key = (cue, token)
        ambiguous = sum(self.losses) >= 2
        lesson = None
        if not terminal and key in self.memory and (self.mode == "always" or ambiguous):
            self.work["reviews"] += 1
            motor = life.simulate(self.brain, [token], self.work)[0]
            paid = self.memory[key]
            if motor[paid] - motor[1 - paid] < life.SETTINGS["temperature"]:
                lesson = (np.eye(2)[[paid]], 1.0)
        if lesson is None:
            action = super()._propose(token, reward, owner, terminal)
        else:
            # The pending outcome is credited once by live, then the stored example
            # teaches locally and the brain issues its action from a fresh settle.
            action = int(
                self.brain.live(
                    life.ROWS[token],
                    reward=[reward],
                    done=[False],
                    decision_id=owner,
                    lesson=lesson,
                )[0]
            )
            state = self.brain.last_arousal
            report = self.brain.last_learning
            self.work["lessons"] += 1
            self.work["accepted"] += int(report["demonstration_accepted"])
            self.work["lesson_sweeps"] += int(report["demonstration_total_steps"])
            self.work[state["mode"]] += 1
            self.work[state["mode"] + "_sweeps"] += state["sweeps"]
            self.work["updates"] += int(state["learned"])
            for name in ("sweeps", "learning_sweeps", "surprise", "want"):
                self.work[name] += state[name]
        self.previous = None if terminal else (key, action)
        if terminal:
            self.memory.clear()
            self.losses.clear()
        return action

    def cycle(self, batch):
        result = super().cycle(batch)
        work = result["work"]
        work["graph_sweep_edges"] += work.get("lesson_sweeps", 0) * result["before"]["synapses"]
        self.work["graph_sweep_edges"] = work["graph_sweep_edges"]
        return result


def trial(arm, seed):
    agent = duel.Participant(arm, seed) if arm in ("raw", "lm") else Review(arm, seed)
    rows = []
    for i, (phase, batch) in enumerate(duel.stream(seed, False), 1):
        before = duel.energy.read_packages()
        start = time.process_time()
        result = agent.cycle(batch)
        result["cpu_s"] = time.process_time() - start
        result["package_j"] = duel.energy.joules(before, duel.energy.read_packages())
        work = result["work"]
        if work["outcomes"] != work["executions"] or work["proposals"] != work["outcomes"] + 1:
            raise RuntimeError("unbalanced outcome ledger")
        result["phase"] = phase
        result["probe"] = agent.old_skill()
        result["old_hits"] = result["probe"]["hits"]
        correct = [int(a) == t[2] for a, t in zip(result["actions"], batch, strict=True)]
        result["hits"] = sum(correct)
        if i in (8, 12, 16):
            result["first24"] = sum(correct[:24])
            # First completed 16-choice window with at least 14 successes.
            result["recovery"] = next(
                (j for j in range(16, 97) if sum(correct[j - 16 : j]) >= 14), None
            )
        rows.append(result)
    final = agent.lm.ledger() if agent.lm is not None else life.topology(agent.brain)
    return dict(arm=arm, seed=seed, episodes=rows, final=final)


def stats(row):
    episodes = row["episodes"]
    switches = [e for e in episodes if "first24" in e]
    joules = [e["package_j"] for e in episodes]
    return dict(
        accuracy=sum(e["hits"] for e in episodes) / 1824,
        first24=sum(e["first24"] for e in switches) / 72,
        recovered=sum(e["recovery"] is not None for e in switches),
        final_old=episodes[-1]["old_hits"] / 2,
        cpu_s=sum(e["cpu_s"] for e in episodes),
        package_j=sum(joules) if None not in joules else None,
        **{
            k: sum(e["work"].get(k, 0) for e in episodes)
            for k in ("reviews", "lessons", "accepted", "private_sweeps", "lesson_sweeps")
        },
    )


def run(seeds=tuple(range(12, 18))):
    for arm in ARMS:
        trial(arm, 0)
    runs = []
    for n, seed in enumerate(seeds):
        split = n % len(ARMS)
        for arm in ARMS[split:] + ARMS[:split]:
            row = trial(arm, seed)
            print(arm, seed, stats(row), flush=True)
            runs.append(row)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    runs = run()
    with args.out.open("x", encoding="utf8") as f:
        f.write(life.cd.canonical_json(runs) + "\n")
