"""One continuing reward stream for TCFD variants and a tiny causal decoder."""

from __future__ import annotations

import argparse
import importlib.util
import time
from functools import cache
from pathlib import Path

import numpy as np

import cadence as cd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tcfd_life", HERE / "life.py")
life = importlib.util.module_from_spec(spec)
spec.loader.exec_module(life)
energy = life.energy
ARMS = ("raw", "raw_history", "prune", "reuse", "mature", "lm")
PHASES = ("direct", "context", "reversal", "context", "reversal")
LENGTHS = (3, 4, 4, 4, 4)
TRIALS = life.TRIALS
MATURITY_SCALE = 0.3


def stream(seed, revisit):
    """The original 11 episodes followed by two more switches on the same RNG stream."""
    yield from life.world(seed, TRIALS, revisit)
    rng = np.random.default_rng([seed, 101])
    for _ in life.SCHEDULE:
        rng.integers(2, size=TRIALS)
    for phase in ("context", "reversal"):
        for _ in range(4):
            batch = []
            for i, bit in enumerate(rng.integers(2, size=TRIALS), 1):
                bit = int(bit)
                if revisit and i % 16 == 0:
                    batch.append((None, bit, bit))
                else:
                    batch.append((2 + bit, life.QUERY, bit ^ (phase == "reversal")))
            yield phase, batch


class Reserve:
    """Park half of each read neuron's outgoing edges, weakest first, at a clean boundary."""

    def __init__(self):
        self.index = np.empty(0, dtype=np.int64)
        self.saved = np.empty(0, dtype=float)

    def change(self, brain, errors, count, reusable):
        if brain.pending_feedback:
            raise RuntimeError("a real choice still awaits its outcome")
        if brain.recall is None:
            return None
        graph = brain.brain
        learner = brain.learner
        if self.index.size:
            if np.any(graph.efficacy[self.index]) or np.any(learner.plastic_synapses[self.index]):
                raise RuntimeError("a parked weight changed")
            if not reusable or errors * 4 < count:
                return None
            idx = self.index
            values = graph.efficacy.copy()
            values[idx] = self.saved
            graph.efficacy = values
            learner.plastic_synapses[idx] = True
            self.index = np.empty(0, dtype=np.int64)
            self.saved = np.empty(0, dtype=float)
            return dict(kind="restore", edges=len(idx), nonzero=np.count_nonzero(values[idx]))

        if errors * 10 > count:
            return None
        c = brain.connectome
        to_association = np.isin(c.post, c.populations["association"])
        parts = []
        weights = np.abs(graph.weights)
        for port in ("history", "recall", "next"):
            for neuron in c.populations[port]:
                outgoing = np.flatnonzero((c.pre == neuron) & to_association)
                ranked = outgoing[np.argsort(weights[outgoing], kind="stable")]
                parts.append(ranked[: len(ranked) // 2])
        idx = np.concatenate(parts)
        if not weights[idx].any():  # no acquired projection to retire yet
            return None
        if (learner.reverse[idx] >= 0).any() or not learner.plastic_synapses[idx].all():
            raise ValueError("only independent, plastic read edges can be parked")
        values = graph.efficacy.copy()
        self.index = idx
        if reusable:
            self.saved = values[idx].copy()
        values[idx] = 0
        graph.efficacy = values
        learner.plastic_synapses[idx] = False
        return dict(kind="park", edges=len(idx), nonzero=np.count_nonzero(weights[idx]))


@cache
def decoder():
    return life.load("tcfd/tiny_lm.py").TinyLM


class Participant(life.Life):
    """Reuse the MVP's world adapter, including waits and the unexecuted end proposal."""

    def __init__(self, arm, seed):
        if arm not in ARMS:
            raise ValueError(arm)
        self.variant = arm
        self.reserve = Reserve()
        self.lm = decoder()(seed) if arm == "lm" else None
        base = {"lm": "random", "raw_history": "raw_history"}.get(arm, "raw")
        super().__init__(base, seed)
        if arm == "mature":
            settings = {k: v for k, v in life.SETTINGS.items() if k != "learned_code"}
            self.brain = cd.Brain.compose(
                6,
                2,
                seed=seed,
                backend="cpu",
                arousal=True,
                maturity=True,
                maturity_scale=MATURITY_SCALE,
                **settings,
            )

    def _propose(self, token, reward, owner, terminal):
        if self.lm is not None:
            return self.lm.issue(token, reward, terminal=terminal)
        return super()._propose(token, reward, owner, terminal)

    def sense(self, token):
        super().sense(token)
        if self.lm is not None:
            self.lm.sense(token)

    def execute(self, action, target):
        reward = super().execute(action, target)
        self.work["losses"] += int(reward < 0)
        return reward

    def cycle(self, batch):
        result = super().cycle(batch)
        if self.variant in ("prune", "reuse"):
            result["event"] = self.reserve.change(
                self.brain, self.work["losses"], len(batch), self.variant == "reuse"
            )
            result["parked"] = len(self.reserve.index)
            result["bank_bytes"] = self.reserve.index.nbytes + self.reserve.saved.nbytes
        if self.variant == "mature":
            result["step_factor"] = self.brain.basal_ganglia.maturity.factor()
        return result

    def old_skill(self):
        if self.lm is not None:
            choices = [self.lm.probe(i) for i in range(2)]
            return dict(
                choices=choices,
                hits=sum(i == a for i, a in enumerate(choices)),
                work={"forward_tokens": 2},
            )
        return life.probe(self)


def run(arm, seed, revisit, *, require_energy=False):
    agent = Participant(arm, seed)
    episodes = []
    for phase, batch in stream(seed, revisit):
        before = energy.read_packages()
        started = time.perf_counter()
        cpu = time.process_time()
        result = agent.cycle(batch)
        cpu = time.process_time() - cpu
        elapsed = time.perf_counter() - started
        package = energy.joules(before, energy.read_packages())
        if require_energy and package is None:
            raise RuntimeError(f"invalid package interval for {arm}, episode {len(episodes) + 1}")
        work = result["work"]
        if work["outcomes"] != work["executions"] or work["proposals"] != work["outcomes"] + 1:
            raise RuntimeError("unbalanced outcome ledger")
        result.update(life.score(phase, batch, result["actions"]))
        episodes.append(
            dict(
                phase=phase,
                **result,
                probe=agent.old_skill(),
                cpu_s=cpu,
                elapsed_s=elapsed,
                package_j=package,
            )
        )
    return dict(
        arm=arm,
        seed=seed,
        revisit=revisit,
        episodes=episodes,
        final=agent.lm.ledger() if agent.lm is not None else life.topology(agent.brain),
    )


def summary(row):
    episodes = row["episodes"]
    ends = [episodes[i - 1] for i in np.cumsum(LENGTHS)]
    late = [e["hits"] / e["trials"] for e in ends]
    old = [e["probe"]["hits"] for e in ends]
    work = [e["work"] for e in episodes]
    joules = [e["package_j"] for e in episodes]
    lm = row["arm"] == "lm"
    return {
        "all_choices": sum(e["hits"] + e["revisit_hits"] for e in episodes)
        / (len(episodes) * TRIALS),
        "overall": sum(e["hits"] for e in episodes) / sum(e["trials"] for e in episodes),
        "late": late,
        "old": old,
        "passed": min(late) >= 0.8 and min(old) == 2,
        "updates": row["final"]["updates"] if lm else sum(w["updates"] for w in work),
        "park": sum((e.get("event") or {}).get("kind") == "park" for e in episodes),
        "restore": sum((e.get("event") or {}).get("kind") == "restore" for e in episodes),
        "cpu_s": sum(e["cpu_s"] for e in episodes),
        "elapsed_s": sum(e["elapsed_s"] for e in episodes),
        "package_j": sum(joules) if None not in joules else None,
    }


def sources():
    return life.provenance.sources(
        life.ROOT,
        "benchmarks/competitors.py",
        "benchmarks/tcfd/life.py",
        "benchmarks/tcfd/energy.py",
        "benchmarks/tcfd/tiny_lm.py",
        "benchmarks/tcfd/duel.py",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(6, 12)))
    parser.add_argument("--require-energy", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("duel_receipt.json"))
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        parser.error("use unique arms and seeds")
    if min(args.seeds) < 0:
        parser.error("use nonnegative seeds")
    if args.require_energy:
        sample = energy.read_packages()
        time.sleep(0.25)
        if energy.joules(sample, energy.read_packages()) is None:
            parser.error("need readable, advancing Linux powercap package counters")
    if "lm" in args.arms:
        import torch

        torch.set_num_threads(1)
    files = sources()
    initial = cd.Receipt.build("tcfd_duel", {}, files).source
    # Discard a warm-up life per strategy, including growth and optimizer setup.
    for arm in args.arms:
        warm = Participant(arm, 9001)
        for _, batch in stream(9001, False):
            warm.cycle(batch)
        del warm
    runs = []
    for n, seed in enumerate(args.seeds):
        for revisit in (False, True) if n % 2 == 0 else (True, False):
            arms = args.arms[n % len(args.arms) :] + args.arms[: n % len(args.arms)]
            for arm in reversed(arms) if revisit else arms:
                row = run(arm, seed, revisit, require_energy=args.require_energy)
                runs.append(row)
                print(seed, "spaced" if revisit else "blocked", arm, summary(row), flush=True)
    body = dict(
        execution=life.provenance.environment(),
        seeds=args.seeds,
        arms=args.arms,
        phases=PHASES,
        lengths=LENGTHS,
        trials=TRIALS,
        runs=runs,
    )
    receipt = cd.Receipt.build("tcfd_duel", body, files)
    if receipt.source != initial:
        raise RuntimeError("sources changed during the paired experiment")
    receipt.write(args.out)
    ok, message = cd.Receipt.verify(args.out, sources=files)
    if not ok:
        raise ValueError(message)
    print(args.out, message)


if __name__ == "__main__":
    main()
