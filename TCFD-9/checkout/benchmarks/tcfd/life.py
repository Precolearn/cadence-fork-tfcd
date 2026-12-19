"""TCFD: reward-driven growth at episode boundaries, with a fixed memory budget."""

from __future__ import annotations

import argparse
import importlib.util
import time
from collections import Counter
from pathlib import Path

import numpy as np

import cadence as cd

ROOT = Path(__file__).resolve().parents[2]


def load(relative):
    path = ROOT / "benchmarks" / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


energy = load("tcfd/energy.py")
competitors = load("competitors.py")
provenance = load("provenance.py")

# A0 A1 B0 B1 query end. Only the environment sees the rule and phase.
ROWS = np.eye(6)[:, None, :]
QUERY, END = 4, 5
SCHEDULE = ("direct",) * 3 + ("context",) * 4 + ("reversal",) * 4
RECALL = dict(recall=True, recall_capacity=4, recall_recency=2.0, recall_address_reward=0.1)
SETTINGS = dict(
    modules=(16,),
    apical=0.1,
    episodic=False,
    arousal_youth=30,
    arousal_need=0.45,
    actor_eta=0.3,
    actor_eta_bias=0.03,
    actor_gamma=0.0,
    temperature=0.1,
    recall=False,
    history_decays=(),
    learned_code=4,
)
HISTORY = {"history_decays": (0.0,)}
GROW = {"tcfd": RECALL, "history": HISTORY, "raw": RECALL, "raw_history": HISTORY}
ARMS = (
    *GROW,
    "compact",
    "raw_compact",
    "full",
    "raw_full",
    "awake",
    "founder",
    "frozen",
    "elman",
    "random",
)
TRIALS = 96


def compose(arm, seed):
    settings = SETTINGS.copy()
    if arm == "founder":
        settings.clear()
    elif arm in ("raw", "raw_history", "raw_compact", "raw_full"):
        del settings["learned_code"]
    elif arm == "awake":
        settings["arousal_threshold"] = 0.0
    elif arm not in (*GROW, "compact", "full", "frozen"):
        raise ValueError(f"unknown Cadence arm {arm}")
    brain = cd.Brain.compose(6, 2, backend="cpu", seed=seed, arousal=True, **settings)
    return brain.grow(**RECALL) if arm in ("full", "raw_full", "awake") else brain


def topology(brain):
    ports = brain.connectome.populations
    return {
        "synapses": brain.connectome.synapses,
        "parameters": brain.parameters(),
        "slots": brain.recall.capacity if brain.recall else 0,
        "history": brain.history is not None,
        "active_read_weights": {
            name: int(
                np.count_nonzero(brain.brain.weights[np.isin(brain.connectome.pre, ports[name])])
            )
            for name in ("history", "recall", "next")
            if name in ports
        },
    }


def simulate(brain, frames, work):
    """Use only qualified private responses. No world outcomes or imagined writes."""
    phases = brain.imagine([ROWS[i] for i in frames])
    work["private_sweeps"] += sum(p.steps for p in phases)
    if len(phases) != len(frames) or not all(p.qualified for p in phases):
        raise RuntimeError(f"private settle refused, attempted work {dict(work)}")
    return [p.state.activation[0, brain.motor_index] for p in phases]


def reconsider(brain, arm, evidence, work):
    """Grow once if the same act at the same prompt paid differently after two cues.

    Evidence consists solely of completed trials (preceding frame, observation, act, reward).
    The growth controller never chooses an action or sends a lesson to the brain.
    """
    if brain.pending_feedback:
        raise RuntimeError("settle the pending outcome before considering growth")
    if arm not in GROW or brain.history is not None or brain.recall is not None:
        return brain, None
    failures = sum(reward < 0 for _, _, _, reward in evidence)
    if failures * 4 < len(evidence):
        return brain, None
    seen = {}
    for cue, prompt, act, reward in evidence:
        if cue is None:
            continue
        other = seen.get((prompt, act, -reward))
        if other is not None and other != cue:
            motors = [simulate(brain, [c, prompt], work)[-1] for c in (other, cue)]
            gap = min(abs(float(m[0] - m[1])) for m in motors)
            grow = bool(motors[0].argmax() == motors[1].argmax() or gap < SETTINGS["temperature"])
            report = dict(cues=[other, cue], prompt=prompt, act=act, motors=motors, grow=grow)
            return (brain.grow(**GROW[arm]) if grow else brain), report
        seen[prompt, act, reward] = cue
    return brain, None


class Life:
    """Match observations and timing across arms. Hold each outcome until the next act."""

    def __init__(self, arm, seed):
        self.arm = arm
        self.rng = np.random.default_rng([seed, 51])
        self.elman = competitors.ActorCritic(6, 2, seed) if arm == "elman" else None
        self.brain = None if arm in ("random", "elman") else compose(arm, seed)
        self.pending = None
        self.work = Counter()

    def issue(self, token, *, terminal=False):
        reward, owner = self.pending or (None, None)
        act = self._propose(token, reward, owner, terminal)
        self.pending = None
        self.work["outcomes"] += int(reward is not None)
        self.work["proposals"] += 1
        return act

    def _propose(self, token, reward, owner, terminal):
        if self.elman:
            return self.elman.act(ROWS[token][0], reward, done=terminal)
        if self.brain is None:
            return int(self.rng.integers(2))
        feedback = (
            {}
            if reward is None
            else dict(
                reward=[reward],
                done=[terminal],
                decision_id=owner,
            )
        )
        act = self.brain.live(ROWS[token], **feedback)
        state = self.brain.last_arousal
        self.work[state["mode"]] += 1
        self.work[state["mode"] + "_sweeps"] += state["sweeps"]
        self.work["updates"] += int(state["learned"])
        for name in ("sweeps", "learning_sweeps", "surprise", "want"):
            self.work[name] += state[name]
        return int(act[0])

    def execute(self, action, target):
        if self.pending is not None:
            raise RuntimeError("previous outcome still pending")
        # No training here. The next live call owns delivery, even across a save.
        reward = 0.0 if target is None else (1.0 if action == target else -1.0)
        self.pending = (reward, self.brain.decision_id if self.brain else None)
        self.work["executions"] += 1
        return reward

    def sense(self, token):
        if self.pending is None:
            raise RuntimeError("no issued action to wait on")
        self.work["waits"] += 1
        if self.brain:
            self.brain.wait(ROWS[token])
            self.work["wait_sweeps"] += self.brain.last_settlement["steps"]
        elif self.elman:
            self.elman.step(ROWS[token][0])

    def cycle(self, trials):
        if not trials or self.pending is not None:
            raise ValueError("a cycle needs trials and a clean boundary")
        self.work = Counter()
        before = topology(self.brain) if self.brain else None
        code = self.brain.learned_code if self.brain else None
        initial = dict(code.work) if code else {}
        evidence = []
        for cue, prompt, target in trials:
            if cue is not None:
                if self.pending is None:
                    # At episode start there is no outstanding act to wait on.
                    self.execute(self.issue(cue), None)
                else:
                    self.sense(cue)
            act = self.issue(prompt)
            reward = self.execute(act, target)
            evidence.append((cue, prompt, act, reward))

        # live returns a proposal even at an episode boundary. Never execute or reward it.
        self.issue(END, terminal=True)
        decision = None
        if self.brain:
            self.brain.reset()
            self.brain, decision = reconsider(self.brain, self.arm, evidence, self.work)
            if code:
                for name in ("sweeps", "updates"):
                    self.work["code_" + name] = code.work[name] - initial[name]
            graph = sum(
                self.work[key]
                for key in ("sweeps", "learning_sweeps", "wait_sweeps", "private_sweeps")
            )
            self.work["graph_sweep_edges"] = graph * before["synapses"]
        if self.elman:
            self.elman.h.fill(0.0)
            self.elman.memo = None
            for trace in (self.elman.actor_trace, self.elman.value_trace):
                for value in trace.values():
                    value.fill(0.0)
        return dict(
            actions="".join(str(a) for _, _, a, _ in evidence),
            before=before,
            decision=decision,
            work=dict(self.work),
        )


def world(seed, trials, revisit=False):
    rng = np.random.default_rng([seed, 101])  # independent of actor sampling
    for phase in SCHEDULE:
        batch = []
        for i, bit in enumerate(rng.integers(2, size=trials), 1):
            bit = int(bit)
            if phase == "direct" or (revisit and i % 16 == 0):
                batch.append((None, bit, bit))
            else:
                batch.append((2 + bit, QUERY, bit ^ (phase == "reversal")))
        yield phase, batch


def probe(life):
    """Two old choices from the same clean boundary, without intervening updates."""
    work = Counter()
    if life.brain:
        choices = [int(simulate(life.brain, [i], work)[0].argmax()) for i in range(2)]
    elif life.elman:
        clone = life.elman.clone()
        choices = [int(clone.policy(ROWS[i][0]).argmax()) for i in range(2)]
    else:
        return None
    return dict(choices=choices, hits=sum(a == i for i, a in enumerate(choices)), work=dict(work))


def frozen(brain, batch):
    # The compact brain owns no recall slots. Its private trace follows the whole
    # stream, with no learning, sampling, feedback, or changes to stored state.
    work = Counter()
    frames, indices = [], []
    for cue, prompt, _ in batch:
        if cue is not None:
            frames.append(cue)
        indices.append(len(frames))
        frames.append(prompt)
    motors = simulate(brain, frames + [END], work)
    before = topology(brain)
    work["graph_sweep_edges"] = work["private_sweeps"] * before["synapses"]
    return dict(
        actions="".join(str(motors[i].argmax()) for i in indices),
        before=before,
        decision=None,
        work=dict(work),
    )


def score(phase, batch, actions):
    hits = []
    visits = []
    for (cue, _, target), act in zip(batch, actions, strict=True):
        group = visits if cue is None and phase != "direct" else hits
        group.append(int(act) == target)
    return dict(hits=sum(hits), trials=len(hits), revisit_hits=sum(visits), revisits=len(visits))


def run(arm, seed, trials=TRIALS, revisit=False):
    life = Life(arm, seed)
    cycles = []
    probes = {}
    for i, (phase, batch) in enumerate(world(seed, trials, revisit), start=1):
        start = energy.read_packages()
        t = time.perf_counter()
        if arm == "frozen" and phase != "direct":
            result = frozen(life.brain, batch)
        else:
            result = life.cycle(batch)
        elapsed = time.perf_counter() - t
        measured = energy.joules(start, energy.read_packages())
        result.update(score(phase, batch, result["actions"]))
        cycles.append(dict(phase=phase, **result, seconds=elapsed, package_joules=measured))
        if i in (3, 7, 11):
            probes[phase] = probe(life)
    return dict(
        arm=arm,
        seed=seed,
        revisit=revisit,
        cycles=cycles,
        old_skill=probes,
        final=topology(life.brain) if life.brain else None,
        ledger=life.elman.ledger() if life.elman else None,
    )


def sources():
    return provenance.sources(
        ROOT, "benchmarks/tcfd/life.py", "benchmarks/tcfd/energy.py", "benchmarks/competitors.py"
    )


def summary(row):
    cycles = row["cycles"]
    direct, context, reversal = (cycles[i]["hits"] / cycles[i]["trials"] for i in (2, 6, 10))
    total = Counter()
    for c in cycles:
        total.update(c["work"])
    old = row["old_skill"]["reversal"]
    values = [c["package_joules"] for c in cycles]
    return dict(
        direct=direct,
        context=context,
        reversal=reversal,
        retained=old["hits"] / 2 if old else None,
        passes=bool(
            min(direct, context, reversal) >= 0.8
            and old
            and old["hits"] == 2
            and row["old_skill"]["direct"]["hits"] == 2
        ),
        growth=[i for i, c in enumerate(cycles, 1) if (c["decision"] or {}).get("grow")],
        graph_sweep_edges=total.get("graph_sweep_edges"),
        code_sweeps=total.get("code_sweeps"),
        updates=row["ledger"]["updates"] if row["ledger"] else total.get("updates"),
        routine=total["routine"] if row["final"] else None,
        seconds=sum(c["seconds"] for c in cycles),
        package_joules=None if None in values else sum(values),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arms", choices=ARMS, nargs="+", default=["tcfd", "raw", "raw_compact", "raw_history"]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--revisit", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("tcfd_receipt.json"))
    args = parser.parse_args()
    files = sources()
    manifest = cd.Receipt.build("tcfd", {}, files).source
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("use distinct nonnegative seeds")
    if len(set(args.arms)) != len(args.arms):
        parser.error("each arm must be unique")
    runs = []
    for seed in args.seeds:
        for arm in args.arms:
            row = run(arm, seed, revisit=args.revisit)
            runs.append(row)
            print(seed, arm, summary(row), flush=True)
    body = dict(
        execution=provenance.environment(),
        settings=SETTINGS,
        growth=GROW,
        trials_per_cycle=TRIALS,
        runs=runs,
    )
    receipt = cd.Receipt.build("tcfd", body, files)
    if manifest != receipt.source:
        raise RuntimeError("sources changed during the run")
    receipt.write(args.out)
    ok, reason = cd.Receipt.verify(args.out, sources=sources())
    if not ok:
        raise ValueError(reason)
    print(args.out, reason)
    for arm in args.arms:
        rows = [summary(row) for row in runs if row["arm"] == arm]
        print(f"{arm}: {sum(r['passes'] for r in rows)}/{len(rows)} pass the behavior screen")


if __name__ == "__main__":
    main()
