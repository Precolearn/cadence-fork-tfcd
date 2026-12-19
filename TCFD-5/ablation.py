"""Post-hoc seed 21 diagnostic only. All frozen steps are unpaced simulations."""

import argparse
import copy
import itertools
from collections import Counter
from pathlib import Path

import torch

from benchmarks.tcfd import drift, duel, guarded, panel05, reversal, selective, tracker05

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "seed21.json"
OUT = HERE / "ablation.json"
KIND = "tcfd05-posthoc-seed21-v1"
SEED = 21
cd = reversal.cd


class LockOnly(guarded.Guarded):
    """Keep 04 lessons unless the 05 loss streak lock blocks them."""

    def _correct(self, cue, paid, reward, owner):
        self.work["proposals_guarded"] += 1
        if self.monitor.locked:
            self.work["vetoes"] += 1
            self.events[-1]["verdict"] = "locked"
            return duel.Participant._propose(self, duel.life.QUERY, reward, owner, False)
        return selective.Selective._correct(self, cue, paid, reward, owner)


class NoLock(guarded.Guarded):
    """Preserve alarm accounting but bypass only its veto during review."""

    def _correct(self, cue, paid, reward, owner):
        locked = self.monitor.locked
        self.monitor.locked = False
        try:
            return super()._correct(cue, paid, reward, owner)
        finally:
            self.monitor.locked = locked


ARMS = dict(
    selective=selective.Selective, lock_only=LockOnly, no_lock=NoLock, guarded=guarded.Guarded
)


class Counted(drift.Frozen):
    sweeps = 0

    def _read(self, token):
        choice = super()._read(token)
        self.sweeps += self.agent.brain.last_settlement["steps"]
        return choice


def run_one(factory):
    agent = factory(SEED)
    episodes = []
    for i, (phase, batch) in enumerate(duel.stream(SEED, False), 1):
        ep = agent.cycle(batch)
        ep.update(phase=phase, probe=agent.old_skill())
        if i in (3, 19):
            # As reversal.windows, additionally count the private assessment sweeps.
            ep.update(windows=[], window_sweeps=0)
            for context in itertools.product((0, 1), repeat=4):
                brain = copy.deepcopy(agent.brain)
                for symbol in context:
                    choice = int(brain.act(duel.life.ROWS[symbol], greedy=True)[0])
                    ep["window_sweeps"] += brain.last_settlement["steps"]
                ep["windows"].append(choice)
        episodes.append(ep)
        if i == tracker05.TRAINING_EPISODES:
            policy = Counted(copy.deepcopy(agent), "anchored")
    choices = "".join(str(policy.step(*event)) for event in drift.events(SEED))
    return dict(seed=SEED, episodes=episodes, anchored=choices, frozen_sweeps=policy.sweeps)


def summarize(runs):
    official = {r["arm"]: r["episodes"] for r in cd.Receipt.read(REFERENCE).body["runs"]}
    summaries = {}
    if set(runs) != set(ARMS):
        raise ValueError("missing arm")
    for name, row in runs.items():
        episodes = row["episodes"]
        if row["seed"] != SEED or set(row["anchored"]) - {"0", "1"}:
            raise ValueError("unexpected seed or decision")
        if name in ("selective", "guarded"):
            for ep, old in zip(episodes, official[name], strict=True):
                if any(ep.get(k) != old.get(k) for k in ("actions", "probe", "windows")):
                    raise ValueError(f"{name} differed from seed21.json")
        score = reversal.score(row)
        total = Counter()
        for ep in episodes:
            total.update(ep["work"])
        total["old_probe_sweeps"] = sum(ep["probe"]["work"]["private_sweeps"] for ep in episodes)
        total["window_sweeps"] = sum(ep.get("window_sweeps", 0) for ep in episodes)
        total["frozen_sweeps"] = row["frozen_sweeps"]
        trace, frames = [], 0
        for (origin, token), act in zip(drift.events(SEED), row["anchored"], strict=True):
            frames += 2 + (origin == "tool")
            trace.append(
                dict(origin=origin, token=token, choices={name: int(act)}, frames={name: frames})
            )
        report = dict(gaps=[], metrics=drift.measure(trace), strict_metrics={})
        tracker05._monitor(trace, report)
        summaries[name] = dict(
            successes=sum(score["hits"]),
            decisions=sum(len(ep["actions"]) for ep in episodes),
            **score,
            anchored=report["metrics"][name][-1],
            work=dict(total),
        )
    return summaries


def sources():
    return (
        panel05.sources()
        + [
            (f"benchmarks/tcfd/{m}.py", Path(panel05.__file__).with_name(f"{m}.py"))
            for m in ("drift", "tracker", "tracker05")
        ]
        + [("ablation.py", Path(__file__)), ("seed21.json", REFERENCE)]
    )


def check(body):
    if body["clock"] != "simulated" or body["frozen_after"] != tracker05.TRAINING_EPISODES:
        return "inconsistent simulation conditions"
    if body["summary"] != summarize(body["runs"]):
        return "mismatched ablation arithmetic"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    panel05.verify(REFERENCE, [SEED])
    files = sources()
    if not args.verify:
        if OUT.exists():
            raise FileExistsError(OUT)
        torch.set_num_threads(1)
        initial = cd.Receipt.build(KIND, {}, files).source
        runs = {name: run_one(factory) for name, factory in ARMS.items()}
        body = dict(
            scope="post-hoc diagnostic only, seed 21",
            clock="simulated",
            frozen_after=tracker05.TRAINING_EPISODES,
            execution=duel.life.provenance.environment(),
            runs=runs,
            summary=summarize(runs),
        )
        receipt = cd.Receipt.build(KIND, body, files)
        if receipt.source != initial:
            raise RuntimeError("sources changed")
        receipt.write(OUT)
    ok, msg = cd.Receipt.verify(OUT, sources=files, check=check)
    if not ok or cd.Receipt.read(OUT).kind != KIND:
        raise ValueError(msg)
    print(msg)
    for name, r in cd.Receipt.read(OUT).body["summary"].items():
        print(name, cd.canonical_json(r))


if __name__ == "__main__":
    main()
