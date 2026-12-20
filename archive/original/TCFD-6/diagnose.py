"""Post-hoc paired TCFD 06 gate diagnostic on two known seeds, with no drift simulation."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.tcfd import adaptive, duel, panel06, reversal

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "diagnostic.json"
OUTPUT = HERE / "diagnose.json"
KIND = "tcfd06-posthoc-gate-v1"
SEEDS = (21, 32)
ARMS = ("adaptive", "locked_veto")
cd = panel06.cd


class LockedVeto(adaptive.Pressure):
    """Keep all pressure readings for audit. The rolling limit has no decision role."""

    def inspect(self, evidence):
        if self.locked:
            return "locked"
        decision = super().inspect(evidence)
        return None if decision == "below_threshold" else decision


def gate(arm):
    # Scope the constructor swap to this serial process and the matching audit.
    if arm == "locked_veto":
        return patch.object(adaptive, "Pressure", LockedVeto)
    return nullcontext()


def run_one(seed, arm):
    episodes = []
    with gate(arm):
        agent = adaptive.Adaptive(seed)
        for i, (phase, batch) in enumerate(duel.stream(seed, False), 1):
            ep = agent.cycle(batch)
            ep.update(phase=phase, probe=agent.old_skill())
            if i in (3, 19):
                ep["windows"] = reversal.windows(agent)
            episodes.append(ep)
    return dict(seed=seed, arm=arm, episodes=episodes)


def summarize(runs):
    if [(r["seed"], r["arm"]) for r in runs] != [(s, a) for s in SEEDS for a in ARMS]:
        raise ValueError("incomplete diagnostic")
    official = {
        r["seed"]: r["episodes"]
        for r in cd.Receipt.read(REFERENCE).body["runs"]
        if r["arm"] == "adaptive"
    }
    output = {}
    for row in runs:
        seed, arm, episodes = row["seed"], row["arm"], row["episodes"]
        with gate(arm):
            adaptive.audit(row)
        score = reversal.score(row)
        trajectory, commits = [], []
        counts = Counter()
        for i, (ep, ref) in enumerate(zip(episodes, official[seed], strict=True), 1):
            if arm == "adaptive" and any(
                ep.get(key) != ref.get(key) for key in ("actions", "probe", "windows", "events")
            ):
                raise ValueError(f"06 replay differs at seed {seed} episode {i}")
            choices = ep["probe"]["choices"]
            if len(choices) != 2 or ep["probe"]["hits"] != sum(
                k == choice for k, choice in enumerate(choices)
            ):
                raise ValueError("invalid old-skill probe")
            trajectory.append(choices)
            counts.update(ep["work"])
            for event in ep["events"]:
                if event.get("verdict") == "commit":
                    commits.append(dict(episode=i, step=event["step"], cue=event["cue"]))
        summary = dict(
            **score,
            successes=sum(score["hits"]),
            decisions=sum(len(ep["actions"]) for ep in episodes),
            direct_choices=trajectory,
            failed_after_acquisition=[
                [i for i, pair in enumerate(trajectory, 1) if i > 3 and pair[j] != j]
                for j in (0, 1)
            ],
            committed=commits,
            **{key: counts[key] for key in panel06.GUARD_WORK},
        )
        output.setdefault(str(seed), {})[arm] = summary
    return output


def check(body):
    if body["seeds"] != list(SEEDS) or summarize(body["runs"]) != body["summary"]:
        return "diagnostic summary mismatch"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    panel06.verify(REFERENCE, SEEDS)
    files = panel06.sources() + [("diagnose.py", Path(__file__)), ("diagnostic.json", REFERENCE)]
    if not args.verify:
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        torch.set_num_threads(1)
        initial = cd.Receipt.build(KIND, {}, files).source
        runs = [run_one(seed, arm) for seed in SEEDS for arm in ARMS]
        runs = cd.Receipt.build(KIND, dict(runs=runs)).body["runs"]
        body = dict(
            scope="Retrospective diagnostic only. No held-out evidence or elapsed-time comparison.",
            intervention="05 lock veto plus 06 evidence and sequence checks. Ignore rolling limit.",
            seeds=SEEDS,
            execution=duel.life.provenance.environment(),
            runs=runs,
            summary=summarize(runs),
        )
        receipt = cd.Receipt.build(KIND, body, files)
        if receipt.source != initial:
            raise RuntimeError("sources changed during diagnostic")
        receipt.write(OUTPUT)
    ok, message = cd.Receipt.verify(OUTPUT, sources=files, check=check)
    receipt = cd.Receipt.read(OUTPUT)
    if not ok or receipt.kind != KIND:
        raise ValueError(message)
    print(message)
    for seed, by_arm in receipt.body["summary"].items():
        for arm, summary in by_arm.items():
            print(seed, arm, cd.canonical_json(summary))


if __name__ == "__main__":
    main()
