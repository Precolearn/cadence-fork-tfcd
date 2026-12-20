"""Measure delayed outcomes in 06 without changing the learner or the 07 probe sequence."""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.tcfd import consolidated, duel, panel07, reversal

HERE = Path(__file__).resolve().parent
OUT = HERE / "control.json"
GROUPS = dict(diagnostic=(21, 32), heldout=panel07.SEEDS)
KIND = "tcfd07-passive-control-v1"
cd = panel07.cd


class Passive(consolidated.Book):
    def prepare(self, work):
        return []

    def tick(self, event, probe, work):
        # Log real candidate edges in the event but nominate none for protection.
        return super().tick(None if event is None else dict(event, edges=[]), probe, work)


def run(seed):
    agent = consolidated.Consolidated(seed)
    agent.book = Passive()
    episodes = []
    for i, (phase, batch) in enumerate(duel.stream(seed, False), 1):
        ep = agent.cycle(batch)
        ep.update(phase=phase, probe=agent.old_skill())
        if i in (3, 19):
            ep["windows"] = reversal.windows(agent)
        episodes.append(ep)
    return dict(seed=seed, arm="adaptive", episodes=episodes)


def tickets(rows):
    result = {}
    for row in rows:
        start = 0
        for ep in row["episodes"]:
            offset = 1 if ep["phase"] != "direct" else 0
            for e in ep["events"]:
                if e.get("verdict") == "commit":
                    key = (row["seed"], start + e["step"] - offset, e["cue"])
                    if key in result:
                        raise ValueError("duplicate ticket")
                    result[key] = {}
            start += len(ep["actions"])
            for t in ep["delayed"]:
                records = result[row["seed"], t["start"], t["cue"]]
                if t["lag"] in records:
                    raise ValueError("duplicate delay")
                records[t["lag"]] = t
    return result


def matched(left, right):
    keys = sorted(left.keys() & right.keys())
    common = {}
    for lag in consolidated.DELAYS:
        pairs = [(left[k].get(lag), right[k].get(lag)) for k in keys]
        if any((a is None) != (b is None) for a, b in pairs):
            raise ValueError("unpaired censoring")
        pairs = [(a, b) for a, b in pairs if a is not None]

        def counts(index, observed=pairs):
            return {
                field: sum(p[index][field] for p in observed)
                for field in ("retained", "survived", "intact", "current")
            }

        common[str(lag)] = dict(
            tested=len(pairs),
            censored=len(keys) - len(pairs),
            adaptive=counts(0),
            consolidated=counts(1),
            adaptive_only_retained=sum(a["retained"] and not b["retained"] for a, b in pairs),
            consolidated_only_retained=sum(b["retained"] and not a["retained"] for a, b in pairs),
        )
    return dict(
        common=common,
        common_keys=keys,
        adaptive_only=sorted(left.keys() - right.keys()),
        consolidated_only=sorted(right.keys() - left.keys()),
    )


def summarize(runs):
    if [r["seed"] for r in runs] != [s for seeds in GROUPS.values() for s in seeds]:
        raise ValueError("expected every seed once in order")
    summary = {}
    for group, seeds in GROUPS.items():
        official = cd.Receipt.read(HERE / f"{group}.json").body["runs"]
        references = {r["seed"]: r for r in official if r["arm"] == "adaptive"}
        right = [r for r in official if r["arm"] == "consolidated"]
        left = [r for r in runs if r["seed"] in seeds]
        for row in left:
            seed = row["seed"]
            with patch.object(consolidated, "Book", Passive):
                consolidated.audit(row)
            comparison = zip(row["episodes"], references[seed]["episodes"], strict=True)
            for i, (ep, ref) in enumerate(comparison, 1):
                events = [{k: v for k, v in e.items() if k != "edges"} for e in ep["events"]]
                if (
                    row["arm"] != "adaptive"
                    or any(
                        ep.get(k) != ref.get(k) for k in ("actions", "probe", "windows", "phase")
                    )
                    or events != ref["events"]
                    or any(ep["work"].get(k, 0) for k in ("consolidations", "slowed_calls"))
                ):
                    raise ValueError(f"passive probes changed 06 at seed {seed} episode {i}")
        summary[group] = dict(
            seeds=seeds,
            adaptive=consolidated.summarize(left),
            consolidated=consolidated.summarize(right),
            **matched(tickets(left), tickets(right)),
        )
    return summary


def check(body):
    if cd.canonical_json(body["summary"]) != cd.canonical_json(summarize(body["runs"])):
        return "lag counts or common tickets differ"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    files = panel07.sources() + [("control.py", Path(__file__))]
    if not args.verify:
        if OUT.exists():
            raise FileExistsError(OUT)
        torch.set_num_threads(1)
        initial = cd.Receipt.build(KIND, {}, files).source
        runs = []
        for seeds in GROUPS.values():
            for seed in seeds:
                runs.append(run(seed))
                print("completed", seed, flush=True)
        runs = cd.Receipt.build(KIND, dict(runs=runs)).body["runs"]
    for group, seeds in GROUPS.items():
        path = HERE / f"{group}.json"
        while not args.verify and not path.exists():
            time.sleep(2)
        panel07.verify(path, seeds)
    if not args.verify:
        if cd.Receipt.build(KIND, {}, files).source != initial:
            raise RuntimeError("source changed")
    files += [(f"{group}.json", HERE / f"{group}.json") for group in GROUPS]
    if not args.verify:
        body = dict(
            scope="Passive probes only. Matched tickets share seed, start and cue, not state.",
            execution=panel07.life.provenance.environment(),
            runs=runs,
            summary=summarize(runs),
        )
        cd.Receipt.build(KIND, body, files).write(OUT)
    ok, message = cd.Receipt.verify(OUT, sources=files, check=check)
    if not ok or cd.Receipt.read(OUT).kind != KIND:
        raise ValueError(message)
    print(message)
    print(cd.canonical_json(cd.Receipt.read(OUT).body["summary"]))


if __name__ == "__main__":
    main()
