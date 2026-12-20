"""Check both panels and simulations, export paired results and refresh wall snapshots."""

import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import simulate

from benchmarks.tcfd import audit05, panel05, reversal, tracker, tracker05

ROOT = Path(__file__).resolve().parent
sim_dir = ROOT / "simulation"
wall_seeds = (21, 30)


def atomic(path, raw):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def write(name, item):
    atomic(
        ROOT / name,
        (json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
    )


def paired(data, csv_rows):
    seeds = data["seeds"]
    scores = {}
    curves = {a: [] for a in panel05.ARMS}
    reasons = Counter()
    changes = []
    for row in data["runs"]:
        seed, arm = row["seed"], row["arm"]
        s = reversal.summarize([row])
        switches = reversal.score(row)["switches"]
        curves[arm].extend(switches)
        cost = Counter()
        for ep in row["episodes"]:
            cost.update(ep["work"])
        fields = dict(
            accuracy=s["accuracy"],
            first24=s["first24"],
            recovery=s["recovery"]["capped_mean"],
            sustained=s["sustained"]["capped_mean"],
            clean=s["clean"]["retention"],
            windows=s["windows"]["retention"],
            cpu_ms_per_success=s["cpu_ms_per_success"],
            joules_per_success=s["joules_per_success"],
        )
        scores[seed, arm] = fields
        csv_rows.append(
            dict(
                seed=seed,
                arm=arm,
                **fields,
                successes=s["successes"],
                **{f"recovery_{z['episode']}": z["recovery"] for z in switches},
                **{f"sustained_{z['episode']}": z["sustained"] for z in switches},
                **{
                    k: cost[k]
                    for k in (
                        *panel05.GUARD_WORK,
                        "discarded_sweeps",
                        "discarded_updates",
                        "lessons",
                        "discarded_lessons",
                    )
                },
            )
        )
        if arm == "guarded":
            for i, ep in enumerate(row["episodes"], 1):
                for event in ep["events"]:
                    reasons[event.get("verdict", "agree")] += 1
                    if event.get("verdict") == "commit":
                        # Score the actual sampled decision only after training.
                        offset = event["step"] - 2
                        cue, _, paid = list(reversal.duel.stream(seed, False))[i - 1][1][offset]
                        if cue != event["cue"]:
                            raise ValueError("mismatched cue")
                        executed = int(ep["actions"][offset])
                        changes.append(
                            dict(
                                seed=seed,
                                episode=i,
                                **event,
                                executed=executed,
                                actual_hit=executed == paid,
                            )
                        )
    result = dict(
        arms=data["summary"], times=curves, verdicts=dict(reasons), committed=changes, seeds=seeds
    )
    if len(seeds) == 1:
        return result
    rng = np.random.default_rng(505)
    ix = rng.integers(0, len(seeds), (20000, len(seeds)))
    result["paired"] = {}
    for arm in ("raw", "selective", "lm"):
        pairs = result["paired"][arm] = {}
        for name in fields:
            items = [(scores[seed, "guarded"][name], scores[seed, arm][name]) for seed in seeds]
            if any(a is None or b is None for a, b in items):
                pairs[name] = None
                continue
            d = np.array([a - b for a, b in items])
            pairs[name] = dict(
                delta=d.mean().item(),
                interval=np.percentile(d[ix].mean(axis=1), [2.5, 97.5]).tolist(),
                higher=int((d > 0).sum()),
                lower=int((d < 0).sum()),
                equal=int((d == 0).sum()),
            )
    return result


def replication(diagnostic):
    path = ROOT / "previous/reversal.json"
    reversal.verify(path)
    old = reversal.cd.Receipt.read(path).body["runs"]
    counts = {}
    for row in diagnostic["runs"]:
        arm = row["arm"]
        if arm == "guarded":
            continue
        prior = next(r for r in old if r["seed"] == 21 and r["arm"] == arm)
        for ep, original in zip(row["episodes"], prior["episodes"], strict=True):
            for key in ("actions", "probe", "windows", "events", "after"):
                if ep.get(key) != original.get(key):
                    raise ValueError(f"seed 21 failed to reproduce {arm} {key}")
        counts[arm] = sum(len(ep["actions"]) for ep in row["episodes"])
    return counts


def interim(rows, gaps):
    """Include every logged decision. Do not create a transition across a gap."""
    out = {}
    if not rows:
        return out
    boundaries = {g["after"] for g in gaps}
    for key in rows[0]["choices"]:
        at_risk = losses = wrong = alarms = high = run = 0
        correct = False
        for i, r in enumerate(rows):
            if r["origin"] == "owner":
                goal = r["token"] - 2
            if r["origin"] == "owner" or i in boundaries:
                correct, run = False, 0
            at_risk += correct
            miss = r["choices"][key] != goal
            losses += correct and miss
            correct = not miss
            wrong += miss
            run = run + 1 if miss else 0
            high = max(run, high)
            alarms += run == 3
        out[key] = dict(
            decisions=len(rows),
            violations=wrong,
            violation_rate=wrong / len(rows),
            losses=losses,
            at_risk=at_risk,
            drift_rate=losses / at_risk if at_risk else None,
            streak=run,
            max_streak=high,
            alarms=alarms,
        )
    return out


def paced(seed, previous=False):
    directory = ROOT / "previous" if previous else ROOT
    path = directory / f"snapshot-{seed}.jsonl"
    source = (ROOT.parent / "TCFD-4" if previous else ROOT) / f"wall-seed{seed}.jsonl"
    if source.exists() and (not previous or (ROOT / "wall-seed21.jsonl").exists()):
        raw = source.read_bytes()
        if raw.endswith(b"\n"):
            atomic(path, raw)
    data = (tracker if previous else tracker05).status(path)
    with path.open(encoding="utf8") as stream:
        _, rows = (tracker if previous else tracker05._runner())._read(stream)
    if data["clock"] != "wall" or data["seed"] != seed:
        raise ValueError("unexpected wall log")
    data["interim"] = interim(rows, data["gaps"])
    if not previous:
        for k, counters in data["monitor"].items():
            if any(
                counters[m] != data["interim"][k][m] for m in ("alarms", "streak", "max_streak")
            ):
                raise ValueError("monitor mismatch")
        with simulate.log(sim_dir, seed).open(encoding="utf8") as stream:
            _, sim = tracker05._runner()._read(stream)
        data["matching_events"] = sum(
            a["choices"] == b["choices"] for a, b in zip(rows, sim[: len(rows)], strict=True)
        )
    return data


def refresh(data):
    status = dict(paced=[paced(s) for s in wall_seeds], previous=[paced(s, True) for s in (18, 21)])
    status["asof"] = time.time()
    data.update(status)
    write("status.json", status)
    source = ROOT / "template.html"
    if source.exists():
        encoded = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        atomic(ROOT / "index.html", source.read_text().replace("___DATA___", encoded).encode())
    print([(s["seed"], s["minutes"], s["strict_horizons"]) for s in data["paced"]], flush=True)


def main():
    csv_rows = []
    data = {}
    for key, name, seeds in (("diagnostic", "seed21", [21]), ("heldout", "heldout", panel05.SEEDS)):
        path = ROOT / (name + ".json")
        panel05.verify(path, seeds)
        body = reversal.cd.Receipt.read(path).body
        audit05.audit(body)
        data[key] = paired(body, csv_rows)
        if key == "diagnostic":
            data["replication"] = replication(body)
    with (ROOT / "seeds.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    simulate.verify(sim_dir)
    digest = reversal.cd.Receipt.read(sim_dir / "simulation.json").body["measures"]
    for key in ("diagnostic", "heldout"):
        data[key]["simulation"] = digest[key]["pooled"]
    data["by_seed"] = {
        seed: {
            name: rows[-1]
            for name, rows in tracker05.status(simulate.log(sim_dir, seed))["metrics"].items()
            if name.endswith("_anchored")
        }
        for seed in simulate.SEEDS
    }
    simulation_rows = []
    for seed in simulate.SEEDS:
        traces = tracker05.status(simulate.log(sim_dir, seed))["metrics"]
        for key, entries in traces.items():
            arm, view = key.split("_")
            for row in entries:
                simulation_rows.append(
                    dict(seed=seed, arm=arm, view=view, clock="simulated", **row)
                )
    with (ROOT / "drift.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(simulation_rows[0]))
        writer.writeheader()
        writer.writerows(simulation_rows)
    import ablation

    ok, msg = reversal.cd.Receipt.verify(
        ROOT / "ablation.json", sources=ablation.sources(), check=ablation.check
    )
    if not ok:
        raise ValueError(msg)
    data["ablation"] = reversal.cd.Receipt.read(ROOT / "ablation.json").body["summary"]
    for arm in ("guarded", "selective"):
        if data["ablation"][arm]["anchored"] != data["by_seed"][21][arm + "_anchored"]:
            raise ValueError("seed 21 simulation mismatch")
    write("comparison.json", data)
    refresh(data)


if __name__ == "__main__":
    main()
