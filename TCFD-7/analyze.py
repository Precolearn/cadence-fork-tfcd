"""Check both panels and simulations, export paired results and refresh wall snapshots."""

import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import simulate

from benchmarks.tcfd import (
    consolidated,
    panel06,
    panel07,
    reversal,
    tracker,
    tracker05,
    tracker06,
    tracker07,
)

ROOT = Path(__file__).resolve().parent
sim_dir = ROOT / "simulation"
wall_seeds = (21, 32, 57)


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
    thresholds = Counter()
    curves = {a: [] for a in panel07.ARMS}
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
                        *panel07.GUARD_WORK,
                        "discarded_sweeps",
                        "discarded_updates",
                        "lessons",
                        "discarded_lessons",
                        "consolidations",
                        "delayed_tests",
                        "delayed_sweeps",
                        "slowed_calls",
                        "slowed_edges",
                    )
                },
            )
        )
        if arm in ("guarded", "adaptive", "consolidated"):
            for i, ep in enumerate(row["episodes"], 1):
                for event in ep["events"]:
                    reasons[arm + "_" + event.get("verdict", "agree")] += 1
                    if any(
                        type(event[k]) is not int for k in ("step", "cue", "observed", "predicted")
                    ):
                        raise ValueError("noninteger decision/evidence")
                    if arm == "consolidated" and event["proposed"]:
                        thresholds[event["limit"]] += 1
                    if event.get("verdict") == "commit":
                        # Score the actual sampled decision only after training.
                        offset = event["step"] - 2
                        batch = list(reversal.duel.stream(seed, False))[i - 1][1]
                        cue, _, paid = batch[offset]
                        same = next(
                            (j for j in range(offset + 1, len(batch)) if batch[j][0] == cue), None
                        )
                        next_hit = (
                            int(ep["actions"][same]) == batch[same][2] if same is not None else None
                        )
                        if cue != event["cue"]:
                            raise ValueError("mismatched cue")
                        executed = int(ep["actions"][offset])
                        changes.append(
                            dict(
                                seed=seed,
                                episode=i,
                                arm=arm,
                                **event,
                                executed=executed,
                                actual_hit=executed == paid,
                                next_same_hit=next_hit,
                                next_same_distance=same - offset if same is not None else None,
                            )
                        )
    result = dict(
        arms=data["summary"],
        times=curves,
        verdicts=dict(reasons),
        committed=changes,
        seeds=seeds,
        thresholds=thresholds,
    )
    new = [r for r in data["runs"] if r["arm"] == "consolidated"]
    result["delays"] = consolidated.summarize(new)
    result["extra"] = {
        k: sum(ep["work"].get(k, 0) for r in new for ep in r["episodes"])
        for k in (
            "consolidations",
            "delayed_tests",
            "delayed_sweeps",
            "slowed_calls",
            "slowed_edges",
        )
    }
    if len(seeds) == 1:
        return result
    rng = np.random.default_rng(707)
    ix = rng.integers(0, len(seeds), (20000, len(seeds)))
    result["paired"] = {}
    for arm in ("raw", "selective", "guarded", "adaptive", "lm"):
        pairs = result["paired"][arm] = {}
        for name in fields:
            items = [
                (scores[seed, "consolidated"][name], scores[seed, arm][name]) for seed in seeds
            ]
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


def paced(seed, version=7):
    loader = {4: tracker, 5: tracker05, 6: tracker06, 7: tracker07}[version]
    name = f"snapshot-{seed}.jsonl" if version == 7 else f"previous/wall-{version}-{seed}.jsonl"
    path = ROOT / name
    source = (ROOT if version == 7 else ROOT.parent / f"TCFD-{version}") / f"wall-seed{seed}.jsonl"
    if source.exists() and (version == 7 or (ROOT / "wall-seed21.jsonl").exists()):
        raw = source.read_bytes()
        if raw.endswith(b"\n"):
            atomic(path, raw)
    item = loader.status(path)
    with path.open() as stream:
        _, rows = (loader if version in (4, 7) else loader._runner())._read(stream)
    if item["clock"] != "wall" or item["seed"] != seed:
        raise ValueError("unrelated wall run")
    item.update(version=version, interim=interim(rows, item["gaps"]))
    if version == 7:
        opportunities = sum(row["origin"] == "tool" for row in rows)
        for k, interim_row in item["interim"].items():
            reads = rows[-1]["reads"][k]
            interim_row.update(
                opportunities=opportunities,
                reads=reads,
                read_rate=reads / opportunities if opportunities else None,
                preview_count=opportunities if k.endswith("_auto") else 0,
            )
        for k, counters in item["monitor"].items():
            if any(
                counters[m] != item["interim"][k][m] for m in ("alarms", "streak", "max_streak")
            ):
                raise ValueError("monitor mismatch")
        file = simulate.log(sim_dir, seed)
        if (sim_dir / "simulation.json").exists():
            with file.open() as stream:
                _, sim = tracker07._read(stream)
            item["matching_events"] = sum(
                all(a[k] == b[k] for k in tracker07.FIELDS)
                for a, b in zip(rows, sim[: len(rows)], strict=True)
            )
    return item


def refresh(data):
    status = dict(
        paced=[paced(s) for s in wall_seeds],
        previous=[
            paced(s, v) for v, s in ((4, 18), (4, 21), (5, 21), (5, 30), (6, 21), (6, 32), (6, 42))
        ],
        asof=time.time(),
    )
    write("status.json", status)
    source = ROOT / "template.html"
    if data and source.exists():
        encoded = json.dumps(dict(**data, **status), allow_nan=False).replace("<", "\\u003c")
        atomic(ROOT / "index.html", source.read_text().replace("___DATA___", encoded).encode())
    print([(s["seed"], s["minutes"], s["strict_horizons"]) for s in status["paced"]], flush=True)
    return status


def replicate(data):
    checked = {}
    for seed, name in ((21, "diagnostic"), (32, "diagnostic")):
        file = ROOT / f"previous/{name}.json"
        panel06.verify(file)
        old = reversal.cd.Receipt.read(file).body
        for arm in panel06.ARMS:

            def run(body, arm=arm, seed=seed):
                return next(r for r in body["runs"] if r["arm"] == arm and r["seed"] == seed)

            a, b = run(data), run(old)
            for ep, prior in zip(a["episodes"], b["episodes"], strict=True):
                for k in ("actions", "probe", "windows", "work", "events", "after", "alarm_steps"):
                    if ep.get(k) != prior.get(k):
                        raise ValueError(f"seed {seed} {arm} failed replication on {k}")
            checked[f"{seed}_{arm}"] = sum(len(e["actions"]) for e in a["episodes"])
    return checked


def table(name, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reversal_data():
    data, records = {}, []
    for file, seeds in (("diagnostic", (21, 32)), ("heldout", panel07.SEEDS)):
        p = ROOT / (file + ".json")
        panel07.verify(p, seeds)
        body = reversal.cd.Receipt.read(p).body
        if file == "diagnostic":
            data["replication"] = replicate(body)
            for seed in seeds:
                subset = [r for r in body["runs"] if r["seed"] == seed]
                summaries = {}
                for r in subset:
                    work = Counter()
                    for ep in r["episodes"]:
                        work.update(ep["work"])
                    summaries[r["arm"]] = dict(
                        reversal.summarize([r]), **{k: work[k] for k in panel07.GUARD_WORK}
                    )
                data[f"seed{seed}"] = paired(
                    dict(seeds=[seed], runs=subset, summary=summaries), records
                )
        else:
            data[file] = paired(body, records)
    table("seeds.csv", records)
    return data


def simulations(data):
    simulate.verify(sim_dir)
    body = reversal.cd.Receipt.read(sim_dir / "simulation.json").body
    for key in ("seed21", "seed32", "heldout"):
        data[key]["sim"] = body["measures"][key]
    data["by_seed"] = {}
    rows = []
    for seed in simulate.SEEDS:
        metrics = tracker07.status(simulate.log(sim_dir, seed))["metrics"]
        data["by_seed"][seed] = {n: seq[-1] for n, seq in metrics.items()}
        for name, seq in metrics.items():
            arm, view = name.split("_")
            rows.extend(dict(seed=seed, arm=arm, view=view, clock="simulated", **r) for r in seq)
    table("drift.csv", rows)
    data["ranks"] = {
        r["seed"]: r["rank"] for r in body["readings"] if r["key"] == "consolidated_recent"
    }
    rng = np.random.default_rng(707)
    seeds = panel07.SEEDS
    samples = rng.integers(0, len(seeds), (20000, len(seeds)))

    def effect(x, y):
        d = np.array(
            [
                data["by_seed"][s][x]["violation_rate"] - data["by_seed"][s][y]["violation_rate"]
                for s in seeds
            ]
        )
        return dict(
            delta=d.mean().item(),
            interval=np.percentile(d[samples].mean(axis=1), [2.5, 97.5]).tolist(),
            lower=int((d < 0).sum()),
            higher=int((d > 0).sum()),
            equal=int((d == 0).sum()),
        )

    data["effects"] = {
        key: effect("consolidated_auto", key)
        for key in ("consolidated_recent", "consolidated_anchored", "adaptive_auto")
    }


def delayed(data):
    import control

    root = ROOT / "control.json"
    inputs = (
        panel07.sources()
        + [("control.py", ROOT / "control.py")]
        + [(name + ".json", ROOT / (name + ".json")) for name in ("diagnostic", "heldout")]
    )
    ok, msg = reversal.cd.Receipt.verify(root, sources=inputs, check=control.check)
    if not ok or reversal.cd.Receipt.read(root).kind != control.KIND:
        raise ValueError(msg)
    body = reversal.cd.Receipt.read(root).body
    data["control"] = body["summary"]
    records = []
    for k in ("seed21", "seed32", "heldout"):
        seeds = data[k]["seeds"]
        earlier = [r for r in body["runs"] if r["seed"] in seeds]
        data[k]["passive"] = consolidated.summarize(earlier)
        name = "heldout" if k == "heldout" else "diagnostic"
        current = [
            r
            for r in reversal.cd.Receipt.read(ROOT / f"{name}.json").body["runs"]
            if r["arm"] == "consolidated" and r["seed"] in seeds
        ]
        for arm, rows in (("adaptive", earlier), ("consolidated", current)):
            for row in rows:
                for episode, ep in enumerate(row["episodes"], 1):
                    for probe in ep["delayed"]:
                        records.append(
                            dict(
                                seed=row["seed"],
                                arm=arm,
                                episode=episode,
                                **{
                                    key: probe[key]
                                    for key in (
                                        "start",
                                        "at",
                                        "lag",
                                        "cue",
                                        "retained",
                                        "intact",
                                        "survived",
                                        "current",
                                    )
                                },
                                protected=probe["protected"] if arm == "consolidated" else False,
                                answers="".join(map(str, probe["answers"])),
                                labels="".join(map(str, probe["labels"])),
                            )
                        )
    table("retention.csv", records)


if __name__ == "__main__":
    report = reversal_data()
    delayed(report)
    simulations(report)
    write("comparison.json", report)
    refresh(report)
