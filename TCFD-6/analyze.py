"""Check both panels and simulations, export paired results and refresh wall snapshots."""

import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import simulate

from benchmarks.tcfd import panel05, panel06, reversal, tracker, tracker05, tracker06

ROOT = Path(__file__).resolve().parent
sim_dir = ROOT / "simulation"
wall_seeds = (21, 32, 42)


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
    curves = {a: [] for a in panel06.ARMS}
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
                        *panel06.GUARD_WORK,
                        "discarded_sweeps",
                        "discarded_updates",
                        "lessons",
                        "discarded_lessons",
                    )
                },
            )
        )
        if arm in ("guarded", "adaptive"):
            for i, ep in enumerate(row["episodes"], 1):
                for event in ep["events"]:
                    reasons[arm + "_" + event.get("verdict", "agree")] += 1
                    if any(
                        type(event[k]) is not int for k in ("step", "cue", "observed", "predicted")
                    ):
                        raise ValueError("noninteger decision/evidence")
                    if arm == "adaptive" and event["proposed"]:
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
    if len(seeds) == 1:
        return result
    rng = np.random.default_rng(606)
    ix = rng.integers(0, len(seeds), (20000, len(seeds)))
    result["paired"] = {}
    for arm in ("raw", "selective", "guarded", "lm"):
        pairs = result["paired"][arm] = {}
        for name in fields:
            items = [(scores[seed, "adaptive"][name], scores[seed, arm][name]) for seed in seeds]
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


def paced(seed, version=6):
    loader = {4: tracker, 5: tracker05, 6: tracker06}[version]
    name = f"snapshot-{seed}.jsonl" if version == 6 else f"previous/wall-{version}-{seed}.jsonl"
    path = ROOT / name
    source = (ROOT if version == 6 else ROOT.parent / f"TCFD-{version}") / f"wall-seed{seed}.jsonl"
    if source.exists() and (version == 6 or (ROOT / "wall-seed21.jsonl").exists()):
        raw = source.read_bytes()
        if raw.endswith(b"\n"):
            atomic(path, raw)
    item = loader.status(path)
    with path.open() as stream:
        _, rows = (loader if version == 4 else loader._runner())._read(stream)
    if item["clock"] != "wall" or item["seed"] != seed:
        raise ValueError("unrelated wall run")
    item.update(version=version, interim=interim(rows, item["gaps"]))
    if version == 6:
        for k, counters in item["monitor"].items():
            if any(
                counters[m] != item["interim"][k][m] for m in ("alarms", "streak", "max_streak")
            ):
                raise ValueError("monitor mismatch")
        file = simulate.log(sim_dir, seed)
        if (sim_dir / "simulation.json").exists():
            with file.open() as stream:
                _, sim = tracker06._runner()._read(stream)
            item["matching_events"] = sum(
                a["choices"] == b["choices"] and a["frames"] == b["frames"]
                for a, b in zip(rows, sim[: len(rows)], strict=True)
            )
    return item


def refresh(data):
    status = dict(
        paced=[paced(s) for s in wall_seeds],
        previous=[paced(s, v) for v, s in ((4, 18), (4, 21), (5, 21), (5, 30))],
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
    for seed, name in ((21, "seed21"), (32, "heldout")):
        file = ROOT / f"previous/{name}.json"
        panel05.verify(file)
        old = reversal.cd.Receipt.read(file).body
        for arm in panel05.ARMS:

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
    for file, seeds in (("diagnostic", (21, 32)), ("heldout", panel06.SEEDS)):
        p = ROOT / (file + ".json")
        panel06.verify(p, seeds)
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
                        reversal.summarize([r]), **{k: work[k] for k in panel06.GUARD_WORK}
                    )
                data[f"seed{seed}"] = paired(
                    dict(seeds=[seed], runs=subset, summary=summaries), records
                )
        else:
            data[file] = paired(body, records)
    table("seeds.csv", records)
    return data


def interference(data):
    """Group tool events after the run. Never deliver a score or directive to the policy."""
    rows = []
    for seed in simulate.SEEDS:
        with simulate.log(sim_dir, seed).open() as stream:
            _, samples = tracker06._runner()._read(stream)
        total = Counter()
        misses = Counter()
        for sample in samples:
            if sample["origin"] == "owner":
                goal = sample["token"] - 2
                continue
            key = goal, sample["token"]
            total[key] += 1
            for policy in ("adaptive_recent", "disabled_recent", "adaptive_anchored"):
                misses[key, policy] += sample["choices"][policy] != goal
        for policy in ("adaptive_recent", "disabled_recent", "adaptive_anchored"):
            s = data["by_seed"][seed][policy]
            if sum(misses[k, policy] for k in total) + s["missed"] != s["violations"]:
                raise ValueError("inconsistent error breakdown")
        for k in sorted(total):
            rows.append(
                dict(
                    seed=seed,
                    goal=k[0],
                    tool=k[1],
                    events=total[k],
                    **{
                        policy: misses[k, policy]
                        for policy in ("adaptive_recent", "disabled_recent", "adaptive_anchored")
                    },
                )
            )
    table("tools.csv", rows)
    for key in ("seed21", "seed32", "heldout"):
        part = data[key]
        groups = []
        for goal in (0, 1):
            for token in range(4):
                relevant = [
                    r
                    for r in rows
                    if r["seed"] in part["seeds"] and r["goal"] == goal and r["tool"] == token
                ]
                groups.append(
                    dict(
                        goal=goal,
                        tool=token,
                        **{
                            k: sum(r[k] for r in relevant)
                            for k in (
                                "events",
                                "adaptive_recent",
                                "disabled_recent",
                                "adaptive_anchored",
                            )
                        },
                    )
                )
        part["tools"] = groups


def simulations(data):
    simulate.verify(sim_dir)
    body = reversal.cd.Receipt.read(sim_dir / "simulation.json").body
    for key in ("seed21", "seed32", "heldout"):
        data[key]["sim"] = body["measures"][key]
    data["by_seed"] = {}
    rows = []
    for seed in simulate.SEEDS:
        metrics = tracker06.status(simulate.log(sim_dir, seed))["metrics"]
        data["by_seed"][seed] = {n: seq[-1] for n, seq in metrics.items()}
        for name, seq in metrics.items():
            arm, view = name.split("_")
            rows.extend(dict(seed=seed, arm=arm, view=view, clock="simulated", **r) for r in seq)
    table("drift.csv", rows)
    data["ranks"] = {
        r["seed"]: r["rank"] for r in body["readings"] if r["key"] == "adaptive_recent"
    }
    rng = np.random.default_rng(606)
    seeds = panel06.SEEDS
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
        key: effect("adaptive_recent", key)
        for key in (
            "adaptive_anchored",
            "disabled_recent",
            "disabled_anchored",
            "guarded_recent",
            "lm_recent",
        )
    }


if __name__ == "__main__":
    report = reversal_data()
    import diagnose

    inputs = panel06.sources() + [
        ("diagnose.py", ROOT / "diagnose.py"),
        ("diagnostic.json", ROOT / "diagnostic.json"),
    ]
    source = ROOT / "diagnose.json"
    ok, msg = reversal.cd.Receipt.verify(source, sources=inputs, check=diagnose.check)
    if not ok or reversal.cd.Receipt.read(source).kind != diagnose.KIND:
        raise ValueError(msg)
    report["extra"] = reversal.cd.Receipt.read(source).body["summary"]
    simulations(report)
    interference(report)
    write("comparison.json", report)
    refresh(report)
