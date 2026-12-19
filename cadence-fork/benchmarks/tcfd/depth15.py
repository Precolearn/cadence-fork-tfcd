"""Paired depth controls. Freeze the first answers before any grading."""

import argparse
import json
import time
from pathlib import Path

import chess
import numpy as np

from . import depth14, ladder14, meter15, strategy14, strategy15
from .depth14 import SETS, digest, read, write

ARMS = ("v14", "matched", "v15", "disabled")


def freeze(root):
    stamps = depth14.freeze()
    for file in ("strategy15.py", "meter15.py", "learn15.py"):
        stamps[file] = digest(strategy14.HERE / file)
    stamps["path.npz"] = digest(root / "arena/model/path.npz")
    return stamps


def predict(folder):
    inputs = folder / "positions.json"
    model = folder.parent / "arena/model"
    players = dict(
        v14=strategy14.Player(),
        matched=strategy14.Player(budget=strategy15.BUDGET),
        v15=strategy15.Player(model),
        disabled=strategy15.Player(model, learn=False),
    )
    rows = {k: [] for k in players}
    for item in read(inputs):
        b = chess.Board(item["fen"])
        for name, p in players.items():
            start = meter15.sample()
            t = time.process_time()
            m = p.choose(b)
            cpu = time.process_time() - t
            stop = meter15.sample()
            if m not in b.legal_moves or b.fen() != item["fen"] or p.last["leaves"] > p.budget:
                raise ValueError("invalid move, mutated input or budget violation")
            rows[name].append(
                dict(
                    **item,
                    uci=m.uci(),
                    cpu_s=cpu,
                    search=p.last,
                    leaves=p.last["leaves"],
                    nodes=p.last["nodes"],
                    depth=p.last["depth"],
                    meter=dict(start=start, stop=stop),
                    energy=meter15.interval(start, stop),
                )
            )
    return dict(inputs=digest(inputs), frozen=freeze(folder.parent), answers=rows)


def grade(folder):
    data = read(folder / "predictions.json")
    truth = read(folder / "truth.json")
    if (
        data["frozen"] != freeze(folder.parent)
        or data["inputs"] != digest(folder / "positions.json")
        or read(folder / "positions.json") != [dict(id=t["id"], fen=t["fen"]) for t in truth]
    ):
        raise ValueError("changed inputs, model or answer positions")
    answers = data["answers"]
    if set(answers) != set(ARMS):
        raise ValueError("missing control arm")
    lines = (folder / "agent.txt").read_text().splitlines()
    answers["agent"] = [
        dict(id=int(i), uci=uci) for i, uci in (line.split() for line in lines if line.strip())
    ]
    scores = {}
    for name, rows in answers.items():
        stats = ladder14.grade(truth, rows)
        if name != "agent":
            cost = {k: sum(r[k] for r in rows) for k in ("leaves", "nodes", "cpu_s")}
            for key in ("cpu_joules", "dram_joules", "gpu_joules"):
                vals = [meter15.interval(**r["meter"])[key] for r in rows]
                cost[key] = None if None in vals else sum(vals)
            stats["cost"] = cost
        scores[name] = stats
    return scores


def paired(series, depths, reference="v14"):
    rng = np.random.default_rng(1521)
    observed = []
    resampled = []
    for block in series:
        pairs = list(zip(block["v15"]["cases"], block[reference]["cases"], strict=True))
        for d in depths:
            diffs = []
            for a, b in pairs:
                if (a["fen"], a["id"], a["depth"]) != (b["fen"], b["id"], b["depth"]):
                    raise ValueError("unpaired decisions")
                if a["depth"] == d:
                    diffs.append(int(a["correct"]) - int(b["correct"]))
            if len(diffs) != 20:
                raise ValueError("unbalanced test")
            observed.extend(diffs)
            resampled.append(rng.choice(diffs, size=(20000, 20)).mean(axis=1))
    dist = np.mean(resampled, axis=0)
    lower = float(np.quantile(dist, 0.05))
    return dict(
        delta=float(np.mean(observed)),
        lower95=lower,
        noninferior=lower > -0.05,
        gains=observed.count(1),
        losses=observed.count(-1),
        n=len(observed),
        ci95=np.quantile(dist, [0.025, 0.975]).tolist(),
    )


def report(root):
    scores = {name: grade(root / name) for name in SETS}
    series = list(scores.values())
    gate = depth14.assess([dict(v14=s["v15"], agent=s["agent"]) for s in series])
    gate["paired"] = {
        k: dict(all=paired(series, ladder14.DEPTHS, k), deepest=paired(series, [7], k))
        for k in ("v14", "matched", "disabled", "agent")
    }
    ablation = {name: s.pop("disabled") for name, s in scores.items()}
    return dict(gate=gate, scores=scores, disabled=ablation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("predict", "score", "verify"):
        mode.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    seen = set()
    for name in SETS:
        folder = args.dir / name
        for row in read(folder / "positions.json"):
            orbit = ladder14.canonical(*ladder14.triple_for(chess.Board(row["fen"])))
            if orbit in seen:
                raise ValueError("duplicate position")
            seen.add(orbit)
        if args.predict:
            write(folder / "predictions.json", predict(folder))
        if args.verify:
            prev = read(folder / "predictions.json")["answers"]
            current = predict(folder)["answers"]
            for arm in ARMS:
                for x, y in zip(prev[arm], current[arm], strict=True):
                    if any(
                        x[k] != y[k]
                        for k in ("uci", "id", "fen", "search", "leaves", "nodes", "depth")
                    ):
                        raise ValueError("prediction mismatch")
    if not args.predict:
        result = report(args.dir)
        path = args.dir / "depth.json"
        if args.verify:
            if json.loads(json.dumps(result)) != read(path):
                raise ValueError("scores mismatch")
        else:
            write(path, result)
        print(result["gate"])


if __name__ == "__main__":
    main()
