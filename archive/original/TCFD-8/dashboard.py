"""Compose a self-contained 08 report from verified panels and independent wall logs."""

import argparse
import csv
import io
import json
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ["pure", "tools", "hybrid"]
PANELS = ["panel", "recheck/panel"]


def atom(name, text):
    stage = ROOT / f"{name}.{os.getpid()}.tmp"
    stage.write_text(text, encoding="utf-8")
    os.replace(stage, ROOT / name)


def read(path):
    return json.loads((ROOT / path).read_text())


def extract():
    trials = []
    lines = []
    for phase, path in enumerate(PANELS, 1):
        source = read(f"{path}/summary.json")["body"]
        data = {}
        sets = {}
        for mode in MODES:
            row = source["summary"][mode]
            counts = Counter()
            sets[mode] = []
            for d, turns in enumerate(row["traces"], 1):
                for i, turn in enumerate(turns, 1):
                    reply = turn["response"]
                    steps = reply["trace"]
                    counts.update(s["tool"] for s in steps)
                    counts["reads"] += sum(s.get("reads", 0) for s in steps)
                    counts["opportunities"] += sum(s.get("origin") == "tool" for s in steps)
                    entry = dict(
                        phase=phase,
                        mode=mode,
                        dialogue=d,
                        turn=i,
                        prompt=turn["prompt"],
                        kind=turn["kind"],
                        status=reply["status"],
                        reply=reply["reply"],
                        passed=turn["passed"],
                        reasons=" ".join(turn["reasons"]),
                        unmatched=turn["unsupported"],
                        numbers=turn["numbers"],
                    )
                    lines.append(entry)
                    sets[mode].append(entry)
            data[mode] = dict(score=row["summary"], stats=row["stats"], counts=counts)
        comparisons = []
        for a, b, c in zip(*sets.values(), strict=True):
            assert a["prompt"] == b["prompt"] == c["prompt"]
            comparisons.append([a, b, c])
        trials.append(dict(arms=data, rows=comparisons))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(lines[0]))
    writer.writeheader()
    writer.writerows(lines)
    atom("turns.csv", "\ufeff" + buf.getvalue())
    return trials


def refresh(trials):
    data = {
        "panels": trials,
        "wall": read("tracking/status.json"),
        "mission": read("mission/status.json"),
        "sim": read("tracking/simulation.json"),
    }
    text = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    atom("index.html", (ROOT / "template.html").read_text().replace("___DATA___", text))
    print(data["mission"]["minutes"], [z["minutes"] for z in data["wall"]["paced"]], flush=True)
    return data["mission"].get("state") != "running" and data["wall"].get("complete")


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--watch", action="store_true")
    args = arg.parse_args()
    paths = [ROOT / s for s in ("tracking/status.json", "mission/status.json", "template.html")]
    trials = extract()
    last = None
    while True:
        checks = [p.stat().st_mtime for p in paths]
        if checks != last:
            if refresh(trials):
                break
            last = checks
        if not args.watch or time.time() - max(checks) > 240:
            break
        time.sleep(10)
