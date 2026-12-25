"""Post-study diagnostic. Frozen queries, never feed an oracle answer back to the model."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learning_eval import advance

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession

PLAN = Path(__file__).resolve().parents[1] / "research/APPLICABILITY_DIAGNOSTIC.md"
PIN = "b5999df7fdf7fbf1b5880ca2fa9ed5c1c039d9349f9d37f1c63bf5c48aa8e75a"


def replay(row, model):
    session = AuditSession(model, guarded=True)
    opened = set()
    reward = None
    last = fixed = 0
    counts = {"switch": Counter(), "stay": Counter()}
    for i, (event, label) in enumerate(zip(row["events"], row["truth"], strict=True)):
        x = np.asarray(event["reading"])
        choice = advance(session, x, reward, i, 0)
        demand(
            choice.action == event["issued"] and choice.context == event["context_before"], "trace drift"
        )
        current = choice.context
        opened.add(current)
        if i < row["warm"]:
            fixed = current
        else:
            demand(not choice.local, "expected fresh snapshot")
            before = session.checkpoint()
            votes = {c: session.recall(x, c) for c in sorted(opened)}
            demand(session.checkpoint() == before and votes[current] == choice.action, "invalid query")
            wrong = choice.action != label
            other = label in votes.values()
            local = event["local"] == label
            counts["switch" if last != current else "stay"].update(
                steps=1,
                issued=int(not wrong),
                previous=int(votes[last] == label),
                fixed=int(votes[fixed] == label),
                local=int(local),
                other_possible=int(wrong and other),
                all_wrong=int(not other),
                local_only=int(not other and local),
                issued_only=int(not wrong and not local),
            )
        reward = event["outcome"] == "success"
        last = current
    return counts


def diagnose(directory):
    demand(digest(PLAN) == PIN, "changed diagnostic")
    doc = json.loads((directory / "comparison.json").read_bytes())
    path = directory / "events.jsonl"
    demand(digest(path) == doc["trace"], "wrong trace")
    models, _, _ = fixture()
    result = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            group, world = row["group"], row["world"]
            if group not in ("real", "margin"):
                continue
            cell = result.setdefault(group, {}).setdefault(
                world, {"switch": Counter(), "stay": Counter()}
            )
            for key, block in replay(row, models[row["index"]]).items():
                cell[key].update(block)
    for group in ("real", "margin"):
        for world in ("fixed", "reversing"):
            totals = sum(result[group][world].values(), Counter())
            ref = doc["groups"][group][world]["methods"]
            demand(
                totals["steps"]
                == totals["issued"] + totals["other_possible"] + totals["all_wrong"]
                == 12400
                and totals["issued"] == ref["native_on"]["correct"]
                and totals["local"] == ref["local"]["correct"],
                "unaccounted errors",
            )
    return dict(protocol=PIN, trace=doc["trace"], groups=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    save(args.directory / "context.json", diagnose(args.directory))
