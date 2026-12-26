"""Compare receipt failures under fixed storage and join the immediate-order controls."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from bank_delay_eval import NAMES, PARENT, PLAN, PROGRAM, ROOT, ROW, STUDY
from fault_eval import demand, save
from impulse_limit_scores import PAIR, STATS, combine, grade, pair

from tfcd.artifacts import digest, fixture

IMMEDIATE = "3e4b06310e0454cf39cd76829bbbccc82acbcbb8fd69427e1510edf2a5f0734d"


def delayed(folder, prior):
    tape = json.loads((folder / "bank.json").read_bytes())
    data = folder / "bank.gz"
    _, x, y = fixture()
    target = np.roll(np.argmax(x[:, :, :2], axis=2), -10, axis=0)
    mark = hashlib.sha256()
    counts = {}
    panels = {}
    matched = {}
    origin = {}
    with gzip.open(data, "rb") as stream:
        for key in NAMES:
            for phase in range(4):
                name = f"{key}/{phase}"
                counts[name] = tape["counts"][name]
                sizes = counts[name]
                demand(len(sizes) == 20 and all(218 <= n <= 680 for n in sizes), "sizes")
                batch = []
                comparisons = []
                for i, n in enumerate(sizes):
                    blob = stream.read((n + 1) * ROW)
                    demand(len(blob) == (n + 1) * ROW, "truncated")
                    mark.update(blob)
                    row, trace = grade(blob, i, phase, y[i], target[i])
                    batch.append(row)
                    if key == "A3x64":
                        origin[phase, i] = trace
                    else:
                        comparisons.append(pair(origin[phase, i], trace))
                panels[name] = combine(batch)
                if key == "A3x64":
                    demand(panels[name] == prior["delayed"][f"dual64/{phase}"], "published delayed")
                else:
                    matched[name] = np.sum(comparisons, axis=0).tolist()
                    if key == "L3x64":
                        demand(
                            panels[name] == prior["delayed"][f"fastmid/{phase}"], "low margin baseline"
                        )
                print(name, panels[name]["sustained"], panels[name]["failed"], flush=True)
        demand(not stream.read(1), "trailing bytes")
    demand(
        tape
        == dict(
            schema="tfcd.bank-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            trace=mark.hexdigest(),
            archive=digest(data),
            counts=counts,
        ),
        "tape",
    )
    return panels, matched, tape


def gates(record, panels):
    answer = {}
    for key in NAMES:
        counts = [record["decision"]["counts"][w][key] for w in ("fixed", "reversing")]
        acceptable = counts == [[8, 64], [8, 64]]
        phases = [panels[f"{key}/{p}"]["passed"] for p in range(4)]
        answer[key] = dict(
            counts=counts, immediate=acceptable, delayed=phases, joint=acceptable and all(phases)
        )
    return dict(arms=answer, primary=answer["A2x96"]["joint"])


def score(folder):
    path = ROOT / "research/evidence/impulse-limit.json"
    current = ROOT / "research/evidence/bank-count.json"
    demand(digest(path) == PARENT and digest(STUDY) == PLAN and digest(current) == IMMEDIATE, "protocol")
    prior = json.loads(path.read_bytes())
    lagged, matched, tape = delayed(folder, prior)
    full = json.loads(current.read_bytes())
    return dict(
        schema="tfcd.bank-delay.v1",
        protocol=PLAN,
        parent=PARENT,
        immediate=IMMEDIATE,
        tape=tape,
        fields=list(STATS),
        pairs=[*PAIR, "clean_net"],
        order=list(NAMES),
        delayed=lagged,
        matched=matched,
        gates=gates(full, lagged),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    save(opt.output, score(opt.folder))
