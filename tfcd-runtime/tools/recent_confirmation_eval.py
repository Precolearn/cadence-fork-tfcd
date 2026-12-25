"""Predeclared eight-settlement checks against two alternative readouts."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from context_lock_build import ROOT
from disjoint_eval import banks
from fault_eval import demand
from switch_direction_eval import CASES, sequences

from tfcd.artifacts import digest, fixture, write

PLAN = "1d2423c15a1b5adb2fc3ed13ed854489c1478d9ca284b0e6a44d411b11101058"
PARENT = "1c8f9b539c7c0dd88648c6f36eb13abeca3e307dbbe1e3d3f5762a774c0c4c28"
METHODS = (
    "CH",
    "close",
    "now",
    "past",
    "three",
    "simple",
    "absolute",
    "relative",
    "CA",
    "MH",
    "MA",
    "M3",
)
RANGES = (*CASES, "aligned", "away")


def enough(q, h):
    return (q >= 6) & (q - h >= 3)


def exhaust():
    passed = 0
    for pattern in product(range(4), repeat=8):
        q = sum(v >> 1 for v in pattern)
        h = sum(v & 1 for v in pattern)
        robust = q >= 5 and q > h
        for code in pattern:
            x = q + (1 if code < 2 else -1)
            y = h + (1 if code % 2 == 0 else -1)
            robust &= x > 4 and x > y
        demand(enough(q, h) == robust, "reported history")
        passed += int(robust)
    return [4**8, 9 * 4**8, passed]


def uses(out, shown):
    _, jump, old, matched, a, h, c, m = out[:, :8].T
    step = np.arange(len(shown))
    s = np.maximum.accumulate(np.where(jump, step, -1))
    near = (s >= 42) & (step - s < 20)

    def history(v, k=8):
        count = np.r_[0, np.cumsum(v == shown)]
        return count[step] - count[np.maximum(0, step - k)]

    q, u, b, z = [history(v) for v in (c, h, a, m)]
    valid = step >= 10
    current = enough(q, u) & valid
    masks = np.column_stack(
        [
            current & old,
            current & near,
            current,
            old,
            history(c, 3) > history(h, 3),
            (q > 4) & (q > u) & valid,
            (q >= 6) & valid,
            (q - u >= 3) & valid,
            enough(q, b) & old,
            enough(z, u) & matched,
            enough(z, b) & matched,
            history(m, 3) > history(h, 3),
        ]
    )
    return masks.astype(bool), q, u


def accounts(out, truth, used, mask):
    a, h, c, m = (out[mask, 4:8] == truth[mask, None]).T
    n = int(mask.sum())
    result = {"n": n, "A": int(a.sum()), "H": int(h.sum())}
    for k, selected in zip(METHODS, used[mask].T, strict=True):
        donor = m if k in ("MH", "MA", "M3") else c
        base = a if k in ("MA", "CA") else h
        y = np.where(selected, donor, base)
        lost = np.bincount(2 * donor[selected] + base[selected], minlength=4).tolist()
        result[k] = [int(y.sum()), int(selected.sum()), *lost]
        demand(lost[2] - lost[1] == int(y.sum()) - int(base.sum()), "signed change")
    return result


def evaluate(table):
    verdict = {}
    for name in METHODS:
        base = "A" if name in ("CA", "MA") else "H"
        verdict[name] = all(table[w][name][0] >= table[w][base] for w in CASES) and (
            table["aligned"][name][0] > table["aligned"][base]
        )
    verdict["specific"] = verdict["CH"] and all(
        table[w]["CH"][0] >= max(table[w]["MH"][0], table[w]["three"][0]) for w in CASES
    )
    return verdict


def batch(lib, models, sensors, side, reps, old=None):
    pool = [{k: [] for k in RANGES} for _ in range(2)]
    witnesses = [None, None]
    logs = [[], []]
    for rep, i, r, branches, _, filters, mark in sequences(lib, models, sensors, side, reps):
        if old is not None:
            demand(mark == old[str(r)]["traces"][len(logs[r])], "changed earlier trial")
        signature = hashlib.sha256(bytes.fromhex(mark))
        for world, (out, truth, shown) in branches.items():
            selected, q, u = uses(out, shown)
            signature.update(selected.astype("u1").tobytes())
            demand(
                np.array_equal(np.where(selected[:, 4], out[:, 6], out[:, 5]), out[:, 8]), "three votes"
            )
            records = pool[r]
            records[world].append((out, truth, selected, filters[:, 0]))
            if world == "return":
                records["aligned"].append((out, truth, selected, filters[:, 2 - r]))
                records["away"].append((out, truth, selected, filters[:, 1 + r]))
            if witnesses[r] is None:
                bad = selected[:, 0] & (out[:, 6] != truth) & (out[:, 5] == truth) & filters[:, 0]
                if bad.any():
                    t = int(np.flatnonzero(bad)[0])
                    witnesses[r] = [rep, i, world, t, int(q[t]), int(u[t]), int(truth[t]), int(out[t, 6])]
        logs[r].append(signature.hexdigest())
    result = {}
    for r in (0, 1):
        table = {}
        for key, rows in pool[r].items():
            table[key] = accounts(*(np.concatenate(col) for col in zip(*rows, strict=True)))
            demand(table[key]["n"] == (37200 if key in CASES else 1200), "phase size")
        result[str(r)] = dict(traces=logs[r], worlds=table, passed=evaluate(table), example=witnesses[r])
    return result


def run(har, path):
    parent = ROOT / "research/evidence/switch-direction.json"
    demand(
        digest(parent) == PARENT and digest(ROOT / "research/RECENT_CONFIRMATION_PROTOCOL.md") == PLAN,
        "lineage",
    )
    prior = json.loads(parent.read_bytes())
    demand(digest(har) == prior["har"], "input")
    tested = exhaust()
    path.mkdir(exist_ok=False)
    source = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"]
    sensors = banks(har)
    models = fixture()[0]
    rounds = {"known": {}, "fresh": {}}
    for arm in ("native", "dual64"):
        lib = compile_variant(path, arm)
        demand(
            {k: digest(path / arm / "src" / (k + ".rs")) for k in ("actor", "control")} == source[arm],
            "sources",
        )
        for side in (0, 1):
            key = arm + "/" + str(side)
            rounds["known"][key] = batch(lib, models, sensors, side, range(3, 6), prior["cells"][key])
            print("Rebuilt", key, flush=True)
            rounds["fresh"][key] = batch(lib, models, sensors, side, range(6, 9))
            print("Measured", key, flush=True)
    return dict(
        schema="tfcd.recent-confirmation.v1",
        protocol=PLAN,
        parent=PARENT,
        har=prior["har"],
        streams=3840,
        ticks=2611200,
        histories=tested,
        methods=list(METHODS),
        batches=rounds,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    write(args.path / "recent-confirmation.json", run(args.har, args.path))
