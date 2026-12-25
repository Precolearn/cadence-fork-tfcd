"""Verify delayed correction from raw inputs and match an independently advanced settled prefix."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from check_quorum import CUTS, MODES, VARIANTS, bits, decisions, honesty, uniforms
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PLAN = "46eb4b269a77c097d92e6d365336f5d2ec13d7aff2cc5b9a232714a381b3bce2"
CASES = ("none", "now", "ignore4", "single1", "single4", "pair1", "pair4", "common4")


def step(state, x, target, i):
    t = 1 + 1000000 * i
    bit = None if i == 0 else bool(state.last_action == target)
    choice = state.observe(x[i % 680], bit, release_ns=t, entered_ns=t, stamp_ns=t + 10)
    require(choice.tick == i and not choice.detached, "clock")
    require((state.update() is None) == (i == 0), "transition")
    return choice


def reference(args):
    folder, row, provisional, final, lag = args
    i = row["i"]
    models, raw, _ = fixture()
    model, x = models[i], raw[i]
    lib = folder / row["variant"] / "target/release/libtfcd_s1.so"
    issued = bits(row, "actions")
    committed = AuditSession(model, library=lib, guarded=True)
    differences = 0
    for t in range(681):
        # At t, results through t - lag - 1 have settled. This prefix only grows.
        cursor = t - lag
        if cursor >= 0:
            choice = step(committed, x, final[cursor - 1] if cursor else None, cursor)
        changed = cursor > 0 and provisional[cursor - 1] != final[cursor - 1]
        if not lag:
            branch = committed
        elif cursor >= 1:
            branch = AuditSession.restore(model, committed.checkpoint(), library=lib)
            if changed:
                differences += int(choice.action != issued[cursor])
        else:
            branch = AuditSession(model, library=lib, guarded=True)
        if lag:
            for j in range(cursor + 1 if cursor >= 1 else 0, t + 1):
                label = (final if j <= cursor else provisional)[j - 1] if j else None
                choice = step(branch, x, label, j)
                if changed and j < t:
                    differences += int(choice.action != issued[j])
        if t < 680:
            require(choice.action == issued[t], f"reference mismatch at {t}")
    require(differences == row["different"], "replay disagreements")
    hold = raw[(i + 10) % 20]
    before = branch.checkpoint()
    votes = [branch.recall(v, choice.context) for v in hold]
    require(votes == bits(row, "hold").tolist() and before == branch.checkpoint(), "holdout")
    require(row["checkpoint"] == (len(before) if lag else 0), "checkpoint size")
    return True


def check_row(row, plan, u, truth, hold, cell):
    case = row["case"]
    delay = int(case[-1]) if case[-1].isdigit() else 0
    if case.startswith(("pair", "common")):
        plan = plan.union(i + 1 for i in plan if i < 679)
    if case == "common4":
        u = np.broadcast_to(u[:, 0:1], (680, 5))
    good = (bits(row, "actions") == truth).astype(int)
    q = bits(row, "queries")
    z = honesty(good, q, row["mode"], 0)
    kind = {0: "none" if case == "none" else "five", 1: "lag1", 4: "lag4"}[delay]
    expected, witness, _, cost = decisions(kind, good, z, plan, u)
    require(
        np.array_equal(z, bits(row, "reports"))
        and np.array_equal(q, expected)
        and np.array_equal(witness, bits(row, "judgments"))
        and cost == row["votes"],
        "budget, schedule or judge",
    )
    received = q.copy()
    received[680 - delay :] = 0
    changes = received.astype(bool) & (z != witness) & (case != "ignore4")
    lag = 0 if case == "ignore4" else delay
    peak = int(max(np.convolve(q, np.ones(lag + 1, dtype=int), "valid"))) if lag else 0
    expected_steps = int(changes.sum()) * lag
    require(
        row["peak"] == peak
        and row["replayed"] == expected_steps
        and 0 <= row["different"] <= expected_steps,
        "bounded tail",
    )
    c = cell["schedules"][row["rep"]]
    c.update(
        queries=int(q.sum()),
        votes=cost,
        arrived=int(received.sum()),
        lies=int((good != z).sum()),
        hold=int((bits(row, "hold") == hold).sum()),
        correct=int(good[60:].sum()),
        replayed=expected_steps,
        different=row["different"],
        corrected=int((changes & (z != good)).sum()),
        introduced=int((changes & (z == good)).sum()),
    )
    cell["peak"] = max(peak, cell["peak"])
    sizes = cell.setdefault("sizes", set())
    sizes.add(row["checkpoint"])
    for j, t in enumerate(CUTS[:-1]):
        valid = np.flatnonzero(np.convolve(good[t : CUTS[j + 1]], np.ones(20, dtype=int), "valid") >= 19)
        amount = 0 if not len(valid) else int(valid[0]) + 20
        c.update(missed=amount == 0, recovered=0 < amount <= 42)
        cell["per_switch"][j] += int(0 < amount <= 42)
        cell["slowest"] = max(cell["slowest"], amount)
    provisional = bits(row, "actions") ^ (1 - z)
    return provisional, provisional ^ changes, lag


def check(folder, workers):
    result = json.loads((folder / "late-audit.json").read_bytes())
    path = folder / "events.jsonl"
    require(
        result["trace"] == sha(path)
        and result["protocol"] == sha(ROOT / "research/LATE_AUDIT_PROTOCOL.md") == PLAN,
        "hash",
    )
    _, raw, y = fixture()
    fixed = (raw[:, :, 1] > raw[:, :, 0]).astype(int)
    truth = fixed.copy()
    truth[:, 160:300] ^= 1
    truth[:, 420:560] ^= 1
    require(np.array_equal(y, truth), "founder truth")
    cells = {}
    replays = []
    with path.open() as f:
        for r in range(21):
            for i in range(20):
                plan, u = uniforms(25122511, r, i)
                for version in VARIANTS:
                    for case in CASES:
                        for mode in ("honest",) if case == "none" else MODES:
                            row = json.loads(next(f))
                            require(
                                (row["rep"], row["i"], row["case"], row["mode"], row["variant"])
                                == (r, i, case, mode, version),
                                "missing stream",
                            )
                            key = f"{version}/{mode}/{case}"
                            if key not in cells:
                                cells[key] = dict(
                                    peak=0,
                                    slowest=0,
                                    per_switch=[0] * 4,
                                    schedules=[Counter() for _ in range(21)],
                                )
                            audit = check_row(row, plan, u, truth[i], fixed[(i + 10) % 20], cells[key])
                            if r == 0:
                                replays.append((folder, row, *audit))
        require(not f.read() and result["streams"] == 18480, "ledger length")
    passed = dict.fromkeys(VARIANTS, True)
    for k, c in cells.items():
        version, _, case = k.split("/")
        sizes = c.pop("sizes")
        require(len(sizes) == 1, "checkpoint shape varies")
        c["bytes"] = sizes.pop()
        totals = Counter()
        for d in c["schedules"]:
            totals.update(d)
        base = cells[version + "/honest/none"]["schedules"]
        c["totals"] = totals
        c["first"] = c["schedules"][0]["recovered"]
        c["repeat"] = sum(c["per_switch"]) - c["first"]
        c["worst_drop"] = max(base[i]["hold"] - v["hold"] for i, v in enumerate(c["schedules"]))
        c["pass"] = totals["recovered"] == 1680 and c["worst_drop"] / 13600 <= 0.03
        if case == "pair4":
            passed[version] &= c["pass"]
        require(c == result["cells"][k], f"counts {k}")
    require(result["cells"] == cells and result["passed"] == passed, "decision")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        require(sum(pool.map(reference, replays)) == 880, "reference count")
    print("18,480 traces checked. Settled-prefix verification for 880 streams", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    check(args.folder, args.workers)
