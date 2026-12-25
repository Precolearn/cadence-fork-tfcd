"""Replay eligibility, delayed sampling and all outcome counts outside the confirmed-only learner."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_late_audit import step
from check_quorum import CUTS, MODES, VARIANTS, bits, honesty, uniforms
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

PLAN = "ff478579b055471b9b6b9613c1d3b01bfb8c5f8e88f46a8dd6d3b1ff2ba3af0f"
SETTINGS = {"full": 0, "lag4": 4, "lag1": 1, "lag8": 8, "perfect": 4, "common": 4, "noisy": 4}


def schedule(row, truth, plan, u, *, burst=16):
    case = row["case"]
    d = SETTINGS[case]
    good = (bits(row, "actions") == truth).astype(int)
    errors = u < {"full": 0.0, "perfect": 0.0, "noisy": 0.05}.get(case, 0.01)
    if case == "common":
        errors = np.tile(errors[:, 0, None], (1, 5))
    wrong = errors.sum(axis=1) > 2
    cost = 3 + ((errors[:, :3].sum(axis=1) % 3) != 0).astype(int) + (errors[:, :4].sum(axis=1) == 2)
    witness = good ^ wrong
    query = np.zeros(len(good), int)
    if case == "full":
        query[:] = 1
    else:
        query[list(plan)] = 1
        for j in np.flatnonzero(witness == 0):
            if query[j]:
                query[j + d + 1 : j + d + 1 + burst] = 1
    require(
        np.array_equal(query, bits(row, "queries"))
        and np.array_equal(query * witness, bits(row, "judgments")),
        "flag or vote",
    )
    t = np.arange(680)
    arrived = np.where(query == 1, t, -1)
    last = np.maximum.accumulate(np.r_[np.full(d + 1, -1), arrived])[:680]
    age = int((t - last).max())
    accepted = int(query[: 680 - d].sum())
    require(
        (int(query @ cost), age, accepted) == (row["votes"], row["oldest"], row["accepted"]),
        "time or budget",
    )
    return good, query, witness, wrong, age, accepted


def direct(model, lib, x, hold, row, q, verdict):
    actions = bits(row, "actions")
    state = AuditSession(model, library=lib, guarded=True)
    if row["case"] == "full":
        target = actions ^ (1 - verdict)
        for t, a in enumerate(actions):
            choice = step(state, x, target[t - 1] if t else None, t)
            require(choice.action == a, "full reference")
        ctx = step(state, x, target[-1], 680).context
        sealed = state
    else:
        history = []
        previous = None

        def disposable():
            if state.next_tick >= 2:
                return AuditSession.restore(model, state.checkpoint(), library=lib)
            branch = AuditSession(model, library=lib, guarded=True)
            if history:
                step(branch, x[history], None, 0)
            return branch

        for t, a in enumerate(actions):
            # Before this decision, only sources j with j + 4 < t are settled.
            branch = disposable()
            now = step_on_point(branch, x[t], previous)
            require(now.action == a, f"uncommitted event changed answer at {t}")
            j = t - 4
            if j >= 0 and q[j]:
                step_on_point(state, x[j], previous)
                previous = int(actions[j] ^ (1 - verdict[j]))
                history.append(j)
        require(len(history) == row["accepted"], "accepted count")
        sealed = disposable()
        ctx = step_on_point(sealed, hold[0], previous).context
    saved = sealed.checkpoint()
    votes = [sealed.recall(v, ctx) for v in hold]
    require(bits(row, "hold").tolist() == votes and saved == sealed.checkpoint(), "readout mismatch")


def step_on_point(state, point, target):
    i = state.next_tick
    t = 1000000 * i + 1
    reward = None if i == 0 else bool(target == state.last_action)
    choice = state.observe(point, reward, release_ns=t, entered_ns=t, stamp_ns=t + 10)
    require(not choice.detached and (state.update() is None) == (i == 0), "committed clock")
    return choice


def verify(folder):
    path = folder / "events.jsonl"
    summary = json.loads((folder / "confirmed.json").read_bytes())
    require(
        sha(ROOT / "research/CONFIRMED_PROTOCOL.md") == PLAN == summary["protocol"]
        and summary["trace"] == sha(path),
        "hash",
    )
    models, raw, _ = fixture()
    fixed = (raw[:, :, 1] > raw[:, :, 0]).astype(int)
    truth = fixed.copy()
    truth[:, 160:300] ^= 1
    truth[:, 420:560] ^= 1
    cells = {}
    with path.open() as f:
        for rep in range(21):
            for i in range(20):
                plan, u = uniforms(25122512, rep, i)
                for v in VARIANTS:
                    for case in SETTINGS:
                        if rep and case == "full":
                            continue
                        row = json.loads(next(f))
                        require(
                            (rep, i, v, case) == (row["rep"], row["i"], row["variant"], row["case"]),
                            "order",
                        )
                        expected = schedule(row, truth[i], plan, u)
                        good, q, j, wrong, age, accepted = expected
                        if not rep and case in ("full", "lag4"):
                            lib = folder / v / "target/release/libtfcd_s1.so"
                            direct(models[i], lib, raw[i], raw[(i + 10) % 20], row, q, j)
                        key = v + "/" + case
                        if key not in cells:
                            cells[key] = dict(schedules=[], per_switch=[0] * 4, oldest=0, slowest=0)
                        cell = cells[key]
                        if i == 0:
                            cell["schedules"].append(Counter())
                        s = cell["schedules"][-1]
                        cell["oldest"] = max(cell["oldest"], age)
                        s.update(
                            correct=int(good[60:].sum()),
                            hold=int((bits(row, "hold") == fixed[(i + 10) % 20]).sum()),
                            queries=int(q.sum()),
                            wrong=int(wrong @ q),
                            accepted=accepted,
                            votes=row["votes"],
                        )
                        for mode in MODES:
                            r = honesty(good, q, mode, 0)
                            require(np.array_equal(r, bits(row, mode)), "different outcome")
                            s[mode] += int((r - good).sum())
                            s[mode + "_visible"] += int((r - good) @ q)
                        for k, end in enumerate(CUTS[1:]):
                            windows = np.convolve(good[CUTS[k] : end], np.ones(20, dtype=int), "valid")
                            valid = np.flatnonzero(windows > 18)
                            lag = int(valid[0]) + 20 if len(valid) else 0
                            cell["slowest"] = max(cell["slowest"], lag)
                            cell["per_switch"][k] += int(0 < lag <= 42)
                            s["recovered"] += int(0 < lag <= 42)
                            s["missed"] += int(lag == 0)
        require(not f.read() and summary["streams"] == 5080, "ledger length")
    for key, c in cells.items():
        baseline = cells[key.split("/")[0] + "/full"]["schedules"][0]
        merged = Counter()
        for d in c["schedules"]:
            merged.update(d)
        c["totals"] = merged
        c["first"] = c["schedules"][0]["recovered"]
        c["repeat"] = merged["recovered"] - c["first"]
        c["worst_drop"] = baseline["hold"] - min(d["hold"] for d in c["schedules"])
        c["pass"] = merged["recovered"] == len(c["schedules"]) * 80 and c["worst_drop"] / 13600 <= 0.03
        require(c == summary["cells"][key], f"cell {key}")
    passed = {v: cells[v + "/lag4"]["pass"] for v in VARIANTS}
    require(cells == summary["cells"] and passed == summary["passed"], "overall")
    print("5,080 confirmed-only streams and 80 direct controls verified", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    verify(cli.parse_args().folder)
