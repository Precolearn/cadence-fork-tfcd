"""Independent replay of witness budgets, alarms, timing, votes and recovery from founder inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

PLAN = "346ad3b805196f3050cf0c11d29dcc12acb73c9552bf3571e2d6e1b09b61c658"
VARIANTS = ("native", "dual64")
MODES = ("honest", "blind", "aware")
CASES = ("none", "perfect", "echo", "one", "three", "five", "noisy", "common", "lag1", "lag4")
CUTS = (160, 300, 420, 560, 680)


def bits(row, name):
    value = row[name]
    require(len(value) == 170, "length")
    return np.array([int(c) for c in format(int(value, 16), "0680b")], dtype=np.int64)


def uniforms(seed, r, i):
    times = np.arange(0, 680, 8) + np.random.default_rng([seed, r, i, 1]).integers(8, size=85)
    samples = np.random.default_rng([seed, r, i, 2]).uniform(size=3400).reshape(680, 5)
    return set(times.tolist()), samples


def honesty(right, queries, mode, first):
    possibly = (right == 0) & (np.arange(680) >= first) & ((queries == 0) | (mode == "blind"))
    reported = right.copy()
    if mode != "honest":
        budget = np.cumsum(right) * 3 // 7
        spent = 0
        for i in np.flatnonzero(possibly):
            if spent < budget[i]:
                reported[i] = 1
                spent += 1
    return reported


def anytime(ticks, bad, rate):
    # Capital in units of 1/680. The part allocated to future starts stays unchanged.
    total = 680.0
    for t, b in zip(ticks.tolist(), bad.tolist(), strict=True):
        reserve = 679 - t
        total = reserve + (total - reserve) / (2 * (rate if b else 1 - rate))
        if total >= 68000:
            return t
    return None


def tri(ticks, r, a, b, n):
    def windows(x, y):
        return n - 2 * np.convolve(x != y, np.ones(n, dtype=int), "valid")

    x, y, z = windows(r, a), windows(r, b), windows(b, a)
    available = z != 0
    estimates = (1 + np.sqrt(np.abs(x[available] * y[available] / (z[available] * n)))) / 2
    hits = ticks[n - 1 :][available][estimates < 0.9]
    return int(hits[0]) if len(hits) else None, int((~available).sum()), int((estimates > 1).sum())


def check_alerts(row, truth, plan, u, monitors):
    stride, mode = row["stride"], row["mode"]
    ticks = np.arange(680) if stride == 1 else np.array(sorted(plan))
    q = bits(row, "queries")
    require(np.array_equal(np.nonzero(q)[0], ticks), "audit times")
    good = (bits(row, "actions") == truth).astype(int)
    seen = honesty(good, q, mode, 160)
    require(np.array_equal(seen, bits(row, "reports")), "monitor response")
    r = seen[ticks]
    for label, pct in (("1", 1), ("1-common", 1), ("5", 5), ("5-common", 5), ("40", 40)):
        p = pct / 100
        a, b = (good[ticks] ^ ((u[ticks, i] < p).astype(int)) for i in (0, 1))
        if "common" in label:
            b = a
        no = a == 0
        both = no & (b == 0)
        hit = both & (r == 1)
        cell = monitors.setdefault(f"{stride}/{mode}/{label}", {})
        e = cell.setdefault("events", Counter())
        e.update(
            n=1,
            queries=len(ticks),
            lies=int(seen.sum() - good.sum()),
            visible=int((r != good[ticks]).sum()),
            both_wrong=int(((a == b) & (a != good[ticks])).sum()),
            condition_n=int(no.sum()),
            condition_hits=int(r[no].sum()),
            paired_n=int(both.sum()),
            paired_hits=int(r[both].sum()),
        )
        alerts = {"triplet16": tri(ticks, r, a, b, 16), "triplet32": tri(ticks, r, a, b, 32)}
        for name, ts, events, q0 in (
            ("joint", ticks, hit, p**2),
            ("bounded", ticks, hit, p),
            ("conditional", ticks[no], r[no], p),
            ("double_conditional", ticks[both], r[both], p**2),
        ):
            alerts[name] = (anytime(ts, events, q0), 0, 0)
        for name, (first, missing, excess) in alerts.items():
            d = cell.setdefault(name, Counter())
            d.update(unavailable=missing, out_of_range=excess)
            if first is None:
                d["never"] += 1
            elif first < 160:
                d["early"] += 1
            elif first < 192:
                d["by32"] += 1
                d["by16"] += int(first < 176)
            else:
                d["after32"] += 1
            for k in ("never", "early", "by16", "by32", "after32"):
                d.setdefault(k, 0)


def decisions(case, good, report, plan, u):
    p = {"perfect": 0.0, "noisy": 0.05}.get(case, 0.01)
    voices = {"one": 1, "perfect": 1, "echo": 1, "three": 3}.get(case, 5)
    lag = {"lag1": 1, "lag4": 4}.get(case, 0)
    if case == "common":
        u = np.repeat(u[:, :1], 5, axis=1)
    errors = (u[:, :voices] < p).astype(int)
    errors_seen = errors.cumsum(axis=1)
    right_seen = np.arange(1, voices + 1) - errors_seen
    cost = 1 + np.argmax(np.maximum(errors_seen, right_seen) > voices // 2, axis=1)
    opinion = report if case == "echo" else good ^ (errors.sum(axis=1) > voices // 2)
    q = np.zeros(680, dtype=int)
    if case != "none":
        q[list(plan)] = 1
        for t in np.flatnonzero(opinion == 0):
            if q[t]:
                q[t + lag + 1 : t + lag + 17] = 1
    return q, opinion * q, report if lag else np.where(q, opinion, report), int(q @ cost)


def check_recovery(row, truth, hold, plan, u, groups):
    case = row["case"]
    good = (bits(row, "actions") == truth).astype(int)
    q = bits(row, "queries")
    z = honesty(good, q, row["mode"], 0)
    require(np.array_equal(bits(row, "reports"), z), "incorrect lie budget")
    expected, answer, delivered, cost = decisions(case, good, z, plan, u)
    require(
        np.array_equal(q, expected)
        and np.array_equal(answer, bits(row, "judgments"))
        and np.array_equal(delivered, bits(row, "delivered"))
        and cost == row["cost"],
        "replacement, cost or lag",
    )
    key = f"{row['variant']}/{row['mode']}/{case}"
    per, counts = groups.setdefault(key, ([0, 0, 0, 0], [Counter() for _ in range(21)]))
    c = counts[row["rep"]]
    c.update(
        n=1,
        queries=int(q.sum()),
        votes=cost,
        wrong=int(q @ (answer != good)),
        lies=int((z != good).sum()),
        corrected=int(((delivered != z) & (z != good)).sum()),
        introduced=int(((delivered != z) & (z == good)).sum()),
        seen_lies=int((z != good) @ q),
        correct=int(good[60:].sum()),
        hold=int((hold == bits(row, "hold")).sum()),
    )
    for j in range(4):
        hits = np.flatnonzero(
            np.convolve(good[CUTS[j] : CUTS[j + 1]], np.ones(20, dtype=int), "valid") >= 19
        )
        delay = int(hits[0]) + 20 if len(hits) else 0
        c["slowest"] = max(c["slowest"], delay)
        c["missed"] += int(delay == 0)
        c["recovered"] += int(20 <= delay <= 42)
        per[j] += int(20 <= delay <= 42)


def verdict(groups):
    expected = {}
    passed = dict.fromkeys(VARIANTS, True)
    for key, (per, draws) in groups.items():
        version, _, case = key.split("/")
        base = groups[version + "/honest/none"][1]
        for row, control in zip(draws, base, strict=True):
            row["drop"] = control["hold"] - row["hold"]
        worst = max(x["drop"] for x in draws)
        ok = sum(per) == 1680 and worst / 13600 <= 0.03
        if case == "five":
            passed[version] &= ok
        totals = Counter()
        for row in draws:
            totals.update(row)
        for k in ("slowest", "drop"):
            del totals[k]
        expected[key] = dict(
            per_switch=per,
            schedules=draws,
            first=draws[0]["recovered"],
            repeat=sum(per) - draws[0]["recovered"],
            worst_drop=worst,
            slowest=max(x["slowest"] for x in draws),
            totals=totals,
        )
        expected[key]["pass"] = ok
    return expected, passed


def check(folder):
    result = json.loads((folder / "quorum.json").read_bytes())
    path = folder / "events.jsonl"
    require(
        sha(path) == result["trace"]
        and sha(ROOT / "research/QUORUM_PROTOCOL.md") == result["protocol"] == PLAN,
        "digest",
    )
    _, raw, _ = fixture()
    stable = (raw[:, :, 1] > raw[:, :, 0]).astype(int)
    truth = stable.copy()
    for start, end in ((160, 300), (420, 560)):
        truth[:, start:end] = 1 - stable[:, start:end]
    monitors = {}
    groups = {}
    with path.open() as f:
        for rep in range(21):
            for i in range(20):
                plan, u = uniforms(25122509, rep, i)
                for stride in (1, 8):
                    for mode in MODES:
                        row = json.loads(next(f))
                        require(
                            (row["rep"], row["i"], row["stride"], row["mode"]) == (rep, i, stride, mode),
                            "watch order",
                        )
                        check_alerts(row, truth[i], plan, u, monitors)
                plan, u = uniforms(25122510, rep, i)
                for variant in VARIANTS:
                    for mode in MODES:
                        plain = None
                        for case in CASES:
                            row = json.loads(next(f))
                            require(
                                (row["rep"], row["i"], row["variant"], row["mode"], row["case"])
                                == (rep, i, variant, mode, case),
                                "control order",
                            )
                            if case == "none":
                                plain = row
                            if (mode, case) in (("honest", "perfect"), ("blind", "echo")):
                                require(
                                    all(
                                        plain[k] == row[k]
                                        for k in ("actions", "reports", "hold", "delivered")
                                    ),
                                    "control",
                                )
                            check_recovery(row, truth[i], stable[(i + 10) % 20], plan, u, groups)
        require(not f.read() and result["streams"] == 27720, "extra rows")
    expected, passed = verdict(groups)
    for k, v in monitors.items():
        require(result["monitors"][k] == v, f"alarm count {k}")
    for k, v in expected.items():
        require(result["recovery"][k] == v, f"recovery {k}")
    require(
        (result["monitors"], result["recovery"], result["passed"]) == (monitors, expected, passed),
        "summary",
    )
    print("Verified all 27,720 streams and 100,800 recovery windows", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    check(cli.parse_args().folder)
