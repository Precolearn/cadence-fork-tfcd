"""Summarize first alerts and recovery separately. Detectors see audited reports, never hidden labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fault_eval import demand, save
from learning_eval import SWITCHES, recovery
from quorum_eval import CONDITIONS, MAIN, PLAN, PROTOCOL, draw

from tfcd.artifacts import digest, fixture


def unpack(row, k):
    return np.unpackbits(np.frombuffer(bytes.fromhex(row[k]), dtype=np.uint8)).astype(bool)


def triplet(t, r, a, b, length):
    def sums(bits):
        cum = np.concatenate(([0], np.cumsum(np.where(bits, 1, -1))))
        return cum[length:] - cum[:-length]

    numerator = np.abs(sums(r == a) * sums(r == b))
    denominator = np.abs(sums(a == b)) * length
    # p_hat < .90 iff the absolute ratio is below .8 squared. Undefined cannot trigger.
    hits = np.flatnonzero(25 * numerator < 16 * denominator)
    first = int(t[hits[0] + length - 1]) if len(hits) else None
    return (
        first,
        int((denominator == 0).sum()),
        int(((denominator > 0) & (numerator > denominator)).sum()),
    )


def alarm(t, event, q):
    """An equal mixture over all 680 possible start ticks, including those not yet active."""
    running = 0.0
    last = -1
    for tick, hit in zip(t.tolist(), event.tolist(), strict=True):
        running = (running + tick - last) * (0.5 / q if hit else 0.5 / (1 - q))
        if running + 679 - tick >= 68000:
            return tick
        last = tick
    return None


def detect(t, r, a, b, p):
    neg = (~a) & (~b)
    first = {
        "conditional": alarm(t[~a], r[~a], p),
        "double_conditional": alarm(t[neg], r[neg], p * p),
        "joint": alarm(t, r & neg, p * p),
        "bounded": alarm(t, r & neg, p),
    }
    result = {name: (value, 0, 0) for name, value in first.items()}
    for length in (16, 32):
        result[f"triplet{length}"] = triplet(t, r, a, b, length)
    return result


def monitor(row, right, report, queries, cells):
    t = np.flatnonzero(queries)
    r = report[t]
    actual = right[t]
    _, u = draw(25122509, row["rep"], row["i"])
    for pct, common in ((1, False), (1, True), (5, False), (5, True), (40, False)):
        key = f"{row['stride']}/{row['mode']}/{pct}" + ("-common" if common else "")
        cell = cells.setdefault(key, {})
        a = actual ^ (u[t, 0] < pct / 100)
        b = actual ^ (u[t, int(not common)] < pct / 100)
        cell.setdefault("events", Counter()).update(
            n=1,
            queries=len(t),
            lies=int((right != report).sum()),
            visible=int((actual != r).sum()),
            both_wrong=int(((actual != a) & (actual != b)).sum()),
            condition_n=int((~a).sum()),
            condition_hits=int((~a & r).sum()),
            paired_n=int((~a & ~b).sum()),
            paired_hits=int((~a & ~b & r).sum()),
        )
        for name, (first, invalid, excess) in detect(t, r, a, b, pct / 100).items():
            d = cell.setdefault(name, Counter())
            d.update(
                unavailable=invalid,
                out_of_range=excess,
                never=first is None,
                early=first is not None and first < 160,
                by16=first is not None and 160 <= first < 176,
                by32=first is not None and 160 <= first < 192,
                after32=first is not None and first >= 192,
            )


def recover(row, right, report, queries, hold, cells):
    key = "/".join(row[k] for k in ("variant", "mode", "case"))
    cell = cells.setdefault(key, {"schedules": [Counter() for _ in range(21)], "per_switch": [0] * 4})
    block = cell["schedules"][row["rep"]]
    judgment = unpack(row, "judgments")
    actual = unpack(row, "delivered")
    block.update(
        n=1,
        queries=int(queries.sum()),
        votes=row["cost"],
        wrong=int(((judgment != right) & queries).sum()),
        lies=int((right != report).sum()),
        corrected=int(((actual == right) & (right != report)).sum()),
        introduced=int(((actual != right) & (right == report)).sum()),
        seen_lies=int((queries & (right != report)).sum()),
        correct=int(right[60:].sum()),
        hold=int((unpack(row, "hold") == hold).sum()),
    )
    slowest = block.get("slowest", 0)
    for j, (start, end) in enumerate(zip(SWITCHES, (*SWITCHES[1:], 680), strict=True)):
        lag = recovery(right[start:end].tolist())
        ok = lag is not None and lag <= 42
        cell["per_switch"][j] += int(ok)
        block.update(recovered=int(ok), missed=int(lag is None))
        slowest = max(slowest, lag or 0)
    block["slowest"] = slowest


def finalize(cells):
    for key, c in cells.items():
        base = cells[key.split("/")[0] + "/honest/none"]["schedules"]
        draws = c["schedules"]
        for batch, b in zip(draws, base, strict=True):
            demand(batch["n"] == 20, "missing founder")
            batch["drop"] = b["hold"] - batch["hold"]
        c["pass"] = all(d["recovered"] == 80 and d["drop"] <= 408 for d in draws)
        c["first"] = draws[0]["recovered"]
        c["repeat"] = sum(d["recovered"] for d in draws[1:])
        c["slowest"] = max(d["slowest"] for d in draws)
        c["worst_drop"] = max(d["drop"] for d in draws)
        c["totals"] = {k: sum(d[k] for d in draws) for k in draws[0] if k not in ("slowest", "drop")}
    return {v: all(cells[v + "/" + m + "/five"]["pass"] for m in CONDITIONS) for v in ("native", MAIN)}


def summarize(folder):
    demand(digest(PROTOCOL) == PLAN, "wrong protocol")
    _, raw, _ = fixture()
    standard = np.argmax(raw[:, :, :2], axis=2)
    labels = standard.copy()
    labels[:, 160:300] ^= 1
    labels[:, 420:560] ^= 1
    monitors = {}
    outcomes = {}
    count = 0
    path = folder / "events.jsonl"
    with path.open() as f:
        for row in map(json.loads, f):
            count += 1
            i = row["i"]
            right = unpack(row, "actions") == labels[i]
            report = unpack(row, "reports")
            queries = unpack(row, "queries")
            if "stride" in row:
                monitor(row, right, report, queries, monitors)
            else:
                recover(row, right, report, queries, standard[(i + 10) % 20], outcomes)
    demand(count == 27720, "incomplete ledger")
    passed = finalize(outcomes)
    save(
        folder / "quorum.json",
        dict(
            trace=digest(path),
            protocol=PLAN,
            streams=count,
            monitors=monitors,
            recovery=outcomes,
            passed=passed,
        ),
    )
    print("Simulation only", passed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    summarize(cli.parse_args().folder)
