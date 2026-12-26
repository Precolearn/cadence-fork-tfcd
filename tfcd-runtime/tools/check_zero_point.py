"""Issue all zero-balance controls in lockstep and reconstruct the previous group margins."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from check_context_lock import check
from check_disagreement_route import SPANS
from check_zero_replay import NEW, PARENT, PLAN

from tfcd.artifacts import digest

POLICIES = [
    "short",
    "two",
    "wide",
    "both",
    "only",
    "against",
    "all_short",
    "short_alone",
    "order",
    "half",
    "wait",
    "reset4",
    "first4",
    "reset2",
]
TIMING = PARENT.with_name("intent-timing.json")


def contest(rows, prior_support):
    a, k, wide, h, y = np.moveaxis(rows, 1, 0)
    mask = a != k
    total = mask.sum(1)
    cols = int(total.max())
    matrix = np.zeros((len(rows), cols, 5), dtype=np.int8)
    if cols:
        owner, t = np.nonzero(mask)
        rank = np.arange(len(t)) - np.repeat(np.cumsum(total) - total, total)
        agree = h == a
        flat = [
            a == y,
            agree,
            wide == a,
            prior_support,
            np.concatenate([agree[:, 310:], agree[:, :310]], axis=1),
        ]
        for j, z in enumerate(flat):
            matrix[owner, rank, j] = z[owner, t]
    return matrix, total


def simulate(rows, remote):
    table, counts = contest(rows, remote)
    n, width, _ = table.shape
    state = np.zeros((n, 14), dtype="<i2")
    locked = np.zeros((n, 14), bool)
    active = np.zeros_like(locked)
    active[:, 7] = True
    high = locked.copy()
    high[:, 11:13] = True
    details = np.zeros((n, 14, 6), dtype="<i2")
    paid, floor, issued, used, won, stopped = np.moveaxis(details, 2, 0)
    runs = np.zeros((n, 14, width), dtype="u1")
    skip = np.ones(n, bool)
    signal = np.zeros((n, 7, 2), dtype=np.int32)
    waiting = np.zeros(n, dtype=np.int16)
    seen = np.zeros((n, 3), bool)
    for r in range(width):
        alive = counts > r
        result, short, wide, order, later = table[:, r].astype(bool).T
        desired = active[:, 1] & alive
        who = np.flatnonzero(desired)
        category = short[who] * 2 + wide[who]
        signal[who, category, 0] += 1
        signal[who, category, 1] += result[who]
        waiting = np.where(alive, np.maximum(0, waiting + np.where(result, 1, -1)), waiting)
        if r + 1 < width:
            for j in range(3):
                target = (waiting == 2 * j + 2) & ~seen[:, j]
                seen[:, j] |= target
                hit = target & (counts > r + 1)
                signal[hit, j + 4, 0] = 1
                signal[hit, j + 4, 1] = table[hit, r + 1, 0]

        bottom = paid == 0
        every = np.ones(n, bool)
        options = np.stack(
            [
                short,
                every,
                wide,
                wide & short,
                short & ~wide,
                ~short,
                short,
                short,
                order,
                later,
                ~skip,
                every,
                every,
                every,
            ],
            axis=1,
        )
        skip ^= alive & active[:, 10] & bottom[:, 10]
        allowed = ~bottom | options
        allowed[:, 6:8] = short[:, None]
        actual = active & allowed & ~locked & alive[:, None]
        runs[:, :, r] = active + 2 * actual
        # Recover the comparison from the binary receipt for the chosen answer.
        reward = np.where(actual, result[:, None], ~result[:, None])
        left_wins = actual == reward
        used += actual & bottom
        won += actual & bottom & reward
        issued += actual
        paid += actual * np.where(reward, 1, -1)
        np.minimum(floor, paid, out=floor)
        locked |= paid < 0
        reset = (~bottom) & (paid == 0)
        state += np.where(left_wins, 1, -1)
        state[:] = np.clip(state, 0, 2 + 2 * high)
        active[state == 0] = False
        active[state == (2 + 2 * high)] = True
        state[active & high] = 2
        high[active] = False
        for index in (11, 13):
            again = reset[:, index]
            high[again, index] = index == 11
            active[again, index] = False
            state[again, index] = 0
        active[:, 7] = True
    stopped[:] = locked
    check(np.all(floor >= -1) and np.array_equal(used - won, stopped), "capped")
    return counts, runs, details, signal


def view(rows, seeds, trace, prior):
    support = rows[:, :, 0] == rows[:, :, 3]
    rotated = np.concatenate([support[1:], support[:1]])
    count, calls, stats, signals = simulate(rows.reshape(-1, 5, 620), rotated.reshape(-1, 620))
    for n, marks, ledger in zip(count, calls, stats, strict=True):
        trace.update(int(n).to_bytes(2, "little"))
        for path, info in zip(marks, ledger, strict=True):
            trace.update(path[:n].tobytes())
            trace.update(info.tobytes())
    totals = {}
    groups = []
    for i, name in enumerate(POLICIES):
        gain = [int(sum(stats[j : j + 20, i, 0].tolist())) for j in range(0, len(stats), 20)]
        groups.append(gain)
        totals[name] = [
            sum(gain),
            min(gain),
            seeds[gain.index(min(gain))],
            sum(s < 0 for s in gain),
            int(min(stats[:, i, 1])),
            *stats[:, i, 2:].sum(0).tolist(),
        ]
    if prior:
        check(groups[1] == [x[4] for x in prior["groups"]], "two")
    changes = [0, 0]
    for main, old in zip(*groups[:2], strict=True):
        if (main < 0) != (old < 0):
            changes[int(main < 0)] += 1
    a, b = stats[:, 0, 0], stats[:, 1, 0]
    pairs = [int((a > b).sum()), int((a == b).sum()), int((a < b).sum())]
    return dict(
        totals=totals,
        groups=[list(row) for row in zip(*groups, strict=True)],
        signals=signals.sum(0).tolist(),
        changes=changes,
        paired=pairs,
        floor=min(groups[0]) >= 0 and bool((stats[:, 0, 1] >= -1).all()),
        value=sum(groups[0]) > max(sum(groups[k]) for k in (1, 8, 9, 10)),
    )


def verify(previous, folder, report):
    parent = json.loads(PARENT.read_bytes())
    meta = json.loads((folder / "groups.json").read_bytes())
    check(
        parent["tape"] == json.loads((previous / "groups.json").read_bytes())
        and meta["starts"] == NEW
        and meta["protocol"] == digest(PLAN),
        "provenance",
    )
    trace = hashlib.sha256()
    panels = {}
    for base, tape, spans in ((previous, parent["tape"], SPANS), (folder, meta, [("held", 512)])):
        cursor = 0
        path = base / "proposals.gz"
        check(digest(path) == tape["archive"], "fingerprint")
        payload = hashlib.sha256()
        with gzip.open(path, "rb") as f:
            for label, size in spans:
                raw = f.read(17000 * size)
                check(len(raw) == 17000 * size, "short matrix")
                payload.update(raw)
                data = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(
                    size, 20, 2, 5, 680
                )
                seeds = tape["starts"][cursor : cursor + size]
                panels[label] = {
                    world: view(
                        data[:, :, i, :, 60:], seeds, trace, parent["panels"].get(label, {}).get(world)
                    )
                    for i, world in enumerate(("fixed", "reversing"))
                }
                cursor += size
                print(label, flush=True)
            check(
                not f.read(1) and payload.hexdigest() == tape["trace"] and cursor == len(tape["starts"]),
                "coverage",
            )
    expected = dict(
        schema="tfcd.zero-point.v1",
        protocol=digest(PLAN),
        parent=digest(PARENT),
        timing=digest(TIMING),
        tape=meta,
        trace=trace.hexdigest(),
        order=POLICIES,
        totals=["net", "minimum", "first", "losses", "floor", "issued", "zero", "won", "exhausted"],
        signals=["neither", "wide", "short", "both", "threshold2", "threshold4", "threshold6"],
        panels=panels,
    )
    check(json.loads(report.read_bytes()) == expected, "zero policies")
    print("Verified 864,640 ledgers and every prior two-vote group total.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "folder", "report"):
        p.add_argument(key, type=Path)
    verify(**vars(p.parse_args()))
