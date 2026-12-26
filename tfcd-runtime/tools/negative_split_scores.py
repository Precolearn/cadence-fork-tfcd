"""Sweep the union of person-specific change points without treating people as vetoes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval as hard
import numpy as np
from fault_eval import demand, save
from live_context_eval import train_data
from negative_split_eval import ANCHOR, CODE, DESIGN, NAMES, PLAN, PREVIOUS, SOURCE, TABLE
from switch_confirm_eval import windows
from switch_outage_eval import CUTS, shifted

from tfcd.artifacts import digest


def blocks(folder, info):
    hashed = hashlib.sha256()
    demand(len(info["counts"]) == 42, "families")
    with gzip.open(folder / "branches.gz", "rb") as f:
        for j, n in enumerate(info["counts"]):
            step = 622 if j < 2 else 112
            packet = f.read(n * step)
            demand(n >= 14 and len(packet) == n * step, "panel")
            hashed.update(packet)
            table = np.frombuffer(packet, "u1").reshape(n, step)
            yield table
        demand(not f.read(1) and hashed.hexdigest() == info["trace"], "trace")


def check_partition(bounds, lens, seen, axis):
    lo, hi = bounds.T
    demand(
        len(lo) > 0
        and lo[0] == -32
        and hi[-1] == 32
        and np.all(lo < hi)
        and np.array_equal(hi[:-1], lo[1:]),
        "coverage",
    )
    demand(np.all(lens[:, 0] >= lens[:, 1]) and np.array_equal(lens[:, 0] > 0, (seen & 2) != 0), "events")
    if axis == 6:
        demand(len(lo) == 1, "parameter-free trial")
    else:
        active = lens[:, 0] - lens[:, 1] if axis % 2 else lens[:, 1]
        demand(active[0] == lens[0, 0] and active[-1] == 0, "sentinels")


def unions(left, passed):
    edges = np.flatnonzero(np.diff(np.r_[False, passed, False]))
    return [[float(left[a]), float(left[b]) if b < len(left) else 32.0] for a, b in edges.reshape(-1, 2)]


def midpoint(spans):
    if not spans:
        return None
    a, b = max(spans, key=lambda s: s[1] - s[0])
    m = 0.5 * (a + b)
    return m if a <= m < b else a


def collect(raw, batch, har):
    grouped = {(base, k): [] for base in (254, 250) for k in range(6, -1, -1)}
    x, y = train_data(har)[0][:2]
    targets = []
    for i in range(20):
        _, gold, ix = hard.draw_balanced(x, y, np.random.default_rng([ANCHOR + i, 55]))
        demand(hashlib.sha256(np.asarray(ix, "<u4").tobytes()).hexdigest() == batch["orders"][i], "draw")
        targets.append(gold.copy())
        gold[160:300] ^= 1
        gold[420:560] ^= 1
        targets.append(gold)
    _, points, truth = shifted()
    for j, table in enumerate(raw):
        data = np.unpackbits(table[:, 2:-25], axis=1, bitorder="little")
        intervals = table[:, -24:-8].copy().view("<f8")
        events = table[:, -8:].copy().view("<u4")
        if j < 2:
            paths = data.reshape(-1, 7, 680)
            correct = paths[:, 0] == truth[17]
            hit = (paths[:, 2] == points[7, :, :2].argmax(1)).sum(1)
            when, drop = windows(correct, CUTS)
            usable = (when > 0).all(1) & (when <= 42).all(1) & ~drop.any(1)
            value = np.where(usable, hit, -1)
            grades = np.column_stack(
                [correct.sum(1), paths[:, 1].sum(1), paths[:, 3].sum(1), hit, when, drop]
            )
        else:
            value = (data[:, 60:] == targets[j - 2][60:]).sum(1)
            grades = None
        pos = 0
        for (base, k), group in grouped.items():
            ids = np.nonzero((table[:, 0] == base) & (table[:, 1] == k))[0]
            demand(np.array_equal(ids, np.arange(pos, pos + len(ids))), "layout")
            pos += len(ids)
            check_partition(intervals[ids], events[ids], table[ids, -25], k)
            group.append(
                (
                    intervals[ids],
                    value[ids],
                    table[ids, 2:-24],
                    events[ids],
                    None if grades is None else grades[ids],
                )
            )
        demand(pos == len(table), "unknown rule")
    return grouped


def compare(group, k, base, ref):
    for edge, tag in enumerate((base, base - 2) if k % 2 == 0 else (base - 2, base)):
        old = ref["records"][tag]
        row = 0 if edge == 0 else -1
        answers = hashlib.sha256()
        for j, (_, _, pack, _, _) in enumerate(group):
            blob = pack[row, :-1].tobytes()
            seen = int(pack[row, -1])
            if j < 2:
                expected = old["late"][j]
                demand(
                    hashlib.sha256(blob).hexdigest() == expected["digest"] and seen == expected["seen"],
                    "retained path",
                )
            else:
                answers.update(blob)
                demand(seen == old["addresses"][j % 2][j // 2 - 1], "used branches")
        demand(answers.hexdigest() == old["digest"], "immediate boundary")


def analyze(group, controls, minimum, k):
    starts = np.unique(np.concatenate([bounds[:, 0] for bounds, *_ in group]))
    totals = np.stack(
        [hits[np.searchsorted(bounds[:, 0], starts, side="right") - 1] for bounds, hits, *_ in group]
    )
    scores = totals[2:].reshape(20, 2, -1).sum(0)
    margins = scores - np.array(controls)[:, 0, None]
    good = (totals[0] >= minimum) & (totals[1] >= totals[0])
    live = (margins >= 0).all(0)
    both = good & live
    choices = unions(starts, both)
    selected = None if k == 6 else midpoint(choices)
    focus = []
    for bounds, _, pack, counts, grade in group[:2]:
        focus.append(
            [
                [*region, *row, *event, int(bits[-1]), hashlib.sha256(bits[:-1].tobytes()).hexdigest()]
                for region, row, event, bits in zip(
                    bounds.tolist(), grade.tolist(), counts.tolist(), pack, strict=True
                )
            ]
        )
    index = int(np.searchsorted(starts, selected, side="right")) - 1 if selected is not None else 0
    stamp = hashlib.sha256(
        starts.astype("<f8").tobytes() + np.vstack([totals[:2], margins]).astype("<i4").tobytes()
    ).hexdigest()
    floor = margins.min(0)
    return dict(
        segments=len(starts),
        delayed=unions(starts, good),
        immediate=unions(starts, live),
        passed=choices,
        worst=margins.min(1).tolist(),
        best_floor=int(floor[good].max()) if good.any() else None,
        midpoint=selected,
        at_choice=None if selected is None and k != 6 else margins[:, index].tolist(),
        retained=focus,
        sweep=stamp,
    )


def score(folder, har):
    info = json.loads((folder / "counts.json").read_bytes())
    demand(digest(DESIGN) == PLAN and digest(TABLE) == PREVIOUS and digest(SOURCE) == CODE, "contract")
    ref = json.loads(TABLE.read_bytes())
    batch = ref["tape"]["batches"][0]
    demand(
        digest(har) == ref["tape"]["har"]
        and batch["seed"] == ANCHOR
        and info
        == dict(
            schema="tfcd.negative-split-input.v1",
            protocol=PLAN,
            parent=PREVIOUS,
            driver=CODE,
            har=digest(har),
            trace=info["trace"],
            archive=digest(folder / "branches.gz"),
            counts=info["counts"],
        ),
        "inputs",
    )
    results = {}
    for (rule, k), row in collect(blocks(folder, info), batch, har).items():
        if k != 6:
            compare(row, k, rule, ref)
        results[f"{rule}/{NAMES[k]}"] = analyze(
            row, batch["controls"], ref["records"][254]["late"][0]["row"][4], k
        )
    return dict(
        schema="tfcd.negative-split.v1", protocol=PLAN, parent=PREVIOUS, meta=info, panels=results
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
