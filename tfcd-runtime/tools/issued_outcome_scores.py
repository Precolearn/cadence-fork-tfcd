"""Certify the origin, action, availability and use of each delayed outcome in the test tapes."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from dispute_delay_scores import raw_block, slips
from fault_eval import demand, save
from issued_outcome_eval import BYTES, DRIVER, PARENT, PLAN, PROGRAM, ROOT, RULES, STUDY
from single_fault_eval import mask
from single_fault_scores import SWITCHES, recoveries

from tfcd.artifacts import digest, fixture


def split_bits(paths, positions, phase, founder, truth, rule):
    actions, asked, _, kept, replay, reported, trained = paths.transpose(1, 0, 2)
    demand(rule in RULES and positions.tolist() == [-1, *np.flatnonzero(asked[0]).tolist()], "positions")
    clock = np.arange(680)
    fault = clock[None, :] == positions[:, None]
    arrivals = asked & (clock < 676)
    available = arrivals & ~fault
    demand(
        (asked | ~fault).all() and np.array_equal(reported, available & (actions == truth)),
        "wrong receipt",
    )
    demand(not np.any(replay & ~available), "replayed missing label")
    fail = available & ~reported
    want = np.broadcast_to(mask("delayed", phase, founder).astype(bool), asked.shape).copy()
    for back in (5, 6):
        want[:, back:] |= fail[:, :-back]
    demand(np.array_equal(asked, want), "wrong schedule")
    same = actions == replay
    opposite = available & ~same
    must = available & same
    if rule == "atmost":
        must |= opposite & reported
    if rule == "atleast":
        must |= opposite & ~reported
    if rule in ("unique", "copied"):
        must = available
    demand(np.array_equal(must, kept), "unjustified uptake")
    reward = reported if rule == "copied" else replay == truth
    demand(np.array_equal(trained, kept & reward), "incorrect training")
    changed = (actions != actions[:1]) | (asked != asked[:1])
    demand(not (changed & (clock <= positions[:, None] + 4)).any(), "future reply")
    return arrivals, available, opposite


def summarize(batch, expected):
    grand = Counter()
    examples = {"first": [], "late": [], "drop": []}
    records = hashlib.sha256()
    maxdelay = worst = maxchecks = 0
    robust = sustain = 0
    for i, positions, paths, truth, reference, masks in batch:
        actions, asked, frozen, kept, replay, reported, trained = paths.transpose(1, 0, 2)
        arrived, usable, other = masks
        right = actions == truth
        delay = recoveries(right)
        slip = slips(right, delay)
        bad = (delay > 42) | (delay == 0)
        held = (frozen == expected[i]).sum(axis=1, dtype=int)
        clean = int(held[0])
        robust += int((~bad.any(0)).sum())
        # The joint condition must hold at the same switch on all histories.
        for col, start in enumerate(SWITCHES):
            if not bad[:, col].any():
                v = np.pad(right[:, start : start + 62].cumsum(1), ((0, 0), (1, 0)))
                weak = v[:, 20:] - v[:, :-20] < 19
                sustain += int(not (weak & (np.arange(20, 63) > delay[:, col, None])).any())
        loss = clean - held
        cost = asked.sum(1, dtype=int) * 2
        wrong = kept & (trained != (replay == truth))
        columns = {
            "asked": asked,
            "arrived": arrived,
            "settled": usable,
            "kept": kept,
            "different": other,
            "on_success": other & reported,
            "on_failure": other & ~reported,
            "inferred": kept & other,
            "invalid": wrong,
            "positive": trained,
            "answered": right,
        }
        for prefix, rows in (("clean", slice(1)), ("fault", slice(1, None))):

            def add(name, v, prefix=prefix):
                grand[prefix + "_" + name] += int(v)

            add("paths", len(positions[rows]))
            for name, column in columns.items():
                add(name, column[rows].sum())
            add("any_difference", other[rows].any(1).sum())
            add("had_inference", (other & kept)[rows].any(1).sum())
            add("misses", bad[rows].sum())
            add("late_paths", bad[rows].any(1).sum())
            add("none", (delay[rows] == 0).sum())
            add("slips", slip[rows].sum())
            add("held", held[rows].sum())
            add("lost", (loss[rows] > 0).sum())
            add("behind_unique", (held[rows] < reference).sum())
            add("deficit", np.maximum(0, reference - held[rows]).sum())
        comp = np.column_stack(
            [positions, delay, slip, held, cost, *[v.sum(1) for v in columns.values()]]
        )
        records.update(comp.astype("<i4").tobytes())
        maxdelay = max(maxdelay, int(delay.max()))
        maxchecks = max(maxchecks, int(cost.max()))
        if int(loss.max()) > worst:
            at = int(loss.argmax())
            worst = int(loss[at])
            examples["drop"] = [200 + i, int(positions[at]), clean, int(held[at])]
        if not examples["late"] and bad.any():
            a, c = np.argwhere(bad)[0]
            examples["late"] = [200 + i, int(positions[a]), int(c), int(delay[a, c])]
        if not examples["first"] and other.any():
            a, j = np.argwhere(other)[0]
            examples["first"] = [
                200 + i,
                int(positions[a]),
                int(j),
                *[int(item[a, j]) for item in (actions, replay, reported, kept, trained)],
            ]
    return dict(
        totals=dict(grand),
        robust=robust,
        sustained=sustain,
        peak=maxchecks,
        slowest=maxdelay,
        worst=worst,
        passed=sustain == 80 and worst == 0,
        examples=examples,
        record=records.hexdigest(),
    )


def study(folder, previous):
    record = ROOT / "research/evidence/dispute-delay.json"
    demand(
        digest(STUDY) == PLAN
        and digest(record) == PARENT
        and digest(ROOT / "tools/single_fault.c") == DRIVER,
        "sources",
    )
    ref = json.loads(record.read_bytes())["inputs"]
    inputs = json.loads((folder / "issued.json").read_bytes())
    archive = folder / "issued.gz"
    demand(
        inputs
        == dict(
            schema="tfcd.issued-ledger.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=DRIVER,
            program=digest(PROGRAM),
            counts=inputs["counts"],
            trace=inputs["trace"],
            archive=digest(archive),
        )
        and len(inputs["counts"]) == 160,
        "source",
    )
    demand(digest(previous) == ref["archive"], "old ledger")
    _, x, y = fixture()
    expected = np.roll(np.argmax(x[:, :, :2], 2), -10, axis=0)
    stamp = hashlib.sha256()
    former = hashlib.sha256()
    panels = {}
    with gzip.open(archive, "rb") as src, gzip.open(previous, "rb") as old:
        for family in ("native", "dual64"):
            for phase in range(4):
                entries = {rule: [] for rule in RULES}
                for i in range(20):
                    counts = inputs["counts"][20 * len(panels) + i]
                    demand(all(218 <= n <= 680 for n in counts), "counts")
                    prior = raw_block(old, former, counts[3])
                    original = int((prior[0, 2] == expected[i]).sum())
                    for name, n in zip(RULES, counts, strict=True):
                        raw = src.read((n + 1) * BYTES)
                        demand(len(raw) == (n + 1) * BYTES, "missing block")
                        stamp.update(raw)
                        group = (
                            np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little")
                            .reshape(-1, 7, 680)
                            .astype(bool)
                        )
                        if name == "unique":
                            demand(
                                np.array_equal(prior[0, :4], group[0, :4])
                                and np.array_equal(prior[4::4, :4], group[1:, :4]),
                                "parent replay",
                            )
                        sites = np.r_[-1, np.flatnonzero(group[0, 1])]
                        flow = split_bits(group, sites, phase, i, y[i], name)
                        entries[name].append((i, sites, group, y[i], original, flow))
                key = family + "/" + str(phase)
                panels[key] = {name: summarize(group, expected) for name, group in entries.items()}
                print(key, [p["sustained"] for p in panels[key].values()], flush=True)
        demand(
            not src.read(1)
            and not old.read(1)
            and former.hexdigest() == ref["trace"]
            and stamp.hexdigest() == inputs["trace"],
            "history",
        )
    return dict(
        schema="tfcd.issued-outcome.v1", protocol=PLAN, inputs=inputs, main="matched", panels=panels
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "existing report")
    save(args.output, study(args.folder, args.previous))
