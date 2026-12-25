"""Test persistence after the first 19-of-20 window without changing a single replay."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fault_eval import demand
from independent_cuts_eval import BASE, COUNT, PHASES, flips, positions
from independent_cuts_scores import read, select

from tfcd.artifacts import digest, fixture, write

PLAN = "2a178b113b2277f105d5f637c732dcdf76bfaab825ddcf9de6c81b9a0009df06"
PARENT = "fe0705964bb8a4e15f4b083a7ec63ce778a74256859af865f7801690aad46fc1"
FAILURES = ["prior", "no_hit", "end42", "end62", "dip42", "dip62", "new_end42"]


def windows(right):
    """Each row holds the last 20 before the switch and 62 starting at it."""
    demand(right.ndim == 2 and right.shape[1] == 82, "window size")
    sums = np.zeros((len(right), 83), dtype="u1")
    np.cumsum(right, axis=1, out=sums[:, 1:])
    passed = sums[:, 40:] - sums[:, 20:-20] >= 19
    until = passed[:, :23]
    found = until.any(1)
    first = np.where(found, until.argmax(1) + 20, 0)
    slips = ~passed & np.maximum.accumulate(passed, axis=1)
    failures = np.column_stack(
        (
            sums[:, 20] < 19,
            ~found,
            ~passed[:, 22],
            ~passed[:, 42],
            slips[:, :23].any(1),
            found & slips.any(1),
        )
    )
    return first, failures


def phase_counts(f, h, base, cuts, changes):
    # A row is a path and a particular switch. Cases are ORed across people and switches.
    hits = np.zeros((2, 43), int)
    totals = np.zeros((2, len(FAILURES)), int)
    prior = np.zeros_like(totals)
    freq = np.zeros((2, COUNT, len(FAILURES)), bool)
    examples = [{}, {}]
    for i in range(20):
        targets = base[i] ^ changes
        blocks = []
        owners = []
        fault = []
        starts = []
        for n, truth in enumerate(targets):
            head = read(f, h, 1)
            sites, _, misses = select(head[0], truth)
            exposed = sites[misses]
            other = read(f, h, len(exposed))
            starts.append(len(owners))
            owners.extend([n] * (1 + len(other)))
            fault.append(-1)
            fault.extend(exposed)
            blocks.extend((head[:, 0, :], other[:, 0, :]))
        groups = np.array(owners)
        initial = np.array(starts)[groups]
        bad = np.array(fault)
        right = np.concatenate(blocks) == targets[groups]
        for j in range(4):
            index = cuts[groups, j, None] + np.arange(-20, 62)
            seen = np.take_along_axis(right, index, axis=1)
            first, fail = windows(seen)
            fail = np.column_stack((fail, fail[:, 2] & ~fail[initial, 2]))
            for kind in range(2):
                keep = (bad >= 0) == kind
                hits[kind] += np.bincount(first[keep], minlength=43)
                totals[kind] += fail[keep].sum(0)
                prior[kind] += fail[keep & fail[:, 0]].sum(0)
                np.logical_or.at(freq[kind], groups[keep], fail[keep])
                for col, label in enumerate(FAILURES):
                    which = np.flatnonzero(keep & fail[:, col])
                    if not len(which):
                        continue
                    idx = which[0]
                    entry = [
                        200 + i,
                        int(groups[idx]),
                        int(idx - initial[idx]),
                        j,
                        int(bad[idx]),
                        int(first[idx]),
                    ]
                    examples[kind][label] = min(entry, examples[kind].get(label, entry))
    stats = {}
    for k, name in enumerate(("clean", "exposed")):
        stats[name] = dict(
            switches=int(hits[k].sum()),
            first=hits[k].tolist(),
            failures=totals[k].tolist(),
            when_prior_failed=prior[k].tolist(),
            cases=freq[k].sum(0).tolist(),
            examples=examples[k],
        )
    stats["joint_cases"] = freq.any(0).sum(0).tolist()
    return stats


def compare(paths):
    parent = BASE / "evidence/independent-cuts.json"
    demand(digest(BASE / "RECOVERY_HOLD_PROTOCOL.md") == PLAN and digest(parent) == PARENT, "inputs")
    old = json.loads(parent.read_text())["layouts"]
    _, x, _ = fixture()
    base = np.argmax(x[:, :, :2], axis=2).astype("u1")
    cuts = positions()
    changes = flips(cuts)
    layouts = {}
    for tag, path in zip(("native", "dual64"), paths, strict=True):
        h = hashlib.sha256()
        panels = {}
        with gzip.open(path, "rb") as stream:
            for phase in PHASES:
                table = phase_counts(stream, h, base, cuts, changes)
                expected = old[tag]["phases"][str(phase)]["totals"]
                latest = max(
                    t
                    for record in ("clean", "exposed")
                    for t, count in enumerate(table[record]["first"])
                    if count
                )
                demand(
                    table["clean"]["switches"] == 4 * COUNT * 20
                    and table["exposed"]["switches"] == 4 * expected[2]
                    and latest == expected[7],
                    "ledger counts",
                )
                panels[str(phase)] = table
                print(tag, phase, table["joint_cases"], flush=True)
            demand(not stream.read(1) and h.hexdigest() == old[tag]["trace"], "trace")
        layouts[tag] = dict(trace=h.hexdigest(), phases=panels)
    return dict(
        schema="tfcd.recovery-hold.v1", protocol=PLAN, parent=PARENT, fields=FAILURES, layouts=layouts
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledgers", nargs=2, type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    demand(not args.output.exists(), "destination")
    write(args.output, compare(args.ledgers))
