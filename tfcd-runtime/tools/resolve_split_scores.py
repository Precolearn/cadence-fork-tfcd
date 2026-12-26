"""Price every first split on its own query path, including unresolved and unused tails."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from double_receipt_scores import SIZE, singles
from fault_eval import demand, save
from resolve_split_eval import (
    BYTES,
    COUNT,
    HEADER,
    PARENT,
    PLAN,
    PROGRAM_SHA,
    ROOT,
    RULES,
    cut_code,
    flips,
    matches,
    positions,
    verify_source,
)
from shifted_delay_eval import COUNT_FIELD, PATCH, query_codes
from shifted_delay_scores import apply_changes

from tfcd.artifacts import digest, fixture

NAMES = ("clean", *RULES)
FIELDS = [
    "founder",
    "layout",
    "fault",
    "r1",
    "r2",
    "r3",
    "r4",
    "hold",
    "clean_hold",
    "dips",
    "asked",
    "tail",
    "clean_asked",
    "clean_tail",
    "cost",
    "peak_write",
]


def prices(rule, fault, asked, tail):
    """In order, pay only deliverable requests and then pay every scheduled request."""
    revisit = (rule in ("wait", "alert")) & (fault >= 0)
    return 3 * (asked - tail) + 2 * (revisit & (fault <= 671)), 3 * asked + 2 * (revisit & (fault <= 675))


def split_records(f, stamp, keys, codes, raw):
    head = f.read(COUNT_FIELD.size)
    demand(len(head) == COUNT_FIELD.size, "short split count")
    count = COUNT_FIELD.unpack(head)[0]
    step = PATCH.size + BYTES
    demand(count <= len(keys) * (len(raw) // BYTES - 1), "split length")
    payload = f.read(step * count)
    demand(len(payload) == count * step, "short patch")
    stamp.update(head)
    stamp.update(payload)
    local = codes[keys]
    missing = ((local[:, None] ^ local[0]) & query_codes(raw)) != 0
    demand(not missing[:, 0].any(), "root split")
    changes = []
    for offset in range(0, len(payload), step):
        j, k = PATCH.unpack_from(payload, offset)
        demand(
            0 < j < missing.shape[1] and missing[:, j].any() and k == keys[missing[:, j].argmax()],
            "patch order",
        )
        b = payload[offset + PATCH.size : offset + step]
        same = ((local ^ codes[k]) & query_codes(b)[0]) == 0
        demand(same.any() and np.all(missing[same, j]), "patch collision")
        missing[same, j] = False
        changes.append((j, np.flatnonzero(same), b))
    demand(not missing.any(), "missing class")
    return changes


def compare_old(paths, changes, keys, old):
    """Canonical clean and no-retry, no-alert rows must match all four behavioural columns."""
    col = np.flatnonzero(keys == 288)
    if not col.size:
        return
    fixed = paths[::4, :4].copy()
    for row, selected, packet in changes:
        if row % 4 == 0 and col[0] in selected:
            fixed[row // 4] = decode(packet)[0, :4]
    demand(
        np.array_equal(fixed[0], old[0, :4]) and np.array_equal(fixed[1:], old[1::2, :4]),
        "canonical control",
    )


def decode(raw):
    return np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(-1, 8, 680)


def overhead(paths, columns, changes):
    def derive(p):
        writes = p[:, 5] + 2 * p[:, 6] + 4 * p[:, 7]
        demand(writes.max() <= 5 and np.array_equal(p[:, 3].sum(1), writes.sum(1)), "write counts")
        return p[:, 1, 676:].sum(1, dtype=np.int16), writes.max(1)

    tail, burst = (np.repeat(a[:, None], columns, axis=1) for a in derive(paths))
    if changes:
        ends, peaks = derive(decode(b"".join(packet for _, _, packet in changes)))
        for i, (j, cols, _) in enumerate(changes):
            tail[j, cols], burst[j, cols] = ends[i], peaks[i]
    return tail, burst


def empty():
    return {k: (Counter(), {}, np.zeros((3, COUNT), bool), {}) for k in NAMES}


def add(row, name, owner, keys, sites, delay, dips, hold, asked, tail, burst, base, end, score):
    total, peak, failed, examples = row
    cost, paid = prices(name, sites[:, None], asked, tail)
    surplus = cost - 3 * base
    trimmed = surplus + 3 * end
    full = paid - 3 * base
    loss = score - hold
    times = np.where(delay, delay, 681).max(2)
    late = times > 42
    dip = dips.sum(2)
    control = late | (dip > 0) | (loss > 0)
    over = surplus > 0
    bad = control | over
    failed[:, keys] |= np.stack([v.any(0) for v in (control, over, bad)])
    total.update(
        paths=bad.size,
        late=int(late.sum()),
        misses=int(((delay > 42) | (delay == 0)).sum()),
        none=int((delay == 0).sum()),
        slips=int(dip.sum()),
        slipped=int((dip > 0).sum()),
        lower=int((loss > 0).sum()),
        control=int(control.sum()),
        over=int(over.sum()),
        over_trimmed=int((trimmed > 0).sum()),
        over_full=int((full > 0).sum()),
        bad=int(bad.sum()),
        tickets=int(cost.sum()),
        paid=int(paid.sum()),
        baseline=int(3 * base * bad.size),
        trimmed=int(3 * (base - end) * bad.size),
        unresolved=int(np.count_nonzero((sites >= 672) & (sites <= 675)) * len(keys))
        if name in ("wait", "alert")
        else 0,
        unseen=int(np.count_nonzero(sites >= 676) * len(keys)),
        burst=int((burst > 1).sum()),
    )
    for field, mat in dict(
        delay=delay,
        drop=loss,
        added=asked - base,
        write=burst,
        cost=cost,
        excess=surplus,
        excess_trimmed=trimmed,
        excess_full=full,
    ).items():
        v = int(mat.max())
        peak[field] = max(v, peak.get(field, v))
    for field, mat in dict(
        slow=times, loss=loss, slips=dip, excess=surplus, trimmed=trimmed, full=full, write=burst
    ).items():
        pos = int(mat.argmax())
        x, y = divmod(pos, len(keys))
        rank = (-int(mat[x, y]), int(sites[x]), owner, int(keys[y]))
        if field not in examples or rank < examples[field][0]:
            sample = [
                owner + 200,
                keys[y],
                sites[x],
                *delay[x, y],
                hold[x, y],
                score,
                dip[x, y],
                asked[x, y],
                tail[x, y],
                base,
                end,
                cost[x, y],
                burst[x, y],
            ]
            examples[field] = (rank, [int(v) for v in sample])


def report(phase):
    result = {}
    for label, (counts, peaks, bad, cases) in phase.items():
        result[label] = dict(
            totals=dict(counts),
            peaks=peaks,
            failed_layouts=[int(v.sum()) for v in bad],
            signatures=[hashlib.sha256(v.astype("u1").tobytes()).hexdigest() for v in bad],
            examples={k: v for k, (_, v) in cases.items()},
            passed=not np.any(bad[2] | phase["clean"][2][2]),
        )
    return result


def family(f, hint, task, phase, source, hold, packed, times, codes, fixed):
    rest = np.ones(COUNT, bool)
    signature = hashlib.sha256()
    groups = histories = expanded = 0
    for _ in range(hint[0]):
        header = f.read(HEADER.size)
        demand(len(header) == HEADER.size, "short header")
        owner, k, n, count = HEADER.unpack(header)
        demand(task == owner and 218 <= n <= 680 and rest.any() and k == rest.argmax(), "family order")
        data = f.read((4 * n + 1) * BYTES)
        demand(len(data) == (4 * n + 1) * BYTES, "short replay")
        signature.update(header)
        signature.update(data)
        same = matches(data[:BYTES], k, packed)
        demand(same[k] and count == same.sum() and np.all(rest[same]), "layout coverage")
        rest[same] = False
        keys = np.flatnonzero(same)
        paths = np.unpackbits(np.frombuffer(data, "u1"), bitorder="little").reshape(-1, 8, 680)
        sites = np.flatnonzero(paths[0, 1])
        demand(len(sites) == n, "fault count")
        changes = split_records(f, signature, keys, codes, data)
        compare_old(paths, changes, keys, fixed)
        tail, burst = overhead(paths, len(keys), changes)
        delay, dips, frozen, checks = apply_changes(paths, source, hold, times[same], changes)
        for rule_idx, label in enumerate(NAMES):
            r = slice(rule_idx, None, 4) if rule_idx else slice(1)
            errors = sites if rule_idx else np.array([-1])
            add(
                phase[label],
                label,
                task % 20,
                keys,
                errors,
                delay[r],
                dips[r],
                frozen[r],
                checks[r],
                tail[r],
                burst[r],
                n,
                int(tail[0, 0]),
                int(frozen[0, 0]),
            )
        groups += 1
        histories += len(paths) + len(changes)
        expanded += len(paths) * count
    demand(
        not rest.any() and [groups, histories, expanded, signature.hexdigest()] == hint, "family digest"
    )


def score(folder, canonical):
    verify_source()
    previous = json.loads((ROOT / "research/evidence/double-receipt.json").read_bytes())["inputs"][
        "groups"
    ]["singles"]
    demand(digest(canonical) == previous["archive"], "control history")
    meta = json.loads((folder / "resolve.json").read_bytes())
    tape = folder / "resolve.gz"
    demand(
        meta["schema"] == "tfcd.resolve-split-history.v1"
        and meta["protocol"] == PLAN
        and meta["archive"] == digest(tape)
        and meta["parent"] == PARENT
        and meta["driver"] == PROGRAM_SHA
        and len(meta["families"]) == 80,
        "archive",
    )
    layout = positions()
    packed = np.packbits(flips(layout), axis=1, bitorder="little")
    _, x, _ = fixture()
    ref = np.argmax(x[:, :, :2], axis=2).astype("u1")
    codes = cut_code(flips(layout))
    results = []
    with gzip.open(tape, "rb") as f, gzip.open(canonical, "rb") as old:
        for phase in range(4):
            rows = empty()
            for i in range(20):
                task = 20 * phase + i
                family(
                    f,
                    meta["families"][task],
                    task,
                    rows,
                    ref[i],
                    ref[(i + 10) % 20],
                    packed,
                    layout,
                    codes,
                    singles(old.read(previous["counts"][task] * SIZE))[1],
                )
            line = report(rows)
            results.append(line)
            print(
                phase,
                [(k, v["failed_layouts"], v["peaks"]["delay"]) for k, v in line.items()],
                flush=True,
            )
        demand(not f.read(1) and not old.read(1), "extra history")
    return dict(
        schema="tfcd.resolve-split.v1",
        protocol=PLAN,
        inputs=meta,
        fields=FIELDS,
        layout_order=["control", "price", "either"],
        main="wait",
        panels=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "canonical", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    demand(not args.out.exists(), "output")
    save(args.out, score(args.folder, args.canonical))
