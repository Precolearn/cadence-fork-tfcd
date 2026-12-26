"""Score every switch at its actual step, even when no query reveals the shift."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from dispute_delay_eval import RULES
from fault_eval import demand, save
from independent_cuts_eval import COUNT, flips, positions
from shifted_delay_eval import (
    BYTES,
    COUNT_FIELD,
    HEADER,
    PARENT,
    PATCH,
    PLAN,
    PROGRAM_SHA,
    PROTOCOL,
    ROOT,
    cut_code,
    matches,
    query_codes,
)

from tfcd.artifacts import digest, fixture

NAMES = ("clean", *RULES)
SAMPLE = ["founder", "layout", "fault", "r1", "r2", "r3", "r4", "hold", "cost", "dips"]


def windows(actions, base, cuts):
    """Same trace, different origins and lengths of the four post-change intervals."""
    when = np.zeros((len(actions), len(cuts), 4), np.int16)
    dips = np.zeros_like(when, bool)
    for c in range(4):
        finish = cuts[:, c + 1] if c < 3 else np.full(len(cuts), 680)
        end = int(finish.max())
        for t in np.unique(cuts[:, c]):
            use = cuts[:, c] == t
            target = base[t:end] ^ (1 - c % 2)
            hits = (actions[:, t:end] == target).cumsum(1, dtype=np.int16)
            good = hits[:, 19:].copy()
            good[:, 1:] -= hits[:, :-20]
            good = good >= 19
            first = np.where(good.any(axis=1), good.argmax(axis=1) + 20, 681)
            when[:, use, c] = np.where(first[:, None] <= finish[use] - t, first[:, None], 0)
            later = (np.arange(20, 63) > first[:, None]) & ~good[:, :43]
            dips[:, use, c] = later.any(1)[:, None]
    return when, dips


def prices(checks, rule, sites):
    return np.asarray(checks, dtype=np.int32) * 2 + ((rule in ("wait", "alert")) * (sites < 676))[:, None]


def new_phase():
    return {label: [Counter(), Counter(), np.zeros(COUNT, bool), {}] for label in NAMES}


def collect(row, owner, keys, sites, delay, dips, held, price, root_price, root_hold):
    total, peak, layout_bad, samples = row
    late = (delay > 42) | (delay == 0)
    shape = late.shape[:2]
    held = np.broadcast_to(held.reshape(len(sites), -1), shape)
    price = np.broadcast_to(price.reshape(len(sites), -1), shape)
    issue = (held < root_hold) | (price > 3 * root_price)
    failed = late.any(2) | issue
    layout_bad[keys] |= failed.any(0)
    total.update(
        paths=failed.size,
        misses=int(late.sum()),
        late_paths=int(late.any(2).sum()),
        vulnerable=int(late.any(0).sum()),
        none=int((delay == 0).sum()),
        lower=int((held < root_hold).sum()),
        over=int((price > 3 * root_price).sum()),
        bad=int(failed.sum()),
        slips=int(dips.sum()),
        tickets=int(price.sum()),
    )
    for name, value in dict(
        delay=delay.max(),
        drop=root_hold - held.min(),
        price=price.max(),
        excess=int(price.max()) - 3 * root_price,
    ).items():
        peak[name] = max(peak[name], int(value))
    span = np.where(delay == 0, 681, delay).max(2)
    x, y = np.unravel_index(span.argmax(), span.shape)
    candidates = [("slow", x, y)]
    if failed.any():
        x, y = np.unravel_index(failed.argmax(), failed.shape)
        candidates.append(("first", x, y))
    for name, x, y in candidates:
        case = [
            owner + 200,
            int(keys[y]),
            int(sites[x]),
            *delay[x, y].tolist(),
            int(held[x, y]),
            int(price[x, y]),
            int(dips[x, y].sum()),
        ]
        rank = (-int(span[x, y]) if name == "slow" else 0, case[2], case[0], case[1])
        if name not in samples or rank < samples[name][0]:
            samples[name] = (rank, case)


def read_variants(file, stamp, keys, times, data, canonical):
    header = file.read(COUNT_FIELD.size)
    demand(len(header) == COUNT_FIELD.size, "short split count")
    count = COUNT_FIELD.unpack(header)[0]
    step = PATCH.size + BYTES
    demand(count <= len(keys) * (len(data) // BYTES - 1), "too many branch classes")
    payload = file.read(step * count)
    demand(len(payload) == step * count, "truncated extra records")
    stamp.update(header)
    stamp.update(payload)
    codes = cut_code(flips(times[keys]))
    active = query_codes(data)
    pending = ((codes[:, None] ^ codes[0]) & active) != 0
    demand(not pending[:, 0].any(), "clean coverage")
    changes = []
    at = np.flatnonzero(keys == 288)
    reference = bytearray(data) if len(at) else None
    for offset in range(0, len(payload), step):
        j, k = PATCH.unpack_from(payload, offset)
        demand(
            0 < j < len(active) and pending[:, j].any() and k == keys[pending[:, j].argmax()],
            "variant index",
        )
        b = payload[offset + PATCH.size : offset + step]
        same = (codes ^ codes[pending[:, j].argmax()]) & query_codes(b)[0] == 0
        demand(same.any() and np.all(pending[same, j]), "variant overlap")
        pending[same, j] = False
        changes.append((j, np.flatnonzero(same), b))
        if reference is not None and same[at[0]]:
            reference[j * BYTES : (j + 1) * BYTES] = b
    demand(not pending.any(), "incomplete variants")
    if reference is not None:
        demand(reference == canonical, "different canonical replay")
    return changes


def apply_changes(paths, source, hold, cuts, changes):
    delay, dips = windows(paths[:, 0], source, cuts)
    shape = (len(paths), len(cuts))
    frozen = np.broadcast_to((paths[:, 2] == hold).sum(1)[:, None], shape).copy()
    checks = np.broadcast_to(paths[:, 1].sum(1, dtype=np.int16)[:, None], shape).copy()
    if changes:
        raw = b"".join(record for _, _, record in changes)
        extra = np.unpackbits(np.frombuffer(raw, "u1"), bitorder="little").reshape(-1, 8, 680)
        a, b = windows(extra[:, 0], source, cuts)
        for pos, (j, cols, _) in enumerate(changes):
            delay[j, cols] = a[pos, cols]
            dips[j, cols] = b[pos, cols]
            frozen[j, cols] = (extra[pos, 2] == hold).sum()
            checks[j, cols] = extra[pos, 1].sum()
    return delay, dips, frozen, checks


def family(f, hint, task, phase, source, hold, packed, times, fixed):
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
        changes = read_variants(f, signature, keys, times, data, fixed)
        delay, dips, frozen, checks = apply_changes(paths, source, hold, times[same], changes)
        for rule_idx, label in enumerate(NAMES):
            r = slice(rule_idx, None, 4) if rule_idx else slice(1)
            errors = sites if rule_idx else np.array([-1])
            cost = prices(checks[r], label, errors)
            collect(
                phase[label],
                task % 20,
                keys,
                errors,
                delay[r],
                dips[r],
                frozen[r],
                cost,
                n,
                int(frozen[0, 0]),
            )
        groups += 1
        histories += len(paths) + len(changes)
        expanded += len(paths) * count
    demand(
        not rest.any() and [groups, histories, expanded, signature.hexdigest()] == hint, "family digest"
    )


def read_original(file):
    first = file.read(BYTES)
    n = sum(v.bit_count() for v in first[85:170])
    demand(218 <= n <= 680, "fixed query count")
    return first + file.read(4 * n * BYTES)


def report(phase):
    result = {}
    for tag, (total, peak, layout_bad, samples) in phase.items():
        result[tag] = dict(
            totals=dict(total),
            peaks=dict(peak),
            failed_layouts=int(layout_bad.sum()),
            signature=hashlib.sha256(layout_bad.astype("u1").tobytes()).hexdigest(),
            examples={k: v for k, (_, v) in samples.items()},
        )
    baseline = phase["clean"][2]
    for name in RULES:
        result[name]["pass"] = not np.any(phase[name][2] | baseline)
    return result


def score(folder, canonical):
    plan = ROOT / "research/evidence/dispute-delay.json"
    demand(digest(PROTOCOL) == PLAN and digest(plan) == PARENT, "protocol")
    demand(digest(canonical) == json.loads(plan.read_bytes())["inputs"]["archive"], "reference")
    meta = json.loads((folder / "shifts.json").read_bytes())
    tape = folder / "shifts.gz"
    demand(
        meta["protocol"] == PLAN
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
    results = []
    with gzip.open(tape, "rb") as f, gzip.open(canonical, "rb") as old:
        for phase in range(4):
            rows = new_phase()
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
                    read_original(old),
                )
            line = report(rows)
            results.append(line)
            print(
                phase,
                [(k, v["failed_layouts"], v["peaks"]["delay"]) for k, v in line.items()],
                flush=True,
            )
        demand(not f.read(1), "extra history")
    return dict(
        schema="tfcd.shifted-delay.v1",
        protocol=PLAN,
        inputs=meta,
        fields=SAMPLE,
        main="ignore",
        panels=results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("folder", "canonical", "out"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.out, score(args.folder, args.canonical))
