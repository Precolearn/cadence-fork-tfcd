"""Rebuild observable intervals and delayed validation without expanding the raw ledger on disk."""

import argparse
import gzip
import hashlib
import itertools
import json
import struct
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_dispute_delay import replay, timeline
from check_validity import ROOT, require, sha
from dispute_delay_eval import build

from tfcd.artifacts import fixture

ORIGINS = (160, 296, 416, 560)
RULES = ("clean", "wait", "alert", "drop", "ignore")
LAYOUT = np.array(list(itertools.product(*(range(k, k + 8) for k in ORIGINS))))


def intervals(queried, reference):
    """A cut must be after the last observed old sign and no later than the first new sign."""
    options = []
    for bound, cut in zip(ORIGINS, reference, strict=True):
        a = np.where(queried[bound:cut])[0]
        b = np.where(queried[cut : bound + 7])[0]
        first = bound + int(a[-1]) + 1 if len(a) else bound
        last = cut + int(b[0]) if len(b) else bound + 7
        options.append(range(first - bound, last - bound + 1))
    return np.array([512 * a + 64 * b + 8 * c + d for a, b, c, d in itertools.product(*options)])


def label(base, changes):
    y = base.copy()
    for start in changes:
        y[start:] = ~y[start:]
    return y


def recover(actions, base, starts):
    """Count moving errors against the original rule. Adjacent regimes are complements."""
    errors = np.zeros((len(actions), 681), np.int16)
    np.cumsum(actions != base, axis=1, out=errors[:, 1:])
    windows = errors[:, 20:] - errors[:, :-20]
    positive = windows <= 1
    negative = windows >= 19
    delays = np.zeros((len(starts), 4, len(actions)), np.int16)
    slips = np.zeros_like(delays, bool)
    for col in range(4):
        good = positive if col % 2 else negative
        for start in set(starts[:, col]):
            take = np.flatnonzero(starts[:, col] == start)
            stop = 680 if col == 3 else ORIGINS[col + 1] + 7
            found = good[:, start : stop - 19]
            n = found.shape[1]
            offset = np.where(found.any(1), found.argmax(1) + 20, 681)
            if col == 3:
                delays[take, col, :] = np.where(offset <= 680 - start, offset, 0)
            else:
                end = starts[take, col + 1]
                delays[take, col, :] = np.where(start + offset <= end[:, None], offset, 0)
            require(n >= 43, "short reversal")
            head = found[:, :43]
            slips[take, col, :] = np.any(np.maximum.accumulate(head, axis=1) != head, axis=1)
    return delays, slips


def gather(rec, owner, keys, errors, changes, times, dips, original, price, rec_limit):
    totals, maxima, bad, examples = rec
    gap = original - changes
    passed = (times > 0) & (times <= 42)
    late = ~passed.all(1)
    fail = late | (gap > 0) | (price > 3 * rec_limit)
    k = len(keys)
    totals.update(
        paths=k * len(errors),
        misses=int(passed.size - passed.sum()),
        late_paths=int(late.sum()),
        vulnerable=int((~passed.all(2)).sum()),
        none=int((times == 0).sum()),
        lower=int((gap > 0).sum()),
        over=int((price > 3 * rec_limit).sum()),
        bad=int(fail.sum()),
        slips=int(dips.sum()),
        tickets=int(price.sum()),
    )
    bad.update(keys[fail.any(1)].tolist())
    maxima["delay"] = max(maxima["delay"], int(times.max()))
    maxima["drop"] = max(maxima["drop"], int(gap.max()))
    maxima["price"] = max(maxima["price"], int(price.max()))
    maxima["excess"] = max(maxima["excess"], int(price.max()) - 3 * rec_limit)
    length = np.where(times > 0, times, 681).max(1)
    for test, mask in (("first", fail), ("slow", length == length.max())):
        if not mask.any():
            continue
        x = int(np.flatnonzero(mask.any(0))[0])
        y = int(np.flatnonzero(mask[:, x])[0])
        sample = [
            owner + 200,
            int(keys[y]),
            int(errors[x]),
            *times[y, :, x].tolist(),
            int(changes[y, x]),
            int(price[y, x]),
            int(dips[y, :, x].sum()),
        ]
        examples[test].append(sample)


def fixed_run(program, model, points, truth, other, unused, phase, blob, owner):
    plan = (np.arange(680) < 64) | (np.arange(680) % 4 == phase)
    payload = b"".join(
        a.tobytes() for a in (model, points, truth.astype("<u8"), other, unused, plan.astype("u1"))
    )
    result = subprocess.check_output([program], input=payload)
    require(result == blob, "raw replay outside representative")
    lib = program.parent / "target/release/libtfcd_s1.so"
    records = np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little").reshape(-1, 8, 680)
    sites = np.flatnonzero(records[0, 1])
    checks = [0] + [
        1 + 4 * int(np.searchsorted(sites, at)) + j for j, at in enumerate((160, 296, 416, 560))
    ]
    for name, index in zip(RULES, checks, strict=True):
        replay((name, lib, owner, model, points, truth, other, np.packbits(records[index]).tobytes()))
    return len(records), len(checks)


def reconcile(file, h, keys, j, sites, table, phase, base, target):
    head = file.read(4)
    h.update(head)
    count = struct.unpack("<I", head)[0]
    require(count <= (len(table) - 1) * len(keys), "extra splits")
    data = file.read(count * 684)
    h.update(data)
    require(len(data) == count * 684, "split data")
    available = np.ones((len(keys), len(table)), bool)
    for slot, a in enumerate(ORIGINS):
        # Two layouts in the root agree on this branch exactly when the number of
        # queries before the switch is the same at the two possible cut positions.
        used = np.zeros((8, len(table)), np.int16)
        np.cumsum(table[:, 1, a : a + 7].T, axis=0, out=used[1:])
        available &= used[LAYOUT[keys, slot] - a] == used[LAYOUT[j, slot] - a]
    require(available[:, 0].all(), "base row")
    t, d = recover(table[:, 0], base, LAYOUT[keys])
    expenses = np.tile(2 * table[:, 1].sum(1), (len(keys), 1))
    accuracy = np.tile((table[:, 2] == target).sum(1), (len(keys), 1))
    example = table.copy()
    values = np.frombuffer(data, "u1").reshape(-1, 684)
    more = np.unpackbits(values[:, 4:].reshape(-1, 8, 85)[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)
    if count:
        et, ed = recover(more[:, 0], base, LAYOUT[keys])
        for i, line in enumerate(more):
            row, p = struct.unpack_from("<HH", data, 684 * i)
            require(0 < row < len(table) and p in keys, "row label")
            place = np.isin(keys, intervals(line[1], LAYOUT[p]))
            require(place.any() and not np.any(available[place, row]), "duplicate patch")
            available[place, row] = True
            which, mode = divmod(row - 1, 4)
            k = sites[which]
            timeline(line[None], np.array([k]), RULES[mode + 1], phase, label(base, LAYOUT[p]))
            require(np.array_equal(line[:2, : k + 5], table[0, :2, : k + 5]), "early patch")
            if place[-1]:
                example[row] = line
            t[place, :, row] = et[place, :, i]
            d[place, :, row] = ed[place, :, i]
            expenses[place, row] = 2 * line[1].sum()
            accuracy[place, row] = (line[2] == target).sum()
    require(available.all(), "missing split")
    return t, d, expenses, accuracy, count, example


def verify_family(f, ref, stats, task, inputs, program, pool):
    models, x, unused = inputs
    phase, i = divmod(task, 20)
    alt = (i + 10) % 20
    base = x[i, :, 1] > x[i, :, 0]
    target = x[alt, :, 1] > x[alt, :, 0]
    h = hashlib.sha256()
    seen = set()
    groups = rows = expanded = 0
    check = None
    for _ in range(ref[0]):
        raw = f.read(8)
        h.update(raw)
        owner, j, n, count = struct.unpack("<4H", raw)
        require(
            owner == task and j == min(set(range(4096)) - seen) and 218 <= n <= 680, "incorrect header"
        )
        blob = f.read(680 * (4 * n + 1))
        h.update(blob)
        require(len(blob) == 680 * (4 * n + 1), "short record")
        values = np.frombuffer(blob, "u1").reshape(-1, 8, 85)
        table = np.unpackbits(values[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)
        sites = np.flatnonzero(table[0, 1])
        require(len(sites) == n, "header count")
        keys = intervals(table[0, 1], LAYOUT[j])
        require(len(keys) == count and j in keys and seen.isdisjoint(keys), "missing or duplicate layout")
        seen.update(keys.tolist())
        t, d, costs, hits, count_extra, example = reconcile(
            f, h, keys, j, sites, table, phase, base, target
        )
        if check is None and len(keys) > 1:
            changed = label(base, LAYOUT[keys[-1]])
            check = pool.submit(
                fixed_run,
                program,
                models[i],
                x[i],
                changed,
                x[alt],
                unused[alt],
                phase,
                np.packbits(example, bitorder="little").tobytes(),
                i,
            )
        y = label(base, LAYOUT[j])
        retained = int((table[0, 2] == target).sum())
        for mode, name in enumerate(RULES):
            index = slice(mode, len(table), 4) if mode else slice(1)
            batch = table[index]
            errors = sites if mode else np.array([-1])
            timeline(batch, errors, name, phase, y)
            if mode:
                before = np.arange(680) <= sites[:, None] + 4
                require(
                    not np.any(before & ((batch[:, 0] != table[0, 0]) | (batch[:, 1] != table[0, 1]))),
                    "leak",
                )
            paid = costs[:, index].copy()
            if name in ("wait", "alert"):
                paid += errors + 4 < 680
            gather(
                stats[name],
                i,
                keys,
                errors,
                hits[:, index],
                t[:, :, index],
                d[:, :, index],
                retained,
                paid,
                n,
            )
        groups += 1
        rows += len(table) + count_extra
        expanded += len(keys) * len(table)
    require(
        [groups, rows, expanded, h.hexdigest()] == ref and len(seen) == 4096 and check is not None,
        "family",
    )
    return check


def summarize(stats):
    result = {}
    for name, (total, maxima, bad, examples) in stats.items():
        mask = bytes(int(t in bad) for t in range(4096))

        def sort_slow(sample):
            return (-max(r or 681 for r in sample[3:7]), sample[2], sample[0], sample[1])

        def sort_first(sample):
            return (sample[2], sample[0], sample[1])

        chosen = {
            key: min(items, key=sort_first if key == "first" else sort_slow)
            for key, items in examples.items()
            if items
        }
        item = dict(
            totals=dict(total),
            peaks=dict(maxima),
            failed_layouts=len(bad),
            signature=hashlib.sha256(mask).hexdigest(),
            examples=chosen,
        )
        if name != "clean":
            item["pass"] = not bad and not stats["clean"][2]
        result[name] = item
    return result


def verify(folder, saved, workers):
    manifest = json.loads((folder / "shifts.json").read_bytes())
    protocol = sha(ROOT / "research/SHIFTED_DELAY_PROTOCOL.md")
    archive = folder / "shifts.gz"
    require(
        1 <= workers <= 8
        and manifest
        == dict(
            schema="tfcd.shifted-delay-history.v2",
            protocol=protocol,
            parent=sha(ROOT / "research/evidence/dispute-delay.json"),
            driver=sha(ROOT / "tools/dispute_delay.c"),
            archive=sha(archive),
            families=manifest["families"],
        )
        and len(manifest["families"]) == 80,
        "archive manifest",
    )
    data = fixture()
    results = []
    direct = api = 0
    with (
        TemporaryDirectory() as td,
        gzip.open(archive, "rb") as f,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        exe = build(Path(td), "native")
        for phase in range(4):
            stats = {name: [Counter(), Counter(), set(), dict(first=[], slow=[])] for name in RULES}
            jobs = []
            for i in range(20):
                task = 20 * phase + i
                jobs.append(verify_family(f, manifest["families"][task], stats, task, data, exe, pool))
            for job in jobs:
                r, k = job.result()
                direct += r
                api += k
            results.append(summarize(stats))
            print("Reconciled", phase, direct, api, flush=True)
        require(not f.read(1), "extra data")
    out = dict(
        schema="tfcd.shifted-delay.v1",
        protocol=protocol,
        inputs=manifest,
        fields=["founder", "layout", "fault", "r1", "r2", "r3", "r4", "hold", "cost", "dips"],
        main="ignore",
        panels=results,
    )
    require(out == json.loads(saved.read_bytes()), "shifted totals and exact cases")
    print(
        "All intervals and timings verified.",
        direct,
        "nonrepresentative C trajectories and",
        api,
        "API traces.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("saved", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.folder, args.saved, args.workers)
