"""Reconstruct the independent cuts without using the producer's masks or prices."""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_rotation import deadlines
from check_single_fault import get_path, replay, validate_times
from check_validity import ROOT, require, sha
from single_fault_eval import compile_replay

from tfcd.artifacts import fixture

LOCK = "7b4bbdf02bb3b244276fd365f9784b80bd62ae822c5e8cd0190739d767dcb83a"
BEFORE = "12160f7534a8048248de217af6d46cee26112469fd08d00226c2ad76f3b6f9e3"
CANDIDATES = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
LABELS = [
    "first",
    "extra",
    "exposed",
    "clean_late",
    "late",
    "hold",
    "either",
    "latest_by_42",
    "peak",
    "largest_drop",
]
TIMES = (0, 3, 7)


def labels(n, base):
    cuts = [
        start + ((n >> shift) & 7)
        for start, shift in zip((160, 296, 416, 560), (9, 6, 3, 0), strict=True)
    ]
    y = base.copy()
    for start in cuts:
        y[start:] = ~y[start:]
    return cuts, y


def sync(s):
    middle = (s + 4) % 8
    return 512 * s + 64 * middle + 8 * middle + s


def decode(head, target):
    times = np.flatnonzero(head[1])
    require(len(times) >= 85, "incomplete audit")
    failed = head[0, times] != target[times]
    past = np.convolve(failed, np.ones(3, dtype=int))[: len(times) - 1]
    recently = np.r_[False, past > 0]
    return times, failed | recently, np.flatnonzero(failed & ~recently)


def reduced(data, target, plan):
    stream = io.BytesIO(data)
    h = hashlib.sha256()
    first = get_path(stream, h)
    times, _, survivors = decode(first, target)
    all_records = [first] + [get_path(stream, h) for _ in times]
    require(not stream.read(1), "extra unpruned records")
    full = np.stack(all_records)
    validate_times(full[:, 1], full[:, 0] == target, plan, 0)
    return full[np.r_[0, 1 + survivors]]


def references(path, base, stamp):
    selected = {}
    h = hashlib.sha256()
    count = 0
    with gzip.open(path, "rb") as f:
        for r in range(64):
            for s in range(8):
                for i in range(20):
                    head = f.read(255)
                    size = sum(b.bit_count() for b in head[85:170])
                    rest = f.read(255 * size)
                    require(size >= 85 and len(rest) == 255 * size, "rotation extent")
                    h.update(head)
                    h.update(rest)
                    count += size + 1
                    if r in (0, 27, 63):
                        phase = r // 9
                        n = sync(s)
                        _, target = labels(n, base[i])
                        plan = np.arange(680) % 8 == phase
                        selected[phase, n, i] = reduced(head + rest, target, plan)
        require(not f.read(1), "extra rotation paths")
    require(h.hexdigest() == stamp and len(selected) == 480, "rotation input")
    print("Checked prior archive", count, "paths and", len(selected), "shared inputs.", flush=True)
    return selected


def charge(group, target, plan):
    a, q, _ = group.transpose(1, 0, 2)
    times, guard, survivors = decode(group[0], target)
    require(len(a) == 1 + len(survivors), "missing or extra branches")
    flips = times[survivors]
    same = np.arange(680) <= flips[:, None]
    require(np.all((a[1:] == a[0]) | ~same), "action changed before observation")
    require(np.all((q[1:] == q[0]) | ~same), "premature reschedule")
    actual = a == target
    verdict = actual.copy()
    verdict[np.arange(1, len(q)), flips] = True
    failures = q & ~verdict
    # A failed check schedules exactly the next 16 steps, even across overlaps.
    sums = np.cumsum(failures, axis=1, dtype=np.int16)
    prev = np.zeros_like(sums)
    prev[:, 1:] = sums[:, :-1]
    prev[:, 17:] -= sums[:, :-17]
    require(np.array_equal(q, plan | (prev != 0)), "review clock")
    rank = q.cumsum(axis=1, dtype=np.int16)
    last = np.maximum.accumulate(np.where(failures, rank, -99), axis=1)
    count = q.sum(1) + (q & (rank <= last + 3)).sum(1)
    require(count[0] == len(times) + guard.sum(), "clean fee")
    # A corrected first error buys exactly three votes at that step.
    prices = count[0] + 3 - (guard.astype(int) + 1)
    prices[survivors] = count[1:]
    peak = max(int(prices.max()), int(count[0]) + int(guard.any()))
    return actual, verdict, flips, prices, peak, int(guard.sum())


def summarize(group, actual, flips, prices, peak, extra, cuts, other):
    hit = deadlines(actual, cuts)
    scores = (group[:, 2] == other).sum(1)
    examples = {}
    slow = lost = harmed = 0
    for j, attempt in enumerate(hit):
        late = any(old and not new for old, new in zip(hit[0], attempt, strict=True))
        down = scores[j] < scores[0]
        slow += int(late)
        lost += int(down)
        harmed += int(late or down)
        for key, needed in [("clean", j == 0 and 0 in attempt), ("late", late), ("hold", down)]:
            if needed and key not in examples:
                examples[key] = dict(
                    time=int(flips[j - 1]) if j else None,
                    prior=hit[0].tolist(),
                    observed=attempt.tolist(),
                    held=[int(scores[0]), int(scores[j])],
                )
    row = [
        len(prices),
        extra,
        len(flips),
        hit[0].tolist().count(0),
        slow,
        lost,
        harmed,
        int(hit.max()),
        peak,
        int(scores[0] - scores.min()),
    ]
    return row, examples


def rollup(rows):
    return [
        int(max(column) if j >= 7 else sum(column)) for j, column in enumerate(zip(*rows, strict=True))
    ]


def check_phase(rows, events):
    all_cases = [rollup(people) for people in zip(*rows, strict=True)]
    flags = bytearray(512)
    clean = harmed = funds = passed = 0
    for n, r in enumerate(all_cases):
        clean += int(bool(r[3]))
        harmed += int(bool(r[6]))
        funds += int(r[1] > r[0] // 4)
        if not (r[3] or r[6]) and r[1] <= r[0] // 4:
            passed += 1
            flags[n // 8] |= 1 << (n % 8)
    founders = [rollup(person) for person in rows]
    return dict(
        passed=passed,
        mask=flags.hex(),
        counts=dict(clean=clean, hurt=harmed, budget=funds),
        totals=rollup(founders),
        founders=founders,
        examples=events,
        table=hashlib.sha256(np.array(rows, dtype="<u2").tobytes()).hexdigest(),
    )


def extra_check(exe, lib, data, i, plan, group, y, actual, verdict):
    models, x, original = data
    j = (i + 10) % 20
    payload = b"".join(
        array.tobytes()
        for array in (models[i], x[i], y.astype("<u8"), x[j], original[j], plan.astype("u1"))
    )
    all_paths = subprocess.check_output([exe, "instant"], input=payload)
    require(np.array_equal(reduced(all_paths, y, plan), group), "complete replay")
    for idx, (a, q, hold) in enumerate(group):
        replay((lib, models[i], x[i], x[j], 0, a, q, verdict[idx], actual[idx], hold))
    return len(group)


def reconstruct(path, ref, data, base, exe, wanted):
    lib = exe.parent / "target/release/libtfcd_s1.so"
    h = hashlib.sha256()
    bills = hashlib.sha256()
    phases = {}
    checked = count = sample = 0
    with gzip.open(path, "rb") as f:
        for phase in TIMES:
            plan = np.zeros(680, bool)
            plan[phase::8] = True
            rows = []
            events = {}
            for i in range(20):
                other = base[(i + 10) % 20]
                current = []
                for n in range(4096):
                    cuts, y = labels(n, base[i])
                    clean = get_path(f, h)
                    _, _, needed = decode(clean, y)
                    group = np.stack([clean] + [get_path(f, h) for _ in needed])
                    count += len(group)
                    if (phase, n, i) in ref:
                        require(np.array_equal(group, ref.pop((phase, n, i))), "synchronous paths differ")
                    actual, verdict, flips, fees, peak, extra = charge(group, y, plan)
                    row, found = summarize(group, actual, flips, fees, peak, extra, cuts, other)
                    bills.update(fees.astype("<u2").tobytes())
                    if n % 64 == 17 and (n // 64) % 20 == i:
                        checked += extra_check(exe, lib, data, i, plan, group, y, actual, verdict)
                        sample += 1
                    for key, item in found.items():
                        if key not in events:
                            events[key] = dict(founder=i + 200, case=n, cuts=cuts, **item)
                    current.append(row)
                rows.append(current)
                print("Rebuilt", path.name, phase, 200 + i, count, flush=True)
            result = check_phase(rows, events)
            require(result == wanted["phases"][str(phase)], "score or fee mismatch")
            phases[str(phase)] = result
        require(not f.read(1) and not ref and sample == 192, "extent or coverage")
    print(
        "Verified",
        count,
        "retained paths,",
        sample,
        "full families,",
        checked,
        "separate replays.",
        flush=True,
    )
    return dict(trace=h.hexdigest(), costs=bills.hexdigest(), phases=phases)


def verify(ledgers, rotations, summary, parent):
    capacity = ROOT / "research/evidence/capacity.json"
    require(sha(ROOT / "research/INDEPENDENT_CUTS_PROTOCOL.md") == LOCK, "design")
    require(sha(parent) == BEFORE and sha(capacity) == CANDIDATES, "inputs")
    source = json.loads(capacity.read_bytes())["source"]
    prior = json.loads(parent.read_bytes())["layouts"]
    wanted = json.loads(summary.read_bytes())
    data = fixture()
    base = data[1][:, :, 1] > data[1][:, :, 0]
    got = {}
    with TemporaryDirectory() as tmp:
        for name, path, original in zip(("native", "dual64"), ledgers, rotations, strict=True):
            exe = compile_replay(Path(tmp), name)
            for key in ["actor", "control"]:
                require(
                    sha(exe.parent / "src" / (key + ".rs")) == source[name][key], "different controller"
                )
            ref = references(original, base, prior[name]["trace"])
            got[name] = reconstruct(path, ref, data, base, exe, wanted["layouts"][name])
            require(got[name] == wanted["layouts"][name], "trace or fees")
    common = {}
    for p in ("0", "3", "7"):
        a, b = [bytes.fromhex(layout["phases"][p]["mask"]) for layout in got.values()]
        common[p] = sum((left & right).bit_count() for left, right in zip(a, b, strict=True))
    require(
        wanted
        == dict(
            schema="tfcd.independent-cuts.v1",
            protocol=LOCK,
            rotation=BEFORE,
            fields=LABELS,
            layouts=got,
            common=common,
            passed=common["0"] == 4096,
        ),
        "joint results",
    )
    print("Rebuilt 24,576 groups, matched 960 synchronous inputs. Joint passes", common)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledgers", type=Path, nargs=2)
    cli.add_argument("rotations", type=Path, nargs=2)
    cli.add_argument("summary", type=Path)
    cli.add_argument("--parent", type=Path, default=ROOT / "research/evidence/rotation.json")
    args = cli.parse_args()
    verify(args.ledgers, args.rotations, args.summary, args.parent)
