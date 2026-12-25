"""Rebuild all rotations and independently replay selected native and dual64 branches."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_silence import recount, schedule_after
from check_single_fault import get_path, replay, validate_times
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture

DESIGN = "8d22abbd8aee0c2404debb6cb2f2ee8a51540b7eb71ce002074cfe47bbf21c46"
SOURCE = "094012b9c81ae97eac19a27d48d8f0ad5ed0ef571fee423a4a562d71c5bae1ae"
PIN = "624bc56ed3d30d7a4d73b39c1a698302758a7b805d8b105514330e9ff6eb7349"
KEYS = [
    "sites",
    "clean_late",
    "latest_by_42",
    "peak",
    "never_extra",
    "never_late",
    "never_hold",
    "never_either",
    "negative_extra",
    "negative_late",
    "negative_hold",
    "negative_either",
    "recent_extra",
    "recent_late",
    "recent_hold",
    "recent_either",
    "all_extra",
    "all_late",
    "all_hold",
    "all_either",
]


def construct(r, s, base):
    a, b = divmod(r, 8)
    plan = np.zeros(680, bool)
    plan[a::16] = True
    plan[8 + b :: 16] = True
    p = (s + 4) % 8
    times = [160 + s, 296 + p, 416 + p, 560 + s]
    truth = base.copy()
    truth[:, times[0] : times[1]] ^= True
    truth[:, times[2] : times[3]] ^= True
    return times, plan, truth


def deadlines(selected, times):
    elapsed = []
    for t in times:
        window = np.lib.stride_tricks.sliding_window_view(selected[:, t : t + 42], 20, axis=1)
        tally = window.sum(axis=-1)
        elapsed.append(np.where(tally.max(1) < 19, 0, (tally >= 19).argmax(1) + 20))
    return np.column_stack(elapsed)


def assess(right, q, kept, plan, times, sites, given):
    num, stats, peak, time_prices, unprotected = recount(plan, times, sites, right, q, given, kept)
    require(np.array_equal(stats[2], stats[4]), "recent v spacing")
    due = schedule_after(plan)
    reachable = [0]
    last = -1
    prior = []
    for k, t in enumerate(sites, 1):
        require(due[t] - last <= 16, "schedule upper bound")
        # In a first-error branch, a positive vote is visible precisely at a wrong action.
        if given[k, t] and all(prior[-3:]):
            reachable.append(k)
        prior.append(bool(given[0, t]))
        last = t
    hits = deadlines(right[reachable], times)
    victims = {}
    for index, k in enumerate(reachable):
        failed = hits[index] == 0
        flags = []
        if k == 0 and failed.any():
            flags.append("clean")
        if k and np.any(failed & (hits[0] != 0)):
            flags.append("late")
        if k and kept[k] < kept[0]:
            flags.append("hold")
        if k:
            require((k in unprotected) == bool(flags), "failed position")
        for label in flags:
            if label not in victims:
                item = dict(
                    time=None if k == 0 else int(sites[k - 1]),
                    prior=hits[0].tolist(),
                    observed=hits[index].tolist(),
                    held=[int(kept[0]), int(kept[k])],
                )
                victims[label] = (k, item)
    require(num == int(np.count_nonzero(hits[0])), "timely count")
    record = [len(sites), 4 - num, int(hits.max()), peak]
    for j in (0, 1, 2, 5):
        record.extend(stats[j, :4].tolist())
    return record, b"".join(v.to_bytes(2, "little") for v in time_prices), victims


def rebuild(path, lib, dataset, pool, submitted):
    models, x, original = dataset
    base = x[:, :, 1] > x[:, :, 0]
    trace = hashlib.sha256()
    costs = hashlib.sha256()
    rows = []
    examples = {}
    accepted = []
    total = replayed = 0
    with gzip.open(path, "rb") as f:
        for r in range(64):
            passes = 0
            for s in range(8):
                times, plan, truth = construct(r, s, base)
                if not s:
                    require(np.array_equal(truth, original), "original cuts")
                tasks = []
                sums = [0] * 20
                for i in range(20):
                    head = get_path(f, trace)
                    data = [head] + [get_path(f, trace) for _ in range(int(head[1].sum()))]
                    a, q, held = np.stack(data).transpose(1, 0, 2)
                    total += len(data)
                    right = a == truth[i]
                    sites, given = validate_times(q, right, plan, 0)
                    other = (i + 10) % 20
                    kept = (held == base[other]).sum(axis=1)
                    sample, charges, victims = assess(right, q, kept, plan, times, sites, given)
                    costs.update(charges)
                    for j, value in enumerate(sample):
                        if j in (2, 3):
                            sums[j] = max(sums[j], value)
                        else:
                            sums[j] += value
                    selected = set()
                    if i == (r + s) % 20:
                        selected.update([0, 1 + len(sites) // 2])
                    for key, (k, event) in victims.items():
                        if key not in examples:
                            selected.add(k)
                            examples[key] = dict(row=r, shift=s, founder=i + 200, **event)
                    for k in sorted(selected):
                        job = (lib, models[i], x[i], x[other], 0, a[k], q[k], given[k], right[k], held[k])
                        tasks.append(pool.submit(replay, job))
                replayed += sum(job.result() for job in tasks)
                require(sums == submitted["rows"][r * 8 + s], f"per-phase values {r} {s}")
                rows.append(sums)
                values = dict(zip(KEYS, sums, strict=True))
                if (
                    not values["clean_late"]
                    and not values["recent_either"]
                    and values["recent_extra"] <= values["sites"] // 4
                ):
                    passes += 1
            if passes == 8:
                accepted.append(r)
            print("Rechecked", r, passes, flush=True)
        require(not f.read(1), "extra bytes")
    passed = sum(1 for r in rows if not (r[1] or r[15]) and r[12] <= r[0] // 4)
    result = dict(
        rows=rows,
        qualified=accepted,
        passed=passed,
        trace=trace.hexdigest(),
        costs=costs.hexdigest(),
        examples=examples,
    )
    require(result == submitted, "clock record mismatch")
    print("Verified", total, "branches,", replayed, "separate native reruns.", flush=True)
    return result


def verify(ledgers, summary, workers):
    require(sha(ROOT / "research/ROTATION_PROTOCOL.md") == DESIGN, "frozen protocol")
    capacity = ROOT / "research/evidence/capacity.json"
    require(
        sha(capacity) == PIN and sha(ROOT / "research/evidence/silence.json") == SOURCE, "input chain"
    )
    reference = json.loads(capacity.read_bytes())["source"]
    data = fixture()
    submitted = json.loads(summary.read_bytes())
    records = {}
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=workers) as pool:
        for name, path in zip(("native", "dual64"), ledgers, strict=True):
            lib = compile_variant(Path(tmp), name)
            for k in ["actor", "control"]:
                require(sha(Path(tmp) / name / "src" / (k + ".rs")) == reference[name][k], "Rust sources")
            records[name] = rebuild(path, lib, data, pool, submitted["layouts"][name])
    common = [r for r in range(64) if all(r in part["qualified"] for part in records.values())]
    expected = dict(
        schema="tfcd.rotation.v1",
        protocol=DESIGN,
        capacity=PIN,
        parent=SOURCE,
        fields=KEYS,
        layouts=records,
        common=common,
        passed=common == list(range(64)),
    )
    require(expected == submitted, "cross-layout result")
    print("Confirmed both controllers and all 1,024 rows.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledgers", nargs=2, type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.ledgers, args.report, args.workers)
