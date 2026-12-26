"""Minimum scheduled repeat measurements with simultaneous, delayed, possibly faulty reports."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
from fault_eval import demand
from local_witness_scores import ROOT

from tfcd.artifacts import digest, write

PLAN = "dbf3730042337a1842f9eb33f0c633b40cd1246e0cb86e832cc1ed90dd43f221"
PARENT = "2a5cd7fcc2c1b5e10fe6c357e8c21f7d0e3b4009c65c1b018f86b8dcd3ea65f3"
SETUPS = {
    "compact": ([3] * 3, [0, 0, 3, 3, 3]),
    "spread": ([1, 2] * 3, [1, 2, 1, 2, 3]),
    "single": ([1, 2] * 3, [1, 2]),
    "missing": ([3] * 3, [0, 0, 3, 3, 3]),
    "early_single": ([1, 2] * 3, [0, 0, 3, 3, 3]),
    "middle": ([1, 2] * 3, [0, 2, 3, 3, 1]),
}
MODES = ("fixed", "zero", "one", "all")
FIELDS = ["paths", "alarm", "early", "wrong", "void", "unresolved", "correct", "by8", "latest"]


WITNESSES = tuple(f"paired-{i}" for i in range(36, 54))


def schedule(name):
    if name in WITNESSES:
        blocks = int(name.split("-")[1]) - 36
        slots = ([0, 0, 3, 3, 3] * blocks) + ([-1, -1, -1, 3, 3] * (18 - blocks)) + [-1, -1]
        singles = iter([1, 2] * 28)
        return np.array(
            [1, 2] * 3 + [0] * 18 + [next(singles) if x < 0 else x for x in slots], dtype="u1"
        )
    warm, repetition = SETUPS[name]
    active = [repetition[j % len(repetition)] for j in range(92)]
    result = warm + [0] * (24 - len(warm)) + active
    if name == "missing":
        result[26] = 2
    return np.array(result, dtype="u1")


def count(word):
    return (sum(int(j).bit_count() for j in word), sum(int(j == 3) for j in word))


def covers(word):
    return all(
        sum(bool(t & r) for t in word[j : j + 5]) >= 3 for j in range(len(word) - 4) for r in (1, 2)
    )


def robust(word):
    return all(
        sum(bool(t & (r if i < cut else 3 - r)) for i, t in enumerate(word[j : j + 5])) >= 3
        for j in range(len(word) - 4)
        for r in (1, 2)
        for cut in range(6)
    )


def frontier(pairs):
    smallest = 10**9
    answer = []
    for x, y in sorted(pairs):
        if y < smallest:
            answer.append([x, y])
            smallest = y
    return answer


def solve(n):
    # Any suffix only interacts with the previous four clocks.
    states = {(): [[0, 0]]}
    for _ in range(n):
        todo = {}
        for suffix, costs in states.items():
            for j in range(4):
                word = (*suffix, j)
                if robust(word):
                    possible = todo.setdefault(word[-4:], set())
                    possible.update((x + j.bit_count(), y + (j == 3)) for x, y in costs)
        states = {key: frontier(pairs) for key, pairs in todo.items()}
    return frontier(cost for records in states.values() for cost in records)


def short():
    results = []
    for n in range(1, 9):
        records = [count(w) for w in product(range(4), repeat=n) if robust(w)]
        front = frontier(records)
        demand(front == solve(n), "suffix enumeration")
        results.append([n, len(records), front])
    return results


def bad_rows(plan):
    # One compromised clock, not one independently compromised bit.
    locations = [(-1, 0)]
    for j, mask in enumerate(plan):
        for e in range(1, 4):
            if not (e & ~int(mask)):
                locations.append((j, e))
    rows = np.zeros((len(locations), len(plan)), "u1")
    ix, mask = zip(*locations, strict=True)
    rows[np.arange(len(rows)), ix] = mask
    return rows


def packed(value):
    return int.from_bytes(np.packbits(value, bitorder="little").tobytes(), "little")


def limits(plan, failed, start=24):
    """Only issued masks and observed failure reports, never identities or onset times.

    State holds all clean histories and all histories with at most one corrupted
    timestamp. A change may start immediately before the current measurement.
    The no-change explanation is included in each family while still possible.
    """
    rows, ticks = failed.shape
    mask = (1 << rows) - 1
    clean = [[mask, 0, 0, 0] for _ in range(4)]
    valid = [part.copy() for part in clean]
    age = np.zeros((4, rows), dtype="u1")
    for j in range(ticks):
        fits = [packed(failed[:, j] == (code & int(plan[j]))) for code in range(4)]
        good = [0] * 4
        for old in range(4):
            a, b = clean[old], valid[old]
            clear = a[0] if j >= start else 0
            kept = b[0] if j >= start else 0
            for mode in range(4):
                same = fits[old ^ mode]
                healthy = a[mode] | clear
                b[mode] = healthy | ((b[mode] | kept) & same)
                a[mode] = healthy & same
                good[mode] |= b[mode]
        for mode in range(4):
            data = (good[0] | good[mode]).to_bytes((rows + 7) // 8, "little")
            age[mode] += np.unpackbits(np.frombuffer(data, "u1"), count=rows, bitorder="little")
    return age.T.copy()


def classify(last, k, mode):
    order = np.sort(last.astype(int), axis=1)
    peak = order[:, -1]
    first = order[:, -2] + 4
    any_call = first < peak + 4
    wrong = any_call & (np.argmax(last, 1) != mode)
    void = peak < 116
    alarm = last[:, 0] < 116
    early = any_call & (first < k)
    if not mode:
        good = ~alarm
        pending = by8 = np.zeros_like(good)
    else:
        good = any_call & ~(wrong | void | early)
        pending = ~(any_call | void)
        by8 = good & (first <= k + 8)
    flags = np.column_stack((np.ones_like(good), alarm, early, wrong, void, pending, good, by8))
    timing = np.where(good & (mode != 0), first - k, -1)
    return [*flags.sum(0).tolist(), int(timing.max())]


def experiment(plan, errors, mode, lag, connected=True):
    starts = np.array([120]) if mode == 0 else np.arange(24, 112)
    profile = np.arange(116)[None, :] - starts[:, None]
    # Fixed action zero. In this binary task, failure means the answer was one.
    changes = ((profile >= 0) * (mode & 1)) | ((profile >= lag) * (mode & 2))
    if not connected:
        demand(mode == 3 and np.all(changes[:, -1] == 3), "live stream must change")
        changes = np.zeros_like(changes)
    old = np.arange(4, dtype="u1")[:, None, None]
    nominal = (old ^ changes.astype("u1")) & plan
    obs = (nominal[:, :, None] ^ errors).reshape(-1, 116)
    last = limits(plan, obs).reshape(4, len(starts), len(errors), 4)
    k = np.broadcast_to(starts[None, :, None], last.shape[:-1])
    correct = np.argmax(last, axis=-1) == mode
    if not connected:
        demand(
            np.array_equal(
                obs.reshape(4, len(starts), len(errors), 116),
                np.broadcast_to(((old & plan) ^ errors)[:, None], (4, len(starts), len(errors), 116)),
            ),
            "unlinked measurements",
        )
    if not lag and connected:
        demand(np.all(last[..., mode] == 116), "actual cause went missing")
    if mode:
        earliest = np.partition(last.astype(int), -2, axis=3)[..., 2] + 4
        on_time = correct & (earliest >= k) & (earliest <= k + 8) & (last[..., mode] == 116)
        robust = int(on_time.all(axis=2).sum())
    else:
        robust = int((last[..., 0] == 116).all(axis=2).sum())
    rows = classify(last.reshape(-1, 4), k.flatten(), mode)
    clean = classify(last[:, :, 0].reshape(-1, 4), k[:, :, 0].flatten(), mode)
    stamp = hashlib.sha256(obs.tobytes() + last.tobytes()).hexdigest()
    return dict(complete=robust, total=4 * len(starts), clean=clean, all=rows, trace=stamp)


def shortfall():
    word = schedule("missing")
    fixed = np.zeros(116, "u1")
    switched = word & 1
    switched[:24] = 0
    fixed[27] ^= 1
    switched[28] ^= 1
    demand(np.array_equal(switched[:29], fixed[:29]) and switched[29:].any(), "deadline collision")
    prefix = limits(word, np.stack([fixed, switched]))
    demand(np.all(prefix[:, :2] >= 29), "collision not recognized")
    return dict(
        old=0,
        changed_at=24,
        region=0,
        fixed_fault=27,
        changed_fault=28,
        received=switched[24:29].tolist(),
    )


def run():
    folder = ROOT / "research"
    demand(
        digest(folder / "PROBE_TIMING_PROTOCOL.md") == PLAN
        and digest(folder / "evidence/change-scope.json") == PARENT,
        "source",
    )
    optimal = [[ticket + 6, dual] for ticket, dual in solve(92)]
    out = {}
    for name in (*SETUPS, *WITNESSES):
        tape = schedule(name)
        errors = bad_rows(tape)
        item = {tag: experiment(tape, errors, mode, 0) for mode, tag in enumerate(MODES)}
        enough = robust(tape[24:].tolist())
        demand(enough == all(x["complete"] == x["total"] for x in item.values()), "schedule criterion")
        if name == "compact":
            item["late"] = experiment(tape, errors, 3, 2)
            # A non-transferring measurement has its own stable answers under either live rule.
            item["detached"] = experiment(tape, errors, 3, 0, False)
            demand(item["detached"]["all"][1] == 0, "spurious transfer")
        out[name] = dict(
            count=list(count(tape)),
            three_each=covers(tape[24:].tolist()),
            coverage=enough,
            faults=len(errors),
            cases=item,
        )
        print(name, count(tape), [item[w]["complete"] for w in MODES], flush=True)
    demand(
        frontier(tuple(x["count"]) for x in out.values() if x["coverage"]) == optimal,
        "frontier witnesses",
    )
    return dict(
        schema="tfcd.probe-timing.v1",
        protocol=PLAN,
        parent=PARENT,
        frontier=optimal,
        small=short(),
        labels=FIELDS,
        results=out,
        missing=shortfall(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    demand(not args.output.exists(), "output")
    write(args.output, run())
