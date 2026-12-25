"""Exhaust all permitted four-bit decisions before testing one frozen table on new permutations."""

import argparse
import gzip
import hashlib
import json
from fractions import Fraction
from math import lcm
from pathlib import Path

import numpy as np
from fault_eval import demand
from recipient_eval import ARMS, COLUMNS, ROOT, extract, result

from tfcd.artifacts import digest, write

PLAN = "598db44d6955800d7896dbaac836660f3283f253e2b64380284d23f015983726"
PRIOR = "8a905f09599edae8d15951d1b4865a1eb0f2bbfdb96a74b8a9f3ab52c58596f6"
EVIDENCE = ROOT / "research/evidence"
CONTROLS = {"H": 0, "CH": 65535, "direction": 65280, "actor": 43690, "donor": 52428, "local48": 61680}
STAGES = ("fit", "repeat", "new")
ORDER = ["passed", "nonnegative", "gain", "used", "person16", "lowest", "aligned"]


def keys(rows):
    c = rows[:, 13]
    return (
        (rows[:, 11] == c).astype(int)
        + 2 * (rows[:, 14] == c)
        + 4 * (rows[:, 15] == c)
        + 8 * (rows[:, 18] > 8)
    )


def collect(rows):
    _, side, rep, _, initial, world, phase, _, _, person, y, actor, local, c, *_ = rows.T
    demand(np.all(local != c) and np.all((actor == c) | (actor == local)), "disagreement")
    cell = side * 16 + initial * 8 + (rep - 9) % 24 // 3
    code = keys(rows)
    gain = np.where(y == c, 1, -1)
    demand(
        np.array_equal((actor == c) * gain, (actor == y).astype(int) - (local == y)), "actor reference"
    )
    cells = np.zeros((32, 5, 16), dtype=np.int64)
    np.add.at(cells, (cell, world, code), gain)
    back = world == 3
    together = back & (phase == 1)
    np.add.at(cells[:, 4], (cell[together], code[together]), gain[together])
    people = np.zeros((30, 16), dtype=np.int64)
    np.add.at(people, (person[back] - 1, code[back]), gain[back])
    counts = np.zeros((32, 30, 3, 16), dtype=np.int64)
    reward = np.zeros_like(counts)
    idx = (cell[back], person[back] - 1, phase[back], code[back])
    np.add.at(counts, idx, 1)
    np.add.at(reward, idx, gain[back])
    uses = counts.sum(axis=(0, 1, 2))
    demand(np.array_equal(people.sum(0), cells[:, 3].sum(0)), "return reconciliation")
    advantage = [Fraction() for _ in range(16)]
    for n, d in zip(counts.reshape(-1, 16), reward.reshape(-1, 16), strict=True):
        size = int(n.sum())
        if size:
            total = int(d.sum())
            for j in np.flatnonzero(n):
                advantage[j] += int(d[j]) - Fraction(total * int(n[j]), size)
    return cells, people, uses, advantage


def necessary(cells, people):
    matrix = np.concatenate([cells[:, :4].reshape(-1, 16), people])
    allowed = np.ones(16, bool)
    proof = []
    while True:
        for number, row in enumerate(matrix):
            if not np.any((row > 0) & allowed) and np.any((row < 0) & allowed):
                remove = (row < 0) & allowed
                proof.append([number, np.flatnonzero(remove).tolist()])
                allowed[remove] = False
                break
        else:
            break
    return dict(
        eliminated=proof,
        remaining=np.flatnonzero(allowed).tolist(),
        upper=int(np.maximum(0, people.sum(0)[allowed]).sum()),
    )


def enumerate_tables(stats):
    cells, people, uses, advantage = stats
    unit = lcm(*(v.denominator for v in advantage))
    margin = [0]
    for v in advantage:
        weight = int(v * unit)
        margin.extend([value + weight for value in margin])
    digest_table = hashlib.sha256()
    parts = []
    matrix = np.vstack([cells.reshape(-1, 16), people, uses])
    for i in range(0, 65536, 1024):
        active = (np.arange(i, i + 1024)[:, None] >> np.arange(16)) & 1
        values = active @ matrix.T
        group = values[:, :160].reshape(-1, 32, 5)
        gains = values[:, 160:190]
        count = ((group[:, :, :4].min(2) >= 0) & (group[:, :, 4] > 0)).sum(1)
        parts.append(
            np.column_stack(
                [
                    count,
                    (gains >= 0).sum(1),
                    gains.sum(1),
                    values[:, -1],
                    gains[:, 15],
                    gains.min(1),
                    group[:, :, 4].sum(1),
                ]
            )
        )
        digest_table.update(values.astype("<i4").tobytes())
    digest_table.update((" ".join(map(str, [unit, *margin])) + "\n").encode("ascii"))
    return np.vstack(parts), margin, unit, digest_table.hexdigest()


def rank(totals):
    return int(
        np.lexsort((-np.arange(65536), -totals[:, 3], totals[:, 2], totals[:, 1], totals[:, 0]))[-1]
    )


def row_detail(stats, totals, margin, unit, number):
    cells, people, _, _ = stats
    key = (number >> np.arange(16)) & 1
    exact = Fraction(margin[number], unit)
    return dict(
        mask=number,
        summary=totals[number].tolist(),
        people=(people @ key).tolist(),
        by_cell=(cells @ key).tolist(),
        above=[exact.numerator, exact.denominator],
    )


def report(stats, frozen):
    totals, margin, unit, stamp = enumerate_tables(stats)
    passed, protected, gain = totals[:, :3].T
    all_groups = passed == 32
    safe = all_groups & (protected == 30)
    strong = safe & (gain >= gain[-1])
    eligible = strong & np.array([v > 0 for v in margin])
    forced = necessary(stats[0], stats[1])
    capacity = sum(1 << j for j in forced["remaining"])
    numbers = np.arange(65536)
    demand(not (numbers[safe] & ~capacity).any() and (gain[safe] <= forced["upper"]).all(), "veto proof")

    def limits(which):
        stages = [which, which & all_groups, which & safe, which & strong, which & eligible]
        maxima = gain[safe & which]
        return dict(
            counts=[int(s.sum()) for s in stages],
            best=int(passed[which].max()),
            ceiling=int(maxima.max()) if len(maxima) else None,
        )

    details = {
        k: row_detail(stats, totals, margin, unit, v) for k, v in {**CONTROLS, "frozen": frozen}.items()
    }
    return dict(
        trace=stamp,
        controls=details,
        all=limits(numbers >= 0),
        coarse=limits(numbers % 257 == 0),
        veto=forced,
        passed=bool(eligible[frozen]),
    ), set(numbers[eligible].tolist())


def prior(path):
    src = EVIDENCE / "recipient.json"
    demand(
        digest(ROOT / "research/BORROW_TABLE_PROTOCOL.md") == PLAN and digest(src) == PRIOR, "fixed study"
    )
    ref = json.loads(src.read_bytes())
    with gzip.open(path, "rb") as f:
        data = f.read(38641 * 19 + 1)
    demand(
        hashlib.sha256(data).hexdigest() == ref["disputes"] and len(data) == 38641 * 19, "prior record"
    )
    parent = EVIDENCE / "confirmation-repeat.json"
    demand(
        digest(parent) == ref["parent"] and result(data, json.loads(parent.read_bytes())) == ref["views"],
        "recipient cross-check",
    )
    return ref, np.frombuffer(data, "u1").reshape(-1, len(COLUMNS))


def locked(rows):
    frozen = {}
    for i, name in enumerate(ARMS):
        data = collect(rows[(rows[:, 0] == i) & (rows[:, 2] < 33)])
        values, _, _, stamp = enumerate_tables(data)
        number = rank(values)
        frozen[name] = dict(table=number, trace=stamp, summary=values[number].tolist())
    return dict(protocol=PLAN, source=PRIOR, selected=frozen)


def compute(archive, har, folder):
    ref, old = prior(archive)
    demand(digest(har) == ref["har"], "HAR")
    folder.mkdir(parents=True, exist_ok=False)
    lock = locked(old)
    write(folder / "selection.json", lock)
    print("Frozen before replay", lock["selected"], flush=True)
    fresh, trace = extract(har, folder, range(57, 81))
    with (
        (folder / "opportunities.bin.gz").open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as archive_file,
    ):
        archive_file.write(fresh)
    new = np.frombuffer(fresh, "u1").reshape(-1, 19)
    demand(np.all((new[:, 2] >= 57) & (new[:, 2] <= 80)), "test repetitions")
    combined = np.vstack((old, new))
    outputs = {}
    for arm, name in enumerate(ARMS):
        number = lock["selected"][name]["table"]
        views = {}
        intersection = None
        for j, key in enumerate(STAGES):
            part = combined[(combined[:, 0] == arm) & ((combined[:, 2] - 9) // 24 == j)]
            view, full = report(collect(part), number)
            views[key] = view
            intersection = full if intersection is None else intersection & full
            if j == 0:
                demand(view["trace"] == lock["selected"][name]["trace"], "selection drift")
            if j < 2:
                parent = ref["views"][name + ("/known" if j == 0 else "/fresh")]
                for control in ("CH", "direction", "actor", "donor", "local48"):
                    ix = ref["methods"].index(control)
                    detail = view["controls"][control]
                    original = parent["windows"]["return"]
                    demand([v[ix] for v in original["people"]] == detail["people"], "person")
                    demand(detail["summary"][0] == parent["passed"][ix], "batches")
                    n, d, r = original["methods"][ix]
                    demand(
                        detail["summary"][2:4] == [d, n]
                        and round(1000 * Fraction(*detail["above"])) == r,
                        "prior totals",
                    )
        outputs[name] = dict(
            table=number, stages=views, intersection=len(intersection), passed=views["new"]["passed"]
        )
    return dict(
        schema="tfcd.borrow-table.v1",
        protocol=PLAN,
        recipient=PRIOR,
        har=ref["har"],
        selection=digest(folder / "selection.json"),
        ticks=15360 * 680,
        streams=15360,
        events=len(new),
        disputes=hashlib.sha256(fresh).hexdigest(),
        trace=trace,
        fields=ORDER,
        layouts=outputs,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prior", type=Path)
    cli.add_argument("har", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    write(args.folder / "borrow-table.json", compute(args.prior, args.har, args.folder))
