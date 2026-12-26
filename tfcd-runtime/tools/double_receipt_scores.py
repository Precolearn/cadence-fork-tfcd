"""Audit the two-ballot corruption ledger, including every reachable second ballot site."""

import argparse
import gzip
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from double_receipt_eval import DRIVER, PARENT, PLAN, PRIMITIVES, PROGRAM, ROOT, SIZE, STUDY, mask
from double_receipt_records import COLUMNS, reduce_block
from fault_eval import demand, save
from issued_outcome_eval import BYTES
from single_fault_scores import SWITCHES, recoveries

from tfcd.artifacts import digest, fixture


def unpack(buffer, expected):
    raw = np.frombuffer(buffer, "u1").reshape(-1, SIZE)
    position = raw[:, :4].copy().view("<u2").astype(int) - 1
    demand(np.array_equal(position, expected), "unreachable or missing addresses")
    values = np.unpackbits(raw[:, 4:], axis=1, bitorder="little").reshape(-1, 7, 680).view(bool)
    return position, values


def singles(block):
    first = np.unpackbits(np.frombuffer(block[4 + 85 : 4 + 170], "u1"), bitorder="little")
    sites = np.flatnonzero(first)
    demand(len(sites) >= 218, "baseline schedule")
    times = np.repeat(sites, 2)
    expected = np.full((2 * len(sites) + 1, 2), -1, dtype=int)
    expected[1:, 0] = times
    expected[2::2, 1] = sites
    return unpack(block, expected)


def subsequent(base):
    # Each query in the already modified branch is eligible after the first fault.
    sites = np.flatnonzero(base[0, 1])
    second = base[1::2, 1] & (np.arange(680) > sites[:, None])
    outer, inner = np.nonzero(second)
    missing = int(np.count_nonzero((np.arange(680) > sites[:, None]) & base[0, 1] & ~second))
    pairs = np.column_stack((sites[outer], inner))
    demand(
        len(pairs) == len(sites) * (len(sites) - 1) // 2 - missing + np.count_nonzero(~base[0, 1, inner]),
        "schedule accounting",
    )
    return pairs, missing


def verify_ledger(pos, paths, base, label, phase, owner):
    sent, asked, held, used, replay, reported, training = paths.transpose(1, 0, 2)
    a, b = pos.T
    tick = np.arange(680)
    hit = sent == label
    x = a[:, None] == tick
    y = b[:, None] == tick
    demand(not np.any((x | y) & ~asked), "unasked fault")
    settled = asked & (tick < 676) & ~(x ^ y)
    claim = (hit ^ x) & settled
    demand(np.array_equal(claim, reported) and not np.any(replay & ~settled), "ballot source")
    demand(
        np.array_equal(used, settled & (replay == sent)) and np.array_equal(training, used & claim),
        "training rule",
    )
    fail = settled & ~reported
    expected = np.broadcast_to(mask("delayed", phase, owner).astype(bool), asked.shape).copy()
    for lag in (5, 6):
        expected[:, lag:] |= fail[:, :-lag]
    demand(np.array_equal(asked, expected), "adaptive schedule")
    # Until the most recent corrupt pair arrives this branch is identical to its immediate ancestor.
    # For two votes at one address the ancestor is the branch without any corruption.
    parent = np.where((b > a) & (a >= 0), 1 + 2 * np.cumsum(base[0, 1])[a] - 2, 0)
    last = np.maximum(a, b)
    before = tick <= last[:, None] + 4
    valid = last >= 0
    for column in (0, 1, 3, 4, 5, 6):
        visible = before if column < 2 else tick < last[:, None]
        demand(
            not np.any(valid[:, None] & visible & (paths[:, column] != base[parent, column])),
            "noncausal change",
        )
    overdue = last >= 676
    demand(np.array_equal(held[overdue], base[parent[overdue], 2]), "late retention")
    return hit


def run_lengths(hit):
    idx = np.arange(680, dtype=np.int16)
    boundary = np.maximum.accumulate(np.where(hit, idx, -1), axis=1)
    return np.max(idx - boundary, axis=1)


def status(hit):
    delay = recoveries(hit)
    drops = np.zeros_like(delay)
    stop = np.full(len(hit), 681)
    for j, t in enumerate(SWITCHES):
        x = np.pad(hit[:, t : t + 62].cumsum(1, dtype=np.int16), ((0, 0), (1, 0)))
        score = x[:, 20:] - x[:, :-20]
        late = (delay[:, j] == 0) | (delay[:, j] > 42)
        after = (np.arange(20, 63) > delay[:, j, None]) & (delay[:, j, None] > 0)
        lost = after & (score < 19)
        drops[:, j] = np.where(lost.any(1), np.argmax(lost, axis=1) + 20, 0)
        end = np.where(late, 42, drops[:, j])
        stop = np.minimum(stop, np.where(end > 0, t + end - 1, 681))
    return delay, drops, stop


def measure(pos, paths, base, y, target, phase, owner):
    a, b = pos.T
    hits = verify_ledger(pos, paths, base, y, phase, owner)
    last = np.maximum(a, b)
    code = np.where(
        a < 0,
        0,
        np.where(
            b < 0,
            1,
            np.where(
                a == b,
                2,
                3
                + np.minimum(
                    2,
                    np.searchsorted(SWITCHES, b, side="right")
                    - np.searchsorted(SWITCHES, a, side="right"),
                ),
            ),
        ),
    )
    new = (b >= 0) & ~base[0, 1, b]
    clean = base[0, 0] == y
    gap = clean.astype(int) - hits
    late = np.arange(680) >= last[:, None] + 5
    held = (base[0, 2] == target).sum() - (paths[:, 2] == target).sum(1)
    when, slips, end = status(hits)
    misses = ((when > 42) | (when == 0)).sum(1)
    losses = (slips > 0).sum(1)
    stop = np.where(end < 681, end, np.where(held > 0, 680, -1))
    i = np.arange(len(paths))
    invalid = (code == 2) & paths[i, 3, a]
    item = np.column_stack(
        (
            a,
            b,
            code,
            new,
            (last >= 0) & (last < 675),
            (last >= 0) & (last < 676),
            paths[:, 1].sum(1),
            paths[:, 3].sum(1),
            invalid,
            gap.sum(1),
            (gap * late).sum(1),
            (gap > 0).sum(1),
            run_lengths(hits),
            held,
            (paths[:, 2] != base[0, 2]).sum(1),
            ((paths[:, 0] != base[0, 0]) & late).any(1),
            misses,
            losses,
            misses > 0,
            (misses + losses) > 0,
            stop,
            held > 0,
            stop >= 0,
            when,
            slips,
        )
    )
    demand(item.shape == (len(paths), len(COLUMNS)), "width")
    return item


def compare_parent(prior, block, sizes):
    pieces = np.frombuffer(block, "u1").reshape(-1, SIZE)
    clean = pieces[:1, 4:].tobytes() + pieces[1::2, 4:].tobytes()
    demand(len(clean) == (1 + sizes[0]) * BYTES and prior.read(len(clean)) == clean, "single comparison")
    skip = (4 + sum(sizes[1:])) * BYTES
    demand(len(prior.read(skip)) == skip, "previous archive")


def metadata(folder, previous):
    ref = ROOT / "research/evidence/issued-outcome.json"
    demand(digest(STUDY) == PLAN and digest(ref) == PARENT, "plan")
    refdata = json.loads(ref.read_bytes())["inputs"]
    demand(
        digest(previous) == refdata["archive"]
        and digest(ROOT / "tools/issued_outcome.c") == PRIMITIVES
        and digest(ROOT / "tools/single_fault.c") == DRIVER,
        "primitives",
    )
    sources = {}
    for key in ("singles", "pairs"):
        item = json.loads((folder / (key + ".json")).read_bytes())
        demand(len(item["counts"]) == 80 and digest(folder / (key + ".gz")) == item["archive"], "archive")
        sources[key] = item
    raw = dict(
        schema="tfcd.double-ledger.v1",
        protocol=PLAN,
        parent=PARENT,
        program=digest(PROGRAM),
        driver=DRIVER,
        primitives=PRIMITIVES,
        groups=sources,
    )
    demand(raw == json.loads((folder / "double.json").read_bytes()), "manifest")
    return refdata, raw


def study(folder, previous):
    ref, raw = metadata(folder, previous)
    streams = raw["groups"]
    stamp = {name: hashlib.sha256() for name in streams}
    _, x, y = fixture()
    target = np.roll(np.argmax(x[:, :, :2], 2), -10, axis=0)
    results = []
    with ExitStack() as context:
        prior = context.enter_context(gzip.open(previous, "rb"))
        sources = {
            name: context.enter_context(gzip.open(folder / (name + ".gz"), "rb")) for name in streams
        }
        for i in range(80):
            phase, owner = divmod(i, 20)
            expected = streams["singles"]["counts"][i]
            block = sources["singles"].read(expected * SIZE)
            stamp["singles"].update(block)
            compare_parent(prior, block, ref["counts"][i])
            pos, base = singles(block)
            pairs, removed = subsequent(base)
            demand(len(pairs) == streams["pairs"]["counts"][i], "pair count")
            args = (base, y[owner], target[owner], phase, owner)
            tables = [measure(pos, base, *args)]
            for left in range(0, len(pairs), 512):
                required = pairs[left : left + 512]
                data = sources["pairs"].read(SIZE * len(required))
                stamp["pairs"].update(data)
                tables.append(measure(*unpack(data, required), *args))
            records = reduce_block(np.concatenate(tables))
            results.append(dict(phase=phase, founder=200 + owner, removed=removed, groups=records))
            print(
                phase,
                200 + owner,
                len(pairs),
                [v["sums"]["bad_case"] for v in records.values()],
                flush=True,
            )
        for name in streams:
            demand(
                not sources[name].read(1) and streams[name]["trace"] == stamp[name].hexdigest(), "trace"
            )
    return dict(
        schema="tfcd.double-receipt.v1", protocol=PLAN, inputs=raw, columns=list(COLUMNS), panels=results
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "previous", "output"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "output")
    save(args.output, study(args.folder, args.previous))
