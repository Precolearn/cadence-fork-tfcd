"""Verify outcome tapes by enumerating possible action pairs, and replay selected histories."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from capacity_build import compile_variant
from check_dispute_delay import read_block
from check_single_fault import BREAKS, base_mask, first_hit
from check_validity import ROOT, require, sha

from tfcd.artifacts import fixture
from tfcd.session import AuditSession

LIMITS = {"matched": (0, 1, 2), "atmost": (0, 1), "atleast": (1, 2), "unique": (1,), "copied": (0, 1, 2)}
WIDTH = 595


def possible(name, sent, success, replay):
    outcomes = {
        pair[int(replay)]
        for pair in product((0, 1), repeat=2)
        if pair[int(sent)] == success and sum(pair) in LIMITS[name]
    }
    if name == "copied":
        return int(success)
    return next(iter(outcomes)) if len(outcomes) == 1 else -1


def action(state, x, success):
    tick = state.next_tick
    due = 1 + 1000000 * tick
    result = state.observe(x, success, release_ns=due, entered_ns=due, stamp_ns=due + 10)
    require(not result.detached and (state.update() is None) == (tick == 0), "transition")
    return result


def replay(job):
    name, lib, model, x, held, blob, fault = job
    log = table(blob)[0]
    sent, _, target, used, _, _, _ = log
    core = AuditSession(model, library=lib, guarded=True)
    history = []
    reward = None

    def duplicate():
        if len(history) > 1:
            return AuditSession.restore(model, core.checkpoint(), library=lib)
        tmp = AuditSession(model, library=lib, guarded=True)
        if history:
            action(tmp, x[history[0]], None)
        return tmp

    for t, point in enumerate(x):
        actual = action(duplicate(), point, reward)
        require(actual.action == sent[t], "original action")
        if t < 4 or not log[1, t - 4] or t - 4 == fault:
            continue
        j = t - 4
        predicted = action(duplicate(), x[j], reward)
        require(predicted.action == log[4, j], "replay candidate")
        result = possible(name, sent[j], log[5, j], predicted.action)
        require(used[j] == (result != -1), "use")
        if result != -1:
            require(action(core, x[j], reward).action == predicted.action, "committed choice")
            reward = bool(result)
            history.append(j)
    require(len(history) == int(used.sum()), "applied")
    end = duplicate()
    context = action(end, held[0], reward).context
    snapshot = end.checkpoint()
    require(
        [end.recall(z, context) for z in held] == target.tolist() and end.checkpoint() == snapshot,
        "retention",
    )
    return 1


def table(body):
    raw = np.frombuffer(body, "u1").reshape(-1, 7, 85)
    return np.unpackbits(raw[:, :, ::-1], axis=2)[:, :, ::-1].astype(bool)


def check_ledger(paths, y, phase, i, name):
    actual, asked, _, kept, again, outcome, paid = paths.transpose(1, 0, 2)
    sites = np.flatnonzero(asked[0])
    faults = np.r_[-1, sites]
    require(len(faults) == len(paths), "positions")
    delivered = asked.copy()
    delivered[:, 676:] = False
    settled = delivered.copy()
    settled[np.arange(1, len(paths)), sites] = False
    success = settled & (actual == y)
    require(np.array_equal(outcome, success) and not (again & ~settled).any(), "settled reward")
    schedule = np.repeat(base_mask(phase, i, True)[None, :], len(paths), axis=0)
    rows, failed = np.where(settled & ~success)
    for wait in (5, 6):
        pending = failed + wait < 680
        schedule[rows[pending], failed[pending] + wait] = True
    require(np.array_equal(asked, schedule), "adaptive requests")
    prefix = np.arange(680) <= sites[:, None] + 4
    require(
        not ((actual[1:] != actual[0]) & prefix).any() and not ((asked[1:] != asked[0]) & prefix).any(),
        "order",
    )
    lut = np.array([possible(name, *bits) for bits in product((0, 1), repeat=3)])
    look = 4 * actual + 2 * success + again
    result = np.where(settled, lut[look], -1)
    require(np.array_equal(kept, result >= 0) and np.array_equal(paid, result == 1), "paired correction")
    # The visible history is the same if every unexecuted outcome is set to
    # the inferred value or to its opposite. Neither completion edits the receipt.
    missing = settled & (again != actual)
    equal = np.where(again == actual, success, paid)
    inverted = np.where(again == actual, success, ~paid)
    require(np.array_equal((equal != inverted) & kept, missing & kept), "counterfactual")
    return faults, delivered, settled, missing


def init():
    return dict(
        totals=Counter(),
        robust=0,
        sustained=0,
        peak=0,
        slowest=0,
        worst=0,
        examples=dict(first=[], late=[], drop=[]),
    )


def count(detail, trace, i, paths, ledger, y, target, base):
    fault, received, valid, different = ledger
    actions, asks, end, use, again, outcome, paid = paths.transpose(1, 0, 2)
    correct = actions == y
    times = first_hit(correct)
    slips = np.zeros(times.shape, bool)
    for j, start in enumerate(BREAKS[:-1]):
        good = (
            np.lib.stride_tricks.sliding_window_view(correct[:, start : start + 62], 20, axis=1).sum(
                axis=2
            )
            >= 19
        )
        slips[:, j] = ((~good) & np.logical_or.accumulate(good, axis=1)).any(axis=1)
    late = (times == 0) | (times > 42)
    detail["robust"] += int((~late.any(0)).sum())
    detail["sustained"] += int((~(late | slips).any(0)).sum())
    detail["slowest"] = max(detail["slowest"], int(times.max()))
    retained = 680 - np.count_nonzero(end != target, axis=1)
    fares = 2 * asks.sum(1, dtype=int)
    detail["peak"] = max(detail["peak"], int(fares.max()))
    labels = (
        "asked",
        "arrived",
        "settled",
        "kept",
        "different",
        "on_success",
        "on_failure",
        "inferred",
        "invalid",
        "positive",
        "answered",
    )
    data = [
        asks,
        received,
        valid,
        use,
        different,
        different & outcome,
        different & ~outcome,
        use & different,
        use & ((again != y) == paid),
        paid,
        correct,
    ]
    products = [np.count_nonzero(d, axis=1) for d in data]
    per = np.stack([fault, *times.T, slips.sum(1), retained, fares, *products], axis=1).astype("<i4")
    trace.update(per.tobytes())
    sums = dict(zip(labels, products, strict=True))
    sums.update(
        paths=np.ones(len(paths), int),
        any_difference=products[4] > 0,
        had_inference=products[7] > 0,
        misses=late.sum(1),
        late_paths=late.any(1),
        none=(times == 0).sum(1),
        slips=slips.sum(1),
        held=retained,
        lost=retained < retained[0],
        behind_unique=retained < base,
        deficit=np.maximum(base - retained, 0),
    )
    for key, column in sums.items():
        detail["totals"]["clean_" + key] += int(column[0])
        detail["totals"]["fault_" + key] += int(sum(column[1:]))
    e = detail["examples"]
    if not e["first"] and different.any():
        a, b = np.unravel_index(different.argmax(), different.shape)
        e["first"] = [200 + i, int(fault[a]), int(b), *paths[a, [0, 4, 5, 3, 6], b].astype(int).tolist()]
    if not e["late"] and late.any():
        a, b = np.unravel_index(late.argmax(), late.shape)
        e["late"] = [200 + i, int(fault[a]), int(b), int(times[a, b])]
    worst = int(retained[0] - retained.min())
    if worst > detail["worst"]:
        detail["worst"] = worst
        e["drop"] = [200 + i, int(fault[retained.argmin()]), int(retained[0]), int(retained.min())]


def unpack(stream, trace):
    first = stream.read(WIDTH)
    require(len(first) == WIDTH, "missing nominal")
    nominal = table(first)[0]
    n = int(nominal[1].sum())
    tail = stream.read(n * WIDTH)
    require(218 <= n <= 680 and len(tail) == n * WIDTH, "incomplete histories")
    data = first + tail
    trace.update(data)
    return data, table(data)


def select(sites):
    # First and last, and the closest previously queried item to each switch.
    return {0, 1, len(sites) - 1, *(int(np.abs(sites[1:] - s).argmin() + 1) for s in BREAKS[:-1])}


def verify(folder, previous, report, workers):
    require(1 <= workers <= 8, "workers")
    saved = json.loads(report.read_bytes())
    folder_log = json.loads((folder / "issued.json").read_bytes())
    parent = ROOT / "research/evidence/dispute-delay.json"
    expected = json.loads(parent.read_bytes())["inputs"]
    require(sha(previous) == expected["archive"], "parent")
    models, x, y = fixture()
    nominal = x[:, :, 1] > x[:, :, 0]
    truth = nominal.copy()
    truth[:, 160:300] ^= True
    truth[:, 420:560] ^= True
    require(np.array_equal(y, truth), "founder")
    history = hashlib.sha256()
    earlier = hashlib.sha256()
    counts = []
    panels = {}
    reviewed = 0
    archive = folder / "issued.gz"
    with (
        TemporaryDirectory() as temp,
        gzip.open(archive, "rb") as stream,
        gzip.open(previous, "rb") as reference,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for family in ("native", "dual64"):
            lib = compile_variant(Path(temp), family)
            for phase in range(4):
                block = {name: init() for name in LIMITS}
                stamps = {name: hashlib.sha256() for name in LIMITS}
                jobs = []
                tag = family + "/" + str(phase)
                for i in range(20):
                    hold = (i + 10) % 20
                    groups = {name: unpack(stream, history) for name in LIMITS}
                    sizes = [len(paths) - 1 for _, paths in groups.values()]
                    counts.append(sizes)
                    original = read_block(reference, earlier, sizes[3])
                    match = np.r_[0, 4 : len(original) : 4]
                    require(
                        np.array_equal(original[match, :4], groups["unique"][1][:, :4]),
                        "original decisions",
                    )
                    base = int((original[0, 2] == nominal[hold]).sum())
                    for name, (data, paths) in groups.items():
                        ledger = check_ledger(paths, truth[i], phase, i, name)
                        count(block[name], stamps[name], i, paths, ledger, truth[i], nominal[hold], base)
                        for j in sorted(select(ledger[0])):
                            chunk = data[WIDTH * j : WIDTH * (j + 1)]
                            args = name, lib, models[i], x[i], x[hold], chunk, int(ledger[0][j])
                            jobs.append(pool.submit(replay, args))
                for name, item in block.items():
                    item["passed"] = item["sustained"] == 80 and item["worst"] == 0
                    item["record"] = stamps[name].hexdigest()
                    require(item == saved["panels"][tag][name], tag + " " + name)
                panels[tag] = block
                reviewed += sum(job.result() for job in jobs)
                print("Verified", tag, reviewed, flush=True)
        require(
            not stream.read(1) and not reference.read(1) and earlier.hexdigest() == expected["trace"],
            "extent",
        )
    plan = sha(ROOT / "research/ISSUED_OUTCOME_PROTOCOL.md")
    require(
        folder_log
        == dict(
            schema="tfcd.issued-ledger.v1",
            protocol=plan,
            parent=sha(parent),
            driver=sha(ROOT / "tools/single_fault.c"),
            program=sha(ROOT / "tools/issued_outcome.c"),
            counts=counts,
            trace=history.hexdigest(),
            archive=sha(archive),
        ),
        "manifest",
    )
    require(
        saved
        == dict(
            schema="tfcd.issued-outcome.v1",
            protocol=plan,
            inputs=folder_log,
            main="matched",
            panels=panels,
        ),
        "report",
    )
    print("All histories and", reviewed, "API replays with paired action receipts verified.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "previous", "report"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
