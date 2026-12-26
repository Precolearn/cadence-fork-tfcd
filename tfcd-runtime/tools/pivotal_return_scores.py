"""Recover the ideal delayed action sequence without pre-decision labels."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fault_eval import demand, save
from first_risk_scores import act, sequences, source
from frozen_forecasts import FIRST, ROOT, faults, inputs, propose

from tfcd.artifacts import digest

PLAN = "86fcf184130db3d89ebd2b5c03fde1209bfcfbb0e1c53f4c638b0d0ee952beb4"
PARENT = "8cda3251268c4993bfe139937a1b2297ad5c12d518a757f5d65694e85b62a9d5"
PROGRAM = ROOT / "tools/pivotal_return.c"
BUILT = "cf14b84cd2ba86eafca7b54b51f2f078c5c740a69605d5090ca1efe940cce558"
METHODS = ("first", "line")
MAXIMA = {"peak", "burst", "clean_peak", "clean_burst", "growth"}


def build(binfile):
    demand(not binfile.exists() and digest(PROGRAM) == BUILT, "C source")
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O3",
            str(PROGRAM),
            "-o",
            str(binfile),
        ],
        check=True,
    )


def restore(binary, items):
    payload = bytearray()
    for _, _, _, _, y, opts, _ in items:
        demand(20 < len(y) <= 127 and 2 <= len(opts) <= 12, "shape")
        payload.extend([len(y), len(opts), *y])
        for v in opts:
            demand(len(v) == len(y), "size")
            payload.extend(v)
    records = subprocess.run([str(binary)], input=payload, stdout=subprocess.PIPE, check=True).stdout
    offset = 0
    for item in items:
        n = len(item[4])
        length = (n + 1) * 4 * n
        matrix = np.frombuffer(records, dtype=np.uint8, count=length, offset=offset).reshape(
            n + 1, 2, 2, n
        )
        offset += length
        yield item, matrix
    demand(offset == len(records), "unexpected trailer")


def verify_clock(steps):
    n = steps.shape[1]
    demand(not np.any((steps != 0) & (steps < np.arange(n) + 5)) and steps.max() < n, "causality")


def accounting(y, h, moves, due):
    """Audit every reachable lie, including the first follow-up on every clean path."""
    n = len(y)
    verify_clock(due)
    target = moves[0]
    different = moves[1:] != target
    changed = different.any(axis=1)
    first = np.where(changed, different.argmax(axis=1), 0)
    demand(
        np.array_equal(first, due[0]) and np.array_equal(first, np.diag(due[1:])),
        "pivotal correspondence",
    )
    ids = np.arange(n)
    # A false ordinary reply leads to agreement with every record except its own.
    ordered = due[1:].astype(int) * n + ids
    halt = first.astype(int) * n + ids
    queried = (due[1:] != 0) & ((~changed[:, None]) | (ordered <= halt[:, None]))
    demand(np.array_equal(np.diag(queried), changed), "discoverability")
    costs = queried.sum(1) + changed
    # At the split, two possible worlds disagree on today's action. A third
    # reply restores the true one. There is no earlier output divergence.
    switch = np.where(changed[:, None] & (ids >= first[:, None]), target, moves[1:])
    demand(np.all(switch == target), "restored actions")
    checks = np.flatnonzero(changed)
    clean = len(checks)
    base_burst = int(np.bincount(first[changed], minlength=n).max())
    peak = max(clean + int(clean > 0), int(costs.max()))
    # Flatten (scenario, time) to count all follow-ups on the same clock.
    row, col = np.nonzero(queried)
    timing = np.concatenate((row * n + due[1:][row, col], checks * n + first[changed]))
    burst = max(base_burst + int(clean > 0), int(np.bincount(timing, minlength=1).max()))
    before = int(changed[:FIRST].sum())
    unused = int(np.count_nonzero(changed & (target == 0)))
    err = np.asarray(h) != y
    gains = np.where(target, np.where(err, 1, -1), 0)
    demand(np.cumsum(gains).min() >= -1 and peak <= n - 4, "score or fee")
    return dict(
        size=n - FIRST,
        score=n - FIRST - int(err[FIRST:].sum()) + int(gains.sum()),
        changes=int(target.sum()),
        cases=n + 1 + clean,
        asked=clean,
        active=int(bool(clean)),
        warm=before,
        unused=unused,
        missed=int(unused > 0),
        worst=peak,
        peak=peak,
        burst=burst,
        clean_peak=clean,
        clean_burst=base_burst,
        blind=n - 5,
        blind_worst=n - 4,
        no_clean=int(not clean and peak > 0),
        invisible=int(costs[~changed].max()),
        growth=peak - clean,
    )


def item_stats(item, matrix):
    tag, model, i, who, y, opts, _ = item
    n = len(y)
    h = opts[1]
    mistakes = faults(y, opts)
    offer = [opts[propose(mistakes[t - 4])][t] for t in range(FIRST, n)]
    view = {}
    for k, rule in enumerate(METHODS):
        chosen = act(h[FIRST:], offer, y[FIRST:].__getitem__, rule)
        actual = [0] * FIRST + [int(a != b) for a, b in zip(chosen, h[FIRST:], strict=True)]
        moves, due = matrix[:, k, 0, :], matrix[:, k, 1, :]
        demand(moves[0].tolist() == actual and not moves[:, :FIRST].any(), "true trajectory")
        view[rule] = accounting(y, h, moves, due)
    return model + "/" + tag.split("/")[1], bytes([i, who, n]), view


def panel(binary, items, prior):
    marks = {}
    cells = {}
    for item, matrix in restore(binary, items):
        key, ident, stats = item_stats(item, matrix)
        group = cells.setdefault(key, {name: Counter() for name in METHODS})
        sign = marks.setdefault(key, hashlib.sha256())
        sign.update(ident)
        sign.update(matrix.tobytes())
        for rule, r in stats.items():
            dest = group[rule]
            for field, value in r.items():
                if field in MAXIMA:
                    dest[field] = max(value, dest[field])
                else:
                    dest[field] += value
    for key, group in cells.items():
        for rule in METHODS:
            demand(group[rule]["score"] == prior[key]["methods"][rule][0], "clean reference")
        group["trace"] = marks[key].hexdigest()
    return cells


def score(har, folder):
    prior = ROOT / "research/evidence/false-return.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/PIVOTAL_RETURN_PROTOCOL.md") == PLAN,
        "protocol",
    )
    ref = json.loads(prior.read_bytes())
    _, groups = inputs(folder)
    data = source(har)
    cells = {}
    with TemporaryDirectory(prefix="tfcd-pivotal-") as tmp:
        exe = Path(tmp) / "pivotal"
        build(exe)
        for label, rows in groups.items():
            items = [item for item in sequences(data, rows, label) if item[0].startswith("full/")]
            cells[label] = panel(exe, items, ref["cells"][label])
            print(label, cells[label]["native/file"]["first"]["worst"], flush=True)
    return dict(
        schema="tfcd.pivotal-return.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=ref["ledger"],
        program=BUILT,
        har=digest(har),
        primary="first",
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.output, score(args.har, args.folder))
