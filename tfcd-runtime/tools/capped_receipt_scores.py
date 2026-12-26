"""Bound follow-up traffic on a clock, with at most one wrong vote in all."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fault_eval import demand, save
from first_risk_scores import sequences, source
from frozen_forecasts import ROOT, inputs

from tfcd.artifacts import digest

PLAN = "9bc6670750d646dbc26edaa514ddf4489c82c2b7e702c86ead1e30290e3aaae9"
PARENT = "09424fe2dac5085e5325e00ee56557db684adc9f1f962fe57aec58c9bbfc79de"
PROGRAM = ROOT / "tools/capped_receipt.c"
BUILT = "67a42c175f73c176f191ff2b38d751219141e1508f00f0648880504fd3ba6aa3"
LOCKS = ("never", "first_loss", "spent", "open")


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
        length = (n - 4) * 6 * n
        matrix = np.frombuffer(records, dtype=np.uint8, count=length, offset=offset).reshape(n - 4, 6, n)
        offset += length
        yield item, matrix
    demand(offset == len(records), "unexpected trailer")


def last_state(take, missing):
    ix = np.flatnonzero(take)
    if not ix.size:
        return "never"
    end = len(take) - 5
    if ix[0] < end and not missing[ix[0]]:
        return "first_loss"
    if ix[-1] >= end:
        return "open"
    return "spent" if 2 * int(missing[ix].sum()) == len(ix) else "open"


def stats(matrix, missing, b):
    moves, due = matrix[:, 0], matrix[:, 1]
    steps = matrix[:, 2 * (b - 1)].astype(int)
    raw = matrix[:, 2 * (b - 1) + 1]
    slot = raw & 3
    urgent = raw > 3
    asked = steps > 0
    n = len(missing)
    times = np.arange(n)
    demand(np.all(asked == (slot > 0)) and raw.max() <= 7 and slot.max() <= b, "slots")
    demand(not np.any(asked & ((steps < times + 5) | (steps >= n))), "receipt")
    demand(not np.any((due > 0) & (~asked | (steps > due))), "late")
    demand(np.array_equal(urgent, asked & (steps == due)) and not np.any(urgent & (slot == b)), "reserve")
    # A bad ordinary ballot i: follow that tape through its first split.
    clock = steps[1:].diagonal()
    at = slot[1:].diagonal()
    split = clock > 0
    closes = clock + (at == b)
    demand(not np.any(closes >= n), "end")
    recorded = np.where(split[:, None] & (times >= closes[:, None]), moves[0], moves[1:])
    demand(np.all(recorded == moves[0]), "wrong action")
    demand(np.array_equal(due[0, : n - 5], (moves[1:] != moves[0]).argmax(axis=1)), "reverse")
    limit = clock * 4 + at
    signed = steps[1:] * 4 + slot[1:]
    paid = asked[1:] & (~split[:, None] | (signed <= limit[:, None]))
    demand(np.array_equal(paid.diagonal(), split), "split")
    counts = paid.sum(1) + split
    lens = np.nonzero(paid)
    clock_ids = np.concatenate((lens[0] * n + steps[1:][lens], np.flatnonzero(split) * n + closes[split]))
    # A false second vote can only hit a scheduled question on the clean path.
    # The last such question realizes the largest total cost of this type.
    clean = int(asked[0].sum())
    worst = max(clean + int(clean > 0), int(counts.max()))
    burst = max(
        int(np.bincount(clock_ids, minlength=1).max()), min(b, int(slot[0].max()) + 1) if clean else 0
    )
    demand(burst <= b and worst <= n - 4 and not np.any((slot[0] == b) & (steps[0] == n - 1)), "capacity")
    return dict(
        people=1,
        score=int((moves[0, 20:] == missing[20:]).sum()),
        cases=1 + n + clean,
        asked=clean,
        blind=n - 5,
        pivotal=int(np.count_nonzero(due[0])),
        urgent=int(urgent[0].sum()),
        early=int((asked[0] & ~urgent[0]).sum()),
        unused=int((asked[0] & (due[0] == 0)).sum()),
        worst=worst,
        burst=burst,
        max_person=worst,
        clean_peak=int(slot[0].max()),
        split_ordinary=int(split.sum()),
        delay_ordinary=int((at == b).sum()),
        delay_extra=int((slot[0] == b).sum()),
        no_saving=int(clean == n - 5),
        carry=int(np.any((at == b) | (slot[0, : n - 5] == b))),
    )


def panel(binary, items, ref):
    out = {}
    signs = {}
    for item, matrix in restore(binary, items):
        tag, name, i, person, y, opts, _ = item
        key = name + "/" + tag.split("/")[1]
        panel = out.setdefault(
            key, {str(b): {group: Counter() for group in (*LOCKS, "all")} for b in (2, 3)}
        )
        mark = signs.setdefault(key, hashlib.sha256())
        mark.update(bytes((i, person, len(y))))
        mark.update(matrix.tobytes())
        missing = np.array(y) != opts[1]
        state = last_state(matrix[0, 0], missing)
        for b in (2, 3):
            row = stats(matrix, missing, b)
            for kind in ("all", state):
                dst = panel[str(b)][kind]
                for k, v in row.items():
                    if k in ("burst", "max_person", "clean_peak"):
                        dst[k] = max(dst[k], v)
                    else:
                        dst[k] += v
    for key, table in out.items():
        for b in ("2", "3"):
            group = table[b]["all"]
            base = ref[key]["first"]
            demand(
                group["score"] == base["score"]
                and group["pivotal"] == base["asked"]
                and group["blind"] == base["blind"],
                "prior",
            )
        table["trace"] = signs[key].hexdigest()
    return out


def score(har, folder):
    prior = ROOT / "research/evidence/pivotal-return.json"
    demand(
        digest(prior) == PARENT and digest(ROOT / "research/CAPPED_RECEIPT_PROTOCOL.md") == PLAN,
        "protocol",
    )
    ref = json.loads(prior.read_bytes())
    _, groups = inputs(folder)
    data = source(har)
    cells = {}
    with TemporaryDirectory(prefix="tfcd-capped-") as tmp:
        exe = Path(tmp) / "capped"
        build(exe)
        for label, rows in groups.items():
            items = [item for item in sequences(data, rows, label) if item[0].startswith("full/")]
            cells[label] = panel(exe, items, ref["cells"][label])
            print(label, cells[label]["native/file"]["2"]["all"], flush=True)
    return dict(
        schema="tfcd.capped-receipt.v1",
        protocol=PLAN,
        parent=PARENT,
        ledger=ref["ledger"],
        har=digest(har),
        program=BUILT,
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "folder", "output"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    save(args.output, score(args.har, args.folder))
