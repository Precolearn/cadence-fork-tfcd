"""Six frozen transfer trials, with separate draw identities for every held-out panel."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from disjoint_eval import banks
from fault_eval import demand
from identity_cost_eval import SOURCE
from recipient_eval import ROOT, extract
from wear_transfer_eval import BASELINE, split
from window_identity_eval import SHA, parse

from tfcd.artifacts import digest, write

PLAN = "8bc5f735239133cd5d549883becf24d32a6a9cb5e2b503c89692849cf3f1e3e7"
TRIALS = {
    "har-345": ("har", 345, 336, 30),
    "har-369": ("har", 369, 360, 30),
    "phone": ("phone", 33, 0, 30),
    "watch": ("watch", 33, 0, 30),
    "phone-new": ("phone", 33, 0, 21),
    "watch-new": ("watch", 33, 0, 21),
}


def other(data):
    x, y, p, keep = data
    demand(set(p[keep & (p >= 1630)]) == set(range(1630, 1651)), "other people")
    parts = []
    for start in (1631, 1630):
        ids = np.concatenate([np.flatnonzero((p == k) & keep) for k in range(start, 1651, 2)])
        demand(
            len(np.unique(p[ids])) in (10, 11) and np.bincount(y[ids], minlength=2).min() >= 340, "supply"
        )
        parts.append((x[ids], y[ids], p[ids] - 1629))
    return parts


def capture(har, wisdm, folder):
    demand(
        digest(ROOT / "research/QUALIFIED_CHECK_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/borrow-credit.json") == BASELINE
        and digest(har) == SOURCE,
        "panel",
    )
    folder.mkdir(parents=True, exist_ok=False)
    data = parse(wisdm)
    selection = dict(protocol=PLAN, prior=BASELINE, har=SOURCE, wisdm=SHA)
    write(folder / "selection.json", selection)
    records = {}
    for name, (sensor, first, offset, size) in TRIALS.items():
        print("Starting", name, flush=True)
        if sensor == "har":
            source, reader = har, banks
        else:
            source, reader = data[sensor][0], (split if size == 30 else other)
        place = folder / name
        place.mkdir()
        tape, stamp = extract(source, place, range(first, first + 24), origin=offset, loader=reader)
        demand(len(tape) % 19 == 0, "event rows")
        with (
            (folder / (name + ".bin.gz")).open("xb") as out,
            gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as f,
        ):
            f.write(tape)
        records[name] = dict(
            draws=[first, first + 23],
            origin=offset,
            population=size,
            streams=15360,
            ticks=10444800,
            wire=stamp,
            disputes=hashlib.sha256(tape).hexdigest(),
            events=len(tape) // 19,
        )
    write(folder / "trace.json", dict(selection=selection, trials=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "wisdm", "folder"):
        parser.add_argument(field, type=Path)
    capture(**vars(parser.parse_args()))
