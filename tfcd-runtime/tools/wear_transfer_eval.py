"""Apply the frozen paid-decision comparison to the two existing WISDM sensor sources."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
from fault_eval import demand
from recipient_eval import ROOT, extract
from window_identity_eval import DEVICES, SHA, parse

from tfcd.artifacts import digest, write

PLAN = "2451c8260566beff22d31adb82de3a1b1804ed475d272b58254eeaad85a00258"
BASELINE = "52c082af2472d8c29436a5f18f33f6eb5af268283a2f4c59e50cd5ca2efcfd69"


def split(rows):
    x, y, p, keep = rows
    demand(set(p[keep]) >= set(range(1600, 1630)), "missing subject")
    groups = []
    for first in (1601, 1600):
        owners = range(first, 1630, 2)
        idx = np.concatenate([np.flatnonzero(keep & (p == person)) for person in owners])
        demand(np.bincount(y[idx], minlength=2).min() >= 340, "sparse source")
        groups.append((x[idx], y[idx], p[idx] - 1599))
    return groups


def capture(wisdm, folder):
    demand(
        digest(ROOT / "research/WEAR_TRANSFER_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/borrow-credit.json") == BASELINE,
        "predeclared transfer",
    )
    folder.mkdir(parents=True, exist_ok=False)
    data = parse(wisdm)
    devices = {}
    for device in DEVICES:
        directory = folder / device
        directory.mkdir()
        print("Starting", device, flush=True)
        rows = data[device][0]
        raw, wire = extract(rows, directory, range(9, 33), loader=split)
        demand(len(raw) % 19 == 0, "incomplete events")
        with (
            (folder / (device + ".bin.gz")).open("xb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as stream,
        ):
            stream.write(raw)
        devices[device] = dict(
            wire=wire,
            streams=15360,
            ticks=10444800,
            events=len(raw) // 19,
            counts=[np.bincount(bits).tolist() for _, bits, _ in split(rows)],
            disputes=hashlib.sha256(raw).hexdigest(),
        )
    write(
        folder / "trace.json",
        dict(protocol=PLAN, prior=BASELINE, source=SHA, draws=[9, 32], devices=devices),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wisdm", type=Path)
    parser.add_argument("folder", type=Path)
    capture(**vars(parser.parse_args()))
