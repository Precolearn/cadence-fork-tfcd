"""Collect held-out pairs of worlds for the per-recipient cost lower bound."""

import argparse
import gzip
import hashlib
from pathlib import Path

from fault_eval import demand
from recipient_eval import ROOT, extract

from tfcd.artifacts import digest, write

PROTOCOL = "e024394031250426a1cf506935429434ba27aef41107ea545b2fe58940df4034"
PARENT = "52c082af2472d8c29436a5f18f33f6eb5af268283a2f4c59e50cd5ca2efcfd69"
SOURCE = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def capture(har, folder):
    demand(
        digest(har) == SOURCE
        and digest(ROOT / "research/evidence/borrow-credit.json") == PARENT
        and digest(ROOT / "research/IDENTITY_COST_PROTOCOL.md") == PROTOCOL,
        "source",
    )
    folder.mkdir(parents=True, exist_ok=False)
    stamp = dict(protocol=PROTOCOL, prior=PARENT, har=SOURCE, draws=[[297, 320], [321, 344]], origin=288)
    write(folder / "selection.json", stamp)
    raw, trace = extract(har, folder, range(297, 345), origin=288)
    with (
        (folder / "opportunities.bin.gz").open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as f,
    ):
        f.write(raw)
    write(
        folder / "trace.json",
        dict(
            selection=stamp,
            wire=trace,
            disputes=hashlib.sha256(raw).hexdigest(),
            events=len(raw) // 19,
            streams=30720,
            ticks=20889600,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    capture(args.har, args.out)
