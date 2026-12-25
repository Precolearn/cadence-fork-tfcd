"""Rebuild two additional HAR blocks only after pinning the order-dependent comparisons."""

import argparse
import gzip
import hashlib
from pathlib import Path

from fault_eval import demand
from recipient_eval import ROOT, extract

from tfcd.artifacts import digest, write

PROTOCOL = "748737550a54096c37d3effde630ff1f0cb624155663b07c24393e8ef28f1862"
PARENT = "2276a4a4172e52b94b8c29df9be77b598e7254e3767c69cbceae75030ed31026"
SOURCE = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def capture(har, folder):
    demand(
        digest(har) == SOURCE and digest(ROOT / "research/SETTLED_CREDIT_PROTOCOL.md") == PROTOCOL,
        "source",
    )
    folder.mkdir(parents=True, exist_ok=False)
    stamp = dict(protocol=PROTOCOL, prior=PARENT, har=SOURCE, draws=[[201, 224], [225, 248]])
    write(folder / "selection.json", stamp)
    raw, trace = extract(har, folder, range(201, 249))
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
