"""Generate out-of-sample borrowing histories with explicit draw origins."""

import argparse
import gzip
import hashlib
from pathlib import Path

from fault_eval import demand
from recipient_eval import ROOT, extract

from tfcd.artifacts import digest, write

PROTOCOL = "bb77693b4931b2711f1e7cb016c9cf827e465c6c3411dda1aa24dd52ad0a4351"
PARENT = "e78cce1a84268b631ff6af7662dc007c7b9f37d85efb7fb22e26c96024d4ec9f"
SOURCE = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"


def capture(har, folder):
    demand(
        digest(har) == SOURCE
        and digest(ROOT / "research/evidence/settled-credit.json") == PARENT
        and digest(ROOT / "research/BORROW_CREDIT_PROTOCOL.md") == PROTOCOL,
        "source",
    )
    folder.mkdir(parents=True, exist_ok=False)
    stamp = dict(protocol=PROTOCOL, prior=PARENT, har=SOURCE, draws=[[249, 272], [273, 296]], origin=240)
    write(folder / "selection.json", stamp)
    raw, trace = extract(har, folder, range(249, 297), origin=240)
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
