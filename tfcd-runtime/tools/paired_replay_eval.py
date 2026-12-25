"""Regenerate two locked draw blocks for each observer set with full-width sampling seeds."""

import argparse
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from disjoint_eval import banks
from fault_eval import demand
from qualified_check_eval import ROOT, SHA, SOURCE, extract, other, parse, split

from tfcd.artifacts import digest, write

PLAN = "d9df2365a85772d2ee4437e7aebf95fa8312fe2a97b6b4684f12b5378b2f27c1"
PARENT = "d80694ec7d26988ee4569847b62fd6f619e4b9e2e8f1ef34ecaa6e171d5ce933"
SETS = ("har", "phone", "phone-new", "watch", "watch-new")


def capture(har, wisdm, folder):
    demand(
        digest(ROOT / "research/PAIRED_RECEIPT_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/evidence/deferred-check.json") == PARENT
        and digest(har) == SOURCE
        and digest(wisdm) == SHA,
        "inputs",
    )
    info = collect(har, wisdm, folder, (393, 417))
    write(folder / "trace.json", dict(protocol=PLAN, prior=PARENT, har=SOURCE, wisdm=SHA, trials=info))


def collect(har, wisdm, folder, blocks):
    folder.mkdir(parents=True, exist_ok=False)
    sources = parse(wisdm)
    info = {}
    for name in SETS:
        population = 21 if name.endswith("-new") else 30
        if name == "har":
            source, loader = har, banks
        else:
            source = sources[name.split("-")[0]][0]
            loader = other if population == 21 else split
        for first in blocks:
            tag = f"{name}-{first}"
            print("Started", tag, flush=True)
            with TemporaryDirectory(dir=folder) as scratch:
                tape, stamp = extract(
                    source, Path(scratch), range(first, first + 24), origin=first - 9, loader=loader
                )
            demand(len(tape) % 19 == 0 and set(tape[2::19]) == set(range(9, 33)), "coverage")
            with (
                (folder / (tag + ".bin.gz")).open("xb") as raw,
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
            ):
                out.write(tape)
            info[tag] = dict(
                draws=[first, first + 23],
                origin=first - 9,
                population=population,
                streams=15360,
                ticks=10444800,
                wire=stamp,
                disputes=hashlib.sha256(tape).hexdigest(),
                events=len(tape) // 19,
            )
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("har", "wisdm", "folder"):
        cli.add_argument(field, type=Path)
    capture(**vars(cli.parse_args()))
