"""Independent raw-to-score audit, including replay of all donor/recipient controllers."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from check_paired_receipt import LIMITED, PARENT, PLAN, independent, split_rows
from check_qualified_check import (
    SHA,
    SOURCE,
    parse,
    read_archive,
    reconstruct,
    separate,
    tail,
    verify_group,
)
from check_validity import ROOT, require, sha

BEFORE = "98ee989e5f9ee9382394a371d35f4f13b7bed6cffd2b4818f0b62bb3e2751d98"


def rebuild(har, wisdm, folder, shifts):
    sensors = read_archive(wisdm)
    for shift in shifts:
        for s, count in (("har", 30), ("phone", 30), ("watch", 30), ("phone", 21), ("watch", 21)):
            name = s + ("-new" if count == 21 else "") + f"-{shift + 9}"
            print("Building", name, flush=True)
            if s == "har":
                source, loader = har, parse
            else:
                source, loader = sensors[s][0], tail if count == 21 else separate
            with TemporaryDirectory() as tmp:
                tape, wire = reconstruct(
                    Path(tmp), source, range(shift + 9, shift + 33), origin=shift, loader=loader
                )
            with gzip.open(folder / (name + ".bin.gz"), "rb") as f:
                require(f.read(len(tape) + 1) == tape, "recording")
            require(set(tape[2::19]) == set(range(9, 33)), "full block")
            entry = dict(
                draws=[shift + 9, shift + 32],
                population=count,
                origin=shift,
                streams=15360,
                ticks=10444800,
                wire=wire,
                events=len(tape) // 19,
                disputes=hashlib.sha256(tape).hexdigest(),
            )
            yield name, entry, tape


def verify(har, wisdm, folder, report):
    root = ROOT / "research"
    require(
        sha(root / "PAIRED_RECEIPT_PROTOCOL.md") == PLAN
        and sha(root / "evidence/deferred-check.json") == PARENT
        and sha(root / "evidence/paired-receipt.json") == BEFORE
        and sha(har) == SHA
        and sha(wisdm) == SOURCE,
        "source",
    )
    meta = {}
    panels = {}
    for name, entry, tape in rebuild(har, wisdm, folder, (384, 408)):
        meta[name] = entry
        count = entry["population"]
        cells = {}
        for arm, rows in split_rows(tape):
            control = verify_group(rows, count, range(9, 33))
            cells[arm] = independent(rows, meta[name], control, LIMITED)
        panels[name] = cells
    replay = dict(protocol=PLAN, prior=PARENT, har=SHA, wisdm=SOURCE, trials=meta)
    require(json.loads((folder / "trace.json").read_bytes()) == replay, "draw and sequence identity")
    require(
        json.loads(report.read_bytes())
        == dict(
            schema="tfcd.paired-replay.v1",
            protocol=PLAN,
            parent=BEFORE,
            primary="replace-1",
            trace=replay,
            panels=panels,
        ),
        "totals",
    )
    print("Verified ten locks, 153,600 histories and all decisions on the twenty panels.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for path in ("har", "wisdm", "folder", "report"):
        cli.add_argument(path, type=Path)
    verify(**vars(cli.parse_args()))
