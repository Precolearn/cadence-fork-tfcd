"""Verify the initial eight rejected clock windows without awarding an energy score."""

import argparse
import json
from pathlib import Path

import habitat_energy
import host_energy as host
import paired_meter

from tfcd.artifacts import digest
from tfcd.trace import ensure

SHA = "a6151cd02d5da4cd46497827da03dac171562cf361066a0c9da39ee9f7441742"


def check(doc):
    ensure(
        doc["schema"] == "tfcd.rejected.clocks.v1"
        and doc["original"] == SHA
        and doc["admitted"] is False
        and len(doc["rows"]) == 8,
        "changed initial trial",
    )
    for k, r in zip(paired_meter.sequence(*habitat_energy.ENGINES), doc["rows"], strict=True):
        ensure(
            r["engine"] == k
            and r["raw"] - r["adjusted"] >= 20_000_000 + r["raw"] // 100
            and r["adjusted"] > 0
            and abs(r["outer"] - r["raw"]) < 1_000_000,
            "initial clock discrepancy",
        )


def examine(path):
    initial = path / "habitat-batch-1.partial"
    ensure(digest(initial) == SHA, "changed initial traces")
    meta, *data = map(json.loads, initial.read_bytes().splitlines())
    host.check_header(meta)
    folder = path / "habitat-clock-1"
    ensure(
        meta["bridge"] == digest(folder / "paired_meter.py")
        and meta["worker"]["sources"]["tools/habitat_energy.py"] == digest(folder / "habitat_energy.py")
        and meta["mode"] == "batch",
        "wrong first sources",
    )
    result = []
    for i, r in enumerate(data):
        ensure(i == r["index"], "missing first window")
        s = r["samples"]
        result.append(
            dict(
                engine=r["engine"], outer=s[-1][1] - s[0][0], raw=r["guest_ns"], adjusted=r["adjusted_ns"]
            )
        )
    doc = dict(schema="tfcd.rejected.clocks.v1", original=SHA, admitted=False, rows=result)
    check(doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("energy", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = examine(args.energy)
    with args.output.open("x", encoding="utf8") as f:
        print(json.dumps(report, sort_keys=True, indent=2), file=f)
