"""Check observed page counts and storage identity independently of a new timing run."""

import argparse
import json
from itertools import accumulate
from pathlib import Path

from check_validity import ROOT, require, sha
from duet_eval import BLOCK, COUNT, EXAMPLE, validate
from interference_eval import PERIOD, validate_window

PLAN = "7bc4faaebb012f10f83b39713ab6773d2ac7d6847665c400417d417a2e4b1478"
ORDER = ("all", "last", "last", "all", "all", "last")


def pages(profile, reference):
    require(len(profile) == 29, "sample number")
    for name in ("Rss", "Private_Dirty", "Anonymous", "Swap"):
        observed = [entry[name] for entry in profile]
        require(all(type(v) is int and v >= 0 and v % 1024 == 0 for v in observed), "memory units")
        saved = reference[name]
        increments = saved["increments"]
        require(list(accumulate(increments, initial=saved["first"])) == observed, "changed page history")
        require(
            saved["peak"] == max(observed)
            and saved["last"] == observed[-1]
            and saved["middle"] == observed[14]
            and saved["growth"] == sum(increments)
            and saved["early"] == sum(increments[:14])
            and saved["late"] == sum(increments[14:]),
            "memory contrast",
        )
    for sample in profile:
        require(sample["Rss"] >= max(sample["Anonymous"], sample["Private_Dirty"]) > 0, "resident pages")


def history(row, ref, order):
    validate_window(row, "full", COUNT)
    require(
        (row["retention"], row["block"], row["position"]) == (ORDER[order], order // 2, order % 2)
        and row["core"] == [2, 4, 6, 8]
        and row["processed"] == COUNT
        and row["totals"]["decisions"] == COUNT + 1
        and type(row["active"]) is int
        and row["active"] == 1,
        "measurement setup",
    )
    # A rejected update at the 2 ms budget still consumes its input. The native
    # audit checks aborts <= over per block and validates status and all receipts.
    validate(
        dict(row, period=PERIOD, active=bool(row["active"])),
        json.loads(EXAMPLE.read_bytes()),
        True,
        COUNT,
        PERIOD,
    )
    require(
        row["recall"] == ref["recall"]
        and row["archive"] == ref["archive"]
        and row["training"] == ref["training"]
        and row["archive_bytes"] == ref["archive_bytes"],
        "recall mismatch",
    )
    for j, (p, c, r) in enumerate(zip(row["profile"], row["saved"], ref["saved"], strict=True), 1):
        require(p["retained"] == (1 if row["retention"] == "last" else j), "log retention")
        require(
            all(c[k] == r[k] for k in ("previous", "receipt", "serial", "i", "sizes")),
            "archive chain mismatch",
        )
        require(
            c["serial"] == j
            and c["i"] == min(COUNT, j * BLOCK)
            and (c["exact_rss"] is not None) == (j == 1),
            "commit boundary",
        )
        require(c["sizes"] == [2472, 2476, 2576] and c["commit_ns"] >= 0, "file size")


def compare_raw(folder, i, row):
    child = json.loads((folder / f"window-{i}.json").read_bytes())
    samples = [json.loads(v) for v in (folder / f"samples-{i}.jsonl").read_text().splitlines()]
    saved = [v["item"] for v in samples]
    require(child["saved"] == (saved if ORDER[i] == "all" else saved[-1:]), "child log")
    observed = [dict(retained=v["retained"], **v["metrics"]) for v in samples]
    require(row == dict(child, profile=observed, retention=ORDER[i], saved=saved), "changed observation")


def verify(report, folder=None):
    anchor = json.loads(EXAMPLE.read_bytes())
    known = json.loads((ROOT / "research/evidence/interference-long.json").read_bytes())["window"]
    require(
        known["archive"] == anchor["archive_sha256"]
        and known["training"] == anchor["training_sha256"]
        and known["recall"]["n"] == anchor["queries"]
        and known["recall"]["correct"] == anchor["archive"],
        "reference drift",
    )
    require(
        report["protocol"] == PLAN == sha(ROOT / "research/FOOTPRINT_PROTOCOL.md")
        and not report["smoke"]
        and not report["physical"]
        and report["diagnostic"],
        "scope",
    )
    sources = (
        "tools/interference_eval.py",
        "tools/duet_eval.py",
        "native/duet.c",
        "research/evidence/cues.json",
    )
    require(
        report["sources"] == {p: sha(ROOT / p) for p in sources}
        and report["har"] == json.loads((ROOT / "research/evidence/disjoint.json").read_bytes())["har"],
        "inputs",
    )
    rows = report["rows"]
    summary = report["summary"]
    require(len(rows) == len(summary["changes"]) == 6, "pair count")
    for i, r in enumerate(rows):
        history(r, known, i)
        pages(r["profile"], summary["changes"][i])
        if folder is not None:
            compare_raw(folder, i, r)

    def growth(i):
        series = rows[i]["profile"]
        return series[-1]["Rss"] - series[0]["Rss"]

    diff = [growth(a) - growth(b) for a, b in ((0, 1), (3, 2), (4, 5))]
    require(
        diff == summary["paired_bytes"] and summary["consistent"] == (min(diff) > 0), "paired summary"
    )
    return diff


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    args = cli.parse_args()
    report = json.loads(((args.folder or ROOT / "research/evidence") / "footprint.json").read_bytes())
    print("Verified six diagnostic windows and 174 observations", verify(report, args.folder))
