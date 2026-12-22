"""How often did repeated probes from the SAME starting point leave blind spots?"""

import argparse
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

from spotcheck_eval import ARMS, RUNS

from tfcd.artifacts import digest, write
from tfcd.trace import ensure


def summarize(rows):
    groups = defaultdict(Counter)
    for row in rows:
        if not row["trials"]:
            continue
        group = row["design"] if row["errors"] else "correct"
        for arm in ARMS:
            runs = [data[arm] for _, k, _, data in row["trials"] if k == 6]
            ensure(
                len(runs) == RUNS and all(v[2] != "skipped" for v in runs),
                "unexpected missing repetition",
            )
            misses = sum(v[2] == "pass" for v in runs)
            keys = {4 * x + k for _, steps, *_ in runs for x, k, s, _, _ in steps if s == "inferred"}
            ensure(
                len(keys) <= row["unknown"]
                and (not keys.intersection(row["errors"])) == (misses == RUNS),
                "inconsistent observations",
            )
            c = groups[group + "-" + arm]
            c.update(
                dict(
                    n=1,
                    detected_every=int(misses == 0),
                    never_detected=int(misses == RUNS),
                    unknown=row["unknown"],
                    touched=len(keys),
                    unseen=row["unknown"] - len(keys),
                )
            )
    return dict(groups)


def analyse(path):
    with lzma.open(path / "trace.xz") as f:
        return summarize(json.load(f))


def audit(report, prior, path=None):
    ensure(
        report["source"] == prior["trace"]
        and report["algorithm"] == digest(Path(__file__))
        and report["schema"] == "tfcd.spot.history.v1",
        "different input",
    )
    ensure(
        set(report["groups"]) == {x + "-" + a for x in ("correct", "elbow", "drum") for a in ARMS},
        "unknown group",
    )
    for key, v in report["groups"].items():
        c = key.split("-")[0]
        ensure(
            v["n"] == (288 if c == "correct" else prior["result"]["initial"][c]["bad"])
            and 0 <= v["detected_every"] + v["never_detected"] <= v["n"]
            and v["touched"] + v["unseen"] == v["unknown"]
            and 0 <= v["touched"] <= v["unknown"] <= 32 * v["n"],
            "invalid coverage",
        )
    if path:
        ensure(
            digest(path / "trace.xz") == prior["trace"] and analyse(path) == report["groups"],
            "different coverage",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    doc = dict(
        schema="tfcd.spot.history.v1",
        algorithm=digest(Path(__file__)),
        source=digest(a.source / "trace.xz"),
        groups=analyse(a.source),
    )
    audit(doc, json.loads((a.source / "report.json").read_bytes()), a.source)
    write(a.output, doc)
