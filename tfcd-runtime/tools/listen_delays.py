"""Group related 25 Hz misses without asserting a cause from timestamps."""

import argparse
import json
import lzma
from collections import Counter
from pathlib import Path

import numpy as np

from tfcd.artifacts import digest, write
from tfcd.trace import ensure

P = 40_000_000


def rows(key, x):
    ensure(
        x.shape[1] == 4 and (np.diff(x, axis=1) >= 0).all() and (x[:-1, 3] <= x[1:, 1]).all(),
        "out of order",
    )
    due, sent, written, end = x.T
    slow = end - due > P
    starts = sent - due > P
    wait = end - sent > P
    busy = np.r_[False, end[:-1] > due[1:] + P]
    blocked = np.r_[False, end[:-1] > due[1:]]
    commit = np.arange(len(x)) % 25 == 24
    ensure(not np.any(busy & ~starts), "prior completion violates chronology")
    data = dict(
        n=len(x),
        miss=int(slow.sum()),
        late_sent=int(starts.sum()),
        late_round=int(wait.sum()),
        both=int((starts & wait).sum()),
        neither=int((slow & ~(starts | wait)).sum()),
        prior_blocked=int((blocked & slow).sum()),
        prior_miss=int(busy.sum()),
        commit=int((slow & commit).sum()),
        worst=int((end - due).max()),
    )
    seq = []
    active = None
    for i in np.flatnonzero(slow):
        i = int(i)
        if active is None or i != active["start"] + active["length"] - 1 or due[i] - due[i - 1] != P:
            active = dict(
                key=key,
                start=i + 1,
                length=0,
                offset=int(due[i]),
                slot=i % 25 + 1,
                prior=int(end[i - 1] - due[i]) if i else None,
                release=int(sent[i] - due[i]),
                write=int(written[i] - sent[i]),
                reply=int(end[i] - written[i]),
                worst=0,
            )
            seq.append(active)
        active["length"] += 1
        active["worst"] = max(active["worst"], int(end[i] - due[i]))
    return data, seq


def analyse(report, root):
    counts = Counter()
    groups = []
    files = {}
    for r in report["run"]["parts"]:
        key = r["key"]
        p = root / key / "elapsed.xz"
        files[key] = digest(p)
        ensure(files[key] == r["files"]["elapsed.xz"], "different input")
        x = np.frombuffer(lzma.decompress(p.read_bytes()), "<i8").reshape(r["rows"], 4)
        d, s = rows(key, x)
        groups.extend(s)
        counts.update({k: v for k, v in d.items() if k != "worst"})
    return dict(
        schema="tfcd.listen.delays.v1",
        analysis=digest(Path(__file__)),
        stage=report["stage"],
        files=files,
        counts=dict(counts),
        groups=groups,
    )


def audit(doc, report, root=None):
    t = report["timing"]
    groups = doc["groups"]
    counts = doc["counts"]
    ensure(
        doc["schema"] == "tfcd.listen.delays.v1"
        and doc["stage"] == report["stage"]
        and doc["analysis"] == digest(Path(__file__))
        and doc["files"] == {r["key"]: r["files"]["elapsed.xz"] for r in report["run"]["parts"]},
        "unmatched timing records",
    )
    ensure(
        counts["n"] == t["all"]["n"]
        and counts["commit"] == t["commit"]["late"]
        and counts["miss"] == t["all"]["late"] == sum(g["length"] for g in groups)
        and counts["late_sent"] == t["submission"]["late"]
        and counts["late_round"] == t["round_trip"]["late"]
        and counts["late_sent"] + counts["late_round"] - counts["both"] + counts["neither"]
        == counts["miss"]
        and counts["prior_miss"] <= min(counts["prior_blocked"], counts["late_sent"])
        and counts["prior_blocked"] <= counts["miss"],
        "unmatched misses",
    )
    ensure(
        all(
            g["length"] > 0
            and g["start"] >= 1
            and g["slot"] == (g["start"] - 1) % 25 + 1
            and g["worst"] >= g["release"] + g["write"] + g["reply"] > P
            for g in groups
        )
        and (not groups or max(g["worst"] for g in groups) == t["all"]["worst"]),
        "bad intervals",
    )
    if root:
        ensure(analyse(report, root) == doc, "different streaks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    source = json.loads(a.report.read_bytes())
    doc = analyse(source, a.folder)
    audit(doc, source)
    write(a.output, doc)
    print(doc["counts"], len(doc["groups"]), sorted(doc["groups"], key=lambda g: -g["length"])[:2])
