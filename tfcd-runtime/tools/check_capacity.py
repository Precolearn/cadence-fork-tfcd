"""Independently recount the capacity comparison and validate source/ledger identities."""

import argparse
import json
from pathlib import Path

import har_eval
import numpy as np
from check_context_lock import ROOT, bank, check, sample, validate, verify_series

from tfcd.artifacts import digest, fixture
from tfcd.session import native

CAPS = {
    "native": 8,
    "dual24": 8,
    "original48": 4,
    "dual48": 4,
    "original64": 3,
    "dual64": 3,
    "margin64": 3,
    "fast64": 3,
}
COMPARISONS = {"native", "knn48", "knn64", "dual24", "dual48", "original64", "margin64", "fast64"}


def recover(action, labels):
    matches = np.array(list(action)) == np.array(list(labels))
    windows = np.convolve(matches.astype(int), np.ones(20, dtype=int), mode="valid")
    ends = np.flatnonzero(windows >= 19) + 20
    return int(ends[0]) if len(ends) else None


def check_long(path, raw):
    seen = {}
    with path.open() as f:
        for line in f:
            name, index, pred = line.split()
            i = int(index)
            stream = seen.setdefault(name, [])
            check(
                i * 200 == len(stream) and i < 20 and set(pred) <= {"0", "1"} and len(pred) == 201 * 64,
                "long replay",
            )
            for j in range(1, 201):
                lo = 64 * j
                ref = raw[i, np.arange(lo, lo + 64) % 680]
                y = (ref[:, 1] > ref[:, 0]) ^ (j % 2)
                truth = "".join(map(str, y.astype(int)))
                stream.append(recover(pred[lo : lo + 64], truth))
    check(
        set(seen) == {"native", "dual64"} and all(len(v) == 4000 for v in seen.values()), "long coverage"
    )
    return {
        k: dict(
            total=len(times),
            late=sum((t or 65) > 42 for t in times),
            missed=times.count(None),
            slowest=max(v or 65 for v in times),
        )
        for k, times in seen.items()
    }


def verify(har, folder):
    result = json.loads((folder / "capacity.json").read_bytes())
    ledger = folder / "events.jsonl"
    long = folder / "repeated.txt"
    hard = ROOT / "research/evidence/hard.json"
    check(
        result["protocol"] == digest(ROOT / "research/CAPACITY_PROTOCOL.md")
        and result["hard"] == digest(hard)
        and result["har"] == digest(har) == har_eval.SHA
        and result["ledger"] == digest(ledger)
        and result["repeated_ledger"] == digest(long),
        "fingerprints",
    )
    for name in CAPS:
        files = folder / name / "src"
        check(
            {k: digest(files / f"{k}.rs") for k in ("actor", "control")} == result["source"][name],
            "source id",
        )
        lib = folder / name / "target/release/libtfcd_s1.so"
        check(
            native(lib).tfcd_size(1) == result["bytes"][name] <= result["bytes"]["native"], "arena size"
        )
    base = json.loads(hard.read_bytes())["tracks"]
    old = json.loads((ROOT / "research/evidence/audit.json").read_bytes())["arms"]["none"]
    pool = bank(har)
    _, raw, _ = fixture()
    check(check_long(long, raw) == result["repeated"], "long count")
    rows = {}
    times = {k: [] for k in (*CAPS, "knn48", "knn64")}
    with ledger.open() as f:
        for line in f:
            row = json.loads(line)
            task, w, i = row["track"], row["world"], row["index"]
            found = rows.setdefault(task + "/" + w, [])
            check(i == len(found) and i < 20, "founder index")
            if task == "founders":
                samples = [(z, (z[:, 1] > z[:, 0]).astype(int)) for z in (raw[i], raw[(i + 10) % 20])]
                sealed = {"native_on": old}
                for name, arm in row["paths"].items():
                    for a, b in ((160, 300), (300, 420), (420, 560), (560, 680)):
                        times[name].append(recover(arm["action"][a:b], row["truth"][a:b]))
            else:
                samples = sample(
                    pool, raw, i, task != "margin", draw=25122508 if task == "repeat" else 20000
                )
                sealed = {} if task == "repeat" else base[task][w]["rows"]
            found.append(validate(row, samples, sealed, capacities=CAPS))
    expected = {a + "/" + b for a in ("real", "margin", "repeat") for b in ("fixed", "reversing")}
    check(set(result["cells"]) == set(rows) == expected | {"founders/reversing"}, "grid")
    check(times == result["times"], "recovery times")
    gates = {}
    for name, series in rows.items():
        verify_series(series, result["cells"][name], "dual64", COMPARISONS, 25122508)
        primary = sum(r["dual64"]["correct"] for r in series)
        if name in expected:
            other = "native" if name.startswith("margin/") else "knn48"
            gates[name] = primary >= sum(r[other]["correct"] for r in series)
        else:
            gates["founders/accuracy"] = primary * 100 >= 12400 * 98
            gates["founders/recovery"] = all(0 < (v or 99) <= 42 for v in times["dual64"])
    check(gates == result["checks"] and all(gates.values()) == result["passed"], "gate logic")
    print("140 streams, 8,000 consecutive changes (two arms) and all contrasts checked", gates)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    verify(args.har, args.folder)
