"""Attribute resident byte changes to aggregate mappings of our own diagnostic child."""

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

import footprint_eval as capture
from check_footprint import compare_raw, history
from check_validity import ROOT, require, sha
from duet_eval import COUNT, encode

PLAN = "bbf145a6db73b648f516470c1beef25bdbeec2f79ea7b149bceb56beeb842039"
PROTOCOL = ROOT / "research/MAPPING_PROTOCOL.md"
PARENT = "2cfd379ac59cd5f3ba68d5b1b4277e60f8e71e974337182625ca1a5eadf02a89"
COUNTERS = ("Rss", "Anonymous", "Private_Dirty", "Swap")
PARTS = ("libc_file", "libc_anon", "other_file", "other_anon")


def classify(lines):
    """Do not retain addresses, command lines, mapping contents or filenames."""
    pages = Counter()
    fields = {}
    group = None

    def finish():
        require(
            len(fields) == len(COUNTERS)
            and fields["Rss"] >= max(fields["Anonymous"], fields["Private_Dirty"]),
            "partial mapping",
        )
        pages[group + "_anon"] += fields["Anonymous"]
        pages[group + "_file"] += fields["Rss"] - fields["Anonymous"]
        pages.update(fields)

    for line in lines:
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
            if group is not None:
                finish()
            fields = {}
            parts = line.split(None, 5)
            group = "libc" if len(parts) > 5 and Path(parts[5].strip()).name == "libc.so.6" else "other"
            continue
        key, _, value = line.partition(":")
        if key in COUNTERS:
            amount, unit = value.split()
            require(
                group is not None and key not in fields and unit == "kB" and int(amount) >= 0,
                "smaps format",
            )
            fields[key] = int(amount) * 1024
    require(group is not None, "empty mapping")
    finish()
    require(set(pages) == set(COUNTERS + PARTS) and pages["libc_file"] > 0, "libc missing")
    return dict(pages)


def segment(a, b):
    changes = {name: b[name] - a[name] for name in (*COUNTERS, *PARTS)}
    changes["remaining"] = changes["Rss"] - changes["libc_file"]
    return changes


def summarize(series):
    late = segment(series[-2], series[-1])
    return dict(
        early=segment(series[0], series[-2]),
        last=late,
        total=segment(series[0], series[-1]),
        supported=late["Rss"] > 0 and 2 * late["libc_file"] >= late["Rss"],
    )


def verify(report, folder=None):
    require(
        sha(PROTOCOL) == PLAN == report["protocol"]
        and sha(Path(capture.__file__)) == PARENT == report["observer"],
        "mapping protocol",
    )
    require(
        sha(capture.PROTOCOL) == capture.PLAN
        and all(sha(ROOT / k) == v for k, v in capture.LOCKS.items()),
        "diagnostic tools changed",
    )
    require(
        report["har"] == json.loads((ROOT / "research/evidence/disjoint.json").read_bytes())["har"]
        and report["physical"] is False,
        "origin",
    )
    ref = json.loads((ROOT / "research/evidence/interference-long.json").read_bytes())["window"]
    require(len(report["rows"]) == 2, "sample size")
    verdict = []
    for i, row in enumerate(report["rows"]):
        history(row, ref, i)
        if folder is not None:
            compare_raw(folder, i, row)
        series = row["profile"]
        require(len(series) == 29, "order")
        for page in series:
            require(
                set(page) == set((*COUNTERS, *PARTS, "retained", "rollup"))
                and all(
                    type(page[k]) is int and page[k] >= 0 and page[k] % 1024 == 0
                    for k in (*PARTS, *COUNTERS)
                ),
                "page units",
            )
            require(
                page["Rss"] == sum(page[k] for k in PARTS)
                and page["Anonymous"] == page["libc_anon"] + page["other_anon"]
                and page["Rss"] >= page["Private_Dirty"],
                "accounting",
            )
            require(set(page["rollup"]) == set(COUNTERS) and min(page["rollup"].values()) >= 0, "rollup")
        record = report["changes"][i]
        for field in (*PARTS, *COUNTERS, "remaining"):
            values = [
                p[field] if field != "remaining" else p["libc_anon"] + p["other_file"] + p["other_anon"]
                for p in series
            ]
            steps = [values[j] - values[j - 1] for j in range(1, len(values))]
            require(
                (record["early"][field], record["last"][field], record["total"][field])
                == (sum(steps[:27]), steps[27], sum(steps)),
                "intervals",
            )
        late = record["last"]
        criterion = late["libc_file"] > 0 and late["Rss"] > 0 and late["libc_file"] >= late["remaining"]
        require(criterion == record["supported"], "classification")
        verdict.append(criterion)
    require(len(report["changes"]) == 2 and all(verdict) == report["supported"], "combined result")
    return all(verdict)


def measure(har, out):
    require(sha(PROTOCOL) == PLAN and sha(Path(capture.__file__)) == PARENT, "design changed")
    out.mkdir(parents=True, exist_ok=False)
    baseline = capture.resident

    def detailed(pid):
        with Path(f"/proc/{pid}/smaps").open(encoding="utf-8", errors="replace") as f:
            pages = classify(f)
        pages["rollup"] = baseline(pid)
        return pages

    rows = []
    try:
        capture.resident = detailed
        with tempfile.TemporaryDirectory() as tmp:
            monitor = capture.bench.compile_sentinel(Path(tmp))
            for i, mode in enumerate(("all", "last")):
                rows.append(capture.window(har, out, i, mode, COUNT, monitor))
                print("Completed", i + 1, mode, flush=True)
        changes = [summarize(r["profile"]) for r in rows]
        report = dict(
            protocol=PLAN,
            observer=PARENT,
            har=sha(har),
            physical=False,
            rows=rows,
            changes=changes,
            supported=all(s["supported"] for s in changes),
        )
        verify(report, out)
        encode(out / "mapping.json", report)
        print("Reproduced terminal increase", report["supported"], changes)
    except Exception as exc:
        encode(out / "failure.json", dict(completed=len(rows), error=repr(exc)))
        raise
    finally:
        capture.resident = baseline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", nargs=2, metavar=("HAR", "NEW_FOLDER"), type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.measure:
        require(not args.verify, "conflicting modes")
        measure(*args.measure)
    else:
        file = (args.verify or ROOT / "research/evidence") / "mapping.json"
        print(
            "Verified mapping observation. Hypothesis supported",
            verify(json.loads(file.read_bytes()), args.verify),
        )
