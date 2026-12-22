"""Cross-check sample-level Linux measurements against the independent Windows elapsed clock."""

import argparse
import json
from pathlib import Path

import numpy as np
import paced_eval

from tfcd.artifacts import digest
from tfcd.trace import ensure

PATH = Path(__file__).resolve().parents[1] / "research/evidence"
NAMES = ("teach", "test")
NS = 10**9
COUNT = {"teach": 71250, "test": 71125}


def stamps(log, *, complete=True):
    lines = log.read_text(encoding="utf-8").splitlines()
    kind, wall, hz = lines[0].split()
    ensure(kind == "START" and int(hz) > 0, "missing Windows start")
    start = int(wall)
    previous = 0
    changes = []
    records = []
    for line in lines[1:]:
        if line.startswith("END "):
            break
        ticks, calendar, value = line.split(" ", 2)
        ns = int(ticks) * NS // int(hz)
        ensure(ns >= previous, "elapsed time went backwards")
        previous = ns
        changes.append((int(calendar) - start) * 10**6 - ns)
        records.append((ns, value))
    ensure(records[0][1].startswith("starting "), "missing launcher")
    if not complete:
        return records[1:], None
    ensure(len(lines) == len(records) + 2 and records[-1][1].startswith("finished "), "incomplete output")
    kind, end, utc, rc = lines[-1].split()
    elapsed = int(end) * NS // int(hz)
    span = (int(utc) - start) * 10**6
    ensure(kind == "END" and int(rc) == 0 and elapsed >= previous, "interrupted run")
    changes.append(span - elapsed)
    return records[1:-1], dict(
        frequency=int(hz),
        windows_ns=elapsed,
        windows_utc_ns=span,
        calendar_max_abs_delta_ns=max(abs(v) for v in changes),
    )


def beats(rows, values):
    """Each sample belongs to one heartbeat. Recompute max and violations without trusting stdout."""
    seen = 0
    period = paced_eval.NORMAL
    differences = []
    previous = 0
    previous_host = 0
    previous_pair = None
    blocks = []
    for t, line in rows:
        person, name, done, count, elapsed, worst, late = line.split()
        person, done, count, elapsed, worst, late = map(int, (person, done, count, elapsed, worst, late))
        key = (person, name)
        if previous_pair != key:
            seen = 0
            previous = 0
            previous_pair = key
        a = values[key]
        stop = min(seen + 1500, len(a))
        ensure(count == COUNT[name] and stop > seen and done == stop, "missing or repeated time block")
        block = a[seen:done, 1]
        ensure(worst == int(block.max()) and late == int((block > period).sum()), "changed heartbeat")
        ensure(
            elapsed > previous and elapsed >= (done - 1) * period + int(block[-1]), "invalid guest time"
        )
        if previous:
            differences.append(t - previous_host - (elapsed - previous))
        blocks.append((key, done, worst, late))
        seen = done
        previous = elapsed
        previous_host = t
    return blocks, differences


def report_delays(data):
    n = len(data)
    ordered = np.sort(data, axis=0)
    result = {}
    for j, col in enumerate(("entry", "finish")):
        result[col] = dict(
            n=n,
            p50=int(ordered[(n - 1) // 2, j]),
            p999=int(ordered[(999 * n - 1) // 1000, j]),
            maximum=int(ordered[-1, j]),
            late=int((ordered[:, j] > paced_eval.NORMAL).sum()),
        )
    return result


def examine(archive, doc):
    host = archive / "clock-windows.log"
    log = archive / "pace-day-01.log"
    rows, meta = stamps(host)
    ensure(
        [v for t, v in rows] == log.read_text(encoding="utf-8").splitlines(),
        "different guest and host records",
    )
    data = {}
    previous = 0
    gaps = []
    beginning = doc["rows"][0]["teach"]["start_ns"]
    audits = []
    for entry in doc["rows"]:
        person = entry["person"]
        for mode in NAMES:
            frame = entry[mode]
            if previous:
                gap = frame["start_ns"] - previous
                ensure(gap >= 0, "overlapping trials")
                gaps.append(gap)
            previous = frame["start_ns"] + frame["raw_ns"]
            trace = archive / str(person) / (mode + ".bin")
            ensure(digest(trace) == frame["sha256"], "trace digest")
            arr = np.fromfile(trace, dtype="<u8").reshape(-1, 2)
            ensure(
                paced_eval.summary(arr, paced_eval.NORMAL) == frame["timing"], "trace latency mismatch"
            )
            data[person, mode] = arr
            enter = arr[:, 0].astype(np.int64)
            finish = arr[:, 1].astype(np.int64)
            intervals = paced_eval.NORMAL + np.diff(finish)
            k = int(np.argmax(finish))
            audits.append(
                dict(
                    person=person,
                    phase=mode,
                    max_interval_ns=int(intervals.max()),
                    max_processing_ns=int((finish - enter).max()),
                    slowest_index=k,
                    entered_ns=int(enter[k]),
                    finish_ns=int(finish[k]),
                    max_rss_kib=frame["max_rss_kib"],
                )
            )
    numbers = []
    confirmed = []
    for t, line in rows:
        if line.startswith("verified "):
            person = int(line.split()[1])
            ensure(len(numbers) == 96 * person, "confirmation out of order")
            confirmed.append(person)
        else:
            numbers.append((t, line))
    ensure(confirmed == list(range(1, 9)), "missing complete stage")
    blocks, diffs = beats(numbers, data)
    order = [(key, n) for key, a in data.items() for n in [*range(1500, len(a), 1500), len(a)]]
    ensure([(key, n) for key, n, *_ in blocks] == order, "changed stage order")
    stages = {
        mode: report_delays(np.concatenate([a for (_, stage), a in data.items() if mode == stage]))
        for mode in NAMES
    }
    both = report_delays(np.concatenate(list(data.values())))
    guest = previous - beginning
    return dict(
        schema="tfcd.clock.v1",
        guest_log=digest(log),
        host_log=digest(host),
        **meta,
        guest_span_ns=guest,
        overhead_ns=meta["windows_ns"] - guest,
        gaps_ns=gaps,
        interval_delta_ns=[min(diffs), max(diffs)],
        heartbeats=len(blocks),
        per_stage=audits,
        stages=stages,
        all_samples=both,
        misses_by_phase={
            f"{p}-{mode}": int(sum(y for x, _, _, y in blocks if x == (p, mode))) for p, mode in data
        },
    )


def audit(data, report):
    totals = report["totals"]
    ensure(
        data["schema"] == "tfcd.clock.v1"
        and data["frequency"] > 0
        and data["heartbeats"] == 768
        and len(data["gaps_ns"]) == 15
        and min(data["gaps_ns"]) >= 0
        and data["guest_span_ns"] == totals["raw_ns"] + sum(data["gaps_ns"])
        and data["windows_ns"] - data["guest_span_ns"] == data["overhead_ns"]
        and abs(data["windows_utc_ns"] - data["windows_ns"]) <= data["calendar_max_abs_delta_ns"]
        and len(data["host_log"]) == len(data["guest_log"]) == 64,
        "broken time summary",
    )
    expected = [(r["person"], mode, r[mode]) for r in report["rows"] for mode in NAMES]
    for (p, mode, d), rec in zip(expected, data["per_stage"], strict=True):
        tm = d["timing"]
        ensure(
            rec["person"] == p
            and rec["phase"] == mode
            and rec["finish_ns"] == tm["response_ns"]["maximum"]
            and 0 <= rec["entered_ns"] <= rec["finish_ns"]
            and rec["entered_ns"] <= tm["enter_ns"]["maximum"]
            and rec["max_processing_ns"] <= rec["finish_ns"]
            and rec["max_processing_ns"] >= rec["finish_ns"] - rec["entered_ns"]
            and 0 <= rec["slowest_index"] < tm["count"]
            and rec["max_interval_ns"] > 0
            and rec["max_rss_kib"] == d["max_rss_kib"]
            and tm["response_ns"]["late"] == data["misses_by_phase"][f"{p}-{mode}"],
            "stage mismatch",
        )
    for label in (*NAMES, "all"):
        relevant = [d["timing"] for _, phase, d in expected if phase == label or label == "all"]
        stats = data["stages"][label] if label != "all" else data["all_samples"]
        for short, long in (("entry", "enter_ns"), ("finish", "response_ns")):
            v = stats[short]
            ensure(
                v["n"] == sum(i["count"] for i in relevant)
                and v["maximum"] == max(i[long]["maximum"] for i in relevant)
                and v["late"] == sum(i[long]["late"] for i in relevant)
                and 0 <= v["p50"] <= v["p999"] <= v["maximum"],
                "aggregate latency",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    doc = json.loads((args.archive / "report.json").read_bytes())
    paced_eval.recheck(doc, json.loads((PATH / "watch.json").read_bytes()), args.archive)
    data = examine(args.archive, doc)
    audit(data, doc)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False), file=f)
    print(data["all_samples"], data["windows_ns"], data["guest_span_ns"])


if __name__ == "__main__":
    main()
