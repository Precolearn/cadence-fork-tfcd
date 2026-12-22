"""All successive stream windows, including the original contrary result."""

import argparse
import json
from pathlib import Path

import delta_energy as experiment
from host_energy import check

PROTOCOL = experiment.METHOD.with_name("DELTA_REPEAT.md")


def totals(reports):
    result = {}
    matches = all(d["analysis"]["valid"] for d in reports)
    for name in experiment.ENGINES:
        rows = [
            (item, price)
            for d in reports
            for item, price in zip(d["windows"], d["analysis"]["windows"], strict=True)
            if item["engine"] == name
        ]
        spent = [e["joules"] for _, e in rows]
        total = sum(spent) if all(x is not None for x in spent) else None
        elapsed = sum(e["meter_ns"] for _, e in rows)
        cpu = sum(r["result"]["cpu_ns"] for r, _ in rows)
        busy = [e["system_busy_fraction"] for _, e in rows]
        result[name] = dict(
            joules=total,
            meter_ns=elapsed,
            cpu_ns=cpu,
            watts=total * 1e9 / elapsed if total and elapsed > 0 else None,
            window_j=spent,
            busy=busy,
            count=sum(r["result"]["count"] for r, _ in rows),
        )
    check(result["rebuild"]["count"] == result["incremental"]["count"], "unequal amount of work")
    change = (
        (result["incremental"]["joules"] / result["rebuild"]["joules"] - 1) * 100 if matches else None
    )
    return dict(**result, valid=matches, change_percent=change)


def summary(series):
    check(len(series) == 4, "missing preregistered repeated measurements")
    prior = 0
    signatures = set()
    for doc in series:
        check(
            doc["mode"] == "stream" and experiment.analysis(doc) == doc["analysis"],
            "stream evidence changed",
        )
        check(doc["windows"][0]["samples"][0][0] > prior, "duplicate or reordered run")
        prior = doc["windows"][-1]["samples"][-1][1]
        signatures.add(experiment.fingerprint(doc["windows"][0]["result"]["libraries"]))
    check(len(signatures) == 1, "different native builds")
    return dict(
        schema="tfcd.delta.repeat.v1",
        protocol=experiment.host.sha(PROTOCOL),
        runs=[totals([d]) for d in series],
        followup=totals(series[1:]),
        all=totals(series),
        adjusted_outside=sum(d["analysis"]["adjusted_outside"] for d in series),
        physical_authority=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("energy", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    reports = []
    for n in range(1, 5):
        source = args.energy / f"delta-stream-{n}.json"
        doc = json.loads(source.read_bytes())
        experiment.paired.check_archive(source, doc)
        reports.append(doc)
    data = summary(reports)
    with args.output.open("xb") as f:
        f.write(experiment.binary(data) + b"\n")
    for item in [*data["runs"], data["followup"], data["all"]]:
        print(item["change_percent"])
