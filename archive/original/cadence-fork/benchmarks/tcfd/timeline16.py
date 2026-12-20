"""Publish a replayable time series without restarting either ongoing monitor."""

import argparse
import csv
import json
from pathlib import Path

from . import mission12


def snapshot(mission, monitor):
    status = mission12.verify(mission)
    rows = []
    with (mission / "dialogues.jsonl").open() as f:
        running = mission12._initial(json.loads(next(f)))
        for _ in range(status["minutes"]):
            mission12._record(running, json.loads(next(f)))
            rows.append(
                {
                    name: [
                        c[k]
                        for k in (
                            "losses",
                            "at_risk",
                            "violations",
                            "decisions",
                            "reads",
                            "opportunities",
                        )
                    ]
                    for name, c in running["current"].items()
                }
            )
    if running["current"] != status["current"]:
        raise ValueError("mission sample drifted")
    samples = []
    with monitor.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            x = json.loads(line)
            if not x["alive"]:
                break
            s = x["sample"]
            if samples and (
                s["pid"] != samples[0]["pid"] or s["monotonic_ns"] <= samples[-1]["monotonic_ns"]
            ):
                raise ValueError("different process or invalid sample order")
            samples.append(
                {
                    **{
                        k: s[k]
                        for k in (
                            "pid",
                            "unix_ns",
                            "monotonic_ns",
                            "mem_total_bytes",
                            "mem_used_bytes",
                            "rss_bytes",
                            "peak_rss_bytes",
                            "gpu_util_percent",
                            "vram_used_bytes",
                            "vram_total_bytes",
                        )
                    },
                    **{
                        k: (x["interval"] or {}).get(k)
                        for k in ("cpu_joules", "dram_joules", "gpu_joules")
                    },
                }
            )
    return status, dict(
        minutes=rows,
        samples=samples,
        start=status["start_utc_s"],
        horizons=status["strict_horizons"],
        gaps=len(status["gaps"]),
    )


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def export(root, mission, monitor):
    status, data = snapshot(mission, monitor)
    (root / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = Path(__file__).with_suffix(".html").read_text().replace("__SNAPSHOT__", raw)
    (root / "timeline.html").write_text(html)
    csv_write(
        root / "mission.csv",
        [
            dict(
                minute=i,
                policy=name,
                **dict(
                    zip(
                        ("losses", "at_risk", "violations", "decisions", "reads", "opportunities"),
                        counts,
                        strict=True,
                    )
                ),
            )
            for i, policies in enumerate(data["minutes"], 1)
            for name, counts in policies.items()
        ],
    )
    if data["samples"]:
        csv_write(root / "resources.csv", data["samples"])
    print(len(data["minutes"]), len(data["samples"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dir", "mission", "meter"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    export(a.dir, a.mission, a.meter)


if __name__ == "__main__":
    main()
