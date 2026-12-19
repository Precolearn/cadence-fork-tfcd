"""Build a portable static report. Running with --watch only follows real clock observations."""

import csv
import json
import os
import sys
import time
from pathlib import Path

base = Path(__file__).resolve().parent


def read(name):
    return json.loads((base / name).read_text(encoding="utf-8"))


def write(path, text):
    scratch = path.with_suffix(f".{os.getpid()}.tmp")
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(path)


def build():
    tasks = read("frozen/benchmarks/tcfd/holdout11.json")["tasks"]
    review = {(j["phase"], j["id"], j["mode"]): j for j in read("review.json")}
    assert len(review) == 174
    reviewed_again = {
        (j["phase"], j["id"], j["mode"]): j for j in read("checkout-review.json")
    }
    assert len(reviewed_again) == 66
    data = {
        "tasks": tasks,
        "clock": read("mission/status.json"),
        "history": read("history10.json"),
        "native": read("native-proof.json")["trials"],
        "extra": read("extra-results.json"),
        "extension": read("extra-cases.json")["tasks"],
    }
    table = []
    data["questions"] = read("fresh.json")["tasks"]
    fresh = {(j["phase"], j["id"], j["mode"]): j for j in read("fresh-review.json")}
    assert len(fresh) == 32
    for stage in ("panel", "checkout-panel", "fresh"):
        if (
            stage == "checkout-panel"
            and not (base / "checkout-panel/summary.json").is_file()
        ):
            continue
        items = {}
        src = (
            (base / "fresh-tasks.jsonl")
            if stage == "fresh"
            else (base / stage / "tasks.jsonl")
        )
        for line in src.read_text().splitlines():
            r = json.loads(line)
            if stage == "fresh" and r["phase"] != "transfer":
                continue
            a = r["response"]
            verdict = (
                review.get((r["phase"], r["id"], r["mode"]), {})
                if stage == "panel"
                else (fresh if stage == "fresh" else reviewed_again)[
                    (r["phase"], r["id"], r["mode"])
                ]
            )
            items.setdefault(r["phase"], {}).setdefault(r["id"], {})[r["mode"]] = {
                "text": a["reply"],
                "ok": r["score"]["passed"],
                "judge": verdict,
                "calls": len(r["calls"]),
                "hit": any(t.get("hit") for t in a["trace"]),
                "steps": [t["detail"] for t in a["trace"]],
                "joules": r["start"]["energy_uj"],
                "compose": next((s for s in a["trace"] if s["tool"] == "compose"), {}),
                "saved": r["files"].get(
                    next(
                        t.get("save")
                        for t in tasks + data["questions"]
                        if t["id"] == r["id"]
                    )
                ),
            }
            table.append(
                [
                    stage,
                    r["id"],
                    r["phase"],
                    r["family"],
                    r["mode"],
                    r["prompt"],
                    a["reply"],
                    r["score"]["passed"],
                    verdict.get("pass"),
                    verdict.get("hallucination"),
                    verdict.get("has_claim"),
                    len(r["calls"]),
                    r["cpu_ns"] / 1e9,
                    verdict.get("reason"),
                    r["start"]["energy_uj"],
                    r["stop"]["energy_uj"],
                    next(
                        (s["signature"] for s in a["trace"] if s["tool"] == "compose"),
                        None,
                    ),
                ]
            )
        data["release" if stage == "checkout-panel" else stage] = {
            "rows": items,
            "summary": {"transfer": read("fresh-summary.json")["results"]}
            if stage == "fresh"
            else read(stage + "/summary.json")["body"]["summary"],
        }
    temp = base / f".answers.{os.getpid()}.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "stage",
                "id",
                "phase",
                "family",
                "mode",
                "prompt",
                "reply",
                "auto_pass",
                "reviewed_pass",
                "error",
                "checkable",
                "calls",
                "cpu_s",
                "review",
                "package_start_uj",
                "package_stop_uj",
                "signature",
            ]
        )
        for row in table:
            writer.writerow(
                [
                    "'" + v
                    if isinstance(v, str) and v.startswith(("=", "@", "-", "+"))
                    else v
                    for v in row
                ]
            )
    temp.replace(base / "answers.csv")
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    write(
        base / "index.html",
        (base / "view.html").read_text().replace("__EVIDENCE__", raw),
    )
    return data["clock"]["state"]


if __name__ == "__main__":
    last = None
    while True:
        clock = base / "mission/status.json"
        version = clock.stat().st_mtime_ns
        if last != version:
            state = build()
            last = version
            if state != "running":
                break
        if "--watch" not in sys.argv:
            break
        time.sleep(12)
