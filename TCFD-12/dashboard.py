"""Compile the frozen first run and a snapshot of ongoing real-time observations.

With --watch, refresh the static outputs when the status or review changes.
No prompts are sent and no model or benchmark code is needed to rebuild.
"""

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLOCK = ROOT / "mission/status.json"
REVIEW = ROOT / "review.json"
RESULT = ROOT / "panel/summary.json"
TEMPLATE = ROOT / "view.html"
HOLDOUT = ROOT / "checkout/benchmarks/tcfd/holdout12.json"
OPS = ("ADD", "SUB", "MUL", "DIV", "MIN", "MAX")


def read(path):
    return json.loads(path.read_bytes())


def cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.lstrip().startswith(("=", "@", "-", "+")):
        return "'" + value
    return value


def build():
    receipt = read(RESULT)
    body = receipt["body"]
    raw = (ROOT / "panel/tasks.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == body["tasks_sha256"]
    entries = [json.loads(line) for line in raw.splitlines()]
    assert len(entries) == 130
    tasks = read(HOLDOUT)["tasks"]
    byid = {t["id"]: t for t in tasks}
    review = (
        {(r["phase"], r["id"], r["mode"]): r for r in read(REVIEW)}
        if REVIEW.exists()
        else {}
    )
    assert not review or len(review) == len(entries)
    proof = read(ROOT / "semantic-proof.json")["scores"]
    data = {
        "tasks": tasks,
        "clock": read(CLOCK),
        "review": bool(review),
        "rows": {},
        "summary": body["summary"],
        "digest": receipt["digest"],
        "ops": OPS,
        "probes": {
            group: {key: [d["correct"], d["total"]] for key, d in tests.items()}
            for group, tests in proof.items()
        },
    }
    table = []
    for r in entries:
        phase, key, mode = r["phase"], r["id"], r["mode"]
        task = byid[key]
        assert r["prompt"] == task["prompt"]
        answer = r["response"]
        verdict = review[phase, key, mode] if review else {}
        events = [e for e in answer["trace"] if e["tool"] == "semantic"]
        expected = task.get("ops") or []
        row = {
            "text": answer["reply"],
            "status": answer["status"],
            "ok": r["score"]["passed"],
            "judge": verdict,
            "calls": len(r["calls"]),
            "steps": answer["trace"],
            "events": events,
            "cpu": r["cpu_ns"] / 1e9,
            "saved": r["files"].get(task.get("save")),
            "evidence": answer.get("evidence", []),
            "reasons": r["score"]["reasons"],
        }
        group = data["rows"].setdefault(phase, {}).setdefault(key, {})
        assert mode not in group
        group[mode] = row
        table.append(
            {
                "phase": phase,
                "id": key,
                "family": r["family"],
                "mode": mode,
                "prompt": task["prompt"],
                "reference": task["expected"],
                "reply": row["text"],
                "status": row["status"],
                "auto_pass": row["ok"],
                "reviewed_pass": verdict.get("pass"),
                "error": verdict.get("hallucination"),
                "checkable": verdict.get("has_claim"),
                "review": verdict.get("reason"),
                "calls": row["calls"],
                "cpu_s": row["cpu"],
                "wall_s": r["elapsed_ns"] / 1e9,
                "expected_ops": expected,
                "executed_ops": [e["op"] for e in events],
                "native_ops": sum(e["native"] for e in events),
                "fallback_ops": sum(e["fallback"] for e in events),
                "semantic_events": events,
                "package_start_uj": r["start"]["energy_uj"],
                "package_stop_uj": r["stop"]["energy_uj"],
                "memory_in": r["memory_in"],
                "memory_out": r["memory_out"],
                "saved": row["saved"],
            }
        )
    target = ROOT / f".answers.{os.getpid()}.tmp"
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(table[0].keys())
        writer.writerows([[cell(v) for v in item.values()] for item in table])
    target.replace(ROOT / "answers.csv")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    tmp = ROOT / f".index.{os.getpid()}.tmp"
    tmp.write_text(TEMPLATE.read_text().replace("__EVIDENCE__", text), encoding="utf-8")
    tmp.replace(ROOT / "index.html")
    return data["clock"]["state"]


if __name__ == "__main__":
    watch = "--watch" in sys.argv
    last = None
    while True:
        if not RESULT.is_file() and not watch:
            raise SystemExit("The first run has no complete receipt yet.")
        if RESULT.is_file():
            version = tuple(
                p.stat().st_mtime_ns if p.exists() else 0
                for p in (CLOCK, REVIEW, TEMPLATE, RESULT)
            )
            if last != version:
                state = build()
                print(state, time.strftime("%F %T UTC", time.gmtime()), flush=True)
                last = version
                if not watch or (state != "running" and REVIEW.exists()):
                    break
        time.sleep(12)
