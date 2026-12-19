"""Refresh only from existing authorized runs. This worker cannot create decisions."""

import json
import time

from analyze import ROOT, refresh, wall_seeds

if __name__ == "__main__":
    sources = [ROOT / f"wall-seed{s}.jsonl" for s in wall_seeds]
    prior = [
        ROOT.parent / f"TCFD-{v}" / f"wall-seed{s}.jsonl"
        for v, s in ((4, 18), (4, 21), (5, 21), (5, 30), (6, 21), (6, 32), (6, 42))
    ]
    comparison = ROOT / "comparison.json"
    sizes = None
    while True:
        files = [*sources, *prior, comparison, ROOT / "template.html"]
        updated = [p.stat().st_mtime_ns if p.exists() else 0 for p in files]
        if sizes != updated:
            data = json.loads(comparison.read_text()) if comparison.exists() else {}
            status = refresh(data)
            sizes = updated
            if all(z["active_complete"] for z in status["paced"]):
                break
        if all(time.time() - p.stat().st_mtime > 180 for p in sources):
            raise SystemExit("No fresh records for three minutes. Check state before resuming.")
        time.sleep(10)
