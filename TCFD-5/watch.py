"""Refresh the offline page and status from the latest persisted wall samples."""

import json
import time

from analyze import ROOT, refresh, wall_seeds

if __name__ == "__main__":
    data = json.loads((ROOT / "comparison.json").read_text())
    paths = [ROOT / f"wall-seed{s}.jsonl" for s in wall_seeds]
    previous = [ROOT.parent / "TCFD-4" / f"wall-seed{s}.jsonl" for s in (18, 21)]
    sizes = None
    while True:
        updated = [p.stat().st_size for p in paths + previous if p.exists()]
        if sizes != updated:
            refresh(data)
            sizes = updated
        if all(z["active_complete"] for z in data["paced"]):
            break
        if all(time.time() - p.stat().st_mtime > 180 for p in paths):
            raise SystemExit("No new 05 samples for three minutes. Check workers before resuming.")
        time.sleep(10)
