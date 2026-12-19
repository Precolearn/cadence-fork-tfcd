"""Refresh the local report when the log size changes. Does not create any new samples."""

import json
import time

from analyze import ROOT, refresh

if __name__ == "__main__":
    data = json.loads((ROOT / "comparison.json").read_text(encoding="utf8"))
    sources = [ROOT / f"wall-seed{seed}.jsonl" for seed in (18, 21)]
    sizes = None
    while True:
        updated = [p.stat().st_size for p in sources]
        if updated != sizes:
            refresh(data)
            sizes = updated
        if all(z["active_complete"] for z in data["paced"]):
            break
        if all(time.time() - p.stat().st_mtime > 180 for p in sources):
            raise SystemExit("No fresh wall records in three minutes. Check worker state.")
        time.sleep(10)
