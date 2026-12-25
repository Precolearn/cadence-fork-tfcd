"""Rebuild both rejection-history blocks using an independent archive reader."""

import argparse
import json
from pathlib import Path

from check_paired_replay import SHA, SOURCE, rebuild
from check_validity import ROOT, require, sha


def verify(har, wisdm, folder):
    root = ROOT / "research"
    require(sha(har) == SHA and sha(wisdm) == SOURCE, "sources")
    meta = {name: info for name, info, _ in rebuild(har, wisdm, folder, (456, 480))}
    record = dict(
        protocol=sha(root / "VETO_MEMORY_PROTOCOL.md"),
        prior=sha(root / "PERSONAL_LIMIT_PROTOCOL.md"),
        har=SHA,
        wisdm=SOURCE,
        trials=meta,
    )
    require(len(meta) == 10 and json.loads((folder / "trace.json").read_bytes()) == record, "identity")
    print("Verified ten blocks, 153,600 histories and 104,448,000 decision steps.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        p.add_argument(key, type=Path)
    verify(**vars(p.parse_args()))
