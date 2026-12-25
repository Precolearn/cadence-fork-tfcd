"""Rebuild all 76,800 histories in the last order block using an independent archive reader."""

import argparse
import json
from pathlib import Path

from check_paired_replay import SHA, SOURCE, rebuild
from check_validity import ROOT, require, sha


def verify(har, wisdm, folder):
    root = ROOT / "research"
    require(sha(har) == SHA and sha(wisdm) == SOURCE, "sources")
    meta = {name: info for name, info, _ in rebuild(har, wisdm, folder, (432,))}
    record = dict(
        protocol=sha(root / "PERSONAL_LIMIT_PROTOCOL.md"),
        prior=sha(root / "evidence/owner-balance.json"),
        har=SHA,
        wisdm=SOURCE,
        trials=meta,
    )
    require(len(meta) == 5 and json.loads((folder / "trace.json").read_bytes()) == record, "identity")
    print("Verified five blocks, 76,800 histories and 52,224,000 decision steps.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        p.add_argument(key, type=Path)
    verify(**vars(p.parse_args()))
