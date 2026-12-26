"""Check distinct orders across all five panels and reissue the 512 new ones."""

import argparse
import hashlib
import json
from pathlib import Path

from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import ROOT, check
from check_disagreement_replay import ORDERS, replay

NEW = list(range(2027190101, 2027241301, 100))
PLAN = ROOT / "research/ZERO_POINT_PROTOCOL.md"
PARENT = ROOT / "research/evidence/disagreement-route.json"


def verify(folder, har, workers):
    check(len(set(ORDERS + NEW)) == 1544, "starts")
    old = json.loads(PARENT.read_bytes())["tape"]
    data = read(har)[0]
    known = [ident for seed in ORDERS for _, _, ident in samples(data, seed)]
    check(
        old["starts"] == ORDERS and old["orders"] == hashlib.sha256("".join(known).encode()).hexdigest(),
        "previous orders",
    )
    more = replay(folder, har, workers, NEW, PLAN, "tfcd.zero-point-inputs.v1")
    check(len(set(known + more)) == 30880, "duplicate draw")
    print("Verified 20,480 new paths with 13,926,400 steps and 30,880 distinct paired draws.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("--workers", type=int, default=2)
    verify(**vars(p.parse_args()))
