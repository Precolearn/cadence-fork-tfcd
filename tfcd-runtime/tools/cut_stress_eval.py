"""Test the last complete band on a frozen list of 512 paired training orders."""

import argparse
import json
from pathlib import Path

from cut_elimination_eval import CODE, KEYS, SOURCE, cuts
from cut_followup_eval import BATCHES
from cut_held_eval import collect
from fault_eval import demand
from live_context_eval import ROOT

from tfcd.artifacts import digest

PLAN = "86394b325fb92b16428a4310024b153e7a8e127810fb6b30e87d935ea4062d22"
PARENT = "ccc7d6458b5a090c93ab19eabd94d88db7b0c679a4bfe09fbd66cb6d01c63709"
PRIOR = ROOT / "research/evidence/cut-held.json"
SEEDS = tuple(2027090101 + j * 100 for j in range(512))
MID = 3.701494426280242
KEY = "254/gap_low"


def scope(har):
    demand(
        digest(ROOT / "research/CUT_STRESS_PROTOCOL.md") == PLAN
        and digest(SOURCE) == CODE
        and digest(PRIOR) == PARENT,
        "scope",
    )
    panels = json.loads(PRIOR.read_bytes())
    live = {name: [] for name in KEYS.values()}
    for piece in panels["panels"]:
        live[piece["name"]].extend(piece["survive"])
    spans = list(cuts(live))
    demand(
        len(spans) == 1 and spans[0][1] == KEY and (spans[0][2] + spans[0][3]) / 2 == MID, "single band"
    )
    demand(panels["tape"]["har"] == digest(har) and len(set(SEEDS + BATCHES)) == 776, "input")
    return live


def run(har, out, workers):
    demand(1 <= workers <= 8, "workers")
    collect(har, out, workers, list(cuts(scope(har))), SEEDS, "tfcd.cut-stress-inputs.v1", PLAN, PARENT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    run(args.har, args.out, args.workers)
