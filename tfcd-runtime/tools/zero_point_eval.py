"""Draw the additional 512 sealed panels for the zero-balance comparison."""

import argparse
from pathlib import Path

from disagreement_route_eval import ALL, generate
from fault_eval import demand
from live_context_eval import ROOT

from tfcd.artifacts import digest

NEW = tuple(2027190101 + 100 * i for i in range(512))
PLAN = "605186c17a808fcd094297b792e4bde05fd8d70ab2563dd1d91e5b635d590a90"
PARENT = "0595fcf64d4f93722cc7129e849fcf58e3c51e9e3ab326df91336ec9c2b2e3de"
TIMING = "e3bbe0899d573dd3eb290e72b88b79d9329ab0a49d7873442e2c588a427404c4"
PRIOR = ROOT / "research/evidence/disagreement-route.json"


def validate():
    demand(len(set(ALL + NEW)) == 1544, "overlap")
    demand(
        digest(ROOT / "research/ZERO_POINT_PROTOCOL.md") == PLAN
        and digest(PRIOR) == PARENT
        and digest(PRIOR.with_name("intent-timing.json")) == TIMING,
        "prerequisites",
    )


def run(har, out, workers):
    validate()
    generate(har, out, workers, NEW, "tfcd.zero-point-inputs.v1", PLAN)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
