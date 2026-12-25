"""Apply a fixed draw protocol to different orders of the same participants."""

import argparse
from pathlib import Path

from fault_eval import demand
from paired_replay_eval import ROOT, SHA, SOURCE, collect

from tfcd.artifacts import digest, write

PLAN = "243ca4a8035f89dadc635344311ab90b933fa38efddbf360d1a39bdcc5aedc81"
PARENT = "b9f347c18e6a7635a307486df885d53fc6657b967ee2e1ba3b737c742dea0738"


def capture(har, wisdm, folder):
    root = ROOT / "research"
    demand(
        digest(root / "PERSONAL_LIMIT_PROTOCOL.md") == PLAN
        and digest(root / "evidence/owner-balance.json") == PARENT
        and digest(har) == SOURCE
        and digest(wisdm) == SHA,
        "inputs",
    )
    info = collect(har, wisdm, folder, (441,))
    write(folder / "trace.json", dict(protocol=PLAN, prior=PARENT, har=SOURCE, wisdm=SHA, trials=info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        parser.add_argument(key, type=Path)
    capture(**vars(parser.parse_args()))
