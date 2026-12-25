"""Build two frozen blocks for checking repeated proposals after an individual veto."""

import argparse
from pathlib import Path

from fault_eval import demand
from paired_replay_eval import ROOT, SHA, SOURCE, collect

from tfcd.artifacts import digest, write

PLAN = "c55837e61ee05ebc147000a649eb3bead4cb6702bfecd924d58950b6501939be"
PARENT = "243ca4a8035f89dadc635344311ab90b933fa38efddbf360d1a39bdcc5aedc81"


def capture(har, wisdm, folder):
    root = ROOT / "research"
    demand(
        digest(root / "VETO_MEMORY_PROTOCOL.md") == PLAN
        and digest(root / "PERSONAL_LIMIT_PROTOCOL.md") == PARENT
        and digest(har) == SOURCE
        and digest(wisdm) == SHA,
        "inputs",
    )
    info = collect(har, wisdm, folder, (465, 489))
    write(folder / "trace.json", dict(protocol=PLAN, prior=PARENT, har=SOURCE, wisdm=SHA, trials=info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("har", "wisdm", "folder"):
        parser.add_argument(key, type=Path)
    capture(**vars(parser.parse_args()))
