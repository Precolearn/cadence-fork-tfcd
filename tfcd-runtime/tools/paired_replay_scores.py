"""Compare the fixed policies on new draw blocks without fitting them to the observed gains."""

import argparse
import json
from pathlib import Path

from fault_eval import demand
from paired_receipt_scores import LOCKED, PRIMARY, compare, verify_plan
from paired_replay_eval import PARENT, PLAN, SETS, SHA, SOURCE
from qualified_check_scores import ARMS, ROOT, read_part, report

from tfcd.artifacts import digest, write

PRIOR = "98ee989e5f9ee9382394a371d35f4f13b7bed6cffd2b4818f0b62bb3e2751d98"


def score(folder):
    verify_plan()
    demand(digest(ROOT / "research/evidence/paired-receipt.json") == PRIOR, "primary")
    trace = json.loads((folder / "trace.json").read_bytes())
    trials = trace["trials"]
    demand(trace == dict(protocol=PLAN, prior=PARENT, har=SOURCE, wisdm=SHA, trials=trials), "inputs")
    names = {f"{s}-{start}" for s in SETS for start in (393, 417)}
    demand(set(trials) == names, "missing panels")
    panels = {}
    for tag, meta in sorted(trials.items()):
        source, num = tag.rsplit("-", 1)
        first = int(num)
        size = 21 if source.endswith("-new") else 30
        demand(
            meta["draws"] == [first, first + 23]
            and meta["origin"] == first - 9
            and meta["population"] == size
            and meta["streams"] == 15360
            and meta["ticks"] == 10444800,
            "identities",
        )
        data = read_part(folder / (tag + ".bin.gz"), meta)
        demand((data[:, 0] < 2).all() and set(map(int, data[:, 2])) == set(range(9, 33)), "wire")
        panels[tag] = {}
        for j, arm in enumerate(ARMS):
            group = data[data[:, 0] == j]
            reference = report(group, size)
            table = compare(group, reference, LOCKED)
            price = table["methods"][PRIMARY]
            panels[tag][arm] = table
            print(
                tag,
                arm,
                reference["passed"],
                price["strict_saving"],
                table["original"] - price["risk"]["single"]["votes"],
                flush=True,
            )
    return dict(
        schema="tfcd.paired-replay.v1",
        protocol=PLAN,
        parent=PRIOR,
        primary=PRIMARY,
        trace=trace,
        panels=panels,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    demand(not args.output.exists(), "destination")
    write(args.output, score(args.folder))
