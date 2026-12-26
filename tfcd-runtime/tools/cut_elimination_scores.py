"""Account for every paired veto from the full set of previously admissible spans."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from cut_elimination_eval import CODE, KEYS, ORDER, PARENT, PLAN, WORLDS, draws, narrow, read_trial, start
from fault_eval import demand, save
from live_context_eval import train_data

from tfcd.artifacts import digest


def score(folder, har):
    live, old = start(har)
    data = train_data(har)[0][:2]
    path = folder / "cuts.gz"
    meta = json.loads((folder / "groups.json").read_bytes())
    groups = meta["groups"]
    demand(
        meta
        == dict(
            schema="tfcd.cut-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            har=digest(har),
            groups=groups,
            archive=digest(path),
            trace=meta["trace"],
        ),
        "raw",
    )
    trace = hashlib.sha256()
    exhausted = {}
    history = []
    total = 0
    with gzip.open(path, "rb") as f:
        for j, batch in enumerate(groups):
            seed = batch["seed"]
            demand(j < len(ORDER) and seed == ORDER[j] and any(live.values()), "batch order")
            samples = list(draws(data, seed))
            demand(batch["orders"] == [v[2] for v in samples[::2]], "draws")
            streams = []
            for n, (_, y, _) in zip(batch["sizes"], samples, strict=True):
                demand(0 < n < 100000, "size")
                raw = f.read(n * 112)
                demand(len(raw) == n * 112, "shortened")
                trace.update(raw)
                streams.append(read_trial(raw, live, y))
                total += n
            pos = old["starts"].index(seed)
            base = [old["now"][w][pos][0] for w in WORLDS]
            remaining, records = narrow(live, streams, base)
            for k in KEYS.values():
                if live[k] and not remaining[k]:
                    exhausted[k] = seed
            history.append(dict(seed=seed, controls=base, regions=records))
            live = remaining
        demand(not f.read(1) and trace.hexdigest() == meta["trace"], "archive")
    demand(len(groups) == len(ORDER) or not any(live.values()), "unfinished")
    return dict(
        schema="tfcd.cut-elimination.v1",
        protocol=PLAN,
        parent=PARENT,
        tape=meta,
        paths=total,
        history=history,
        eliminated=exhausted,
        surviving=live,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.folder, args.har))
