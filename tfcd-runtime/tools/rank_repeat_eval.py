"""Repeat the rank alarm on four unseen blocks without touching the live agent."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from context_shift_eval import ARMS, WIDTH, R, sample
from fault_eval import demand

from tfcd.artifacts import digest, fixture, write

PLAN = "73570cd743416067faa8fe33b012ee5d6f871d865e431e5ccce8dd731f7d192c"
PRIOR = "478313b4ab5c7d5489f5b0ade0b512f78f1fae9ce72a7aac907a792d0433259f"


def inputs(har):
    parent = R / "evidence/context-shift.json"
    demand(digest(parent) == PRIOR and digest(R / "RANK_REPEAT_PROTOCOL.md") == PLAN, "protocol")
    demand(digest(har) == json.loads(parent.read_bytes())["trace"]["har"], "dataset")
    models, x, _ = fixture()
    train, yt, _, test, yq, _ = hard_eval.load_har(har)
    banks = {"real": hard_eval.real_bank(train, yt, test, yq)}
    for g in range(6, 22):
        for i, m in enumerate(models):
            past, before, q, truth, *_ = hard_eval.founder_pack(
                "real", i, x, 20000 * g + 200 + i, banks, True, None
            )
            seen = past[:420].copy()
            seen[300:] = seen[300:, [2, 3, 0, 1]]
            cut = int(np.random.default_rng([25122761, g, i]).integers(40, 78))
            yield (g, i, cut), m, seen, before[:420].astype(int), q[:120], truth[:120].astype(int)


def capture(har, out):
    out.mkdir(parents=True, exist_ok=False)
    signature = hashlib.sha256()
    wire = hashlib.sha256()
    sources = json.loads((R / "evidence/capacity.json").read_bytes())["source"]
    with (
        (out / "revisit.bin.gz").open("xb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as f,
    ):
        for key in ARMS:
            lib = compile_variant(out, key)
            demand(
                {stem: digest(out / key / "src" / (stem + ".rs")) for stem in ("actor", "control")}
                == sources[key],
                "library",
            )
            for coordinate, m, seen, before, q, y in inputs(har):
                g, i, k = coordinate
                chunk = bytes(coordinate) + sample(m, seen, before, q, y, k, lib, wire)
                demand(len(chunk) == WIDTH, "record size")
                f.write(chunk)
                signature.update(chunk)
                if i == 19:
                    print(key, g, flush=True)
    write(out / "trace.json", dict(har=digest(har), wire=wire.hexdigest(), records=signature.hexdigest()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("har", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    capture(args.har, args.out)
