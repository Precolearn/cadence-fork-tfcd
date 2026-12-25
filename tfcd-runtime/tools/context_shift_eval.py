"""Replay a clean rule, one false feedback event and an undisclosed reversal on identical inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import hard_eval
import numpy as np
from capacity_build import compile_variant
from context_set_eval import ARMS, probes
from fault_eval import demand
from uncued_eval import STEPS, R, act, prefix

from tfcd.artifacts import digest, fixture, write
from tfcd.session import AuditSession

PLAN = "e9d20ab14323c413bb7967381e1d6e88014fd529a865e6b3107807bc3dd3fc99"
PRIOR = "cf4b2a4e734fa5839932dd423a3b677b2a4203a11f09ca60660edb9830431442"
BASES = (0, 20200, 40200, 60200, 80200, 100200)
RUN = "consolidated"
WIDTH = 3 + 120 * 8 + 6 * 120 * 2


def inputs(har):
    models, x, y = fixture()
    train, ytr, _, test, yte, _ = hard_eval.load_har(har)
    banks = {"real": hard_eval.real_bank(train, ytr, test, yte)}
    for g, seed in enumerate(BASES):
        for i, m in enumerate(models):
            if g == 0:
                past, before, q, truth = x[i], y[i], x[i, 560:], y[i, 560:]
            else:
                past, before, q, truth, *_ = hard_eval.founder_pack(
                    "real", i, x, seed + i, banks, True, None
                )
            seen = past[:420].copy()
            seen[300:] = seen[300:, [2, 3, 0, 1]]
            cut = int(np.random.default_rng([25122761, g, i]).integers(40, 78))
            yield (g, i, cut), m, seen, before[:420].astype(int), q[:STEPS], truth[:STEPS].astype(int)


def sample(m, seen, labels, q, y, cut, library, wire):
    _, saved, last, level, _, _, start = prefix(m, seen, labels, RUN, library)
    wire.update(start)
    settled = AuditSession.restore(m, saved, library=library)
    act(settled, q[0], last, 420, RUN, level)
    before = settled.checkpoint()
    context = np.asarray([probes(settled, v) for v in q], dtype="u1")
    demand(before == settled.checkpoint(), "mutation")
    wire.update(context.tobytes())
    view = bytearray(context.tobytes())
    for initial in range(2):
        previous = []
        for branch in range(3):
            agent = AuditSession.restore(m, saved, library=library)
            report = last
            stage = level
            history = bytearray()
            for j, v in enumerate(q):
                decision, h, _, trace = act(agent, v, report, 420 + j, RUN, stage)
                stage = decision.mode
                altered = (branch == 1 and j == cut) or (branch == 2 and j >= cut)
                report = bool(decision.action == (int(y[j]) ^ initial ^ int(altered)))
                history.extend(trace)
                view.extend([h, decision.action])
            wire.update(history)
            previous.append(history)
        stop = 192 * (cut + 1)
        demand(previous[0][:stop] == previous[1][:stop] == previous[2][:stop], "leaked cut")
        demand(previous[1][: stop + 192] == previous[2][: stop + 192], "leaked duration")
    return view


def capture(har, out):
    parent = R / "evidence/context-set.json"
    demand(digest(parent) == PRIOR and digest(R / "CONTEXT_SHIFT_PROTOCOL.md") == PLAN, "protocol")
    record = json.loads(parent.read_bytes())
    demand(digest(har) == record["trace"]["har"], "dataset")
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
