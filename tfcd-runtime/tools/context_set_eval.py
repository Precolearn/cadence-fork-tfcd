"""Distinguish what the currently visible contexts contain from which one was chosen."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from capacity_build import compile_variant
from fault_eval import demand
from uncued_eval import ERRORS, MODES, STEPS, R, act, branch, prefix, prepare

from tfcd.artifacts import digest, write
from tfcd.session import AuditSession

PLAN = "e5fd58787157bc4659fc74ad7b629cb44a98838c8369f99b4a8253f5827350f7"
PRIOR = "0796a109703632689a86926624adeeb6445a7b4d1012c6892a8184a673cf9cc4"
ARMS = ("native", "dual64")
WIDTH = 8
TAIL = 2 * len(ERRORS) * STEPS * 192
ROW = 3 + STEPS * (14 + 2 * len(ERRORS) * 2)


def probes(session, v):
    reply = []
    for j in range(WIDTH):
        try:
            reply.append(session.recall(v, j))
        except ValueError as exc:
            if str(exc) != "no matching frozen context":
                raise
            reply.append(255)
    n = sum(a < 2 for a in reply)
    demand(n > 0 and all((a < 2) == (i < n) for i, a in enumerate(reply)), "missing context")
    return reply


def observe_all(m, pre, labels, q, y, mode, lib):
    original, tape = branch(m, pre, labels, q, y, mode, lib)
    _, saved, last, level, _, ids, start = prefix(m, pre, labels, mode, lib)
    demand(tape.startswith(start) and original["ids"] == ids, "training trace")
    frozen = np.frombuffer(tape, dtype="u1", offset=len(start), count=STEPS * 195).reshape(STEPS, 195)
    live = np.frombuffer(tape, dtype="u1", offset=len(tape) - TAIL).reshape(2, len(ERRORS), STEPS, 192)
    rows = []
    for i, v in enumerate(q):
        one = AuditSession.restore(m, saved, library=lib)
        decision, local, _, packet = act(one, v, last, 420, mode, level)
        demand(packet == frozen[i, 3:].tobytes(), "independent decision")
        before = one.checkpoint()
        if i == 0:
            bank = [probes(one, x) for x in q]
        readout = probes(one, v)
        demand(readout == bank[i] and decision.action == readout[decision.context], "unsynced readout")
        demand(one.checkpoint() == before, "readout changed checkpoint")
        rows.append([*frozen[i, :3], decision.context, local, decision.action, *readout])
    record = bytes(ids) + np.asarray(rows, "u1").tobytes() + live[:, :, :, [80, 88]].tobytes()
    demand(len(record) == ROW, "short bank record")
    return tape, record


def capture(har, out):
    ref = R / "evidence/uncued.json"
    demand(digest(ref) == PRIOR and digest(R / "CONTEXT_SET_PROTOCOL.md") == PLAN, "plan")
    parent = json.loads(ref.read_bytes())
    demand(digest(har) == parent["har"], "source")
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    compressed = hashlib.sha256()
    archives = json.loads((R / "evidence/capacity.json").read_bytes())["source"]
    with (
        (out / "contexts.bin.gz").open("xb") as target,
        gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as f,
    ):
        for key in ARMS:
            lib = compile_variant(out, key)
            demand(
                {s: digest(out / key / "src" / (s + ".rs")) for s in ("actor", "control")}
                == archives[key],
                "native sources",
            )
            trace = hashlib.sha256()
            for family, seed, m, pre, labels, q, y in prepare(har):
                for mode in MODES:
                    tape, record = observe_all(m, pre, labels, q, y, mode, lib)
                    trace.update(tape)
                    f.write(record)
                    compressed.update(record)
                if (seed + 1) % 5 == 0:
                    print(key, family, seed, flush=True)
            hashes[key] = trace.hexdigest()
    demand(hashes["native"] == parent["trace"], "original wire differs")
    write(out / "trace.json", dict(wire=hashes, derived=compressed.hexdigest(), har=parent["har"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    capture(args.har, args.out)
