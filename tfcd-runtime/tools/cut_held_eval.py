"""Cover every remaining band for every previously held order, including failed ones."""

import argparse
import gzip
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from cut_elimination_eval import CODE, SOURCE, chunk, compile_driver, cuts, draws
from cut_followup_eval import HELD
from fault_eval import demand, save
from live_context_eval import ROOT, train_data

from tfcd.artifacts import digest

PLAN = "bab9150eb0a8a8f4c0a0aec1cef50d9b27202e2d119e8a9098f7be4c94541ddc"
PREVIOUS = ROOT / "research/evidence/cut-elimination.json"
PARENT = "7cd6e499e663dd04d5f035a14bc05b4805839a870586adbe865458c16b18fd77"


def scope(har):
    demand(
        digest(ROOT / "research/CUT_HELD_PROTOCOL.md") == PLAN
        and digest(SOURCE) == CODE
        and digest(PREVIOUS) == PARENT,
        "scope",
    )
    book = json.loads(PREVIOUS.read_bytes())
    demand(book["tape"]["har"] == digest(har) and len(HELD) == 64, "input")
    return book["surviving"]


def run(har, out, workers):
    spans = list(cuts(scope(har)))
    demand(len(spans) == 5 and 1 <= workers <= 8, "settings")
    collect(har, out, workers, spans, HELD, "tfcd.cut-held-inputs.v1", PLAN, PARENT)


def collect(har, out, workers, spans, seeds, schema, plan, parent):
    packet = struct.pack("<I", len(spans)) + b"".join(
        struct.pack("<BBdd", *code, lo, hi) for code, _, lo, hi in spans
    )
    data = train_data(har)[0][:2]
    out.mkdir()
    path = out / "cuts.gz"
    trace = hashlib.sha256()
    groups = []
    with (
        TemporaryDirectory() as home,
        path.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        exe = compile_driver(Path(home))
        for seed in seeds:
            trials = list(draws(data, seed))
            jobs = [(exe, body + packet) for body, _, _ in trials]
            sizes = []
            for rec in pool.map(chunk, jobs):
                sizes.append(len(rec) // 112)
                tape.write(rec)
                trace.update(rec)
            groups.append(dict(seed=seed, orders=[mark for _, _, mark in trials[::2]], sizes=sizes))
            print(seed, sum(sizes), flush=True)
    save(
        out / "groups.json",
        dict(
            schema=schema,
            protocol=plan,
            driver=CODE,
            parent=parent,
            har=digest(har),
            groups=groups,
            archive=digest(path),
            trace=trace.hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    run(args.har, args.out, args.workers)
