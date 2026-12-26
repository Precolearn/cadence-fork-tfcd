"""Replay the signed local test and six midpoints locked on two known challenges."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from context_lock_build import replace_one
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from margin_grid_eval import make
from margin_grid_immediate import CONTROLS, FIELDS, series
from switch_confirm_eval import LABEL, locked
from write_reasons_eval import CLAUSES, ORDERS, TRIALS, request

from tfcd.artifacts import digest

PLAN = "a86471e7e7f3eb4df0cb657cc4581476aa210c9cdc299212622d8d352edbe682"
DESIGN = ROOT / "research/POLICY_CHECK_PROTOCOL.md"
PARENT = "bbef84e5e40e29bd33e415f073b7bdeddc34a11d871ab7e217b18857213e2735"
BASE = ROOT / "research/evidence/write-reasons.json"
CASES = {
    "local5": None,
    "local7": None,
    "vote5": 3.7575344489039884,
    "vote7": 3.735001970960041,
    "fast5": 0.010585283701056056,
    "fast7": 0.008923383463426518,
    "gap5": 2.365104446429938,
    "gap7": 2.365615559394877,
}
KEYS = tuple(CASES)


def variant(key):
    demand(key in CASES, "fixed case")
    code, ctl, sensor = locked(LABEL)
    param = CASES[key]
    mode = key[:-1]
    control = "self.ans.mode == 1" if key.endswith("7") else "false"
    marker = "self.fallback.add(obs, a, reward);"
    if mode == "local":
        code = replace_one(code, marker, "let prior = self.fallback.votes(&obs);\n        " + marker)
    threshold = {
        "local": "(prior[a]-prior[1-a]) <= 0.0",
        "vote": f"signed <= {param}",
        "fast": f"self.fast > {param}",
        "gap": f"signed - self.fast <= {param}",
    }[mode]
    # B may be the only reason to learn at k=2. At k=3 both tables always learn.
    write = f"""let low = self.votes(self.context, &self.last_key, enabled)[a] < 0.2;
        let insert = if reward {{
            write_conflict || self.ans.mode == 1 || low
        }} else {{
            low || {control} || (write_conflict && (self.ans.mode == 1 || ({threshold})))
        }};
        if insert"""
    return replace_one(code, "if " + " || ".join(CLAUSES), write), ctl, sensor


def scope(workers, prior=BASE):
    demand(1 <= workers <= 8 and digest(DESIGN) == PLAN and digest(prior) == PARENT, "contract")
    return dict(protocol=PLAN, parent=PARENT, settings=CASES)


def instant(out, har, workers, prior=BASE):
    meta = scope(workers, prior)
    parent = json.loads(prior.read_bytes())
    demand(parent["starts"] == list(ORDERS), "frozen order")
    data = train_data(har)[0][:2]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in KEYS:
            make(root, name, False, variant=variant)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cells = {}
            for seed, row in pool.map(partial(series, keys=KEYS), [(root, data, s) for s in ORDERS]):
                cells[seed] = row
                print(seed, flush=True)
    save(
        out,
        dict(
            schema="tfcd.policy-now.v1",
            **meta,
            har=digest(har),
            fields=list(FIELDS),
            order=[*CONTROLS, *KEYS],
            cells=cells,
        ),
    )


def delayed(out, workers, prior=BASE):
    meta = scope(workers, prior)
    out.mkdir()
    path = out / "paths.gz"
    trace = hashlib.sha256()
    sizes = {}
    with (
        path.open("xb") as f,
        gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for name in KEYS:
            with TemporaryDirectory() as root:
                exe = make(Path(root), name, True, variant=variant)
                sizes[name] = []
                for n, raw in pool.map(partial(request, exe), TRIALS):
                    sizes[name].append(n)
                    trace.update(raw)
                    tape.write(raw)
                    if len(sizes[name]) in (1, 20, 40, 60, 80, 81):
                        print(name, len(sizes[name]), sum(sizes[name]), flush=True)
    save(
        out / "masks.json",
        dict(
            schema="tfcd.policy-late.v1",
            **meta,
            counts=sizes,
            trace=trace.hexdigest(),
            archive=digest(path),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--har", type=Path)
    args = p.parse_args()
    if args.har:
        instant(args.output, args.har, args.workers)
    else:
        delayed(args.output, args.workers)
