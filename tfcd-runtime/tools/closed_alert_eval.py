"""Replay the issued warning with its own future decisions, queries and matched-action writes."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from context_lock_build import replace_one
from fault_eval import demand, save
from negative_table_eval import build_driver
from shared_alert_eval import KEYS
from single_fault_eval import ROOT, mask
from switch_outage_eval import shifted
from write_reasons_eval import TRIALS, variant

from tfcd.artifacts import digest, fixture

PLAN = "9f4efc5363fcaad3a7048c6aff74fa2806fd71b62b1e4d2e0358ea5577e09da3"
PARENT = "2433a586a4a6e8adfc2b69d51d589d858b5e560f11aa2d44be04ce82c46354be"
CODE = "1889837f5c8f3e0daa34fec4abb23da4deaf410fa854c419f0b7ac6f5c5df691"
SOURCE = ROOT / "tools/closed_alert.c"
PRIOR = ROOT / "research/evidence/shared-alert.json"
ARMS = "ABCDEFGK"
FIELDS = (
    "action",
    "query",
    "hold",
    "kept",
    "replay",
    "success",
    "paid",
    "J",
    "L",
    "local",
    "active",
    "warning",
)
BLOCK = len(ARMS) * len(FIELDS) * 85
HOOK = """
static LOCAL_VOTE: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
#[no_mangle]
pub extern "C" fn ring_only(active: u8) {
    LOCAL_VOTE.store(active != 0,core::sync::atomic::Ordering::Relaxed);
}
fn full_vote() -> bool {
    !LOCAL_VOTE.load(core::sync::atomic::Ordering::Relaxed)
}
"""


def check_inputs():
    demand(
        digest(ROOT / "research/CLOSED_ALERT_PROTOCOL.md") == PLAN and digest(SOURCE) == CODE, "design"
    )
    demand(digest(PRIOR) == PARENT, "prior")


def instrument(key):
    demand(key in KEYS, "arm")
    text, control, _ = variant(key)
    for place, old, new in [
        ("context", "true", "full_vote()"),
        ("self.context", "fresh", "fresh && full_vote()"),
    ]:
        text = replace_one(
            text, f"self.votes({place}, &key, {old});", f"self.votes({place}, &key, {new});"
        )
    return text + HOOK, control


def request(job):
    exe, idx = job
    phase, i, move = TRIALS[min(idx, 80)]
    model, x, y = shifted() if move else fixture()
    fault = 8 if idx == 81 else -1
    other = (i + 10) % 20
    body = b"".join(
        a.tobytes()
        for a in (model[i], x[i], y[i], x[other], fixture()[2][other], mask("delayed", phase, i))
    )
    tape = subprocess.check_output([exe, str(fault)], input=body)
    demand(len(tape) == BLOCK, "row")
    return tape


def generate(folder, workers):
    check_inputs()
    demand(1 <= workers <= 8, "workers")
    folder.mkdir()
    archive = folder / "routes.gz"
    trace = hashlib.sha256()
    with (
        TemporaryDirectory() as tmp,
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as tape,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for key in KEYS:
            root = Path(tmp) / key
            root.mkdir()
            exe = build_driver(root, SOURCE, *instrument(key))
            for data in pool.map(request, [(exe, i) for i in range(82)]):
                trace.update(data)
                tape.write(data)
            print(key, 82, flush=True)
    save(
        folder / "routes.json",
        dict(
            schema="tfcd.closed-alert-raw.v1",
            protocol=PLAN,
            driver=CODE,
            parent=PARENT,
            archive=digest(archive),
            trace=trace.hexdigest(),
            keys=list(KEYS),
            arms=list(ARMS),
            fields=list(FIELDS),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
