"""Replay adjacent prefix swaps at the actual write disagreements of five locked policies."""

import argparse
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from context_lock_build import replace_one
from cut_elimination_eval import draws
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from negative_table_eval import build_driver
from write_reasons_eval import CLAUSES, variant

from tfcd.artifacts import digest

PLAN = "54002dff8098a0cc7a9ab0ed9383e3d6b226e1c96bc46ce2d84e04be93a1615a"
CODE = "a150f0cc8f156d4ee0651b04bc0fc048f2a456985f0e8c116ca8665831f4f4ee"
FOLLOW = "f3f26d3af8781cd08c70949d3d7923aeb6510d55d2fd0115da3e414a57ee3658"
STRESS = "516f13cee80288b98f3d468793184b009c1f6eb858f21e9933db0709775e57c9"
SOURCE = ROOT / "tools/entry_swap.c"
PRIOR = ROOT / "research/evidence/cut-followup.json"
ORDERS = (2027085501, 2027098201)
KEYS = ("fast5-0", "gap5-0", "fast7-0", "gap7-0", "gap7-1")
HOOK = """
use core::sync::atomic::{AtomicU32,Ordering::Relaxed};
static SELECTED:AtomicU32=AtomicU32::new(0);
static OBSERVED:AtomicU32=AtomicU32::new(u32::MAX);
#[no_mangle]
pub extern "C" fn switch_arm(j:u32) {
    SELECTED.store(j,Relaxed);
    OBSERVED.store(u32::MAX,Relaxed);
}
#[no_mangle]
pub extern "C" fn last_entry()->u32 { OBSERVED.load(Relaxed) }
"""


def scope(har):
    demand(
        digest(ROOT / "research/ENTRY_SWAP_PROTOCOL.md") == PLAN and digest(SOURCE) == CODE, "protocol"
    )
    demand(digest(PRIOR) == FOLLOW and digest(PRIOR.with_name("cut-stress.json")) == STRESS, "inputs")
    info = json.loads(PRIOR.read_bytes())
    demand(set(info["tape"]["points"]) == set(KEYS), "policy set")
    demand(
        json.loads(PRIOR.with_name("cut-stress.json").read_bytes())["tape"]["har"] == digest(har),
        "archive",
    )
    return info["tape"]["points"]


def instrument(points):
    source, control, _ = variant("m7")
    parts = []
    for j, name in enumerate(KEYS):
        c = points[name][3]
        clause = f"self.fast > {c}" if name.startswith("fast") else f"signed - self.fast <= {c}"
        other = "self.ans.mode == 1" if "7-" in name else "false"
        parts.append(
            f"if low || {other} || (write_conflict && (self.ans.mode == 1 || {clause})) {{ mask |= {1 << j}; }}"
        )
    body = (
        """
    let low = self.votes(self.context,&self.last_key,enabled)[a]<0.2;
    let location=u32::from(write_conflict) + 2*u32::from(self.ans.mode==1) + 4*u32::from(low);
    let mut mask=0u32;
    if reward { if location!=0 { mask=31; } } else {
    """
        + "\n".join(parts)
        + """
    }
    OBSERVED.store(location + 8*u32::from(reward) + (mask<<4),Relaxed);
    let insert=mask & (1<<SELECTED.load(Relaxed)) != 0;
    """
    )
    return replace_one(source, "let insert = " + " || ".join(CLAUSES) + ";", body) + HOOK, control


def collect(job):
    exe, payload = job
    return subprocess.check_output([exe], input=payload)


def run(har, out, workers):
    demand(1 <= workers <= 8, "workers")
    points = scope(har)
    out.mkdir()
    path = out / "swaps.gz"
    data = train_data(har)[0][:2]
    trace = hashlib.sha256()
    groups = []
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        path.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as tape,
    ):
        exe = build_driver(Path(tmp), SOURCE, *instrument(points))
        for seed in ORDERS:
            trials = list(draws(data, seed))
            sizes = []
            for raw in pool.map(collect, [(exe, x) for x, _, _ in trials]):
                demand(len(raw) >= 5 * 1443 and (len(raw) - 5 * 1443) % 87 == 0, "swaps")
                sizes.append(len(raw))
                trace.update(raw)
                tape.write(raw)
            groups.append(dict(seed=seed, sizes=sizes, inputs=[v for _, _, v in trials[::2]]))
            print(seed, sum((v - 5 * 1443) // 87 for v in sizes), flush=True)
    save(
        out / "groups.json",
        dict(
            schema="tfcd.entry-swap-inputs.v1",
            protocol=PLAN,
            driver=CODE,
            follow=FOLLOW,
            stress=STRESS,
            har=digest(har),
            points=points,
            archive=digest(path),
            trace=trace.hexdigest(),
            groups=groups,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
