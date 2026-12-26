"""Reissue the last representable threshold of every path via the split native API."""

import argparse
import ctypes as ct
import gzip
import json
import math
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from check_bank_count import samples
from check_cohort_alarm import read
from check_context_lock import check
from check_expiry import Host
from check_issued_outcome import action, possible, table
from check_reasons_immediate import source
from context_lock_build import build

from tfcd.artifacts import fixture
from tfcd.session import AuditSession, native

HOOK = """
use core::sync::atomic::{AtomicU64,Ordering::SeqCst};
static LEDGER:[AtomicU64;8]=[const {AtomicU64::new(0)};8];
#[no_mangle]
pub extern "C" fn ledger(i:usize)->u64 {LEDGER[i].load(SeqCst)}
fn put(i:usize,v:u64) { LEDGER[i].store(v,SeqCst); }
#[no_mangle]
pub extern "C" fn begin_trial(original: u64, kind:u64, upper:f64) {
    for (j,v) in [original,kind,upper.to_bits(),(-32.0_f64).to_bits(),
           32.0_f64.to_bits(),0,0,0].into_iter().enumerate() {put(j,v);}
}
fn accepted(k:u8,v:f64,f:f64,prior:[f64;2],a:usize) -> bool {
    put(7,ledger(7)|(1<<k));
    if k!=1 {return k>0 && (k!=2 || ledger(0)==254);}
    put(5,ledger(5)+1);
    let kind=ledger(1);
    let ok=if kind==6 {prior[a]<=prior[1-a]} else {
        let z=match kind {0|1=>v,2|3=>f,4|5=>v-f,_=>unreachable!()};
        assert!(z > -31.0 && z < 31.0);
        let low=z<=f64::from_bits(ledger(2));
        if low && z>f64::from_bits(ledger(3)) {put(3,z.to_bits());}
        if !low && z<f64::from_bits(ledger(4)) {put(4,z.to_bits());}
        low == (kind & 1 == 1)
    };
    if ok {put(6,ledger(6)+1);}
    ok
}
"""


def actor():
    code, ctl = source("n4")
    probe = "self.fallback.add(obs, a, reward);"
    clause = "let rules = [4u8, 7u8];\n        if (flag & rules[reward as usize]) != 0"
    check(code.count(probe) == code.count(clause) == 1, "sites")
    src = code.replace(probe, "let prior = self.fallback.votes(&self.last_key[..4]);\n        " + probe)
    branch = "if if reward {flag>0} else {accepted(flag,self.last_votes[a],self.fast,prior,a)}"
    return src.replace(clause, branch) + HOOK, ctl


def last(lo, hi):
    check(-32.0 <= lo < hi <= 32.0, "finite endpoints")
    test = math.nextafter(hi, -math.inf)
    check(lo <= test < hi, "representable")
    return test


def configure(path):
    lib = native(path)
    lib.begin_trial.argtypes = [ct.c_uint64, ct.c_uint64, ct.c_double]
    lib.begin_trial.restype = None
    lib.ledger.argtypes = [ct.c_size_t]
    lib.ledger.restype = ct.c_uint64
    return lib


def cached(path, model, x, held, body, fault):
    """Reuse a sealed projection until a receipt changes the permanent history."""
    issued, asked, expected, used, other, truth, paid = table(body)[0]
    core = AuditSession(model, library=path, guarded=True)
    reward = None
    history = []
    frozen = None
    context = None

    def candidate(item):
        if frozen is not None:
            return frozen.recall(item, context)
        trial = AuditSession(model, library=path, guarded=True)
        if history:
            action(trial, x[history[0]], None)
        return action(trial, item, reward).action

    for t, item in enumerate(x):
        check(candidate(item) == issued[t], "actual issued action")
        j = t - 4
        if j < 0 or j == fault or not asked[j]:
            continue
        again = candidate(x[j])
        result = possible("matched", issued[j], truth[j], again)
        check(again == other[j] and used[j] == (result != -1) and paid[j] == (result == 1), "receipt")
        if result == -1:
            continue
        check(action(core, x[j], reward).action == again, "committed action")
        history.append(j)
        reward = bool(result)
        if len(history) > 1:
            frozen = AuditSession.restore(model, core.checkpoint(), library=path)
            context = action(frozen, x[j], reward).context
    check(frozen is not None and len(history) == int(used.sum()), "last projection")
    stamp = frozen.checkpoint()
    check(
        [candidate(item) for item in held] == expected.tolist() and frozen.checkpoint() == stamp,
        "held decisions",
    )


def run(job):
    path, model, x, y, held, which, packets = job
    lib = configure(path)
    for raw in packets:
        policy, kind = raw[:2]
        lo, hi, number, stored = struct.unpack("<ddII", raw[-24:])
        check(policy in [254, 250] and kind < 7, "family")
        lib.begin_trial(policy, kind, last(lo, hi))
        body = raw[2:-25]
        if which < 2:
            cached(path, model, x, held, body, (-1, 8)[which])
        else:
            record = int.from_bytes(body, "little")
            host = Host(lib, model, x, y)
            a = None
            for t in range(680):
                host.next(t, a, "timely")
                a = host.frame[11]
                if a != record % 2:
                    raise ValueError(f"immediate {policy} {kind} {lo} {hi} {t}")
                record //= 2
        left, right = struct.unpack("<dd", struct.pack("<QQ", lib.ledger(3), lib.ledger(4)))
        check(
            (left, right) == (lo, hi)
            and [lib.ledger(j) for j in [5, 6, 7]] == [number, stored, raw[-25]],
            f"ledger {which} {policy} {kind} {lo} {hi}",
        )
    return len(packets)


def jobs(path, tape, counts, har):
    models, x, _ = fixture()
    streams = list(samples(read(har)[0], 2027072101))
    check(len(counts) == 42, "panels")
    for k, n in enumerate(counts):
        width = 622 if k < 2 else 112
        if k < 2:
            m, points, truth, held = models[17], x[17], None, x[7]
        else:
            i, w = divmod(k - 2, 2)
            points, orig, _ = streams[i]
            truth = orig.copy()
            if w:
                truth[160:300] ^= 1
                truth[420:560] ^= 1
            m, held = models[i], None
        for j in range(0, n, 32):
            packets = [tape.read(width) for _ in range(j, min(n, j + 32))]
            check(all(len(r) == width for r in packets), "truncated")
            yield path, m, points, truth, held, k, packets


def verify(folder, har, workers):
    check(1 <= workers <= 8, "workers")
    counts = json.loads((folder / "counts.json").read_bytes())["counts"]
    with (
        TemporaryDirectory() as tmp,
        gzip.open(folder / "branches.gz", "rb") as tape,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        path = build(Path(tmp) / "actor", *actor())
        total = 0
        for n in pool.map(run, jobs(path, tape, counts, har)):
            total += n
            if total <= 112 or total // 1024 != (total - n) // 1024:
                print(total, flush=True)
        check(total == sum(counts) and not tape.read(1), "all paths")
        print("Verified", total, "opposite ends including every decision, observed address and bound.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("har", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    verify(args.folder, args.har, args.workers)
