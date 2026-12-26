"""Freeze the issued vote before the delayed receipt and remove one component at a time."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_issued_outcome import action, table
from context_lock_build import build, replace_one
from fault_eval import demand, save
from live_context_eval import ROOT
from margin_grid_eval import make
from write_reasons_eval import TRIALS, request, variant
from write_reasons_scores import records

from tfcd.artifacts import digest, fixture
from tfcd.session import AuditSession, native

PLAN = "641ecde2c64fc4ac3f5629102a167ddc608879b59e2d2e1f1b1c48a8c27f1e84"
DESIGN = ROOT / "research/SHARED_ALERT_PROTOCOL.md"
BASE = ROOT / "research/evidence/write-reasons.json"
PARENT = "bbef84e5e40e29bd33e415f073b7bdeddc34a11d871ab7e217b18857213e2735"
KEYS = ("m7", "n5", "n4")
LABELS = ("mixed", "no_shared", "fallback", "no_motor", "ring", "no_ring", "active")
HOOK = """
use core::sync::atomic::{AtomicU8, Ordering::Relaxed};
static SNAP: AtomicU8=AtomicU8::new(0);
#[no_mangle]
pub extern "C" fn ablations() -> u8 { SNAP.swap(0,Relaxed) }
"""
OBSERVE = """
        let ring=self.votes(context,&key,false);
        let fallback=self.fallback.votes(&key[..4]);
        let mut proto=[0.0;2];
        for (arm,x) in proto.iter_mut().enumerate() {
            let mut dot=0.0;
            for i in 0..16 {dot+=self.snapshot.readout[context][arm][i]*key[i];}
            *x=4.*(dot * core::f64::consts::FRAC_1_SQRT_2 - 0.7).max(0.);
            assert_eq!(ring[arm]+*x, v[arm]);
        }
        let pick=|x:[f64;2]| x[1]+0.12*state.fired[1] > x[0]+0.12*state.fired[0];
        let trial=[pick(v),pick(ring),fallback[1]>fallback[0],v[1]>v[0],ring[1]>ring[0],pick(proto)];
        let mut mask=64;
        for (j,r) in trial.iter().enumerate(){ mask|=u8::from(*r)<<j; }
        SNAP.store(mask,Relaxed);
"""


def program(name):
    demand(name in KEYS, "study arm")
    src, ctl, _ = variant(name)
    point = "let v = self.votes(context, &key, true);"
    return replace_one(src, point, point + OBSERVE) + HOOK, ctl


def emit(path, model, stream, packet, fault):
    lib = native(path)
    lib.ablations.restype = ct.c_uint8
    issued, asked, _, admitted, replayed, right, paid = table(packet)[0]
    permanent = AuditSession(model, library=path, guarded=True)
    reward = None
    first = None
    frozen = None
    context = None

    def predict(x):
        if frozen is not None:
            choice = frozen.recall(x, context)
            mask = lib.ablations()
            demand(mask >= 64 and mask & 1 == choice, "frozen choice")
            return choice, mask
        temp = AuditSession(model, library=path, guarded=True)
        if first is not None:
            action(temp, stream[first], None)
        choice = action(temp, x, reward).action
        return choice, 63 * choice

    flags = bytearray()
    for t, x in enumerate(stream):
        chosen, word = predict(x)
        demand(chosen == issued[t], "issued")
        flags.append(word)
        j = t - 4
        if j < 0 or j == fault or not asked[j]:
            continue
        current, _ = predict(stream[j])
        demand(current == replayed[j] and admitted[j] == (current == issued[j]), "agreement")
        if current != issued[j]:
            continue
        demand(paid[j] == right[j] and action(permanent, stream[j], reward).action == current, "ledger")
        reward = bool(right[j])
        if first is None:
            first = j
        else:
            frozen = AuditSession.restore(model, permanent.checkpoint(), library=path)
            context = action(frozen, stream[j], reward).context
    demand(len(flags) == 680 and frozen is not None, "full trial")
    return bytes(flags)


def packets(cfg, key, job, raw):
    p, i, move = job
    index = 80 if move else p * 20 + i
    old = cfg["late"][key][index]
    demand(hashlib.sha256(raw).hexdigest() == old["trace"] and len(raw) == old["paths"] * 850, "anchor")
    yield index, i, -1, raw[:595]
    if move:
        marks = np.unpackbits(np.frombuffer(raw[85:170], "u1"), bitorder="little")
        demand(marks[8], "disputed")
        off = 850 * (1 + int(marks[:8].sum()))
        yield index, i, 8, raw[off : off + 595]


def streams(tmp, prior, source):
    if source:
        book = json.loads((source / "masks.json").read_bytes())
        demand(book == prior["tape"], "raw source")
        for key, job, raw in records(source, book):
            if key in KEYS:
                for args in packets(prior, key, job, raw):
                    yield key, args
    else:
        for key in KEYS:
            exe = make(tmp, key, True, variant=variant)
            for job in TRIALS:
                _, raw = request(exe, job)
                for args in packets(prior, key, job, raw):
                    yield key, args


def single(job):
    path, body = job
    index, i, fault, packet = body
    models, x, _ = fixture()
    return bytes([index, i, fault + 1]) + packet + emit(path, models[i], x[i], packet, fault)


def run(out, workers, source=None):
    demand(1 <= workers <= 8 and digest(DESIGN) == PLAN and digest(BASE) == PARENT, "contract")
    prior = json.loads(BASE.read_bytes())
    out.mkdir()
    archive = out / "decisions.gz"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        libraries = {key: build(root / ("snap-" + key), *program(key)) for key in KEYS}
        jobs = {key: [] for key in KEYS}
        for key, args in streams(root, prior, source):
            jobs[key].append((libraries[key], args))
        trace = hashlib.sha256()
        with (
            archive.open("xb") as f,
            gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as tape,
            ProcessPoolExecutor(max_workers=workers) as pool,
        ):
            for key in KEYS:
                demand(len(jobs[key]) == 82, "size")
                for data in pool.map(single, jobs[key]):
                    trace.update(data)
                    tape.write(data)
                print(key, len(jobs[key]), flush=True)
    save(
        out / "receipt.json",
        dict(
            schema="tfcd.alert-decisions.v1",
            protocol=PLAN,
            parent=PARENT,
            keys=list(KEYS),
            labels=list(LABELS),
            archive=digest(archive),
            trace=trace.hexdigest(),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    opt = ap.parse_args()
    run(opt.output, opt.workers, opt.source)
