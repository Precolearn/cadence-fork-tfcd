"""Compute exact closed binary64 rectangles preserving all state-changing comparisons."""

import ctypes as ct
import hashlib
import struct
import subprocess

import hard_eval as hard
import numpy as np
from bank_count_build import layout
from check_context_lock import votes
from context_lock_build import build, replace_one
from fault_eval import demand
from live_context_eval import ROOT, train_data

from tfcd.artifacts import digest, fixture

PLAN = "0190ef0d2b30ee887c1a3b0031322c6c2cbf6bd45e4220eda47d917d4cd27cb3"
PARENT = "b06eaa01d5260f6ee13ecbd929396c596d55791b7d04276d552eeb5493d53881"
DRIVER = "df3a6baea7e7cf8be3a02a7da1f5504472cfac14593a4f6b457e9cf0226fe7ba"
CODE = ROOT / "tools/margin_witness.c"
STUDY = ROOT / "research/MARGIN_WITNESS_PROTOCOL.md"

# These two slots live only in a disposable build. One caller, no concurrent changes.
READOUT = """
static WM: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
static WF: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
#[no_mangle]
pub extern "C" fn tfcd_witness_set(m:f64, f:f64) -> i32 {
    if !(0.2..=1.0).contains(&m) || !(1.01..=1.1).contains(&f) {return -1;}
    WM.store(m.to_bits(), core::sync::atomic::Ordering::Relaxed);
    WF.store(f.to_bits(), core::sync::atomic::Ordering::Relaxed);
    0
}
/// # Safety
/// Pass a sealed live actor and disjoint aligned output of at least three doubles.
#[no_mangle]
pub unsafe extern "C" fn tfcd_witness_read(ptr:*const core::ffi::c_void, ok:u32, dst:*mut f64)->i32 {
    if ptr.is_null() || dst.is_null() || ok>1 {return -1;}
    let a = unsafe { &*ptr.cast::<Actor>() };
    if a.staged || a.expected == 0 || a.last_action > 1 {return -1;}
    let row = unsafe { core::slice::from_raw_parts_mut(dst,3) };
    row[0]=a.slow;
    row[1]=a.fast;
    let v = a.last_votes[a.last_action];
    row[2]=if ok==1 {-v} else {v};
    0
}
"""


def index(x):
    demand(0.0 < x < np.inf, "positive threshold")
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def value(i):
    return struct.unpack("<d", struct.pack("<Q", i))[0]


BOX = tuple(map(index, (0.2, 1.0, 1.01, 1.1)))


def contains(box, m, f):
    return box[0] <= m <= box[1] and box[2] <= f <= box[3]


def intersect(rectangles):
    a, b, c, d = zip(*rectangles, strict=True)
    return max(a), min(b), max(c), min(d)


def subtract(box, hit):
    l0, r0, b0, t0 = box
    l1, r1, b1, t1 = intersect([box, hit])
    if l1 > r1 or b1 > t1:
        return [box]
    out = []
    if l0 < l1:
        out.append((l0, l1 - 1, b0, t0))
    if r0 > r1:
        out.append((r1 + 1, r0, b0, t0))
    if b0 < b1:
        out.append((l1, r1, b0, b1 - 1))
    if t0 > t1:
        out.append((l1, r1, t1 + 1, t0))
    return out


def rectangle(values, m, f):
    demand(contains(BOX, m, f) and np.isfinite(values).all(), "finite")
    slow, fast, vote = values.T
    relevant = slow >= 0.03
    conflict = vote > value(m)
    allow = fast >= value(f)
    mask = conflict & relevant
    a, b, c, d = BOX
    a = index(max(0.2, vote[relevant & ~conflict].max(initial=0.0)))
    b = min(b, index(vote[mask].min(initial=2.0)) - 1)
    below = fast[mask & ~allow].max(initial=0.0)
    if below >= 1.01:
        c = index(below) + 1
    d = index(min(1.1, fast[mask & allow].min(initial=2.0)))
    demand(contains((a, b, c, d), m, f), "empty branch")
    return a, b, c, d


def compile_host(folder):
    demand(digest(STUDY) == PLAN and digest(CODE) == DRIVER, "experiment")
    src, control = layout("A2x96")
    for before, symbol, template in (
        ("else { 1.0 };\n        let wrong", "WM", "else { %s };\n        let wrong"),
        ("self.fast >= 1.1", "WF", "self.fast >= %s"),
    ):
        src = replace_one(
            src,
            before,
            template % f"f64::from_bits({symbol}.load(core::sync::atomic::Ordering::Relaxed))",
        )
    lib = build(folder / "witness", src + READOUT, control)
    output = folder / "steps.so"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-O3",
            "-fno-fast-math",
            "-fPIC",
            "-shared",
            "-Wl,-z,defs",
            "-I",
            str(ROOT / "native"),
            str(CODE),
            str(lib.with_suffix(".a")),
            "-lm",
            "-ldl",
            "-pthread",
            "-o",
            str(output),
        ],
        check=True,
    )
    run = ct.CDLL(str(output)).witness_steps
    run.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_double, ct.c_void_p, ct.c_void_p]
    run.restype = ct.c_int
    return run


def material(har):
    x, y = train_data(har)[0][:2]
    models = fixture()[0]

    def batches(seed):
        result = []
        for i, model in enumerate(models):
            obs, clean, _ = hard.draw_balanced(x, y, np.random.default_rng([seed + i, 55]))
            truth = clean.copy()
            truth[160:300] ^= 1
            truth[420:560] ^= 1
            k = next(votes(obs, truth, obs[:0], lengths=(48,)))[0]
            count = int((np.array(list(map(int, k[60:]))) == truth[60:]).sum())
            data = np.asarray(obs, dtype="<f8").tobytes() + np.asarray(truth, dtype="<u8").tobytes()
            demand(len(data) == 3400 * 8, "native input")
            result.append(
                (np.ascontiguousarray(model, dtype="<f8"), ct.create_string_buffer(data), truth, count)
            )
        return result

    return batches


def run_path(fn, row, m, f):
    model, buf, y, control = row
    z = np.empty(680, "u1")
    v = np.empty((680, 3), "<f8")
    demand(fn(model.ctypes.data, buf, value(m), value(f), z.ctypes.data, v.ctypes.data) == 0, "native")
    # Feedback on the final answer cannot change any of the 680 scored or warmup actions.
    demand(v[0, 0] < 0.03, "initial slow value")
    box = rectangle(v[:-1], m, f)
    earned = int((z[60:] == y[60:]).sum())
    return box, earned - control, hashlib.sha256(z.tobytes()).hexdigest()
