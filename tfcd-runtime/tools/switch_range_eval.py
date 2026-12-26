"""Walk exact switch boundaries with fixed low write and high impulse thresholds."""

import argparse
import ctypes as ct
import gzip
import hashlib
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from conflict_roles_eval import HELD, KNOWN, variant
from context_lock_build import build, replace_one
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from margin_grid_eval import DRIVER as SCHEDULE
from margin_grid_eval import PRIMITIVES, mask
from margin_witness_eval import CODE, DRIVER, READOUT

from tfcd.artifacts import digest, fixture

DESIGN = ROOT / "research/SWITCH_RANGE_PROTOCOL.md"
PLAN = "eff6fd3a0bf840ab1eab2cd31b1343a8b7b7150062eaac4525ae8da0b91a4805"
SWEEP = ROOT / "tools/switch_range.c"
DEFERRED = "581163066bab861cba260915c4af62df5eb5e3d28e5d5dc39aaf7f2d0210a80a"
PARENT = "214637ea08fe2d4f3d586527188ce13f21cdb9a727c4c41bc0856d2db72625d6"
LOW = 0.2
STOP = float(np.nextafter(1.0, 2.0))
HEADER = struct.Struct("<Hdd")
WIDTH = HEADER.size + 595
NOW = struct.Struct("<dd85s")
SEEDS = (*KNOWN, *HELD)


def program():
    demand(digest(DESIGN) == PLAN and digest(CODE) == DRIVER and digest(SWEEP) == DEFERRED, "protocol")
    src, ctl, _ = variant("LHH")
    # Only the switch test changes. The stimulating event uses the high
    # threshold regardless of the value in the test driver's constant slot.
    src = replace_one(
        src,
        "let wrong = signed > (if self.slow < 0.03 { 0.2 } else { 1.0 });",
        "let wrong = signed > (if self.slow < 0.03 { 0.2 } else { f64::from_bits(WM.load(core::sync::atomic::Ordering::Relaxed)) });",
    )
    return src + READOUT, ctl


def compile_drivers(folder):
    lib = build(folder / "range", *program())
    ref = ROOT / "tools/issued_outcome.c"
    demand(digest(ref) == PRIMITIVES and digest(ROOT / "tools/single_fault.c") == SCHEDULE, "clock")
    base, tag, _ = ref.read_text().partition("static void outcome(")
    demand(tag and "static void apply(" in base, "receipt")
    with (folder / "issued_primitives.h").open("x") as f:
        f.write(base)
    for shared, src, out in [(True, CODE, "now.so"), (False, SWEEP, "deferred")]:
        flags = ["-shared", "-fPIC", "-Wl,-z,defs"] if shared else ["-static"]
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-fno-fast-math",
                *flags,
                "-I",
                str(ROOT / "native"),
                "-I",
                str(folder),
                "-I",
                str(ROOT / "tools"),
                str(src),
                str(lib.with_suffix(".a")),
                "-lm",
                "-ldl",
                "-pthread",
                "-o",
                str(folder / out),
            ],
            check=True,
        )


def steps(folder):
    call = ct.CDLL(str(folder / "now.so")).witness_steps
    call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_double, ct.c_void_p, ct.c_void_p]
    call.restype = ct.c_int
    return call


def frontier(observed, left):
    demand(LOW <= left < STOP and np.isfinite(observed).all(), "finite inputs")
    slow, fast, vote = observed.T
    enabled = (slow >= 0.03) & (fast >= 1.01) & (vote > left)
    return float(vote[enabled].min(initial=STOP))


def immediate(call, model, x, y):
    buf = ct.create_string_buffer(x.astype("<f8").tobytes() + y.astype("<u8").tobytes())
    model = np.ascontiguousarray(model, dtype="<f8")
    z = np.empty(680, dtype="u1")
    values = np.empty((680, 3), dtype="<f8")
    result = bytearray()
    left = LOW
    while left < STOP:
        demand(
            call(model.ctypes.data, buf, left, 1.01, z.ctypes.data, values.ctypes.data) == 0, "trajectory"
        )
        demand(values[0, 0] < 0.03, "cold")
        right = frontier(values[:-1], left)
        result.extend(NOW.pack(left, right, np.packbits(z, bitorder="little").tobytes()))
        left = right
    return bytes(result)


def group(task):
    folder, data, seed = task
    fn = steps(folder)
    base, labels = data
    output = bytearray()
    for i, m in enumerate(fixture()[0]):
        x, plain, _ = hard.draw_balanced(base, labels, np.random.default_rng([seed + i, 55]))
        for flip in (False, True):
            y = plain.copy()
            if flip:
                y[160:300] ^= 1
                y[420:560] ^= 1
            output.extend(immediate(fn, m, x, y))
    return bytes(output)


def family(exe, model, x, y, phase, i):
    j = (i + 10) % 20
    data = (
        model.tobytes()
        + x[i].tobytes()
        + y[i].tobytes()
        + x[j].tobytes()
        + y[j].tobytes()
        + mask("delayed", phase, i).tobytes()
    )
    return subprocess.check_output([exe], input=data)


def store_blocks(folder, kind, width, blocks):
    archive = folder / (kind + ".gz")
    sizes = []
    trace = hashlib.sha256()
    with archive.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        for n, raw in enumerate(blocks):
            demand(len(raw) % width == 0 and raw, "records")
            sizes.append(len(raw) // width)
            trace.update(raw)
            z.write(raw)
            print(kind, n, sizes[-1], f.tell(), flush=True)
    return dict(records=sizes, trace=trace.hexdigest(), archive=digest(archive))


def generate(har, folder, workers):
    demand(1 <= workers <= 8, "workers")
    models, x, y = fixture()
    data = train_data(har)[0][:2]
    folder.mkdir()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        compile_drivers(root)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            now = store_blocks(folder, "now", NOW.size, pool.map(group, [(root, data, s) for s in SEEDS]))

        def deferred(job):
            phase, i = job
            return family(root / "deferred", models[i], x, y, phase, i)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [(p, i) for p in range(4) for i in range(20)]
            late = store_blocks(folder, "late", WIDTH, pool.map(deferred, jobs))
    save(
        folder / "segments.json",
        dict(
            schema="tfcd.switch-range-history.v1",
            protocol=PLAN,
            har=digest(har),
            original=PARENT,
            now=now,
            late=late,
            immediate=DRIVER,
            driver=DEFERRED,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    generate(opt.har, opt.output, opt.workers)
