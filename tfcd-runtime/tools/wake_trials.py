"""Single-writer S2 benchmark. Replay only, distinct allowed Linux cores, no policy escalation."""

import argparse
import ctypes as ct
import hashlib
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import age_trials as age
import numpy as np

from tfcd.artifacts import HOME, SOURCES, digest, fixture, programs, write
from tfcd.session import native
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("every", "six", "age", "alert", "block")
SEQUENCE = POLICIES[:4] + POLICIES[:4][::-1]
TICK = 1_000_000
COUNT = 2947 * 16
PERIODS = {"pilot": TICK, "founders": TICK, "har": TICK, "fast": TICK, "slow": 5 * TICK}
INPUTS = (
    "research/WAKE_PROTOCOL.md",
    "tools/wake_trials.py",
    "tools/age_trials.py",
    "native/wake.c",
    "native/tfcd.h",
    "native/src/actor.rs",
    "native/src/exchange.rs",
    "native/src/lane.rs",
    "native/src/sleep.rs",
    "native/src/abi.rs",
    "tools/duet_eval.py",
    "tools/har_eval.py",
)
STEP = np.dtype(
    age.DTYPE.descr[:16]
    + [
        (k, "<u8")
        for k in (
            "due",
            "entered",
            "returned",
            "reward",
            "prior",
            "sent",
            "target",
            "reason",
            "signalled",
            "woke",
            "finished",
        )
    ]
)
WORK = np.dtype(
    [
        (k, "<u8")
        for k in ("event", "serial", "seen", "began", "committed", "digest", "updates", "changed")
    ]
)
ACCOUNT = (
    "s1_cpu",
    "s2_cpu",
    "sleeps",
    "resumes",
    "timed_out",
    "raced",
    "interrupted",
    "batches",
    "last",
    "elapsed",
)


def order(group):
    if group in ("fast", "slow"):
        b = "block" if group == "slow" else "six"
        return ("every", b, b, "every", b, "every", "every", b)
    if group == "pilot":
        return POLICIES
    return SEQUENCE


def period(group, rule):
    return 5 * TICK if group == "pilot" and rule == "block" else PERIODS[group]


def read_source(group, file=None, *, archive=None):
    m, x, y = fixture()
    if group == "har":
        if file is not None:
            import duet_eval

            _, _, test, labels = duet_eval.read(file)
            v, t = duet_eval.signals(test, labels, COUNT)
            ensure(len(labels) == 2947 and v.shape == (COUNT, 4), "test set")
            data = np.column_stack((v, t)).astype("<f8")
            if archive:
                with (archive / "signals.bin").open("xb") as f:
                    data.tofile(f)
        else:
            src = archive / "signals.bin"
            ensure(src.stat().st_size == COUNT * 40, "feature file length")
            data = np.fromfile(src, "<f8").reshape(COUNT, 5)
        ensure(
            np.all((data[:, 4] == 0) | (data[:, 4] == 1)) and np.all(np.abs(data[:, :4]) < 128),
            "bad feature",
        )
        m, x, y = m[:1], data[None, :, :4], data[None, :, 4].astype("<u8")
    elif group == "pilot":
        m, x, y = m[:2], x[:2, :90], y[:2, :90]
    return tuple(np.ascontiguousarray(u) for u in (m, x, y))


def inputs(arrays, group):
    m, x, y = arrays
    groups, each = y.shape
    ensure(
        m.shape == (groups, 1346)
        and x.shape == (groups, each, 4)
        and m.dtype == x.dtype == np.dtype("<f8")
        and y.dtype == np.dtype("<u8")
        and all(z.flags.c_contiguous for z in arrays)
        and np.all(y <= 1)
        and np.all(np.abs(x) <= 128)
        and groups * each <= 65536,
        "wake shape",
    )
    return dict(
        data={
            n: hashlib.sha256(z.tobytes()).hexdigest()
            for n, z in zip(("model", "x", "y"), arrays, strict=True)
        },
        groups=groups,
        each=each,
        source=SOURCES,
        group=group,
    )


def build(directory):
    dst = directory / "wake.so"
    subprocess.run(
        [
            "gcc",
            *age.FLAGS,
            str(ROOT / "native/wake.c"),
            "-L",
            str(HOME),
            "-Wl,-z,defs",
            f"-Wl,-rpath,{HOME}",
            "-l:libtfcd_s1.so",
            "-pthread",
            "-lm",
            "-o",
            str(dst),
        ],
        check=True,
    )
    lib = native(dst)
    func = lib.tfcd_wake_trial
    func.argtypes = [ct.c_void_p] * 9 + [ct.c_size_t] * 2 + [ct.c_uint32] * 3 + [ct.c_uint64]
    func.restype = ct.c_int
    return lib, digest(dst)


def source():
    return {k: digest(ROOT / k) for k in INPUTS}


def layout(group, cores, arrays, binary):
    ensure(
        len(cores) == 2 and len(set(cores)) == 2 and all(type(k) is int and k >= 0 for k in cores),
        "need two CPUs",
    )
    return dict(
        schema="tfcd.wake.v1",
        group=group,
        cores=list(cores),
        binary=binary,
        s1=programs()["libtfcd_s1.so"],
        input=inputs(arrays, group),
        step=list(STEP.names),
        work=list(WORK.names),
        source=source(),
        arch=platform.machine(),
        kernel=platform.release(),
        compiler=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        runs=[],
    )


class Window:
    def __init__(self, lib, arrays, cores):
        inputs(arrays, "trial")
        self.lib = lib
        self.arrays = arrays
        self.cores = cores
        self.groups, self.each = arrays[2].shape
        self.arenas = age.storage(lib)
        self.rows = np.zeros(self.groups * self.each, STEP)
        self.work = np.zeros(self.groups * (self.each - 1), WORK)
        self.stats = np.zeros(len(ACCOUNT), "<u8")
        self.ptrs = [z.ctypes.data for z in (*self.arenas, *arrays, self.rows, self.work, self.stats)]
        self.allowed = os.sched_getaffinity(0)
        ensure(
            STEP.itemsize == 216
            and WORK.itemsize == 64
            and set(cores) <= self.allowed
            and len(set(cores)) == 2,
            "unavailable cores or bad ABI",
        )

    def run(self, rule, step):
        ensure(os.sched_getaffinity(0) == self.allowed, "unexpected cpuset")
        start = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        rc = self.lib.tfcd_wake_trial(
            *self.ptrs, self.groups, self.each, *self.cores, POLICIES.index(rule), step
        )
        end = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        ensure(rc == 0, f"notification trial failed {rc}")
        ensure(os.sched_getaffinity(0) == self.allowed, "restoring CPU affinity")
        self.start = start
        self.end = end
        self.rule = rule
        self.step = step

    def save(self, out, index):
        meta = dict(
            index=index,
            rule=self.rule,
            period=self.step,
            start=self.start,
            end=self.end,
            account=dict(zip(ACCOUNT, map(int, self.stats), strict=True)),
        )
        for name, rows in (("steps", self.rows), ("lessons", self.work)):
            path = out / f"{index}-{name}.bin"
            with path.open("xb") as f:
                rows.tofile(f)
            meta[name] = digest(path)
        return meta


def collect(out, group, cores, har=None):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    ensure((har is not None) == (group == "har"), "HAR path required for phone test only")
    arrays = read_source(group, har, archive=out)
    with tempfile.TemporaryDirectory() as d:
        lib, binary = build(Path(d))
        info = layout(group, cores, arrays, binary)
        write(out / "setup.json", info)
        for i, rule in enumerate(order(group)):
            w = Window(lib, arrays, cores)
            w.run(rule, period(group, rule))
            meta = w.save(out, i)
            info["runs"].append(meta)
            print(i, rule, meta["account"]["last"], meta["account"]["elapsed"], flush=True)
        ensure(info["source"] == source() and inputs(arrays, group) == info["input"], "modified worker")
        write(out / "trace.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["pilot", "founders", "har"])
    p.add_argument("out", type=Path)
    p.add_argument("--cores", type=int, nargs=2, required=True)
    p.add_argument("--har", type=Path)
    args = p.parse_args()
    collect(args.out, args.group, tuple(args.cores), args.har)
