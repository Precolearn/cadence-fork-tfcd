"""Build a temporary diagnostic, run one deterministic pass or two paced passes, store every step."""

import argparse
import ctypes as ct
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from tfcd.artifacts import HOME, SOURCES, digest, fixture, programs, write
from tfcd.session import _storage, native
from tfcd.trace import ensure

ROOT = Path(__file__).resolve().parents[1]
LEASE = 8_000_000
GROUPS = 20
EACH = 680
N = GROUPS * EACH
COLUMNS = ["serial", "observed", "observed_ns", "checksum", "changed", "context", "stage", "charge", "steps", "proposed", "local", "issued", "safe", "stamp", "margin", "bound", "blind", "residual", "fixed", "corrected", "live", "due", "entered", "checked", "returned", "reward", "depth", "drained", "reason", "begin_ns", "observer_ns", "core_ns", "teacher_ns"]
DTYPE = np.dtype(
    [(k, "<f8" if k in ("margin", "bound", "blind", "residual") else "<u8") for k in COLUMNS]
)
SOURCES_AGE = (
    "research/AGE_PROTOCOL.md",
    "tools/age_trials.py",
    "native/age_trial.c",
    "native/age.c",
    "native/tfcd_age.h",
    "native/tfcd.h",
    "native/src/abi.rs",
    "native/src/actor.rs",
    "native/src/sleep.rs",
)
SLOW = (1_000_000, 10, 1)
COMMON = {
    "every": (1_000_000, 1, 0),
    "five": (1_000_000, 5, 0),
    "ten": (1_000_000, 10, 0),
    "alert": SLOW,
    "sensor5": (5_000_000, 1, 0),
}
EXTRA = {"twenty": (1_000_000, 20, 0), "sensor10": (10_000_000, 1, 0), "edge": (3_999_950, 1, 0)}
ALL = {**COMMON, **EXTRA}
FLAGS = [
    "-std=c11",
    "-O3",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fPIC",
    "-shared",
    "-Wall",
    "-Wextra",
    "-Werror",
]


def layout(pace):
    if not pace:
        return [(k, k) for k in ALL]
    return [(f"{i}-{k}", k) for i, items in enumerate((COMMON, reversed(COMMON)), 1) for k in items]


def sources():
    return {f: digest(ROOT / f) for f in SOURCES_AGE}


def build(folder):
    out = folder / "tfcd-age.so"
    src = ROOT / "native"
    subprocess.run(
        [
            "gcc",
            *FLAGS,
            str(src / "age.c"),
            str(src / "age_trial.c"),
            "-L",
            str(HOME),
            "-Wl,-z,defs",
            f"-Wl,-rpath,{HOME}",
            "-l:libtfcd_s1.so",
            "-lm",
            "-o",
            str(out),
        ],
        check=True,
    )
    return out


def storage(lib):
    return [_storage(lib.tfcd_size(i)) for i in range(3)]


def trial(lib, arrays, kind, paced):
    model, x, y = (np.ascontiguousarray(a) for a in arrays)
    groups, each, _ = x.shape
    ensure(
        model.dtype == x.dtype == np.dtype("<f8")
        and y.dtype == np.dtype("<u8")
        and x.shape == (groups, each, 4)
        and y.shape == (groups, each)
        and int(y.max()) <= 1
        and model.shape == (groups, 1346)
        and 1 <= groups <= GROUPS
        and 2 <= each <= EACH
        and DTYPE.itemsize == 33 * 8,
        "trial shape",
    )
    period, cadence, trigger = ALL[kind]
    mode = 2 if paced else int(kind == "edge")
    rows = np.zeros(groups * each, DTYPE)
    arenas = storage(lib)
    run = lib.tfcd_age_trial
    run.argtypes = [ct.c_void_p] * 7 + [ct.c_size_t] * 2 + [ct.c_uint64] * 2 + [ct.c_uint32] * 2
    run.restype = ct.c_int
    rc = run(
        *(a.ctypes.data for a in (*arenas, model, x, y, rows)),
        groups,
        each,
        period,
        cadence,
        mode,
        trigger,
    )
    ensure(rc == 0, f"shadow replay failed {rc}")
    return rows


def record(out, pace):
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    arrays = fixture()
    log = dict(
        schema="tfcd.age.raw.v1",
        paced=pace,
        inputs=SOURCES,
        source=sources(),
        columns=COLUMNS,
        samples=N,
        arch=platform.machine(),
        kernel=platform.release(),
        s1=programs()["libtfcd_s1.so"],
        flags=FLAGS,
        cc=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        runs=[],
    )
    with tempfile.TemporaryDirectory() as d:
        binary = build(Path(d))
        log["binary"] = digest(binary)
        lib = native(binary)
        write(out / "setup.json", log)
        for key, kind in layout(pace):
            start = time.monotonic_ns()
            cpu = time.process_time_ns()
            rows = trial(lib, arrays, kind, pace)
            cpu = time.process_time_ns() - cpu
            end = time.monotonic_ns()
            trace = out / (key + ".bin")
            with trace.open("xb") as f:
                rows.tofile(f)
            log["runs"].append(
                dict(key=key, kind=kind, start=start, end=end, cpu=cpu, sha256=digest(trace))
            )
            print(key, len(rows), end - start, cpu, flush=True)
    ensure(log["source"] == sources() and log["s1"] == programs()["libtfcd_s1.so"], "source changed")
    write(out / "trace.json", log)
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--paced", action="store_true")
    args = parser.parse_args()
    info = record(args.output, args.paced)
    print(json.dumps({k: info[k] for k in ("schema", "paced", "samples", "binary")}, sort_keys=True))
