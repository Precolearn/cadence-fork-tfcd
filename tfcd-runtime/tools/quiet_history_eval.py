"""Test existing 64-sample controls in isolated builds. All tapes use the same A observer."""

import argparse
import ctypes as ct
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from context_lock_build import build, replace_one
from fault_eval import demand, save
from impulse_limit_eval import DRIVER, PRIMITIVES, PROGRAM, ROOT, ROW, mask, probe, variant

from tfcd.artifacts import digest, fixture
from tfcd.session import native

PLAN = "f63c760d6c323fd7cc300166e25c33274f994355d80a6519d15f8265a72aef2e"
PARENT = "c5ca36ad9741065eb2e061a0cab1e9d129363440d49697368619dc06ec194a3f"
STUDY = ROOT / "research/QUIET_HISTORY_PROTOCOL.md"
NAMES = ("A", "N", "V", "B", "M", "U")
CALM = "self.slow - (3.0 / 65.0) * self.fast < 0.03"
LOW = "self.slow < 0.03"
WIDE = "self.slow < 0.1068"
GATE = "self.slow < 0.03 || self.fast >= 1.1"
LIMIT = "if self.slow < 0.03 { 0.2 } else { 1.0 }"


def conditions(name):
    demand(name in NAMES, "arm")
    quiet = LOW if name in "AN" else WIDE if name == "U" else CALM
    low = quiet if name in "BU" else f"!({quiet})" if name == "M" else "false"
    slow = "false" if name == "N" else LOW
    return quiet, low, slow


def source(name):
    actor, rule = variant("dual64")
    if name == "A":
        return actor, rule
    quiet, low, slow = conditions(name)
    if quiet != LOW:
        actor = replace_one(actor, LIMIT, f"if {quiet} {{ 0.2 }} else {{ 1.0 }}")
    if name != "V":
        clock = "1.1" if low == "false" else f"(if {low} {{ 1.01 }} else {{ 1.1 }})"
        statement = f"{slow} || self.fast >= {clock}" if name != "N" else "self.fast >= 1.1"
        actor = replace_one(actor, GATE, statement)
    return actor, rule


DIRECT = """
/// # Safety
/// A sealed live actor. Return measured predicates, never used for a decision.
#[no_mangle]
pub unsafe extern "C" fn tfcd_quiet_read(ptr: *const core::ffi::c_void, success: u32) -> u32 {
    if ptr.is_null() || success > 1 { return 99; }
    let a = unsafe { &*ptr.cast::<Actor>() };
    if a.staged || a.expected == 0 || a.last_action > 1 { return 99; }
    let v = a.last_votes[a.last_action] * if success == 1 {-1.0} else {1.0};
    let plain = v > if a.slow < 0.03 {0.2} else {1.0};
    let conflict = v > if QUIET {0.2} else {1.0};
    let fast = a.fast >= if QUICK {1.01} else {1.1};
    let cheap = SLOW;
    let switch = conflict && (cheap || fast);
    u32::from(switch) | (u32::from(conflict && cheap && !fast) << 1)
        | (u32::from(conflict != plain) << 2)
        | (u32::from(conflict && !cheap && fast && a.fast < 1.1) << 3)
}
"""


def direct(folder, name):
    src, ctl = source(name)
    obs = DIRECT
    for tag, repl in zip(("QUIET", "QUICK", "SLOW"), conditions(name), strict=True):
        obs = obs.replace(tag, repl.replace("self.", "a."))
    library = native(build(folder / name, src + obs, ctl))
    library.tfcd_quiet_read.argtypes = [ct.c_void_p, ct.c_uint]
    library.tfcd_quiet_read.restype = ct.c_uint
    return library


def runner(folder, name):
    src, ctl = source(name)
    target = folder / name
    lib = build(target, src + probe("dual64"), ctl)
    prior = ROOT / "tools/issued_outcome.c"
    demand(digest(prior) == PRIMITIVES and digest(ROOT / "tools/single_fault.c") == DRIVER, "primitives")
    base, tag, _ = prior.read_text().partition("static void outcome(")
    demand(tag and "static void apply(" in base, "header")
    with (target / "issued_primitives.h").open("x") as out:
        out.write(base)
    exe = target / "history"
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
            "-static",
            "-I",
            str(target),
            "-I",
            str(ROOT / "native"),
            "-I",
            str(ROOT / "tools"),
            str(PROGRAM),
            str(lib.with_suffix(".a")),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def produce(folder, workers):
    demand(
        1 <= workers <= 8
        and digest(STUDY) == PLAN
        and digest(ROOT / "research/evidence/impulse-limit.json") == PARENT,
        "protocol",
    )
    models, x, y = fixture()
    samples = [p.tobytes() + b.tobytes() for p, b in zip(x, y, strict=True)]
    folder.mkdir(parents=True, exist_ok=False)
    trace = hashlib.sha256()
    groups = {}
    data = folder / "history.gz"
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        data.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream,
    ):
        for name in NAMES:
            exe = runner(folder, name)

            def process(job, exe=exe):
                phase, i = job
                payload = (
                    models[i].tobytes()
                    + samples[i]
                    + samples[(i + 10) % 20]
                    + mask("delayed", phase, i).tobytes()
                )
                return subprocess.check_output([exe], input=payload)

            for phase in range(4):
                sizes = []
                for blob in pool.map(process, [(phase, i) for i in range(20)]):
                    total = sum(b.bit_count() for b in blob[85:170])
                    demand(len(blob) == ROW * (1 + total) and 218 <= total <= 680, "record")
                    sizes.append(total)
                    trace.update(blob)
                    stream.write(blob)
                groups[f"{name}/{phase}"] = sizes
                print(name, phase, sum(sizes), flush=True)
    save(
        folder / "history.json",
        dict(
            schema="tfcd.quiet-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            trace=trace.hexdigest(),
            archive=digest(data),
            counts=groups,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    produce(a.output, a.workers)
