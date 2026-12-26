"""Compare the published fast threshold with the rounded midpoint between two stimulus bounds."""

import argparse
import ctypes as ct
import gzip
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capacity_build import sources
from context_lock_build import build, replace_one
from double_receipt_eval import DRIVER, PRIMITIVES
from fault_eval import demand, save
from single_fault_eval import ROOT, mask

from tfcd.artifacts import digest, fixture
from tfcd.session import native

PLAN = "435ee189224bfe9a97d64b7eb49b2a2adebc1efec9cf80263edfdb719a79a759"
PARENT = "343262ff721d035f66321664af9d5f264ce028e6dfe56106e8eba2c3245de9a4"
STUDY = ROOT / "research/IMPULSE_LIMIT_PROTOCOL.md"
PROGRAM = ROOT / "tools/impulse_limit.c"
NAMES = ("native", "dual64", "mid64", "fast64", "fastmid")
ALTS = {"mid64": "dual64", "fastmid": "fast64"}
ROW = 850
PROBE = """
/// # Safety
/// A live, initialized actor after sealing its last issued action. Test builds only.
#[no_mangle]
pub unsafe extern "C" fn tfcd_conflict_band(ptr: *const core::ffi::c_void, success: u32) -> u32 {
    if ptr.is_null() || success > 1 {return 99;}
    let a = unsafe { &*ptr.cast::<Actor>() };
    if a.staged || a.expected == 0 || a.last_action > 1 {return 99;}
    let limit = BAND_MARGIN;
    let vote = a.last_votes[a.last_action];
    let conflict = if success != 0 {vote < -limit} else {vote > limit};
    if !conflict {0} else if a.slow < 0.03 {1} else if a.fast < 1.01 {2}
    else if a.fast < 1.1 {3} else {4}
}
"""


def variant(key):
    demand(key in NAMES, "unknown variant")
    name = ALTS.get(key, key)
    actor, control = sources(name)
    ref = json.loads((ROOT / "research/evidence/capacity.json").read_bytes())["source"][name]
    for code, part in ((actor, "actor"), (control, "control")):
        demand(hashlib.sha256(code.encode()).hexdigest() == ref[part], "controller drift")
    if key in ALTS:
        actor = replace_one(actor, "self.fast >= 1.1", "self.fast >= 1.01")
    return actor, control


def probe(key):
    expr = "if a.slow < 0.03 {0.2} else {1.0}" if key in ("dual64", "mid64") else "0.2"
    return PROBE.replace("BAND_MARGIN", expr)


def observer(library):
    lib = native(library)
    lib.tfcd_conflict_band.argtypes = [ct.c_void_p, ct.c_uint]
    lib.tfcd_conflict_band.restype = ct.c_uint
    return lib


def compile_probe(folder, key):
    actor, control = variant(key)
    target = folder / key
    lib = build(target, actor + probe(key), control)
    prior = ROOT / "tools/issued_outcome.c"
    demand(digest(prior) == PRIMITIVES and digest(ROOT / "tools/single_fault.c") == DRIVER, "primitives")
    base, tag, _ = prior.read_text().partition("static void outcome(")
    demand(tag and "static void apply(" in base, "header")
    with (target / "issued_primitives.h").open("x") as out:
        out.write(base)
    exe = target / "impulse"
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
        and digest(ROOT / "research/evidence/issued-outcome.json") == PARENT,
        "protocol",
    )
    models, x, y = fixture()
    samples = [p.tobytes() + b.tobytes() for p, b in zip(x, y, strict=True)]
    folder.mkdir(parents=True, exist_ok=False)
    trace = hashlib.sha256()
    groups = {}
    data = folder / "impulse.gz"
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        data.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream,
    ):
        for key in NAMES:
            exe = compile_probe(folder, key)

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
                groups[f"{key}/{phase}"] = sizes
                print(key, phase, sum(sizes), flush=True)
    save(
        folder / "impulse.json",
        dict(
            schema="tfcd.impulse-tape.v1",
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
