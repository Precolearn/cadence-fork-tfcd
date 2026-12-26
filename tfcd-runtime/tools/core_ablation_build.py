"""A test-only Rust harness. No generated source can be selected by the production build."""

import ctypes as ct
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
from capacity_build import sources
from context_lock_build import BASE, replace_one
from fault_eval import demand

ROOT = BASE.parent
HERE = Path(__file__).resolve().parent
TRIAL = HERE / "core_ablation.rs"
ARMS = ("S", "C", "R", "V", "L", "G", "P", "N", "H24", "H48", "K48", "K192")
FIELDS = (
    "action",
    "context",
    "trigger",
    "safe",
    "kept",
    "conflict",
    "source",
    "version",
    "dist",
    "stamp",
    "length",
    "trained",
    "background",
)
ROWS = 681 + 48 + 6 * 42
MODULES = (
    "abi",
    "actor",
    "checkpoint",
    "control",
    "dispatch",
    "exchange",
    "guard",
    "lane",
    "motor",
    "sleep",
)


def compile_lab(folder):
    # The unchanged 8x24 actor uses Hot<24>. Only the lab also needs differently sized rings.
    _, control = sources("original64")
    actor = (BASE / "src/actor.rs").read_text(encoding="utf8")
    actor = replace_one(actor, "impl Hot {", "impl Hot<24> {")
    control = replace_one(
        control,
        "let mut scores = [0.; N];",
        "crate::actor::study::distance(self.size);\n        let mut scores = [0.; N];",
    )
    actor = replace_one(
        actor,
        "if enabled {\n            for (arm, score)",
        "if enabled {\n            study::prototype();\n            for (arm, score)",
    )
    # The original actor takes just the previous answer. These three sites allow the
    # isolated harness to pass no receipt, or restore the original event's release.
    actor = replace_one(actor, "(!first && reward > 1)", "(!first && reward > 1 && reward != 3)")
    actor = replace_one(
        actor, "if !first {\n            wrong", "if !first && reward != 3 {\n            wrong"
    )
    actor = replace_one(actor, "tick: tick - 1,", "tick: (self.last_release - 1) / 1_000_000,")
    actor += '\n#[path = "study.rs"]\npub(crate) mod study;\n'
    folder.mkdir()
    for name in MODULES:
        target = folder / (name + ".rs")
        if name in ("actor", "control"):
            target.write_text(actor if name == "actor" else control, encoding="utf8", newline="\n")
        else:
            shutil.copyfile(BASE / "src" / target.name, target)
    shutil.copyfile(TRIAL, folder / "study.rs")
    root = "#![deny(unsafe_op_in_unsafe_fn)]\n" + "".join(f"mod {m};\n" for m in MODULES)
    (folder / "lab.rs").write_text(root, encoding="utf8", newline="\n")
    path = (folder / "lab.so").resolve()
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "--crate-type=cdylib",
            "-O",
            "-C",
            "overflow-checks=yes",
            "-C",
            "panic=abort",
            "-A",
            "dead_code",
            "-D",
            "warnings",
            "lab.rs",
            "-o",
            str(path),
        ],
        cwd=folder,
        check=True,
    )
    return path, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.rs"))}


def load_engine(path):
    lib = ct.CDLL(str(path))
    call = lib.tfcd_ablation
    call.argtypes = [ct.c_uint32] * 4 + [ct.c_void_p] * 7
    call.restype = ct.c_int
    return call


def play(call, name, model, x, y, ask, delay, *, dual=False, fork=False):
    demand(name in ARMS and type(delay) is int and delay in (0, 4), "arm or clock")
    demand(type(dual) is bool and type(fork) is bool and (not fork or name == "R"), "branch")
    demand(model.shape == (1346,) and x.shape == (728, 4) and y.shape == ask.shape == (680,), "shape")
    demand(np.isfinite(model).all() and np.isin(y, [0, 1]).all() and np.isin(ask, [0, 1]).all(), "values")
    demand(model.dtype == np.float64 and np.isrealobj(x), "real-valued model and input")
    data = [
        np.require(a, dtype=t, requirements=["A", "C"])
        for a, t in ((model, "<f8"), (x, "<f8"), (y, "u1"), (ask, "u1"))
    ]
    rows = np.zeros((ROWS, len(FIELDS)), dtype="<u2")
    meta = np.zeros(6, dtype="<u8")
    ns = np.zeros(681, dtype="<u8")
    args = [a.ctypes.data for a in (*data, rows, meta, ns)]
    demand(call(ARMS.index(name), int(dual), delay, int(fork), *args) == 0, "native study input")
    demand(meta[3] == model.nbytes and meta[2] > 0, "native layout")
    return rows, meta, ns
