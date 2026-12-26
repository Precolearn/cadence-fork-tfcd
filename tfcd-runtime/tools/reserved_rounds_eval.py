"""Compare dense starts and reserved periodic checks, always charging the same finite budget."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from context_lock_build import replace_one
from fault_eval import demand, save
from ticket_cap_eval import PROGRAM, ROOT, verify_source
from ticket_cap_eval import build as reference

from tfcd.artifacts import digest, fixture

PLAN = "cc700662db07642a0ac9f6b5b310afd4d925b38265b7bfb89289780c337034d0"
ADDENDUM = "d0f6f88215647d06ffabccb316d0f0cf222431779130f0185684144c2786055f"
ARMS = "ABCD"
FIFTH = (None, 636, 640, 644)
WIDTH = 9 * 85 + 2
TRIALS = tuple((t, late, arm) for t in range(80) for late in FIFTH for arm in ARMS)


def verify_inputs():
    verify_source()
    demand(
        digest(ROOT / "research/RESERVED_ROUNDS_PROTOCOL.md") == PLAN
        and digest(ROOT / "research/RESERVED_ROUNDS_RECALL.md") == ADDENDUM,
        "protocol",
    )


def instrument():
    source = PROGRAM.read_text()
    source = replace_one(
        source,
        "static void episode(int cap, int pulse) {",
        """static int reserve;

static void episode(int cap, int pulse) {
    int remaining = 0;
    unsigned start_context = 0;
    for (int i = 0; i < HISTORY - 4; ++i)
        remaining += plan[i];""",
    )
    source = replace_one(
        source,
        "        log.asked[t] = t < HISTORY - 4 && count < cap && (plan[t] || t <= until);",
        """        if (t < HISTORY - 4)
            remaining -= plan[t];
        int spare = count + (reserve ? remaining : 0) < cap;
        log.asked[t] = t < HISTORY - 4 && count < cap && (plan[t] || (spare && t <= until));
        check(!reserve || (t >= HISTORY - 4 || !plan[t] || log.asked[t]), "missing check");""",
    )
    source = replace_one(
        source,
        '        check(writes[t] <= 5, "burst");',
        """        check(writes[t] <= 5, "burst");
        if (t == 63) {
            check(core.n >= 2, "cold");
            start_context = log.context;
        }""",
    )
    source = replace_one(
        source,
        "        emit(bits);\n    }",
        """        emit(bits);
    }
    unsigned char keep[HISTORY];
    for (int i = 0; i < HISTORY; ++i)
        keep[i] = (unsigned char)recall(&branch, hold.x[i], start_context);
    emit(keep);
    check(putchar((int)start_context) != EOF && putchar((int)log.context) != EOF, "context IDs");""",
    )
    source = replace_one(
        source,
        '    check(argc == 1 || argc == 3, "expected fault and control");',
        """    check(argc == 2 || argc == 3, "expected reservation flag and optional site");
    reserve = atoi(argv[1]);
    check(reserve == 0 || reserve == 1, "reservation");""",
    )
    source = replace_one(source, "j >= 64 || plan[j]", "j >= 32 || plan[j]")
    begin = source.index("        int control = atoi")
    end = source.index("    } else {", begin)
    return (
        source[:begin]
        + """        fault = atoi(argv[2]);
        check(fault >= -1 && fault < HISTORY - 4, "split");
        episode(232, 3);
"""
        + source[end:]
    )


def build(tmp):
    root = reference(tmp).parent
    program = root / "reserved.c"
    exe = root / "rounds"
    with program.open("x") as output:
        output.write(instrument())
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
            str(ROOT / "native"),
            "-I",
            str(ROOT / "tools"),
            str(program),
            str(root / "target/release/libtfcd_s1.a"),
            "-lm",
            "-pthread",
            "-ldl",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def arrangement(task, late, arm):
    phase, i = divmod(task, 20)
    other = (i + 10) % 20
    models, x, y = fixture()
    truth = y[i].copy()
    if late is not None:
        truth[late:] ^= 1
    k = 64 if arm in "AB" else 32
    t = np.arange(680)
    visits = ((t < k) | (t % 4 == phase)).astype("u1")
    return b"".join(v.tobytes() for v in (models[i], x[i], truth, x[other], y[other], visits))


def one(spec):
    exe, trial = spec
    raw = subprocess.check_output([exe, str(int(trial[2] in "BD"))], input=arrangement(*trial))
    n = sum(b.bit_count() for b in raw[85:170])
    demand(193 <= n <= 232 and len(raw) == (n + 1) * WIDTH, "path count")
    return n, raw


def generate(out, workers):
    verify_inputs()
    demand(1 <= workers <= 8, "workers")
    out.mkdir()
    path = out / "rounds.gz"
    counts = []
    stamp = hashlib.sha256()
    with (
        TemporaryDirectory() as td,
        path.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=4) as z,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        exe = build(Path(td))
        for j, (n, raw) in enumerate(pool.map(one, [(exe, t) for t in TRIALS]), 1):
            z.write(raw)
            stamp.update(raw)
            counts.append(n + 1)
            if j % 80 == 0:
                print(j, sum(counts), flush=True)
    save(
        out / "rounds.json",
        dict(
            schema="tfcd.reserved-rounds-tape.v1",
            protocol=PLAN,
            addendum=ADDENDUM,
            driver=hashlib.sha256(instrument().encode()).hexdigest(),
            counts=counts,
            trace=stamp.hexdigest(),
            archive=digest(path),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
