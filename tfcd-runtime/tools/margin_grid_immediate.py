"""Run the entire margin grid on the same immediate receipt streams, including 32 new orders."""

import argparse
import ctypes as ct
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from bank_count_scores import FIELDS, FRESH, OLD, replay
from check_context_lock import votes
from fault_eval import demand, save
from live_context_eval import train_data
from margin_grid_eval import BASE, CORNERS, NAMES, PLAN, ROOT, STUDY, make

from tfcd.artifacts import digest, fixture
from tfcd.session import native

UNSEEN = tuple(2027050101 + 100 * i for i in range(32))
CONTROLS = ("K48", "K96", "H")


def series(task, *, keys=NAMES):
    folder, data, start = task
    x0, y0 = data
    models = fixture()[0]
    libs = {}
    for k in keys:
        lib = native(folder / k.replace("/", "_") / "target/release/libtfcd_s1.so")
        lib.tfcd_bank_level.argtypes = [ct.c_void_p]
        lib.tfcd_bank_level.restype = ct.c_uint
        libs[k] = lib
    streams = [hard.draw_balanced(x0, y0, np.random.default_rng([start + i, 55])) for i in range(20)]
    fingerprints = [
        hashlib.sha256(np.asarray(used, dtype="<u4").tobytes()).hexdigest() for _, _, used in streams
    ]
    result = {}
    for world in ("fixed", "reversing"):
        mark = hashlib.sha256()
        rows = []
        stats = {k: [] for k in keys}
        for m, (x, source, _) in zip(models, streams, strict=True):
            y = source.copy()
            if world != "fixed":
                y[160:300] ^= 1
                y[420:560] ^= 1
            a, b, h = [np.asarray(list(map(int, v))) for v, _ in votes(x, y, x[:0], lengths=(48, 96))]
            row = [int((r[60:] == y[60:]).sum()) for r in (a, b, h)]
            for k, lib in libs.items():
                values = replay(lib, "A2x96", m, x, y, h, a, mark)
                demand(values[0] - row[0] == values[5] - values[6], "paired")
                row.append(values[0])
                stats[k].append(values)
            rows.append(row)
        result[world] = dict(
            paired=rows,
            arm={k: np.sum(v, axis=0).tolist() for k, v in stats.items()},
            base=dict(zip(CONTROLS, np.sum(np.asarray(rows)[:, :3], axis=0).tolist(), strict=True)),
            trace=mark.hexdigest(),
        )
    return str(start), dict(**result, inputs=fingerprints)


def check_corners(cell, prior, order):
    demand(cell["inputs"] == prior["inputs"], "wrong samples")
    for w in ("fixed", "reversing"):
        a, b = cell[w], prior[w]
        for name, target in CORNERS.items():
            demand(a["arm"][name] == b["arm"][target], "corner")
        for row, ref in zip(a["paired"], b["paired"], strict=True):
            for name, target in [*((k, k) for k in CONTROLS), *CORNERS.items()]:
                demand(
                    row[(*CONTROLS, *NAMES).index(name)] == ref[order.index(target)], "per-model corner"
                )


def run(har, workers):
    path = ROOT / "research/evidence/bank-count.json"
    demand(digest(path) == BASE and digest(STUDY) == PLAN and 1 <= workers <= 8, "protocol")
    prior = json.loads(path.read_bytes())
    demand(digest(har) == prior["har"], "HAR")
    data = train_data(har)[0][:2]
    cells = {}
    seen = set()
    with TemporaryDirectory() as out:
        folder = Path(out)
        for k in NAMES:
            make(folder, k, False)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, cell in pool.map(series, [(folder, data, n) for n in (*OLD, *FRESH, *UNSEEN)]):
                if int(key) not in UNSEEN:
                    check_corners(cell, prior["cells"][key], prior["order"])
                cells[key] = cell
                seen.update(cell["inputs"])
                print(key, flush=True)
    demand(len(seen) == 2080, "repeated draw")
    return dict(
        schema="tfcd.margin-immediate.v1",
        protocol=PLAN,
        base=BASE,
        har=digest(har),
        fields=list(FIELDS),
        order=[*CONTROLS, *NAMES],
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    opt = p.parse_args()
    save(opt.output, run(opt.har, opt.workers))
