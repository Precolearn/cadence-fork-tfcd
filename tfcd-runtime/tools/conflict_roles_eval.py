"""Separate the write, impulse and switch uses of the previous signed vote in research copies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from context_lock_build import replace_one
from fault_eval import demand, save
from live_context_eval import train_data
from margin_grid_eval import PROGRAM, ROOT, collect, make, source
from margin_grid_immediate import CONTROLS, FIELDS, FRESH, OLD, UNSEEN, series

from tfcd.artifacts import digest

PLAN = "21a058f4c9299a8dded5a6d3c0432e6e13c7cc3e938903c749afcd288570aca4"
PARENT = "b06eaa01d5260f6ee13ecbd929396c596d55791b7d04276d552eeb5493d53881"
DESIGN = ROOT / "research/CONFLICT_ROLES_PROTOCOL.md"
GRID = ROOT / "research/evidence/margin-grid.json"
CUBE = tuple(map("".join, product("LH", repeat=3)))
MAIN = "HHL"
KNOWN = (*OLD, *FRESH, *UNSEEN)
HELD = tuple(2027060101 + 100 * i for i in range(32))
CORNERS = {"LLL": "2/101", "HHH": "10/101"}


def variant(name):
    demand(name in CUBE, "unknown role assignment")
    # Keep the probe tied to consideration for switching. Bind all three
    # predicates before feedback changes the selected context or either ring.
    code, control, sensor = source("2/101" if name[-1] == "L" else "10/101")
    start = code.index("        let limit = if self.slow")
    finish = code.index("        if wrong &&", start)
    tests = ["        let signed = if reward { -self.last_votes[a] } else { self.last_votes[a] };"]
    for label, high in zip(("write_conflict", "impulse", "wrong"), name, strict=True):
        cutoff = "0.2" if high == "L" else "(if self.slow < 0.03 { 0.2 } else { 1.0 })"
        tests.append(f"        let {label} = signed > {cutoff};")
    code = replace_one(code, code[start:finish], "\n".join(tests) + "\n")
    code = replace_one(code, "if wrong || self.ans.mode", "if write_conflict || self.ans.mode")
    code = replace_one(code, "\n        wrong\n    }", "\n        impulse\n    }")
    return code, control, sensor


def revisit(result, previous, order):
    demand(result["inputs"] == previous["inputs"], "orders")
    for world in ("fixed", "reversing"):
        a = result[world]
        b = previous[world]
        demand(a["base"] == b["base"], "baseline")
        for name, old in CORNERS.items():
            demand(a["arm"][name] == b["arm"][old], "corner")
        for u, v in zip(a["paired"], b["paired"], strict=True):
            demand(
                u[:3] == v[:3]
                and all(u[3 + CUBE.index(k)] == v[order.index(j)] for k, j in CORNERS.items()),
                "individual",
            )


def immediate(har, workers):
    demand(digest(GRID) == PARENT and digest(DESIGN) == PLAN and 1 <= workers <= 8, "experiment")
    prior = json.loads(GRID.read_bytes())["now"]
    demand(digest(har) == prior["har"], "source")
    data = train_data(har)[0][:2]
    cells = {}
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        for key in CUBE:
            make(root, key, False, variant=variant)
        tasks = [(root, data, n) for n in (*KNOWN, *HELD)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for seed, cell in pool.map(partial(series, keys=CUBE), tasks):
                if int(seed) in KNOWN:
                    revisit(cell, prior["cells"][seed], prior["order"])
                cells[seed] = cell
                print(seed, flush=True)
    demand(len({k for row in cells.values() for k in row["inputs"]}) == 2720, "input reuse")
    return dict(
        schema="tfcd.roles-immediate.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(FIELDS),
        order=[*CONTROLS, *CUBE],
        cells=cells,
    )


def delayed(folder, workers):
    demand(digest(GRID) == PARENT and digest(DESIGN) == PLAN, "experiment")
    counts, trace, archive = collect(folder, workers, CUBE, variant)
    save(
        folder / "roles.json",
        dict(
            schema="tfcd.roles-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            driver=digest(PROGRAM),
            counts=counts,
            trace=trace,
            archive=archive,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--immediate", metavar="HAR", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.immediate:
        save(args.output, immediate(args.immediate, args.workers))
    else:
        delayed(args.output, args.workers)
