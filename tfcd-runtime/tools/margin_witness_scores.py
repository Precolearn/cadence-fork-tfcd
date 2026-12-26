"""Disprove a two-threshold region with delayed counterexamples plus paired immediate starts."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from context_lock_build import build, replace_one
from fault_eval import demand, save
from impulse_limit_scores import decode, grade
from margin_grid_eval import DRIVER as SCHEDULE
from margin_grid_eval import PRIMITIVES, PROGRAM, PROGRAM_HASH, ROW, mask, source
from margin_witness_eval import (
    BOX,
    DRIVER,
    PARENT,
    PLAN,
    READOUT,
    ROOT,
    compile_host,
    contains,
    index,
    intersect,
    material,
    rectangle,
    run_path,
    subtract,
)

from tfcd.artifacts import digest, fixture

FAULTS = (
    ("10/110", 10, 420, None),
    ("8/101", 19, 300, None),
    ("10/101", 19, 300, None),
    ("8/110", 10, 420, 1.0595),
    ("8/110", 10, 420, 1.0595000000000014),
)
SEEDS = (20200, 2027052501)
GRID = ROOT / "research/evidence/margin-grid.json"


def encode(box):
    return [format(x, "016x") for x in box]


def delayed_build(folder, key, speed):
    src, ctl, sensor = source(key)
    if speed is not None:
        src = replace_one(src, "self.fast >= 1.1", "self.fast >= " + repr(speed))
    out = folder / ("test-" + key.replace("/", "_") + "-" + str(speed))
    lib = build(out, src + sensor + READOUT, ctl)
    base = ROOT / "tools/issued_outcome.c"
    demand(
        digest(PROGRAM) == PROGRAM_HASH
        and digest(base) == PRIMITIVES
        and digest(ROOT / "tools/single_fault.c") == SCHEDULE,
        "kernel",
    )
    before, tag, _ = base.read_text().partition("static void outcome(")
    demand(tag and "static void apply(" in before, "issued contract")
    with (out / "issued_primitives.h").open("x") as f:
        f.write(before)
    program = replace_one(
        PROGRAM.read_text(),
        "static void classify(void) {",
        """extern int tfcd_witness_read(const void *, unsigned, double *);
static void classify(void) {
    double values[HISTORY][3] = {{0}};""",
    )
    program = replace_one(
        program,
        "            unsigned code =",
        """            check(!tfcd_witness_read(core.actor,log.paid[j],values[j]),"state");
            unsigned code =""",
    )
    program = replace_one(
        program,
        "        emit(bands[k]);",
        """        emit(bands[k]);
    check(fwrite(values,sizeof(values),1,stdout)==1,"observation");""",
    )
    driver = out / "run.c"
    with driver.open("x") as f:
        f.write(program)
    host = out / "test"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fno-fast-math",
            "-static",
            "-O3",
            "-I",
            str(out),
            "-I",
            str(ROOT / "native"),
            "-I",
            str(ROOT / "tools"),
            str(driver),
            str(lib.with_suffix(".a")),
            "-lm",
            "-ldl",
            "-pthread",
            "-o",
            str(host),
        ],
        check=True,
    )
    return host


def delayed(folder, prior):
    models, x, y = fixture()
    rows = []
    remain = [BOX]
    for k, i, site, speed in FAULTS:
        host = delayed_build(folder, k, speed)
        other = (i + 10) % 20
        payload = (
            models[i].tobytes()
            + x[i].tobytes()
            + y[i].tobytes()
            + x[other].tobytes()
            + y[other].tobytes()
            + mask("delayed", 0, i).tobytes()
        )
        buf = subprocess.check_output([host], input=payload)
        parts = np.frombuffer(buf, "u1").reshape(-1, ROW + 680 * 24)
        raw = parts[:, :ROW].tobytes()
        values = np.frombuffer(parts[:, ROW:].tobytes(), "<f8").reshape(-1, 680, 3)
        summary, trace = grade(raw, i, 0, y[i], np.argmax(x[other, :, :2], axis=1))
        if speed is None:
            demand(summary == prior["delayed"][k + "/0"]["rows"][i], "grid changed")
        q, good, _, _, held = trace
        loc = np.flatnonzero(q == site)
        demand(loc.size == 1 and good[0] and not good[loc[0]], "failure absent")
        pos = int(loc[0])
        paths, _ = decode(raw)
        a, b = map(int, k.split("/"))
        m, f = index(a / 10), index(b / 100 if speed is None else speed)
        boxes = []
        for j in (0, pos):
            v = values[j, paths[j, 3]]
            demand(v[0, 0] < 0.03, "first")
            boxes.append(rectangle(v, m, f))
        area = intersect(boxes)
        rows.append(
            dict(
                at=encode((m, f)),
                pair=[parts[j, :ROW].tobytes().hex() for j in (0, pos)],
                model=i,
                site=site,
                clean=encode(boxes[0]),
                fault=encode(boxes[1]),
                both=encode(area),
                held=[int(held[0]), int(held[pos])],
                grid=k if speed is None else None,
            )
        )
        remain = [piece for part in remain for piece in subtract(part, area)]
    # A bounding rectangle intentionally rechecks any overlap along its staircase.
    demand(remain, "expected an immediate comparison")
    a, b, c, d = zip(*remain, strict=True)
    return rows, (min(a), max(b), min(c), max(d))


def partition(fn, row, domain):
    todo = [domain]
    cells = {}
    while todo:
        box = todo.pop()
        m, f = box[0::2]
        hit = next((r for r in reversed(cells) if contains(r, m, f)), None)
        if hit is None:
            raw, score, sig = run_path(fn, row, m, f)
            hit = intersect([raw, domain])
            for left in set(hit[:2]):
                for bottom in set(hit[2:]):
                    if (left, bottom) != (m, f):
                        demand(run_path(fn, row, left, bottom) == (raw, score, sig), "corner changed")
            cells[hit] = (score, sig)
        todo.extend(subtract(box, hit))
    area = sum((b - a + 1) * (d - c + 1) for a, b, c, d in cells)
    demand(area == (domain[1] - domain[0] + 1) * (domain[3] - domain[2] + 1), "partition")
    return cells


def sieve(groups, domain):
    cells = [(k, v[0]) for by_model in groups for k, v in by_model.items()]
    xs = sorted({z for (a, b, _, _), _ in cells for z in (a, b + 1)})
    ys = sorted({z for (_, _, c, d), _ in cells for z in (c, d + 1)})
    demand(len(groups) == 20 and (xs[0], xs[-1] - 1, ys[0], ys[-1] - 1) == domain, "extent")
    xd = {x: i for i, x in enumerate(xs)}
    yd = {y: i for i, y in enumerate(ys)}
    demand(len(xs) * len(ys) <= 5_000_000, "grid memory")
    out = np.zeros((len(xs), len(ys)), dtype=np.int32)
    for (a, b, c, d), delta in cells:
        i, j, u, v = xd[a], xd[b + 1], yd[c], yd[d + 1]
        out[i, u] += delta
        out[i, v] -= delta
        out[j, u] -= delta
        out[j, v] += delta
    np.cumsum(out, axis=1, out=out)
    np.cumsum(out, axis=0, out=out)
    grid = out[:-1, :-1]
    left = []
    prev = {}
    for i, vals in enumerate(grid):
        begin, end = np.flatnonzero(np.diff(np.r_[False, vals >= 0, False])).reshape(-1, 2).T
        current = {}
        for u, v in zip(begin, end, strict=True):
            if (u, v) in prev:
                j = prev[u, v]
                left[j] = (left[j][0], xs[i + 1] - 1, ys[u], ys[v] - 1)
            else:
                j = len(left)
                left.append((xs[i], xs[i + 1] - 1, ys[u], ys[v] - 1))
            current[u, v] = j
        prev = current
    return left, dict(
        dimensions=list(grid.shape),
        minimum=int(grid.min()),
        maximum=int(grid.max()),
        viable=int(np.count_nonzero(grid >= 0)),
        tiles=[encode(k) for k in left],
    )


def score(har, grid):
    demand(digest(grid) == PARENT, "prior report")
    prior = json.loads(grid.read_bytes())
    demand(digest(har) == prior["har"], "HAR")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        witnesses, domain = delayed(root, prior)
        host = compile_host(root)
        inputs = material(har)
        left = [domain]
        results = {}
        for seed in SEEDS:
            paths = inputs(seed)
            base = prior["now"]["cells"][str(seed)]["reversing"]["paired"]
            demand([v[3] for v in paths] == [v[0] for v in base], "comparison")
            groups = [partition(host, row, domain) for row in paths]
            allowed, summary = sieve(groups, domain)
            left = [
                v for a in left for b in allowed if (v := intersect((a, b)))[0] <= v[1] and v[2] <= v[3]
            ]
            rows = [[[*encode(k), *d] for k, d in sorted(cells.items())] for cells in groups]
            results[str(seed)] = dict(**summary, paths=rows)
            print(seed, sum(map(len, rows)), len(allowed), len(left), flush=True)
    return dict(
        schema="tfcd.margin-witness.v1",
        protocol=PLAN,
        parent=PARENT,
        driver=DRIVER,
        har=digest(har),
        scope=encode(BOX),
        delayed=witnesses,
        remainder=encode(domain),
        immediate=results,
        unresolved=sorted(encode(k) for k in left),
        excluded=not left,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--grid", type=Path, default=GRID)
    opt = p.parse_args()
    save(opt.output, score(opt.har, opt.grid))
