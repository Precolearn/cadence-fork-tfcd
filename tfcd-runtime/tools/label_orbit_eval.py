"""Enumerate all 5,832 donor assignments preserving each person's class counts."""

import argparse
import ctypes as ct
import gzip
import hashlib
import itertools
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_context_lock import votes
from cohort_alarm_scores import population
from equal_origin_scores import Delayed
from fault_eval import demand, save
from live_context_eval import ROOT
from rotating_source_draw import panel, sample, seating

from tfcd.artifacts import digest

PLAN = "82101f31be8b74f56ed0397a7648e6df11c9ac1c2a4790da75465fdd994e5a38"
DRIVER = "a2e34df70536d19062aaafec49a7cf74485a35db322c9c3eb1f3ea42a48c94ad"
PARENT = "e7f38c612fffce1a5a0d71b6f8ba9a6832d129ddb31168cdd62e9bfec27558e9"
PROTOCOL = ROOT / "research/LABEL_ORBIT_PROTOCOL.md"
SOURCE = ROOT / "tools/label_orbit.c"
LINK = ROOT / "research/evidence/rotating-source.json"
COUNT = 5832
SIZE = 19
SHELLS = (1, 15, 99, 377, 912, 1452, 1520, 1008, 384, 64)


def assignments(y, people):
    demand(y.shape == people.shape == (24,) and np.isin(y, [0, 1]).all(), "donor records")
    pieces = []
    for who in np.unique(people):
        pos = np.flatnonzero(people == who)
        codes = sorted(set(itertools.permutations(y[pos].tolist())))
        demand(len(pos) in (2, 3) and len(codes) == len(pos), "quotas")
        pieces.append((pos, np.array(codes)))
    sizes = tuple(len(z) for z, _ in pieces)
    demand(sorted(sizes) == [2] * 3 + [3] * 6, "ownership")
    out = np.zeros((COUNT, 24), dtype="u1")
    for (pos, labels), indices in zip(pieces, np.unravel_index(np.arange(COUNT), sizes), strict=True):
        out[:, pos] = labels[indices]
    flips = (out != y).sum(1)
    demand(not np.any(flips % 2) and tuple(np.bincount(flips // 2)) == SHELLS, "shells")
    return out, flips // 2


def rational(design, target, question):
    rows = [[*map(Fraction, map(float, x)), int(t)] for x, t in zip(design, target, strict=True)]
    # Augment the normal matrix by the right-hand side. Only the four slopes are penalized.
    matrix = [
        [int(i == j and i < 4) + sum(r[i] * r[j] for r in rows) for j in range(6)] for i in range(5)
    ]
    for i in range(5):
        scale = matrix[i][i]
        demand(scale > 0, "positive pivot")
        matrix[i] = [v / scale for v in matrix[i]]
        for j in range(5):
            if j != i:
                m = matrix[j][i]
                matrix[j] = [u - m * v for u, v in zip(matrix[j], matrix[i], strict=True)]
    return int(
        sum(Fraction(float(t)) * r[-1] for t, r in zip(question, matrix, strict=True)) >= Fraction(1, 2)
    )


def predict(x, y, u, labels):
    design = np.c_[np.vstack((x[:24], u)), np.ones(48)]
    target = np.column_stack((np.broadcast_to(y[:24], (len(labels), 24)), labels))
    test = np.c_[x[48:], np.ones(632)]
    linear = np.linalg.solve(design.T @ design + np.diag([1.0, 1.0, 1.0, 1.0, 0.0]), design.T)
    limits = target @ linear.T
    acts = np.empty((len(labels), 632), "u1")
    count = 0
    for t in range(0, len(labels), 256):
        values = limits[t : t + 256] @ test.T
        demand(np.isfinite(values).all(), "score")
        acts[t : t + 256] = values >= 0.5
        for a, b in zip(*np.where(abs(values - 0.5) < 1e-10), strict=True):
            acts[t + a, b] = rational(design, target[t + a], test[b])
            count += 1
    return acts, count


def compiler(folder):
    demand(digest(SOURCE) == DRIVER, "source")
    so = folder / "orbit.so"
    subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O3",
            "-fno-fast-math",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fPIC",
            "-shared",
            str(SOURCE),
            "-o",
            str(so),
        ],
        check=True,
    )
    return so


def replay(lib, guess, owner, truth, home, r, enabled):
    fn = ct.CDLL(str(lib)).label_orbit
    fn.argtypes = [ct.c_int, *([ct.c_void_p] * 5), ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    raw = [np.asarray(v) for v in (guess, owner, truth, home, r)]
    demand(
        all(
            v.dtype.kind in "uib" and v.size and v.min() >= 0 and v.max() < (9 if j == 1 else 2)
            for j, v in enumerate(raw)
        ),
        "vote alphabet",
    )
    data = [np.ascontiguousarray(v, dtype="u1") for v in raw]
    demand(
        1 <= len(guess) <= COUNT
        and data[0].shape == (len(guess), 632)
        and data[0].max() <= 1
        and all(v.shape == (632,) for v in data[1:]),
        "dimensions",
    )
    out = np.empty((len(guess), SIZE), "i1")
    demand(fn(len(guess), *(v.ctypes.data for v in data), int(enabled), out.ctypes.data) == 0, "cascade")
    return out


def baseline(x, truth, who):
    (_, _), (local, _) = votes(x, truth, x[:0], lengths=(48,))
    home = list(map(int, local))
    path = Delayed("R", x, who.tolist(), None, None)
    out = []
    for t, h in enumerate(home):
        chosen = path.choose(t, h, h)
        path.receive(t, int(chosen == truth[t]))
        out.append(chosen)
    return home[48:], out[48:], bool(path.visible.ready)


def case(job):
    lib, data, alloc, fold, k = job
    ix, offers, cuts = sample(data, alloc, fold, k)
    x, y, who = [v[ix] for v in data]
    owner = np.unique(who, return_inverse=True)[1][48:]
    refs = []
    for flip in [False, True]:
        truth = y.astype(int, copy=True)
        if flip:
            truth ^= np.searchsorted(cuts, np.arange(680), side="right") % 2
        refs.append((truth[48:], *baseline(x, truth, who)))
    rows = []
    for key in "UDE":
        u, v, w = [a[offers[key]] for a in data]
        labels, radius = assignments(v, w)
        pred, tight = predict(x, y, u, labels)
        originals = int(np.flatnonzero(radius == 0)[0])
        compressed = bytearray()
        for block in refs:
            counts = replay(lib, pred, owner, *block)
            compressed.extend(counts.tobytes())
        rows.append((originals, tight, bytes(compressed)))
    return rows


def generate(har, folder, workers):
    demand(digest(PROTOCOL) == PLAN and digest(LINK) == PARENT and 1 <= workers <= 8, "study")
    prior = json.loads(LINK.read_bytes())
    demand(digest(har) == prior["har"], "source")
    train, test = population(har)
    roles = panel(seating(train[2], test[2]))[0]
    data = [np.concatenate(z) for z in zip(train, test, strict=True)]
    folder.mkdir()
    trace = hashlib.sha256()
    archive = folder / "counts.gz"
    exact = []
    with (
        TemporaryDirectory() as temp,
        ProcessPoolExecutor(max_workers=workers) as pool,
        archive.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0, compresslevel=2) as f,
    ):
        lib = compiler(Path(temp))
        tasks = [(lib, data, roles[i], i, j) for i in range(30) for j in range(9)]
        for n, row in enumerate(pool.map(case, tasks)):
            i, j = divmod(n, 9)
            for key, (index, tight, block) in zip("UDE", row, strict=True):
                exact.append(tight)
                z = np.frombuffer(block, "i1").reshape(2, COUNT, SIZE)
                for w, name in enumerate(["fixed", "all"]):
                    ref = prior["cells"][f"{name}/{i}"]["rows"][j]["arms"][key + "/RP"]
                    trial = z[w, index]
                    demand(
                        (trial[0], trial[1:10].sum(), -trial[10:].min()) == (ref[-1], ref[0], ref[3]),
                        "original",
                    )
                f.write(block)
                trace.update(block)
            if j in (0, 8):
                print(n, sum(exact), file.tell(), flush=True)
    save(
        folder / "labels.json",
        dict(
            schema="tfcd.orbit-tape.v1",
            protocol=PLAN,
            driver=DRIVER,
            parent=PARENT,
            har=digest(har),
            exact=exact,
            archive=digest(archive),
            trace=trace.hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    generate(args.har, args.output, args.workers)
