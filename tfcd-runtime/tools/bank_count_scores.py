"""Factor the HAR gain into ring width and ring count using isolated controller builds."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from bank_count_build import LAYOUTS, instrument
from check_context_lock import votes
from check_expiry import Host
from fault_eval import demand, save
from live_context_eval import ROOT, train_data

from tfcd.artifacts import digest, fixture
from tfcd.session import native

PLAN = "a5d2c1bcd56674e6128880941f4973078ecf0b5ddfaa5fe89b613579d305773b"
PARENT = "fc824d9761edb61402b63a740d7e0a0be91b4dc61c25ef43b3c7584a0976b64e"
OLD = (20200, 2027012201, 2027012301, 2027012401, 2027012801, 2027012901, 2027013001, 2027013101)
FRESH = tuple(2027030101 + 100 * j for j in range(64))
K = (48, 64, 96, 192)
REFS = ("K48", "K96", "A1x96", "A1x192", "A3x64")
FIELDS = ("correct", "changes", "writes", "available", "partial", "only_controller", "only_K48")
BASIC = ("K48", "K64", "K96", "K192", "H")


def replay(lib, key, m, x, y, h, k, stamp):
    mode, banks, size = LAYOUTS[key]
    host = Host(lib, m, x, y)
    old = last = None
    switches = reads = partial = 0
    count = [0] * banks
    actions = []
    for t in range(681):
        stamp.update(host.next(t, last, "timely"))
        ctx = int(host.frame[5])
        packed = lib.tfcd_bank_level(host.addr[1])
        pos, n = divmod(packed, 256)
        demand(0 <= ctx < banks and 0 <= n <= size and pos < size, "telemetry")
        delta = (pos - count[ctx]) % size
        demand(delta in (0, 1) and (t > 0 or not delta), "advance")
        count[ctx] += delta
        demand(n == min(count[ctx], size), "fill")
        switches += int(t > 0 and ctx != old)
        old = ctx
        if t < 680:
            demand(h[t] == host.frame[10], "H")
            last = int(host.frame[11])
            actions.append(last)
            if t >= 60:
                reads += n
                partial += int(n < size)
    stamp.update(hashlib.sha256(host.state()).digest())
    demand(mode != "F" or sum(count) == 680, "missing writes")
    ok = np.array(actions[60:]) == y[60:]
    baseline = k[60:] == y[60:]
    return [
        int(ok.sum()),
        switches,
        sum(count),
        reads,
        partial,
        int((ok & ~baseline).sum()),
        int((baseline & ~ok).sum()),
    ]


def batch(task):
    har, folder, start = task
    snapshots, _, _ = fixture()
    (base, labels, *_), _ = train_data(har)
    modules = {}
    import ctypes

    for key in LAYOUTS:
        lib = native(folder / key / "target/release/libtfcd_s1.so")
        lib.tfcd_bank_level.argtypes = [ctypes.c_void_p]
        lib.tfcd_bank_level.restype = ctypes.c_uint
        modules[key] = lib
    material = []
    for i in range(20):
        x, y, j = hard.draw_balanced(base, labels, np.random.default_rng([start + i, 55]))
        material.append((x, y, hashlib.sha256(np.asarray(j, dtype="<u4").tobytes()).hexdigest()))
    result = {}
    for world in ("fixed", "reversing"):
        stamp = hashlib.sha256()
        rows = {k: [] for k in LAYOUTS}
        normal = []
        for model, (x, clean, _) in zip(snapshots, material, strict=True):
            y = clean.copy()
            if world == "reversing":
                y[160:300] ^= 1
                y[420:560] ^= 1
            baseline = [np.asarray(list(map(int, b))) for b, _ in votes(x, y, x[:0], lengths=K)]
            normal.append([int((a[60:] == y[60:]).sum()) for a in baseline])
            for name, lib in modules.items():
                rows[name].append(replay(lib, name, model, x, y, baseline[-1], baseline[0], stamp))
        totals = {k: np.sum(v, axis=0).tolist() for k, v in rows.items()}
        sums = dict(zip(BASIC, np.sum(normal, axis=0).tolist(), strict=True))
        scores = {k: v[0] for k, v in totals.items()}
        delta = {}
        for m in "AF":
            width = scores[m + "2x96"] - scores[m + "2x64"]
            count = scores[m + "2x64"] - scores[m + "3x64"]
            cross = width - (scores[m + "3x96"] - scores[m + "3x64"])
            delta[m] = [width, count, cross]
        for t in totals.values():
            demand(t[0] - sums["K48"] == t[5] - t[6], "marginals")
        result[world] = dict(
            base=sums,
            arm=totals,
            paths=stamp.hexdigest(),
            decomposition=delta,
            paired=[z + [rows[k][i][0] for k in LAYOUTS] for i, z in enumerate(normal)],
        )
        if start in OLD:
            result[world]["legacy"] = [row[:2] for row in rows["A3x64"]]
    interactions = [
        result["reversing"]["decomposition"][m][2] - result["fixed"]["decomposition"][m][2] for m in "AF"
    ]
    return str(start), dict(**result, interaction=interactions, inputs=[item[-1] for item in material])


def lower(rounds):
    demand(len(rounds) == 8, "rounds")
    s = sum(rounds)
    variance = 8 * sum(v * v for v in rounds) - s * s
    passes = s > 0 and 7 * (1000 * s) ** 2 > 2365**2 * variance
    return [rounds, s, variance, min(rounds), s - max(rounds), passes]


def summarize(cells):
    counts = {}
    comparisons = {}
    for world in ("fixed", "reversing"):
        old = [cells[str(j)][world] for j in OLD]
        fresh = [cells[str(j)][world] for j in FRESH]
        counts[world] = {
            k: [sum(r["arm"][k][0] >= r["base"]["K48"] for r in panels) for panels in (old, fresh)]
            for k in LAYOUTS
        }
        for label in REFS:
            ds = [
                r["arm"]["A2x96"][0] - (r["base"][label] if label in BASIC else r["arm"][label][0])
                for r in fresh
            ]
            comparisons[world + "/" + label] = lower([sum(ds[j : j + 8]) for j in range(0, 64, 8)])
    return dict(
        counts=counts,
        contrasts=comparisons,
        primary=all(v["A2x96"] == [8, 64] for v in counts.values()),
        attribution=all(v[-1] for v in comparisons.values()),
    )


def score(har, workers):
    parent = ROOT / "research/evidence/quiet-history.json"
    demand(
        1 <= workers <= 8
        and digest(parent) == PARENT
        and digest(ROOT / "research/BANK_COUNT_PROTOCOL.md") == PLAN,
        "protocol",
    )
    old = json.loads(parent.read_bytes())
    demand(digest(har) == old["har"], "HAR")
    cells = {}
    seen = set()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for key in LAYOUTS:
            instrument(folder, key)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for name, cell in pool.map(batch, [(har, folder, t) for t in (*OLD, *FRESH)]):
                if int(name) in OLD:
                    for w in ("fixed", "reversing"):
                        prev = old["full"][name + "/" + w]["rows"]
                        demand([v[3][:2] for v in prev] == cell[w]["legacy"], "anchor")
                        demand(
                            [[v[0], v[1], v[2]] for v in prev]
                            == [[v[0], v[1], v[4]] for v in cell[w]["paired"]],
                            "baseline",
                        )
                seen.update(cell["inputs"])
                cells[name] = cell
                print(
                    name,
                    *(
                        cell[w]["arm"]["A2x96"][0] - cell[w]["base"]["K48"]
                        for w in ("fixed", "reversing")
                    ),
                    flush=True,
                )
    demand(len(seen) == 1440, "duplicate order")
    return dict(
        schema="tfcd.bank-count.v1",
        protocol=PLAN,
        parent=PARENT,
        har=digest(har),
        fields=list(FIELDS),
        order=[*BASIC, *LAYOUTS],
        cells=cells,
        decision=summarize(cells),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    save(args.output, score(args.har, args.workers))
