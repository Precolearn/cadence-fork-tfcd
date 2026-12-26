"""Challenge the frozen table on new orders and irregular change times on both HAR sides."""

import argparse
import gzip
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
import numpy as np
from cut_followup_eval import variant
from disagreement_route_eval import KEY, SOURCE, WIDTH, validate
from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from negative_table_eval import build_driver
from support_table_select import PLAN, SEEDS

from tfcd.artifacts import digest, fixture

LOCK = "747425318b2f97f48018aacb08572876f0c5f6236402c23bdd9b3e9ee2fd1aac"
SIDES = ("train", "test")
STARTS = tuple(base + 100 * i for base in (2027800101, 2027830101) for i in range(256))


def boundaries(serial):
    return np.arange(100, 521, 140) + np.random.default_rng([serial, 9126]).integers(80, size=4)


def paired(data, seed):
    x, y = data
    for i, model in enumerate(fixture()[0]):
        a, b, index = hard.draw_balanced(x, y, np.random.default_rng([seed + i, 55]))
        code = hashlib.sha256(np.asarray(index, "<u4").tobytes()).hexdigest()
        first, second, third, last = boundaries(seed + i)
        for world in range(2):
            if world:
                b[first:second] ^= 1
                b[third:last] ^= 1
            yield model.tobytes() + a.astype("<f8").tobytes() + b.astype("<u8").tobytes(), b.copy(), code


def one(job):
    exe, data, start = job
    rows = list(paired(data, start))
    raw = subprocess.check_output([exe], input=b"".join(r[0] for r in rows))
    demand(len(raw) == WIDTH, "paths")
    answers = np.unpackbits(np.frombuffer(raw, "u1").reshape(40, 5, 85)[:, 4], axis=1, bitorder="little")
    demand(np.array_equal(answers, np.stack([r[1] for r in rows])), "labels")
    return raw, [r[2] for r in rows[::2]]


def generate(choice, har, out, workers):
    demand(
        digest(choice) == LOCK and digest(ROOT / "research/SUPPORT_TABLE_PROTOCOL.md") == PLAN, "locked"
    )
    demand(1 <= workers <= 8 and len(set((*SEEDS, *STARTS))) == 2056, "worker count or starts")
    points = validate(har)
    out.mkdir()
    file = out / "proposals.gz"
    tape = hashlib.sha256()
    order = hashlib.sha256()
    seen = set()
    tr, y, te, b = train_data(har)[0][:4]
    with (
        TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=workers) as pool,
        file.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=4) as g,
    ):
        a, c, _ = variant(KEY, points=points)
        exe = build_driver(Path(tmp), SOURCE, a, c)
        jobs = [(exe, (tr, y) if i < 256 else (te, b), start) for i, start in enumerate(STARTS)]
        for j, (raw, ids) in enumerate(pool.map(one, jobs), 1):
            seen.update(ids)
            demand(len(seen) == j * 20, "duplicate order")
            order.update("".join(ids).encode())
            tape.update(raw)
            g.write(raw)
            if j % 32 == 0:
                print(j, STARTS[j - 1], flush=True)
    save(
        out / "groups.json",
        dict(
            schema="tfcd.support-table-inputs.v1",
            protocol=PLAN,
            choice=LOCK,
            har=digest(har),
            driver=digest(SOURCE),
            starts=list(STARTS),
            orders=order.hexdigest(),
            trace=tape.hexdigest(),
            archive=digest(file),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("choice", "har", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    generate(**vars(p.parse_args()))
