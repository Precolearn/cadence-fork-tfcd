"""Encode complete-second public movement inputs and an independent vectorized activity reference."""

import argparse
import hashlib
import json
import lzma
from pathlib import Path

import motion_source as ms
import natural_source as ns
import numpy as np

from tfcd.artifacts import digest, write
from tfcd.movement import describe_many, quantize
from tfcd.trace import ensure

UNSEEN = 255
ROOT = Path(__file__).resolve().parents[1]
FIRST = tuple(f"m{k}" for k in ms.FIT)
NEXT = tuple(f"m{k}" for k in ms.HOLD)
OTHER = tuple(f"p{k}" for k in ns.PEOPLE)
ORDER = (*FIRST, *NEXT, *OTHER)
DURATIONS = (8278, 16033, 28721)
VALID = (8278, 16033, 21153)


def inputs(motion, other):
    ensure(digest(motion) == ms.SHA and digest(other) == ns.SHA, "unexpected public corpus")
    for meta, x, _, _ in ms.study(motion, ms.FIT + ms.HOLD):
        yield "m" + str(meta["person"]), meta["dropped"], np.ones(len(x), bool), x
    for r in ns.read(other):
        n, tail = divmod(len(r.y), 100)
        ok = (r.mask[: 25 * n].reshape(n, 25) == 7).all(axis=1)
        x = quantize(r.x[: 25 * n].reshape(n, 25, 3, 3)[ok])
        yield "p" + str(r.info["person"]), tail, ok, x


def measure(x):
    a = x.astype(np.int64)
    f = describe_many(x)
    # Every site still above the threshold is represented by the same bit at n = 25.
    sums = a.cumsum(axis=1)
    powers = (a * a).sum(axis=3).cumsum(axis=1)
    numbers = np.arange(1, 26, dtype=np.int64).reshape(1, 25, 1)
    deviation = numbers * powers - (sums * sums).sum(axis=3)
    hot = deviation >= numbers * (25 * 128 * 128)
    ensure(not (hot[:, :-1, :] & ~hot[:, 1:, :]).any(), "a settled bit fell")
    final = hot[:, -1, :]
    ensure(np.array_equal(final, f[:, ::10] >= 128), "different integer motion threshold")
    counts = np.where(final, hot.argmax(axis=1) + 1, 25)
    masks = (final * np.asarray([1, 2, 4])).sum(axis=1).astype("u1")
    return masks, dict(
        all=75 * len(x),
        used=int(counts.sum()),
        earlier=int((counts < 25).sum()),
        active=int(final.sum()),
        bins=np.bincount(counts.ravel(), minlength=26).tolist(),
    )


def build(motion, pamap, out):
    out.mkdir(mode=0o700)
    people = {}
    for key, tail, ok, x in inputs(motion, pamap):
        path = out / (key + ".xz")
        expected, calc = measure(x)
        masks = np.full(len(ok), UNSEEN, dtype="u1")
        masks[ok] = expected
        raw = x.astype("<i2").tobytes()
        with lzma.open(path, "xb", preset=1) as z:
            z.write(masks.tobytes())
            z.write(raw)
        people[key] = dict(
            slots=len(ok),
            valid=len(x),
            invalid=len(ok) - len(x),
            tail=tail,
            digest=digest(path),
            raw=hashlib.sha256(raw).hexdigest(),
            pattern=hashlib.sha256(masks.tobytes()).hexdigest(),
            work=calc,
        )
        print(key, len(ok), len(x), calc["all"], calc["used"], flush=True)
    value = dict(schema="tfcd.listen.sources.v1", motion=ms.SHA, pamap=ns.SHA, people=people)
    check(value)
    write(out / "input.json", value)


def check(record):
    people = record["people"]
    ensure(
        record["schema"] == "tfcd.listen.sources.v1"
        and set(people) == set(ORDER)
        and record["motion"] == ms.SHA
        and record["pamap"] == ns.SHA,
        "incompatible source",
    )
    for keys, n, m in zip((FIRST, NEXT, OTHER), DURATIONS, VALID, strict=True):
        ensure(
            sum(people[k]["slots"] for k in keys) == n and sum(people[k]["valid"] for k in keys) == m,
            "truncated records",
        )
    for key in ORDER:
        item = people[key]
        counts = item["work"]
        ensure(
            0 < item["valid"] <= item["slots"] <= 7200
            and item["slots"] == item["valid"] + item["invalid"]
            and 0 <= item["tail"] < (50 if key.startswith("m") else 100)
            and len(counts["bins"]) == 26
            and counts["bins"][:2] == [0, 0]
            and sum(counts["bins"]) * 25 == counts["all"] == item["valid"] * 75
            and sum(k * v for k, v in enumerate(counts["bins"])) == counts["used"]
            and sum(counts["bins"][:25]) == counts["earlier"] <= counts["active"] <= item["valid"] * 3,
            "invalid record size",
        )


def read(root, key, item, *, verify=False):
    path = root / (key + ".xz")
    ensure(digest(path) == item["digest"], "source record changed")
    n, m = item["slots"], item["valid"]
    with lzma.open(path, "rb") as z:
        code = z.read(n)
        raw = z.read(m * 450 + 1)
        ensure(
            len(code) == n
            and len(raw) == m * 450
            and hashlib.sha256(raw).hexdigest() == item["raw"]
            and hashlib.sha256(code).hexdigest() == item["pattern"],
            "unexpected source bits",
        )
    masks = np.frombuffer(code, "u1")
    x = np.frombuffer(raw, "<i2").reshape(m, 25, 3, 3)
    ensure(
        np.count_nonzero(masks != UNSEEN) == m and ((masks == UNSEEN) | (masks < 8)).all(),
        "missing seconds",
    )
    if verify:
        reference, cost = measure(x)
        ensure(
            np.array_equal(reference, masks[masks != UNSEEN]) and cost == item["work"], "changed activity"
        )
    return masks, x


def source(cache):
    d = json.loads((cache / "input.json").read_bytes())
    check(d)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for v in ("motion", "pamap", "out"):
        p.add_argument(v, type=Path)
    a = p.parse_args()
    build(a.motion, a.pamap, a.out)
