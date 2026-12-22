"""Read WISDM wrist acceleration only. Preserve original file order, even near clock jumps."""

import io
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.activity import features
from tfcd.artifacts import digest
from tfcd.evolve import WRIST
from tfcd.trace import ensure

SHA = "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469"
CODES = "ABCDEFGHIJKLMOPQRS"
NAMES = WRIST
RANGES = (range(1600, 1630), range(1630, 1640), range(1640, 1651))
TYPE = np.dtype([("person", "<i4"), ("code", "S8"), ("time", "<i8"), ("axis", "<f8", (3,))])


def segment(raw, person):
    rows = np.loadtxt(io.BytesIO(raw.replace(b";", b"")), dtype=TYPE, delimiter=",", ndmin=1)
    if not 0 < len(rows) < 200000 or not (rows["person"] == person).all():
        raise ValueError("mixed or empty participant record")
    clock = rows["time"]
    start = np.r_[0, 1 + np.flatnonzero(rows["code"][1:] != rows["code"][:-1]), len(rows)]
    result = []
    labels = []
    tail = bad = back = gaps = 0
    for lo, hi in pairwise(start):
        code = rows["code"][lo].decode("ascii")
        if len(code) != 1 or code not in CODES:
            raise ValueError("invalid activity")
        diff = np.diff(clock[lo:hi])
        back += int((diff <= 0).sum())
        gaps += int((diff > 100000000).sum())
        size = int(hi - lo)
        tail += size % 128
        group = rows["axis"][lo : lo + size // 128 * 128].reshape(-1, 128, 3) / 9.80665
        for x in group:
            if not (np.abs(x) <= 16).all():
                bad += 1
                continue
            result.append(features(x))
            labels.append(CODES.index(code))
    ensure(len(rows) == tail + 128 * (len(labels) + bad), "lost readings")
    return (
        result,
        labels,
        dict(
            person=person,
            samples=len(rows),
            runs=len(start) - 1,
            discarded_tail=tail,
            rejected_windows=bad,
            nonincreasing=back,
            over_100000000=gaps,
            support=np.bincount(labels, minlength=18).tolist(),
        ),
    )


def watch(path: Path):
    ensure(digest(path) == SHA, "changed WISDM archive")
    out = []
    quality = []
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as z:
        for subjects in RANGES:
            x = []
            y = []
            for p in subjects:
                raw = z.read(f"wisdm-dataset/raw/watch/accel/data_{p}_accel_watch.txt")
                data, labels, row = segment(raw, p)
                x.extend(data)
                y.extend(labels)
                quality.append(row)
            out.append((np.stack(x), np.array(y), list(subjects)))
    return out, quality


def audit(quality, row):
    ensure([m["person"] for m in quality] == list(range(1600, 1651)), "missing participant")
    for m in quality:
        ensure(
            m["samples"] == m["discarded_tail"] + 128 * (sum(m["support"]) + m["rejected_windows"])
            and len(m["support"]) == 18
            and m["runs"] * 127 >= m["discarded_tail"] >= 0
            and all(type(q) is int and q >= 0 for q in m["support"]),
            "bad wrist counts",
        )
    for i, subjects in enumerate(RANGES):
        support = np.sum([m["support"] for m in quality if m["person"] in subjects], axis=0)
        ensure(int(support.sum()) == row["size"][i], "partial dataset")
        if i == 1:
            ensure(support.tolist() == row["population"], "wrong validation")
        if i == 2:
            ensure(support.tolist() == np.sum(row["base"]["confusion"], axis=1).tolist(), "wrong test")
