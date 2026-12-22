"""Motion-word source. Only nine acceleration columns and evaluator labels are decoded."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path
from zipfile import ZipFile

import natural_source
import numpy as np

from tfcd.artifacts import digest
from tfcd.landmarks import Anchors
from tfcd.movement import describe, describe_many, quantize
from tfcd.trace import ensure

SHA = "16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0"
NAMES = (
    "未標示",
    "站立",
    "坐姿",
    "躺臥",
    "步行",
    "爬樓梯",
    "彎腰",
    "抬臂",
    "蹲起",
    "騎自行車",
    "慢跑",
    "跑步",
    "前後跳",
)
SOURCE = {1: 3, 2: 2, 3: 1, 4: 4, 5: 11, 6: 9, 12: 5, 13: 5}
COLUMNS = (0, 1, 2, 14, 15, 16, 5, 6, 7, 23)
FIT = (1, 2, 3)
HOLD = tuple(range(4, 11))


def single_label(block):
    y = block[:, 0].astype(np.int16)
    y[(block != y[:, None]).any(axis=1)] = -1
    return y


def provenance(x):
    return hashlib.sha256(x.astype("<i2", copy=False).tobytes()).hexdigest()


def packed(x):
    codes = describe_many(x)
    for k in {0, len(x) // 2, len(x) - 1}:
        ensure(describe(x[k]) == tuple(codes[k].tolist()), "scalar feature mismatch")
    return codes


def study(path, people):
    ensure(digest(Path(path)) == SHA, "different MHEALTH source")
    with ZipFile(path) as z:
        for person in people:
            ensure(person in FIT or person in HOLD, "unknown file")
            (item,) = [k for k in z.namelist() if k.endswith(f"/mHealth_subject{person}.log")]
            with z.open(item) as f:
                a = np.loadtxt(f, usecols=COLUMNS, ndmin=2, encoding="bytes")
            ensure(
                a.shape[1] == 10 and 1000 <= len(a) <= 400000 and np.isin(a[:, 9], np.arange(13)).all(),
                "unexpected timeline",
            )
            n = len(a) // 50
            labels = single_label(a[: 50 * n, 9].reshape(n, 50))
            raw = a[: 50 * n, :9].reshape(n, 25, 2, 3, 3)
            ensure(np.all(np.abs(raw) <= 156), "missing or clipped recording")
            x = quantize(raw.mean(axis=2))
            codes = packed(x)
            meta = dict(
                person=person,
                rows=len(a),
                seconds=n,
                dropped=len(a) - 50 * n,
                raw=provenance(x),
                labels=provenance(labels),
                features=hashlib.sha256(codes.astype("<i4").tobytes()).hexdigest(),
            )
            yield meta, x, codes, labels


def prior(path):
    """Sample the same number per word. Spread across all eligible PAMAP2 volunteers."""
    ensure(digest(Path(path)) == natural_source.SHA, "different PAMAP2 source")
    donors = {k: [] for k in sorted(set(SOURCE.values()))}
    for r in natural_source.read(path):
        n = len(r.y) // 100
        valid = (r.mask[: 25 * n].reshape(n, 25) == natural_source.ALL).all(axis=1)
        y = single_label(r.y[: 100 * n].reshape(n, 100))
        for k in donors:
            choose = np.flatnonzero(valid & np.isin(y, [i for i, j in SOURCE.items() if j == k]))
            if not len(choose):
                continue
            person = r.info["person"]
            for j in range(16):
                at = int(choose[((2 * j + 1) * len(choose)) // 32])
                x = r.x[at * 25 : at * 25 + 25]
                donors[k].append((person, at, x))
    rows = []
    for category, bank in donors.items():
        ensure(bank and len(bank) % 16 == 0, "missing donor label")
        n = len(bank) // 16
        for j in range(16):
            person, at, x = bank[(j % n) * 16 + j]
            q = quantize(x)
            rows.append(
                dict(
                    person=person, second=at, name=NAMES[category], code=describe(q), sha256=provenance(q)
                )
            )
    return rows


def origins(examples, records):
    names = NAMES[1:5]
    rows = []
    for meta, x, codes, labels in records:
        ensure(meta["person"] in FIT, "target calibration must be development only")
        for k, w in enumerate(names, 1):
            candidates = np.flatnonzero(labels == k)
            index = int(candidates[len(candidates) // 2])
            rows.append(
                dict(
                    person=meta["person"],
                    second=index,
                    name=w,
                    code=tuple(codes[index].tolist()),
                    sha256=provenance(x[index]),
                )
            )
    ensure(len(rows) == 4 * len(FIT) and [d["person"] for d in rows[::4]] == list(FIT), "missing anchor")
    values = tuple((item["name"], tuple(item["code"])) for item in examples)
    old = Anchors.learn(names, values)
    new = Anchors.learn(names, tuple((a["name"], a["code"]) for a in rows))
    return old, new, rows


def resources(examples, records):
    old, target, _ = origins(examples, records)
    encoded = dict(
        schema="tfcd.motion.init.v1",
        names=target.names,
        points=target.points,
        prior=[(i["name"], old.transform(tuple(i["code"]))) for i in examples],
    )
    lesson = b"".join(np.column_stack((codes, y)).astype("<i4").tobytes() for _, _, codes, y in records)
    return {
        "motion.json": (
            json.dumps(encoded, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        ).encode(),
        "motion.bin": zlib.compress(lesson, 9),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mhealth", type=Path)
    p.add_argument("pamap", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for file, buf in resources(prior(a.pamap), list(study(a.mhealth, FIT))).items():
        path = a.out / file
        path.write_bytes(buf)
        print(file, len(buf), digest(path))
