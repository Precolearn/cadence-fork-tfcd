"""Read only the original Protocol recordings and preserve all labelled time slots."""

import argparse
import base64
import contextlib
import hashlib
import json
import shutil
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from tfcd.artifacts import digest
from tfcd.field import CHANNELS
from tfcd.resample import GROUP, LIMIT, TICK
from tfcd.trace import ensure

PEOPLE = tuple(range(1, 10))
NAMES = {
    0: "其他",
    1: "躺臥",
    2: "坐姿",
    3: "站立",
    4: "步行",
    5: "跑步",
    6: "騎自行車",
    7: "北歐健走",
    12: "上樓梯",
    13: "下樓梯",
    16: "吸塵",
    17: "熨燙",
    24: "跳繩",
}
CODES = {name: k for k, name in NAMES.items()}
CODES[None] = -1
EXTRA = (9, 10, 11, 18, 19, 20)
COLS = (0, 1, 21, 22, 23, 4, 5, 6, 38, 39, 40)
SHA = "6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4"
ALL = 7


def pack(data):
    return base64.b64encode(zlib.compress(data, 9)).decode("ascii")


def unpack(data, n):
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(data, validate=True), n + 1)
    ensure(
        len(raw) == n and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
        "bad packed length",
    )
    return raw


def intervals(x):
    if not len(x):
        return
    starts = np.flatnonzero(np.r_[True, x[1:] != x[:-1]])
    for i, j in zip(starts, np.r_[starts[1:], len(x)], strict=True):
        yield int(i), int(j), int(x[i])


def valid_seconds(mask):
    # Index of the last usable 25 Hz group in each second and in each complete five seconds.
    seconds = []
    fives = set()
    valid = np.flatnonzero(mask == ALL)
    for chunks in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
        seconds.extend(chunks[24::25].tolist())
        fives.update(chunks[124::125].tolist())
    return seconds, fives


def stamp(origin, index):
    return (origin + (index + 1) * GROUP - 1) * TICK


def lesson(y, index):
    stop = (index + 1) * GROUP
    ensure(stop >= 500 and np.min(y[stop - 500 : stop]) >= 0, "unusable lesson")
    times = np.bincount(y[stop - 500 : stop])
    return int(times.argmax()) if times.max() >= 400 else 0


def models(labels, fives):
    """One unanimous clip per available class. Only for a donor, never as a feature."""
    seen = set()
    sequence = []
    for index in sorted(fives):
        stop = (index + 1) * GROUP
        k = int(labels[stop - 1])
        if k >= 0 and k not in seen and np.all(labels[stop - 500 : stop] == k):
            seen.add(k)
            sequence.append([index, k])
    return sequence


def outline(person, first, y, mask, missing, extreme):
    seconds, fives = valid_seconds(mask)
    ensure(len(mask) == len(y) // GROUP and first >= 0 and len(y) <= 720000, "bounds")
    return dict(
        person=person,
        first=first,
        ticks=len(y),
        rows=int((y >= 0).sum()),
        no_row=int((y < 0).sum()),
        missing=missing,
        beyond=extreme,
        classes=[[j, k] for _, j, k in intervals(y)],
        masks=pack(mask.tobytes()),
        site_counts=np.bincount(mask, minlength=8).tolist(),
        joint=int((mask == ALL).sum()),
        seconds=len(seconds),
        fives=len(fives),
        donors=models(y, fives),
    )


def recover(info, *, optional=False):
    size = info["ticks"]
    ensure(0 < size <= 720000 and info["person"] in PEOPLE, "bounds")
    y = np.empty(size, dtype=np.int8)
    previous = 0
    for end, activity in info["classes"]:
        ensure(
            type(end) is int
            and previous < end <= size
            and (activity in NAMES or activity == -1 or (optional and activity in EXTRA)),
            "bad label range",
        )
        y[previous:end] = activity
        previous = end
    ensure(previous == size, "incomplete truth")
    mask = np.frombuffer(unpack(info["masks"], size // GROUP), dtype=np.uint8)
    ensure(np.all(mask <= ALL), "wrong site mask")
    gap = (y[: len(mask) * GROUP].reshape(-1, GROUP) < 0).any(axis=1)
    ensure(not mask[gap].any(), "received a nonexistent group")
    for key in ("missing", "beyond"):
        ensure(len(info[key]) == 3 and all(0 <= c <= info["rows"] for c in info[key]), "bad site counts")
    observed = outline(info["person"], info["first"], y, mask, info["missing"], info["beyond"])
    ensure(info == observed, "inconsistent source details")
    return y, mask


@dataclass
class Recording:
    info: dict
    y: np.ndarray
    mask: np.ndarray
    x: np.ndarray

    def frame(self, index):
        ensure(self.mask[index] == ALL, "incomplete group")
        return dict(
            at_ns=stamp(self.info["first"], index),
            **dict(zip(CHANNELS, self.x[index].tolist(), strict=True)),
        )

    def example(self, index):
        ensure(index >= 124 and np.all(self.mask[index - 124 : index + 1] == ALL), "incomplete donor")
        return self.x[index - 124 : index + 1]


def recording(person, table, *, optional=False):
    ensure(
        person in PEOPLE and table.ndim == 2 and table.shape[1] == 11 and 0 < len(table) <= 720000,
        "protocol columns",
    )
    ensure(
        np.all(np.isfinite(table[:, :2]))
        and np.all(np.isin(table[:, 1], [*NAMES, *(EXTRA if optional else ())])),
        "unknown activity or clock",
    )
    exact = table[:, 0] * 100
    ticks = np.rint(exact).astype(np.int64)
    ensure(
        np.max(np.abs(exact - ticks)) < 1e-5 and ticks[0] >= 0 and np.all(np.diff(ticks) > 0),
        "nonstandard clock",
    )
    origin = int(ticks[0])
    ticks -= origin
    n = int(ticks[-1]) + 1
    ensure(n <= 720000, "implausible duration")
    y = np.full(n, -1, dtype=np.int8)
    y[ticks] = table[:, 1].astype(np.int8)
    xyz = table[:, 2:].reshape(-1, 3, 3)
    finite = np.all(np.isfinite(xyz), axis=-1)
    missing = (~finite).sum(axis=0).tolist()
    extreme = (finite & (np.abs(xyz) > LIMIT).any(axis=-1)).sum(axis=0).tolist()
    full = np.full((n, 3, 3), np.nan)
    full[ticks] = xyz
    quad = full[: n // GROUP * GROUP].reshape(-1, GROUP, 3, 3)
    ok = np.all(np.isfinite(quad) & (np.abs(quad) <= LIMIT), axis=(1, 3))
    mask = (ok @ np.array([1, 2, 4], dtype=np.uint8)).astype(np.uint8)
    with np.errstate(invalid="ignore"):
        x = quad.mean(axis=1)
    x[~ok] = np.nan
    info = outline(person, origin, y, mask, missing, extreme)
    labels, sites = recover(info, optional=optional)
    ensure(np.array_equal(labels, y) and np.array_equal(sites, mask), "failed round trip")
    return Recording(info, y, mask, x)


@contextlib.contextmanager
def protocol(path):
    with ZipFile(path) as outer:
        if "PAMAP2_Dataset.zip" in outer.namelist():
            with tempfile.TemporaryFile() as inner:
                with outer.open("PAMAP2_Dataset.zip") as f:
                    shutil.copyfileobj(f, inner, 2**20)
                inner.seek(0)
                with ZipFile(inner) as stream:
                    yield stream
        else:
            yield outer


def read(path):
    with protocol(path) as stream:
        names = [p for p in stream.namelist() if ("/Protocol/" in ("/" + p)) and p.endswith(".dat")]
        ensure(len(names) == 9, "expected nine protocol files")
        for p in PEOPLE:
            (target,) = [f for f in names if f.endswith(f"/subject10{p}.dat")]
            with stream.open(target) as src:
                table = np.loadtxt(src, dtype=np.float64, usecols=COLS, encoding="bytes", ndmin=2)
            yield recording(p, table)


def describe(data):
    details = [r.info for r in data]
    return dict(
        schema="tfcd.pamap.v1",
        dataset=SHA,
        people=details,
        means=[
            hashlib.sha256(np.ascontiguousarray(r.x[r.mask == ALL], dtype="<f8").tobytes()).hexdigest()
            for r in data
        ],
    )


def audit(doc):
    ensure(doc["dataset"] == SHA and doc["schema"] == "tfcd.pamap.v1", "different source")
    ensure([a["person"] for a in doc["people"]] == list(PEOPLE), "participant order")
    ensure(
        len(doc["means"]) == 9 and all(len(bytes.fromhex(x)) == 32 for x in doc["means"]),
        "bad sample identities",
    )
    for info in doc["people"]:
        recover(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ensure(digest(args.data) == SHA, "different PAMAP2 archive")
    recordings = []
    for rec in read(args.data):
        a = rec.info
        print(
            *[
                a[k]
                for k in (
                    "person",
                    "first",
                    "ticks",
                    "rows",
                    "missing",
                    "beyond",
                    "joint",
                    "seconds",
                    "fives",
                )
            ],
            len(a["donors"]),
            flush=True,
        )
        recordings.append(rec)
    doc = describe(recordings)
    audit(doc)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(doc, sort_keys=True, separators=(",", ":")), file=f)
