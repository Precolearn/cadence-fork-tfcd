"""Read two documented accelerometer layouts from untouched REALDISP text logs."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from itertools import islice
from zipfile import ZipFile

import numpy as np

from tfcd.movement import WIDTH, describe, describe_many, quantize
from tfcd.trace import ensure

SITES = {"uci": (54, 93, 2), "manual": (28, 2, 106)}
DEVELOPMENT = tuple(f"subject{i}_ideal.log" for i in range(1, 5))
MANUAL = "57fac837b775a0ea32eae13008ac32631e106b1a9bcaba970702ae200da5b394"
PREFIX = "subject"
SIZE = 50
LABELS = tuple(range(1, 34))
NAMES = tuple([""] + [f"R{v:02}" for v in LABELS])
SUPERVISED = tuple(LABELS[::2])
FILENAME = re.compile(r"subject(\d+)_(ideal|self|mutual)(\d*)\.log")
REASONS = ("width", "time", "jump", "sensor", "range", "zero0", "zero1", "zero2")


def identity(name):
    match = FILENAME.fullmatch(name)
    ensure(match is not None, "unrecognized recording " + name)
    person, kind, extra = match.groups()
    ensure(1 <= int(person) <= 17 and (not extra or kind == "mutual"), "recording identity")
    return int(person), kind, extra


def inventory(data):
    with ZipFile(data) as z:
        items = z.infolist()
        ensure(
            len(items) == len(set(z.namelist()))
            and hashlib.sha256(z.read("dataset manual.pdf")).hexdigest() == MANUAL,
            "mismatched dataset",
        )
        logs = {}
        for entry in items:
            name = entry.filename
            if name == "dataset manual.pdf":
                continue
            person, kind, extra = identity(name)
            logs[name] = dict(
                person=person, kind=kind, condition=extra, crc=entry.CRC, length=entry.file_size
            )
    ensure(
        set(DEVELOPMENT) <= set(logs) and {a["person"] for a in logs.values()} == set(range(1, 18)),
        "missing subjects",
    )
    return dict(sorted(logs.items(), key=lambda entry: identity(entry[0])))


def parse(lines):
    """Do not compact empty rows or shift the label and sensor columns."""
    try:
        a = np.loadtxt(lines, delimiter="\t", comments=None, dtype=np.float64, ndmin=2)
        if a.shape == (len(lines), 120):
            return a, np.ones(len(a), dtype=bool)
    except (ValueError, UnicodeError):
        pass
    a = np.full((len(lines), 120), np.nan)
    good = np.zeros(len(a), dtype=bool)
    for i, row in enumerate(lines):
        fields = row.rstrip(b"\r\n").split(b"\t")
        if len(fields) != 120:
            continue
        good[i] = True
        try:
            a[i] = fields
        except (ValueError, OverflowError):
            for j, v in enumerate(fields):
                try:
                    a[i, j] = float(v)
                except (ValueError, OverflowError):
                    a[i, j] = np.nan
    return a, good


@dataclass(frozen=True, slots=True)
class Page:
    labels: np.ndarray
    problems: dict
    codes: dict

    def export(self):
        return [
            self.labels.tolist(),
            {k: [self.problems[k].tolist(), self.codes[k].tolist()] for k in SITES},
        ]


def invalid(reasons):
    return [k for i, k in enumerate(REASONS) if reasons >> i & 1]


def block(a, width, prior, *, crosscheck=False):
    n = len(a) // SIZE
    cut = n * SIZE
    sec, usec = a[:, 0], a[:, 1]
    time_ok = (
        width
        & np.isfinite(sec)
        & (sec == np.floor(sec))
        & (sec >= 0)
        & (sec < 2**32)
        & np.isfinite(usec)
        & (usec == np.floor(usec))
        & (usec >= 0)
        & (usec < 1e6)
    )
    ts = np.where(time_ok, sec, 0).astype(np.int64) * 1000000 + np.where(time_ok, usec, 0).astype(
        np.int64
    )
    jump = (
        (np.diff(ts, prepend=ts[0] - 20000 if prior is None else prior) != 20000)
        & time_ok
        & np.r_[prior is not None, time_ok[:-1]]
    )
    valid = np.isfinite(a[:, 2:119]).all(axis=1)
    activity = a[:, 119]
    label_ok = (
        width
        & np.isfinite(activity)
        & (activity >= 0)
        & (activity <= 33)
        & (activity == np.floor(activity))
    )
    ids = np.where(label_ok, activity, -1).astype(np.int32)[:cut].reshape(n, SIZE)
    labels = np.where((ids < 0).any(axis=1), 0, np.where(np.ptp(ids, axis=1) == 0, ids[:, 0], -1))
    audit = Counter(
        rows=len(a),
        full=n,
        tail=len(a) - cut,
        missing_label=int((~label_ok).sum()),
        missing_label_blocks=int((ids < 0).any(axis=1).sum()),
    )
    common = np.zeros(n, dtype=np.int32)
    for i, bad in enumerate((~width, ~time_ok & width, jump, ~valid & width)):
        audit[REASONS[i] + "_rows"] = int(bad.sum())
        common += bad[:cut].reshape(n, SIZE).any(axis=1).astype(np.int32) << i
    problems = {}
    codes = {}
    for key, cols in SITES.items():
        selected = a[:, [c + j for c in cols for j in range(3)]].reshape(len(a), 3, 3)
        outside = (np.isfinite(selected) & (np.abs(selected) > 156)).any(axis=(1, 2))
        audit[key + "_outliers"] = int(outside.sum())
        frame = selected[:cut].reshape(n, SIZE, 3, 3)
        mask = common.copy()
        mask += outside[:cut].reshape(n, SIZE).any(axis=1).astype(np.int32) << 4
        for site in range(3):
            mask += (frame[:, :, site, :] == 0).all(axis=(1, 2)).astype(np.int32) << (5 + site)
        ok = mask == 0
        audit[key + "_valid"] = int(ok.sum())
        for i, reason in enumerate(REASONS):
            audit[key + "_" + reason] = int(((mask >> i) & 1).sum())
        code = np.zeros((n, WIDTH), dtype=np.int32)
        if np.any(ok):
            rows = frame[ok]
            x = quantize((rows[:, 0::2] + rows[:, 1::2]) * 0.5)
            code[ok] = describe_many(x)
            if crosscheck:
                for t, c in zip(x, code[ok], strict=True):
                    ensure(tuple(c) == describe(t), "descriptor discrepancy")
        problems[key] = mask
        codes[key] = code
    audit["both_valid"] = int(((problems["manual"] | problems["uci"]) == 0).sum())
    return Page(labels, problems, codes), audit, int(ts[-1]) if time_ok[-1] else None


def from_log(stream, *, crosscheck=False):
    pages = []
    total = Counter()
    prior = None
    sha = hashlib.sha256()
    while lines := list(islice(stream, 50000)):
        for line in lines:
            sha.update(line)
        a, width = parse(lines)
        p, audit, prior = block(a, width, prior, crosscheck=crosscheck)
        pages.append(p)
        total.update(audit)
    ensure(len(pages) > 0 and total["rows"] == total["full"] * SIZE + total["tail"], "wrong seconds")
    page = Page(
        np.concatenate([p.labels for p in pages]),
        {k: np.concatenate([p.problems[k] for p in pages]) for k in SITES},
        {k: np.concatenate([p.codes[k] for p in pages]) for k in SITES},
    )
    return page, dict(summary=total, source=sha.hexdigest())


def decode(raw):
    y, arrays = raw
    ensure(
        set(arrays) == set(SITES) and all(type(k) is int and -1 <= k <= 33 for k in y),
        "invalid ground truth",
    )
    reasons = {}
    codes = {}
    for key, (conditions, features) in arrays.items():
        a = np.asarray(conditions, dtype=np.int32)
        x = np.asarray(features, dtype=np.int32)
        ensure(
            a.shape == (len(y),)
            and x.shape == (len(y), WIDTH)
            and (a >= 0).all()
            and (a < 1 << len(REASONS)).all()
            and not x[a != 0].any(),
            "bad feature archive",
        )
        reasons[key] = a
        codes[key] = x
    return Page(np.asarray(y, dtype=np.int32), reasons, codes)
