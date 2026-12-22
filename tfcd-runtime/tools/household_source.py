"""Two independent decoders for a minute of the public UCI 235 sub-metering data."""

import csv
import hashlib
import io
import math
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from zipfile import ZipFile

from tfcd.artifacts import digest
from tfcd.intervals import GAP, INVALID, Event
from tfcd.trace import ensure

SOURCE = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
MEMBER = "household_power_consumption.txt"
FIELDS = ("Sub_metering_1", "Sub_metering_2", "Sub_metering_3")


def timestamp(a, b):
    d, m, y = map(int, a.split(b"/"))
    h, v, s = map(int, b.split(b":"))
    ensure(0 <= h < 24 and 0 <= v < 60 and s == 0, "invalid time")
    return date(y, m, d).toordinal() * 1440 + h * 60 + v, y


def encode(fields):
    if len(fields) != 9:
        return INVALID
    try:
        x, y, z = map(float, fields[-3:])
    except (ValueError, OverflowError):
        return INVALID
    if not all(math.isfinite(v) and v >= 0 for v in (x, y, z)):
        return INVALID
    return int(x > 0) + 2 * int(y > 0) + 4 * int(z > 0)


def parse(src):
    fields = src.readline().decode("ascii").rstrip("\r\n").split(";")
    ensure(
        len(fields) == 9 and tuple(fields[-3:]) == FIELDS and fields[:2] == ["Date", "Time"],
        "meter columns",
    )
    codes = bytearray()
    years = bytearray()
    coverage = {}
    counts = Counter()
    first = previous = None
    missing = jumps = 0
    for row in src:
        cells = row.rstrip(b"\r\n").split(b";")
        at, year = timestamp(*cells[:2])
        value = encode(cells)
        if first is None:
            first = at
        if value == INVALID:
            missing += 1
        counts[str(value)] += 1
        if previous is not None and at != previous + 1:
            value |= GAP
            jumps += 1
        codes.append(value)
        years.append(year - 2000)
        previous = at
        span = coverage.setdefault(str(year), [len(codes), len(codes)])
        span[1] = len(codes)
    ensure(codes, "empty data")
    return (
        bytes(codes),
        bytes(years),
        dict(
            rows=len(codes),
            start=first,
            end=previous,
            distribution=counts,
            missing=missing,
            jumps=jumps,
            years=coverage,
            mask=hashlib.sha256(codes).hexdigest(),
            calendar=hashlib.sha256(years).hexdigest(),
        ),
    )


def other_value(row):
    if len(row) != 9:
        return 8
    try:
        values = [Decimal(row[j]) for j in (6, 7, 8)]
    except InvalidOperation:
        return 8
    if any(not x.is_finite() or x < 0 for x in values):
        return 8
    return sum(weight for x, weight in zip(values, (1, 2, 4), strict=True) if x > 0)


def independent(src, codes, years):
    reader = csv.reader(io.TextIOWrapper(src, encoding="ascii", newline=""), delimiter=";")
    header = next(reader)
    ensure(tuple(header[6:]) == FIELDS, "meter names")
    prior = last = old = None
    gap = timedelta(minutes=1)
    runs = 0
    n = 0
    for n, items in enumerate(reader, 1):
        now = datetime.strptime(" ".join(items[:2]), "%d/%m/%Y %H:%M:%S")
        changed = prior is not None and now - prior != gap
        prior = now
        y = other_value(items)
        ensure(
            codes[n - 1] == y + 16 * changed and years[n - 1] == now.year - 2000,
            "alternate parser mismatch",
        )
        if changed or y == 8:
            last = None
            runs = 0
        if y == 8:
            continue
        runs = runs + 1 if runs and old == y else 1
        old = y
        if runs == 2 and last != y:
            yield Event(n, y, last is None)
            last = y
    ensure(n == len(codes) == len(years), "missing samples")


def source(path, *, verify):
    ensure(digest(path) == SOURCE, "wrong UCI 235 archive")
    with ZipFile(path) as z:
        ensure(z.namelist() == [MEMBER], "unexpected archive")
        with z.open(MEMBER) as stream:
            codes, years, stats = parse(stream)
        ensure(len(codes) == 2075259, "wrong minute count")
        replay = None
        if verify:
            with z.open(MEMBER) as second:
                replay = list(independent(second, codes, years))
    return codes, years, stats, replay
