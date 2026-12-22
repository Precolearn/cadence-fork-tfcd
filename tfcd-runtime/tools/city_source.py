"""Direction of three public distribution zone meters, aligned to ten-minute intervals."""

import csv
import io
import math
import re
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from zipfile import ZipFile

from tfcd.artifacts import digest
from tfcd.intervals import INVALID, Event
from tfcd.trace import ensure

SHA = "3c4bf684161180937043a9fb65701a83d44b740b0d42f0492b6e7aec57ddbbfe"
NAME = "Tetuan City power consumption.csv"


def minute(t):
    pieces = t.replace("T", " ").split()
    d = pieces[0]
    if "/" in d:
        m, day, y = map(int, d.split("/"))
    else:
        y, m, day = map(int, d.split("-"))
    nums = list(map(int, pieces[1].split(":")))
    ensure(
        len(nums) in (2, 3) and 0 <= nums[0] < 24 and 0 <= nums[1] < 60 and not any(nums[2:]),
        "invalid city time",
    )
    return date(y, m, day).toordinal() * 1440 + nums[0] * 60 + nums[1]


def values(row):
    if len(row) != 9:
        return None
    try:
        items = tuple(float(v) for v in row[-3:])
    except (OverflowError, ValueError):
        return None
    return items if all(math.isfinite(v) and v >= 0 for v in items) else None


def read_rows(src):
    reader = csv.reader(io.TextIOWrapper(src, encoding="utf-8-sig", newline=""))
    header = [re.sub("[^a-z0-9]", "", x.lower()) for x in next(reader)]
    ensure(
        len(header) == 9
        and header[0] == "datetime"
        and header[-3:] == [f"zone{i}powerconsumption" for i in (1, 2, 3)],
        "unexpected city columns",
    )
    prev = None
    prev_at = None
    start = None
    gaps = invalid = 0
    tape = bytearray()
    for row in reader:
        ensure(row, "missing dated city row")
        at = minute(row[0])
        if start is None:
            start = at
        if prev_at is not None and at != prev_at + 10:
            gaps += 1
            prev = None
        sample = values(row)
        invalid += int(sample is None)
        if prev is None or sample is None:
            tape.append(INVALID)
        else:
            tape.append(sum(1 << i for i, (x, y) in enumerate(zip(prev, sample, strict=True)) if x < y))
        prev, prev_at = sample, at
    ensure(tape, "empty city")
    return bytes(tape), dict(
        start=start,
        end=prev_at,
        rows=len(tape),
        gaps=gaps,
        invalid=invalid,
        distribution=Counter(map(str, tape)),
    )


def parse_stamp(t):
    for pattern in ("%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(t.replace("T", " "), pattern)
        except ValueError:
            continue
    raise ValueError("invalid date")


def independent(src, tape):
    next(src)
    before = stamp = latest = previous = None
    count = 0
    for count, line in enumerate(src, 1):
        fields = line.decode("utf-8").rstrip("\r\n").split(",")
        date_time = parse_stamp(fields[0])
        if stamp is None or date_time - stamp != timedelta(minutes=10):
            before = None
        stamp = date_time
        values = None
        if len(fields) == 9:
            try:
                row = [Decimal(fields[j]) for j in (6, 7, 8)]
                if all(v.is_finite() and v >= 0 for v in row):
                    values = row
            except InvalidOperation:
                pass
        if before is None or values is None:
            current = 8
            previous = latest = None
        else:
            current = (values[0] > before[0]) + 2 * (values[1] > before[1]) + 4 * (values[2] > before[2])
            if current == previous and latest != current:
                yield Event(count, current, latest is None)
                latest = current
            previous = current
        before = values
        ensure(current == tape[count - 1], "different meter direction")
    ensure(count == len(tape), "incomplete directions")


def load(path):
    ensure(digest(path) == SHA, "wrong source")
    with ZipFile(path) as z:
        ensure(z.namelist() == [NAME], "unknown files")
        with z.open(NAME) as f:
            tape, stats = read_rows(f)
        with z.open(NAME) as f:
            outcome = list(independent(f, tape))
    return tape, stats, outcome
