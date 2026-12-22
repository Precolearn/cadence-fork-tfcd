"""Secondary recognition may accelerate a line only if the strict transport agrees."""

import json
import random

import pytest

from tfcd.decimal_input import DecimalEncoder
from tfcd.imu import RECORD, Encoder

LINE = b'{"at_ns":5,"torso":[0,1,-1.5],"arm":[1,2,3],"leg":[-7,8,9]}\n'


def compare(data, previous=-1, cut=False):
    a, b = Encoder(previous), DecimalEncoder(previous)
    a.cut = b.cut = cut
    try:
        original = a.encode(data)
    except (ValueError, OverflowError, RecursionError, TypeError, KeyError) as exc:
        with pytest.raises(type(exc)):
            b.encode(data)
        assert (b.last, b.cut) == (previous, cut)
        return None
    out = b.encode(data)
    assert out == original and (a.last, a.cut) == (b.last, b.cut)
    assert b.fallback + b.recognized == 1
    return b.recognized


def test_all_axis_midpoints_both_signs_and_closest_neighbors():
    py, fast = Encoder(), DecimalEncoder()
    values = []
    n = 0
    count = 0

    def send():
        nonlocal count, n
        padded = values + ["0"] * (9 - len(values))
        data = (
            '{"at_ns":'
            + str(n)
            + ',"torso":['
            + ",".join(padded[:3])
            + '],"arm":['
            + ",".join(padded[3:6])
            + '],"leg":['
            + ",".join(padded[6:])
            + "]}\r\n"
        ).encode()
        assert fast.encode(data) == py.encode(data)
        n += 1
        count += len(values)
        values.clear()

    for k in range(19968):
        for step in (-1, 0, 1):
            a, b = divmod((2 * k + 1) * 390625 + step, 10**8)
            for sign in ("", "-"):
                values.append(f"{sign}{a}.{b:08d}")
                if len(values) == 9:
                    send()
    if values:
        send()
    assert count == 119808 and fast.fallback == 0 and fast.recognized == n


def test_fallback_preserves_strict_general_json_timestamp_and_cut():
    base = Encoder()
    fast = DecimalEncoder()
    off = 2**63 - 4
    ordered = dict(at_ns=off, torso=[156, -156, -0.0], arm=[1, 2, 3], leg=[0.1, 0, 0])
    odd = dict(leg=[1.0e-12, 1e-24, -0.00390625], torso=[0, 0, 0], arm=[2, 3, 4], at_ns=off + 1)
    for v in (dict(segment=True), ordered, dict(segment=True), odd):
        line = json.dumps(v).encode()
        assert base.encode(line) == fast.encode(line)
    assert fast.last == off + 1 and not fast.cut and (fast.recognized, fast.fallback) == (1, 3)
    with pytest.raises(ValueError):
        fast.encode(json.dumps(ordered).encode())
    data = LINE.replace(b":5,", b":9223372036854775807,")
    result = fast.encode(data)
    assert result == base.encode(data) and RECORD.unpack(result)[0] == 2**63 - 1
    assert compare(LINE.replace(b":5,", b":9223372036854775808,")) is None
    assert compare(LINE.replace(b":5,", b":-0,")) == 0
    assert compare(LINE.replace(b"arm", b"\\u0061rm")) == 0


def test_mutations_and_malformed_suffix_cannot_bypass_validation():
    rng = random.Random(2200)
    assert compare(LINE, 4, True) == 1
    for data in [
        LINE.rstrip() + b"\x00",
        LINE.replace(b"-1.5", b"- 1"),
        LINE.replace(b"-1.5", b"1e100"),
        LINE.replace(b":5", b":05"),
        LINE.replace(b'":5', b'":4,"at_ns":5'),
        LINE.replace(b"1.5", b"156.00000001"),
        LINE.replace(b"1.5", b"0" * 1900),
        LINE.replace(b"-1.5", b"true"),
        LINE.replace(b",3]", b",3,4]"),
        LINE + LINE,
        LINE + b" " * 2048,
    ]:
        assert compare(data) is None
    for pos in range(len(LINE)):
        for mark in (b"", b"+", b" ", b".", b"\x00", b"0", b"9", b"\xba", b'"', b"\r", b"\t"):
            compare(LINE[:pos] + mark + LINE[pos + 1 :])
    for _ in range(400):
        k = rng.randrange(len(LINE))
        compare(LINE[:k] + rng.randbytes(rng.randrange(12)) + LINE[k:])
    for num in (b"1e2", b"0.000000001", b"1.000000000", b"1.58E+01", b"-0.000000000"):
        assert compare(LINE.replace(b"-1.5", num)) == 0


def test_no_cross_sender_or_output_aliasing():
    a = DecimalEncoder()
    first = a.encode(LINE)
    b = DecimalEncoder()
    assert b.encode(LINE.replace(b"-1.5", b"-156")) != first
    assert a.encode(LINE.replace(b":5,", b":6,")) != first
    assert first == Encoder().encode(LINE)
    with pytest.raises(ValueError):
        a.encode(bytearray(LINE))
    assert compare(b" " * (2048 - len(LINE)) + LINE) == 1
