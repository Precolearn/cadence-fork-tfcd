"""The fast parser must never change legality, elapsed time or one packed byte."""

import itertools
import json
import random
from struct import unpack

import pytest

from tfcd.field_order import AnyOrderEncoder
from tfcd.imu import Encoder

FIELDS = (
    b'"at_ns" : 9007199254740997',
    b'"torso" : [ -5.25, 0.00390625, -0.01171875 ]',
    b'"arm":[0.01171875,156,-156]',
    b'"leg":[1,-0.0,2.125]',
)


def row(keys):
    return b" \t{\n" + b"\r,\t".join(FIELDS[j] for j in keys) + b" }\r\n"


def compare(data, previous=-1, cut=False, state=None):
    base, ext = Encoder(previous), AnyOrderEncoder(previous)
    base.cut = ext.cut = cut
    try:
        answer = base.encode(data)
    except (ValueError, TypeError, OverflowError, RecursionError, KeyError) as e:
        with pytest.raises(type(e)):
            ext.encode(data)
        assert (ext.last, ext.cut, ext.recognized, ext.fallback) == (previous, cut, 0, 0)
        if state is not None:
            assert state == "invalid"
        return None
    out = ext.encode(data)
    assert out == answer
    assert (base.last, base.cut) == (ext.last, ext.cut)
    assert ext.recognized + ext.fallback == 1
    if state:
        assert state == ("direct" if ext.recognized else "fallback")
    return out


def test_four_key_sequences_and_exact_ties():
    total = 0
    for seq in itertools.product(range(4), repeat=4):
        raw = row(seq)
        if len(set(seq)) < 4:
            compare(raw, state="invalid")
        else:
            total += 1
            out = compare(raw, cut=True, state="direct")
            assert unpack("<q9hH", out) == (
                9007199254740997,
                -672,
                0,
                -2,
                2,
                19968,
                -19968,
                128,
                0,
                272,
                1,
            )
            compare(raw, previous=9007199254740997, state="invalid")
            compare(b" " * (2048 - len(raw)) + raw, state="direct")
            compare(b" " * (2049 - len(raw)) + raw, state="invalid")
    assert total == 24


def test_keep_original_on_all_full_parser_paths():
    s = row([3, 2, 0, 1])
    for value in [b"0e0", b"-5.25e+0", b"-5.250000000", b"1.0E-2"]:
        compare(s.replace(b"-5.25", value), state="fallback")
    compare(s.replace(b"at_ns", b"at_\\u006es"), state="fallback")
    compare(b'{"segment":true}\n', state="fallback")
    for bad in [
        s + b"[]",
        s + b"0",
        s.replace(b"2.125]", b"2.125,4]"),
        s.replace(b'leg"', b'leg\\u0000"'),
        s.replace(b'leg"', b'\\u0061rm"'),
        s.replace(b"-156", b"-156.00000001"),
        s.replace(b"0.01171875", b"+1"),
        s.replace(b"[-", b"[").replace(b"2.125", b"-"),
        s.replace(b"1,-", b"1 -"),
        s.replace(b"1,-", b'1],"arm":[0,-'),
        s.replace(b"1,-", b"[],1,-"),
        s.replace(b"-0.0", b'"0"'),
        s.replace(b"-0.0", b"false"),
        s.replace(b"-0.0", b"{ }"),
        s.replace(b"-0.0", b"00"),
        s.replace(b"9007199254740997", b"9223372036854775808"),
        s.replace(b"9007199254740997", b"90.0"),
        s.replace(b"9007199254740997", b"-3"),
        s.replace(b"9007199254740997", b"false"),
        s.replace(b"9007199254740997", b""),
    ]:
        compare(bad, cut=True, state="invalid")


def test_damage_and_truncation_match_whole_line_parser():
    mark = (
        b"",
        b"0",
        b"7",
        b".",
        b" ",
        b"-",
        b"+",
        b'"',
        b":",
        b",",
        b"[]",
        b"{",
        b"}",
        b"e",
        b"\x00",
        b"\xff",
    )
    for p in [(2, 3, 1, 0), (0, 3, 2, 1), (1, 2, 0, 3)]:
        rs = row(p)
        for i in range(len(rs)):
            compare(rs[:i])
            for token in mark:
                compare(rs[:i] + token + rs[i + 1 :], previous=17, cut=True)
    rg = random.Random(810)
    orders = list(itertools.permutations(range(4)))
    for _ in range(1800):
        data = row(rg.choice(orders))
        j = rg.randrange(len(data))
        compare(data[:j] + rg.randbytes(rg.randrange(10)) + data[j + rg.randrange(9) :])


def test_fallback_and_segment_do_not_poison_later_fields():
    a, b = Encoder(), AnyOrderEncoder()
    indices = list(itertools.permutations(range(4)))
    for i, k in enumerate(indices * 4):
        if i % 7 == 1:
            assert a.encode(b'{"segment":true}\n') == b.encode(b'{"segment":true}\n')
        z = row(k).replace(b"9007199254740997", str(i).encode())
        if i % 4 == 2:
            z = z.replace(b"2.125", b"2125.0e-3")
        if i % 3 == 1:
            with pytest.raises(ValueError):
                b.encode(z.replace(b"2.125", b"NaN") + b"x")
        assert a.encode(z) == b.encode(z)
        assert b.last == i and not b.cut
        with pytest.raises(ValueError):
            b.encode(z)
    assert b.recognized == 72 and b.fallback == 24 + 14
    for value in [None, 1, {}, bytearray(b"{}")]:
        with pytest.raises(ValueError):
            b.encode(value)
    assert json.loads(row(indices[-1]))["at_ns"] == 9007199254740997
