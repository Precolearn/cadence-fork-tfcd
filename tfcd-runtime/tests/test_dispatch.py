"""Old and new paths must agree on delivery, rejection and continuation."""

import itertools
import json

import pytest

from tfcd.dispatch import SelectiveEncoder
from tfcd.field_order import AnyOrderEncoder
from tfcd.imu import Encoder
from tfcd.motion_stream import MAX_LINE


def sample(t, number="1", order=(0, 1, 2, 3)):
    cols = [f'"at_ns":{t}', f'"torso":[{number},0,1]', '"arm":[0,0,1]', '"leg":[0,0,1]']
    return ("{" + ",".join(cols[i] for i in order) + "}\n").encode()


def test_expensive_retries_and_return_on_the_first_simple_order():
    new = SelectiveEncoder()
    old = AnyOrderEncoder()
    for j in range(4):
        raw = sample(j, "2.9e0")
        assert new.encode(raw) == old.encode(raw)
    assert new.bypassed == 0 and new.misses == 4
    for j in range(4, 104):
        raw = sample(j, "2.9E0" if j % 2 else "2.9e0")
        assert new.encode(raw) == old.encode(raw)
    assert new.bypassed == 100 and old.fallback == new.fallback == 104
    mark = b'{"segment":true}\n'
    assert new.encode(mark) == old.encode(mark) == b""
    assert new.misses == 4 and new.bypassed == 101 and new.cut
    raw = sample(104, "2.9", (3, 0, 1, 2))
    assert new.encode(raw) == old.encode(raw)
    assert new.misses == 0 and not new.cut and new.recognized == 1


def test_interleaving_unknown_valid_and_bad_lines_does_not_advance_on_rejection():
    new = SelectiveEncoder()
    base = Encoder()
    other = SelectiveEncoder()
    for j in range(5):
        raw = sample(j, "1.0e2")
        assert new.encode(raw) == base.encode(raw)
    assert other.bypassed == other.misses == 0 and other.last == -1
    invalid = [
        b"",
        b"{",
        b"\x00\n",
        sample(5, "NaN"),
        sample(5, "1e999"),
        sample(5, "1E4"),
        sample(5, "5e0").replace(b'"arm"', b'"leg"'),
        sample(5, "1e0").replace(b"[1e0", b"[1e0e0"),
        sample(4, "1e0"),
        sample(5, "1", order=(2, 2, 0, 1)),
        b" " * (MAX_LINE + 1) + sample(5, "5e0"),
        json.dumps({"segment": False}).encode(),
    ]
    for bad in invalid:
        before = (new.last, new.cut, new.bypassed, new.recognized, new.fallback, new.misses)
        with pytest.raises(ValueError):
            new.encode(bad)
        with pytest.raises(ValueError):
            base.encode(bad)
        assert (new.last, new.cut, new.bypassed, new.recognized, new.fallback, new.misses) == before
        assert (new.last, new.cut) == (base.last, base.cut)
    with pytest.raises(ValueError):
        new.encode(bytearray(sample(5, "1E0")))
    assert new.encode(sample(5)) == base.encode(sample(5)) and not new.misses


def test_no_false_misses_on_all_orders_after_exponents():
    enc = SelectiveEncoder()
    baseline = AnyOrderEncoder()
    decoded = Encoder()
    n = 0
    for layout in itertools.permutations(range(4)):
        for raw_number in ["0e0", "0E1", "-1e-2", "2E+0", "-0.5e2", "2.5"]:
            row = sample(n, raw_number, layout)
            assert enc.encode(row) == baseline.encode(row) == decoded.encode(row)
            assert enc.recognized == baseline.recognized and enc.fallback == baseline.fallback
            n += 1
        assert enc.misses == 0
    assert enc.recognized == enc.bypassed == 24
