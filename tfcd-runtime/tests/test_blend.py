"""Forecast before seeing the answer. Treat discontinuities as missing transitions."""

from pathlib import Path
from random import Random

import pytest

from tfcd.blend import BASE, MODES, PRIOR, TOTAL, WEIGHT, WINDOW, Blend, apportioned
from tfcd.blend_code import HEADER, decode, encode, table


@pytest.fixture()
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import blend_eval

    return blend_eval


def test_evict_transitions_from_every_offset_at_cuts(check):
    rng = Random(7420)
    log = []
    memory = Blend()
    for i in range(375):
        y = rng.randrange(8)
        fresh = i in (0, 1, 3, 6, 10, 15, 159, 161, 179, 203, 285, 319) or y == log[-1][0]
        prior = memory.predict() if log else None
        weights = memory.weights
        old = memory.push(y, start=fresh)
        if fresh:
            assert old is None and memory.weights == weights
        else:
            assert prior is old and old.mass[log[-1][0]] == 0
            assert sum(old.mass) == TOTAL and min(old.mass[t] for t in range(8) if t != log[-1][0]) > 0
            assert max(old.mass) == old.mass[old.likely]
            if 156 <= i <= 177 or i % 23 == 1:
                check.reference(log, old, memory, y)
        log.append((y, fresh))
        assert len(memory.events) == min(len(log), WINDOW)
        assert sum(memory.weights) == WEIGHT and min(memory.weights) >= WEIGHT // 1024
        if i >= WINDOW - 2:
            recovered = Blend.read(memory.pack())
            assert recovered.predict() == memory.predict()
            assert vars(memory.rows) == vars(recovered.rows)
    assert check.direct(log) == memory.predict().votes


def test_shared_prior_and_a_break_with_identical_value(check):
    model = Blend()
    with pytest.raises(ValueError):
        model.predict()
    assert model.push(6) is None
    assert model.weights == PRIOR
    assert model.predict().likely == 0
    assert len(model.predict().votes) == len(MODES)
    assert all(sum(row) == BASE and row[6] == 0 for row in model.predict().votes)
    assert apportioned((0, 1, 1, 1), 8, unit=1) == (0, 3, 3, 2)
    assert model.push(6, start=True) is None
    assert model.predict().history == (6,) and sum(model.rows.popular) == 0
    assert model.predict().votes == check.direct([(6, True)] * 2)
    assert model.push(0) is not None
    assert model.rows.popular == [1] + [0] * 7
    assert model.rows.back == [0, 0]


def test_reject_duplicate_and_bad_numbers_without_learning():
    model = Blend()
    model.push(4)
    state = model.pack()
    for y, start in ((True, False), (-1, False), (8, True), (4, False), (1, 0), (0.0, True)):
        with pytest.raises(ValueError):
            model.push(y, start=start)
        assert state == model.pack()
    for k, v in (
        ("schema", "tfcd.blend.v4"),
        ("events", [4]),
        ("events", [12, 4]),
        ("events", [9, True]),
        ("events", [12, 16]),
        ("events", [9] * (WINDOW + 1)),
        ("weights", [WEIGHT]),
        ("weights", [PRIOR[0] - 1, PRIOR[1] + 1, *PRIOR[2:]]),
        ("weights", [0, 2 * PRIOR[0], *PRIOR[2:]]),
    ):
        with pytest.raises(ValueError):
            Blend.read({**state, k: v})
    assert model.pack() == state


@pytest.mark.parametrize("fixed", [True, False])
def test_codec_exact_reconstruction_and_canonical_packet(fixed):
    events = [(i % 8, i % 23 == 0) for i in range(375)]
    blob = encode(iter(events), fixed=fixed)
    assert decode(blob, fixed=fixed) == tuple(events)
    assert encode(decode(blob, fixed=fixed), fixed=fixed) == blob
    assert decode(encode([], fixed=fixed), fixed=fixed) == ()
    if not fixed:
        assert len(blob) < len(encode(events, fixed=True))
    packet = encode([(2, True)], fixed=fixed)
    assert packet == HEADER.pack(1, 3) + b"\x80\x40"
    for bad in (
        blob[:-1],
        blob + b"\x00",
        b"",
        HEADER.pack(1, 0),
        packet[:-1] + b"\x41",
        packet[:8] + b"\x00\x40",
        packet[:8] + b"\x81\x40",
        HEADER.pack(0xFFFFFFFF, 0xFFFFFFFF),
        HEADER.pack(1, 4) + b"\x80\x40",
        HEADER.pack(1, 2) + b"\x80\x40",
    ):
        with pytest.raises(ValueError):
            decode(bad, fixed=fixed)
    with pytest.raises(ValueError):
        encode([(1, False)], fixed=fixed)
    with pytest.raises(ValueError):
        encode([(3, True), (3, False)], fixed=fixed)


def test_incomplete_code_does_not_name_the_current_mask():
    for x in range(8):
        mass = tuple(0 if x == i else 2**i for i in range(8))
        codes = table(mass)
        assert codes[x] == ""
        active = [c for c in codes if c]
        assert len(set(active)) == 7 and sum(2 ** -len(c) for c in active) == 1
        assert all(not u.startswith(v) for u in active for v in active if u != v)
    with pytest.raises(ValueError):
        table((1,) * 8)
    with pytest.raises(ValueError):
        decode(HEADER.pack(2, 6) + b"\x80\x00", fixed=True)
