"""Credibility comes from subsequent observations, including under interrupted recording."""

from io import BytesIO
from itertools import permutations, product
from pathlib import Path
from random import Random

import pytest

from tfcd.analogy import CONTEXTS, MASS, TOTAL, WEIGHT, Analogy, Bank, adjust, suffixes
from tfcd.intervals import Debounce, changes, together


@pytest.fixture()
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import analogy_eval

    return analogy_eval


def test_sensor_discontinuities_and_independent_meter_parser(evaluation):
    head = "Date;Time;A;B;C;D;Sub_metering_1;Sub_metering_2;Sub_metering_3"
    values = [
        ("17:55", "1;0;0"),
        ("17:56", "1;0;0"),
        ("17:57", "0;0;1"),
        ("17:58", "1;0;0"),
        ("18:02", "1;0;0"),
        ("18:03", "1;0;0"),
        ("18:04", "?;0;1"),
        ("18:05", "3;4;7"),
        ("18:06", "1;2;4"),
        ("18:07", "0;0;1"),
        ("18:08", "0;0;1"),
        ("18:09", "NaN;2;3"),
        ("18:10", "1;-2;1"),
        ("18:11", "0;0;"),
        ("18:12", "0;0"),
    ]
    rows = [head, *[f"09/10/2007;{at}:00;0;0;0;0;{row}" for at, row in values]]
    data = ("\n".join(rows) + "\n").encode()
    raw = evaluation.raw
    codes, years, stats = raw.parse(BytesIO(data))
    assert codes == bytes([1, 1, 4, 1, 17, 1, 8, 7, 7, 4, 4, 8, 8, 8, 8])
    assert (stats["jumps"], stats["missing"]) == (1, 5)
    observed = list(changes(codes))
    assert observed == [(2, 1, True), (6, 1, True), (9, 7, True), (11, 4, False)]
    assert observed == list(raw.independent(BytesIO(data), codes, years))
    assert list(changes(together([b"\1", b"\1", b"\1\1"]))) == [(4, 1, True)]
    with pytest.raises(ValueError):
        list(changes([10]))
    with pytest.raises(ValueError):
        Debounce.read([2, None])


def test_permutations_have_identical_counts_and_source_ownership():
    tape = (6, 1, 2, 1, 6, 1, 0)
    bank = Bank()
    bank.add(tape[:-1], tape[-1])
    assert len(bank.rows) == 5
    expected = bank.pack()
    assert expected["ABCBAB"] == [0, 0, 0, 1, 0, 0, 0]
    for renamed in permutations(range(4)):
        alt = dict(zip((6, 1, 2, 0), renamed, strict=True))
        trial = Bank()
        trial.add(tuple(alt[k] for k in tape[:-1]), alt[tape[-1]])
        assert trial.pack() == expected
    agent = Analogy(bank)
    bank.add(tape[:-1], tape[-1])
    assert agent.source.pack() == expected
    assert len(CONTEXTS) == 75
    for _ in range(200):
        bank.add(tape[:-1], tape[-1])
    assert all(0 < sum(row) <= 127 for row in bank.rows.values())
    assert list(suffixes(tape))[-1].binding == (1, 2, 6, 0)


def test_no_effect_across_breaks_and_recover_before_full_window():
    model = Analogy()
    for _ in range(10):
        assert model.push(5, start=True) is None
        assert not model.local.rows and model.gate == WEIGHT // 2
        assert len(model.predict().tail) == 1
    before = model.pack()
    for y, start in ((5, False), (8, True), (False, True), (-1, True), (3, 1)):
        with pytest.raises(ValueError):
            model.push(y, start=start)
        assert before == model.pack()
    invalid = [
        {**before, "gate": 1},
        {**before, "local": {"ABC": [1, 0, 0, 0, 0, 0, 0]}},
        {**before, "source": {"ABC": [0, 0, False, 0, 0, 0, 0]}},
        {**before, "source": {"ABA": [20, 0, 0, 0, 0, 0, 0]}},
        {**before, "source": {"AA": [0, 1, 0, 0, 0, 0, 0]}},
    ]
    for row in invalid:
        with pytest.raises(ValueError):
            Analogy.read(row)


def test_weight_bound_and_lossless_restart_after_many_outcomes(evaluation):
    source = [(i, y, i == 0) for i, y in enumerate([7, 6, 2, 6] * 62)]
    b = evaluation.ref.direct(source)
    brain = Analogy(b)
    oracle = evaluation.ref.Other(source, source)
    rng = Random(136)
    for i in range(350):
        y = rng.randrange(8)
        start = not brain.tail or not i % 89 or y == brain.tail[-1]
        if not start:
            item, answers = evaluation.explain(brain, b, brain.gate)
            assert sum(item.mass) == MASS and sum(item.local) == sum(item.loan) == TOTAL
            oracle.check(brain, answers, brain.gate, brain.gate, 0)
        old = brain.push(y, start=start)
        oracle.push(y, start)
        if old is not None:
            assert item is old
        if i in (0, 1, 158, 159, 160, 161, 210, 343, 349):
            assert Analogy.read(brain.pack()).predict() == brain.predict()
    for g, c, t in product(
        [1, 2, 3, WEIGHT // 2, WEIGHT - 2, WEIGHT - 1], [1, 3, TOTAL - 6], [1, 11, TOTAL - 6]
    ):
        evaluation.ref.check_gate(g, c, t, g * t + (WEIGHT - g) * c, adjust(g, c, t))
    with pytest.raises(ValueError):
        adjust(WEIGHT, 1, 1)


def test_measurement_precedes_update_and_detects_modified_transcript(evaluation):
    source, shuffled = evaluation.teachers()
    data = bytes([1, 1, 0, 0, 3, 3, 0, 0, 8, 7, 7, 3, 3] * 9)
    years = bytes([8]) * len(data)
    stream = BytesIO()
    result = evaluation.measure(data, years, source, shuffled, save=stream, verify=True)
    stream.seek(0)
    assert evaluation.measure(data, years, source, shuffled, read=stream) == result
    changed = stream.getvalue().replace(b"\n", b" \n", 1)
    with pytest.raises(ValueError):
        evaluation.measure(data, years, source, shuffled, read=BytesIO(changed))
