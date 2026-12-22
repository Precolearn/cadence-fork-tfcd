import hashlib
import itertools

import numpy as np
import pytest

from tfcd.journal import initialize, journal
from tfcd.pulse import Confirmation, Lesson, Memory, Receiver, Search, excerpt
from tfcd.watch import recent


def segment(ticks, offset=0, constant=7.5):
    for j in range(ticks):
        yield dict(
            at_ns=(offset + j) * 40_000_000,
            torso=[constant, 0.0, 0.0],
            arm=[0.0, constant, 0.0],
            leg=[0.0, 0.0, constant],
        )


def test_no_stale_lesson_and_no_contaminated_short_window_on_gap(tmp_path):
    store = tmp_path / "short"
    initialize(store)
    with journal(store) as owner:
        coach = Lesson(owner)
        for z in segment(1250):
            event = coach.accept(z)
        question = event["question"]
        assert coach.accept(next(segment(1, 1251)))["event"] == "gap"
        with pytest.raises(ValueError):
            coach.accept(dict(answer=question["token"], word="右"))
        for z in segment(1249, 1252):
            event = coach.accept(z)
        message = dict(answer=event["question"]["token"], word="右")
        coach.accept(message)
        with pytest.raises(ValueError):
            coach.accept(message)
        assert coach.memory.lengths() == [5]
        recorded = owner.current
    with journal(store) as owner:
        patient = Receiver(owner)
        assert owner.current == recorded and patient.search.size == 5
        for row in segment(50):
            result = patient.accept(row)
        assert result["agreement"] == "右" and result["stable"] is None
        assert patient.accept(next(segment(1, 51)))["event"] == "gap"
        for row in segment(74, 52):
            result = patient.accept(row)
        assert result["clip"] == 5 and result["stable"] == "右" and not result["physical_authority"]
        assert result["examined"] == 1 and result["early"]
        with pytest.raises(ValueError):
            patient.accept(row)
        assert owner.current == recorded


def test_prefix_quantization_limits_and_ties():
    rng = np.random.default_rng(7741)
    for _ in range(70):
        x = rng.normal(size=(25, 3, 3)) * 8
        q = excerpt(x)
        # Independent implementation casts to float32 before rounding.
        assert np.max(abs(q - np.floor(recent(x).reshape(-1) * 128 + 0.5))) <= 1
    for y in (
        np.full((25, 3, 3), np.inf),
        np.full((25, 3, 3), np.nan),
        np.ones((24, 3, 3)),
        np.full((25, 3, 3), 156.001),
    ):
        with pytest.raises(ValueError):
            excerpt(y)
    book = Memory()
    x = np.ones((125, 3, 3))
    for name in ("hello", "same"):
        book.teach(name, x)
    search = Search(book)
    for hint in (-1, 0, 1):
        assert search.find(excerpt(x[:25]), hint) == (-1, 0, 10, False)
    for bad in (-2, False, 2, 2**34):
        with pytest.raises(ValueError):
            search.find(excerpt(x[:25]), bad)
    with pytest.raises(ValueError):
        search.find(np.full(36, 1281, dtype=np.int16))


def test_all_slots_and_authentic_but_invalid_bytes():
    book = Memory()
    for i in range(24):
        for n in range(9):
            book.teach(f"v{i}", np.full((125, 3, 3), 0.1 * n + i * 0.3))
    raw = book.pack()
    assert len(raw) < 262052
    assert Memory.restore(raw).pack() == raw
    assert Search(book).size == 960
    with pytest.raises(ValueError):
        book.teach("tooMany", np.ones((125, 3, 3)))
    with pytest.raises(ValueError):
        Memory.restore(raw[:-1])
    payload = raw[32:-2] + b"\x00\x40"
    with pytest.raises(ValueError):
        Memory.restore(hashlib.sha256(payload).digest() + payload)


@pytest.mark.parametrize("swift", [True, False])
def test_unambiguous_votes_and_rearming_exhaustively(swift):
    choices = [(-1, 0), (0, 1), (0, 2), (1, 1), (1, 2)]
    for stream in itertools.product(choices, repeat=6):
        gate = Confirmation(swift)
        latched = -1
        expected = []
        observed = []
        for j, (word, quality) in enumerate(stream):
            observed.append(gate.accept(word, quality)[1])
            width = 2 if swift else 3
            window = stream[max(0, j + 1 - width) : j + 1]
            same = len(window) == width and all(w == word for w, _ in window)
            secure = swift or all(a[1] == 2 or b[1] == 2 for a, b in itertools.pairwise(window))
            if word >= 0 and latched != word and same and secure:
                latched = word
                expected.append(word)
            else:
                expected.append(-1)
        assert observed == expected
