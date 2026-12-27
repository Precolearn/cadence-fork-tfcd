"""Independent replay must survive removing everything except paid action feedback."""

import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_paid_windows as paid


def tickets(bits=(0,) * 10):
    return [[j, [0.125, -1, 2, 3], a, a] for j, a in enumerate(bits)]


def reconstruct(rows):
    detector = paid.Stream()
    return paid.summarize(detector.settle(r) for r in rows)


def test_exhaustive_issuance_invariance_and_wrong_success():
    baseline = reconstruct(tickets())
    assert baseline["triggers"] == [] and baseline["ties"] == 0
    for actions in product((0, 1), repeat=10):
        assert reconstruct(tickets(actions)) == baseline
    data = tickets((1,) + (0,) * 9)
    data[0][3] = 0
    changed = reconstruct(data)
    assert changed["triggers"] == [13]
    assert changed["ties"] > 0
    assert changed["peak_hidden"] == 4
    assert changed["sum_hidden"] == 4 * (680 - 14)


def test_ties_and_unresolved_intervals_are_distinct():
    assert paid.side([(0, 0, 0, 0), (0, -1, 1, 0)]) == 0
    point = (0, 0, 0, 0)
    left = paid.entry(point, (1, (1, 0, 0, 0), 0))
    right = paid.entry(point, (2, (-1, 0, 0, 0), 1))
    assert paid.side([left, right]) == 0
    farther = paid.entry(point, (3, (0, 2, 2, 0), 0))
    assert paid.side([right, farther]) > 0
    with pytest.raises(ValueError, match="uncertified"):
        paid.side([(1, 0, 1, 1), (2, 1, 0, 1)])
    assert paid.coordinate(-0.125) == -(1 << 157)
    with pytest.raises(ValueError, match="scale"):
        paid.coordinate(2.0**-161)


def test_no_proposal_no_trigger_no_labels_in_messages():
    case = SimpleNamespace(x=np.ones((728, 4)), requested=np.arange(680) < 248)
    raw = bytearray(728 * 11)
    expected = []
    for j in range(248):
        raw[(j + 4) * 11 + 8] = 1
        expected.append([j, [1.0] * 4, 0, 0])
    original = list(paid.packets(raw, case))
    assert original == expected
    for col in (1, 2, 3, 4, 5, 6, 7, 9, 10):
        raw[col::11] = b"\xff" * 728
    assert list(paid.packets(raw, case)) == original
    raw[0] = 1
    assert list(paid.packets(raw, case)) != original
    raw[8] = 1
    with pytest.raises(ValueError, match="early"):
        list(paid.packets(raw, case))
    raw[8] = 0
    raw[680 * 11 + 8] = 1
    with pytest.raises(ValueError, match="frozen"):
        list(paid.packets(raw, case))


def test_worker_in_fresh_interpreter_and_bad_input():
    sample = tickets()
    other = tickets()
    other[0][3] = 1
    streams = [("clean", sample), ("fault", other), ("again", sample)]
    result = paid.isolated(streams)
    assert result["clean"] == result["again"] == reconstruct(sample)
    assert result["fault"] == reconstruct(other)
    assert result["clean"]["events"] != result["fault"]["events"]
    with pytest.raises(ValueError, match="order"):
        reconstruct([sample[0], sample[0]])
    sample[0][3] = 2
    with pytest.raises(ValueError, match="binary"):
        reconstruct(sample)


def test_next_ticket_cannot_be_requested_before_full_event(monkeypatch):
    receipts = tickets()
    count = 0
    real = paid.exchange

    def check_reply(child, item):
        nonlocal count
        result = real(child, item)
        if item is not None:
            assert result[0][:3] == [count + 4, count, 0]
            assert len(result[0][3]) == count + 1
            count += 1
        return result

    def sequential():
        for j, packet in enumerate(receipts):
            assert count == j
            yield packet

    monkeypatch.setattr(paid, "exchange", check_reply)
    assert paid.isolated([("once", sequential())])["once"] == reconstruct(receipts)
    assert count == 10


def test_cancelling_vote_swap_escapes_loss_totals_but_fails_replay(monkeypatch):
    sample = tickets()
    sample[0][3] = 1
    real = paid.exchange

    def swapped(child, item):
        reply = real(child, item)
        if item is not None and item[0] == 9:
            assert reply[0][4] == [[10, 2], [5, 0]]
            # Both sources have label zero and belong only to the longer window.
            assert reply[3][1:3] == [1, 0]
            reply[3][1:3] = [0, 1]
        return reply

    monkeypatch.setattr(paid, "exchange", swapped)
    with pytest.raises(ValueError, match="inner votes at 13"):
        paid.isolated([("swap", sample)])
