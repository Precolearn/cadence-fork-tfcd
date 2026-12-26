"""Check isolated write changes without crediting the initiating answer."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from io import BytesIO

from check_entry_swap import count, route
from entry_swap_scores import EDGES, PAIRS, chain, effect, hits, indices, read_actions, summary


def packed(mask):
    return np.packbits(mask, bitorder="little").tobytes()


def integer(mask):
    return int.from_bytes(packed(mask), "little")


@pytest.mark.parametrize(
    "j", [0, 1, 26, 58, 59, 60, 158, 159, 160, 298, 299, 300, 418, 419, 420, 558, 559, 560, 677, 678]
)
def test_change_has_no_effect_until_the_next_answer(j):
    y = np.arange(680) % 2
    a = np.zeros(680, dtype=np.uint8)
    b = a.copy()
    b[j + 1 :] = 1
    stamp = np.zeros(679, dtype=np.uint16)
    stamp[j] = 17
    raw = bytearray()
    for i in indices(stamp != 0):
        raw.extend((i + 1).to_bytes(2, "little") + packed(b if i >= j else a))
    result = chain(BytesIO(raw), 0, 1, [b, a], [stamp], y)
    seen = []
    other = route(
        BytesIO(raw),
        stamp.tolist(),
        [integer(b), integer(a)],
        0,
        1,
        integer(y),
        lambda *args: seen.append(args),
    )
    assert result == other
    assert len(seen) == 4
    assert result["changes"][0][:5] == [j, 1, 1, j + 1, 679 - j]
    assert sum(result["segments"]) == int((b[60:] == y[60:]).sum()) - int((a[60:] == y[60:]).sum())
    assert hits(b) == count(integer(b))


@pytest.mark.parametrize("length", range(4))
def test_first_middle_last_can_coincide(length):
    flags = np.array([False] * length + [True] * 4)
    assert indices(flags) == list(range(length + 4))


def test_attention_to_unscored_changes():
    a = np.zeros(680, int)
    b = a.copy()
    b[57] = 1
    e = effect(26, 1, False, a, b, b)
    assert e[3:5] == [57, 1] and e[-1] == 0
    assert hits(np.ones(680)) == [100, 140, 120, 140, 120]
    assert list(EDGES) == [60, 160, 300, 420, 560, 680]


def test_changed_answer_must_follow_its_receipt():
    a = np.zeros(680, int)
    b = a.copy()
    b[60] = 1
    with pytest.raises(RuntimeError, match="prefix already"):
        effect(60, 1, True, a, b, b)


def test_short_actions_and_wrong_prefix_are_rejected():
    with pytest.raises(RuntimeError, match="short actions"):
        read_actions(BytesIO(bytes(84)))
    a = np.zeros(680, int)
    with pytest.raises(RuntimeError, match="prefix length"):
        chain(BytesIO(bytes(87)), 0, 1, [a, a], [a[:-1]], a)


def test_same_decision_must_not_change_future():
    a = np.zeros(680, int)
    b = a.copy()
    b[679] = 1
    with pytest.raises(RuntimeError, match="identical decision"):
        chain(BytesIO(b"\1\0" + packed(b)), 0, 1, [a, a], [a[:-1]], a)


def test_reversing_directions_are_never_pooled():
    records = [
        {
            "directions": [
                dict(changes=[[2, 1, 0, 61, 1, [], [], (1 if k % 2 else -1)]], same=[1]) for k in range(8)
            ]
        }
    ]
    totals = summary(records)
    for i, (u, v) in enumerate(PAIRS):
        assert PAIRS[i ^ 1] == (v, u)
        assert totals[i]["net"] == -totals[i ^ 1]["net"] != 0
        assert totals[i]["same"] == 1
