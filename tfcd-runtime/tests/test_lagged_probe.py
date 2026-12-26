"""Adversarial observations for delayed repeat queries."""

import json
import sys
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_lagged_probe as check
import lagged_probe_scores as score


def responses(word, sequence):
    nominal = tuple(a & b for a, b in zip(word, sequence, strict=True))
    out = {nominal}
    for i, p in enumerate(word):
        for m in (1, 2, 3):
            if m & p == m:
                out.add((*nominal[:i], nominal[i] ^ m, *nominal[i + 1 :]))
    return out


@pytest.mark.parametrize("lag,kind", list(product(range(1, 4), score.KINDS)))
def test_all_windows(lag, kind):
    p = score.masks(5, lag, kind)
    for w in product(range(4), repeat=5):
        assert score.distance(w, p) == check.gap(w, lag, kind)
        if not score.valid(w, p):
            collision = score.collide(w, lag, kind)
            check.check_collision(collision, w, lag, kind)
            assert tuple(collision["received"]) in responses(w, collision["single"]) & responses(
                w, collision["other"]
            )


@pytest.mark.parametrize("lag,kind", list(product(range(5), score.KINDS)))
def test_deadline_by_intersecting_received_messages(lag, kind):
    n = lag + 3 + (lag if kind == "apart" else 0)
    for width in (n - 1, n):
        word = (3,) * width
        actual, possible = check.models(width, lag, kind)
        visible = {m: set() for m in range(4)}
        for mode, seq in possible:
            visible[mode].update(responses(word, seq))
        found = any(
            not responses(word, seq).isdisjoint(visible[other])
            for mode, seq in actual
            for other in range(4)
            if other != mode
        )
        assert found == (width < n)


@pytest.mark.parametrize("old,bit,missing", list(product(range(4), (1, 2), range(1, 5))))
def test_first_changed_clock_in_a_late_window(old, bit, missing):
    # Last target k=111. A rival that starts at 113 or 112 must be retained.
    asks = [3] * 5
    asks[missing] ^= bit
    actual = [old, old ^ bit, old ^ bit, old ^ bit, old ^ bit]
    other = (
        [old, old, old ^ bit, old ^ 3, old ^ 3]
        if missing == 1
        else [old, old ^ (3 - bit), old ^ 3, old ^ 3, old ^ 3]
    )
    if missing != 1:
        actual = [old, old ^ (3 - bit), old ^ (3 - bit), old ^ (3 - bit), old ^ (3 - bit)]
    assert responses(asks, actual) & responses(asks, other)
    assert responses([3] * 5, actual).isdisjoint(responses([3] * 5, other))


def test_adaptive_cost_and_counterexample():
    result = json.loads((score.ROOT / "research/evidence/lagged-probe.json").read_bytes())
    check.warm()
    assert result["windows"]["alarm-1"]["best"] == [142, 45, 644]
    assert result["windows"]["same-1"]["best"] == [142, 68, 300]
    assert result["windows"]["apart-1"]["best"] == [188, 91, 1]
    assert result["windows"]["apart-1"]["adaptive_start"] == [186, 91]
    assert result["windows"]["apart-3"]["distance"] == 0
    assert result["tight"]["apart-4"]["deadline"] == 14
    assert result["missing"]["received"] == [0, 0, 1, 3, 1]


def test_one_reported_clock_is_one_fault():
    assert len(responses([3, 3], [0, 0])) == 7
    assert (3, 0) in responses([3, 3], [0, 0])
    assert (2, 1) not in responses([3, 3], [0, 0])
    with pytest.raises(ValueError, match="no overlap"):
        score.collide((3,) * 5, 1, "apart")
