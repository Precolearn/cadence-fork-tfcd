"""Pin the transfer boundary, membership shifts and the personal account clock."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_cohort_alarm as c
import cohort_alarm_scores as s


@pytest.mark.parametrize("count", [9, 21])
@pytest.mark.parametrize("world", s.WORLDS)
def test_only_selected_people_change(count, world):
    order = np.arange(count)[::-1].tolist()
    owners = [i % count for i in range(680)]
    base = np.arange(680) % 2
    cuts = [160, 300, 420, 560]
    y, mask, r = s.switch(owners, order, cuts, base, world)
    size = {"one": 1, "minor": count // 2, "all": count, "fixed": 0}[world]
    for i, p in enumerate(owners):
        assert mask[i] == (p >= count - size)
        assert r[i] == (160 <= i < 300 or 420 <= i < 560)
        assert y[i] == (base[i] ^ int(mask[i] and r[i]))


@pytest.mark.parametrize("seed", [3, 8, 21])
def test_source_end_and_first_score(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(680, 4))
    b = rng.normal(size=(680, 4))
    y = rng.integers(0, 2, 680)
    actual = s.variants(x, y, b)
    line, hot = c.controls((x, y), b)
    assert actual == (line.tolist(), hot.tolist())
    x[24:] *= -1
    y[24:] ^= 1
    assert actual == s.variants(x, y, b)
    b[300:] *= -1
    assert actual[0][:276] == s.variants(x, y, b)[0][:276]


@pytest.mark.parametrize("mode", s.RULES)
@pytest.mark.parametrize("world", s.WORLDS)
def test_receipt_and_aggregation_independent(mode, world):
    rng = np.random.default_rng(517)
    owners = rng.integers(0, 9, 680)
    base = rng.integers(0, 2, 680)
    cuts = [161, 293, 412, 540]
    y, who, reg = s.switch(owners.tolist(), list(range(9)), cuts, base, world)
    guess = base[24:] ^ (rng.random(656) < 0.14)
    h = base ^ (rng.random(680) < 0.28)
    a = s.choose(h[60:].tolist(), y, owners[60:].tolist(), guess.tolist(), mode)
    values = s.grade(
        a, owners[60:], who[60:], reg[60:], cuts, world == "all", mode not in ("pool", "open")
    )
    ticks, b = c.intervention(
        mode,
        guess,
        np.array(y),
        h,
        owners,
        np.array(who),
        np.array(who) & np.array(reg, dtype=bool),
        cuts,
        world == "all",
        hashlib.sha256(),
    )
    assert a[2] == ticks and values == b
    assert values[s.METRICS.index("net")] == sum(a[-1])
    assert (
        s.choose(h[60:].tolist(), [*y[:-1], 1 - y[-1]], owners[60:].tolist(), guess.tolist(), mode)[3]
        == a[3]
    )


def test_personal_floor_cannot_be_subsidized():
    x = [0, 1] * 18 + [1] * 8
    paid = [0] * 24 + x[:-8] + [1, 1, 0, 0, 1, 1, 0, 0]
    people = [1, 1, 2, 2] * 2

    def net(rule):
        return s.choose([0] * 8, paid, people, x, rule)[4]

    assert net("shared") == [1, 1, -1, 0, 1, 1, 0, 0]
    assert net("pool") == [1, 1, -1, -1] * 2


@pytest.mark.parametrize("extra", [0, 1])
def test_alarm_boundary_and_excess(extra):
    cuts = [81, 199, 400, 510]
    ticks = [82, 241, 408, 552] + [647] * extra
    pose = [sum(v <= i for v in ticks) % 2 for i in range(60, 680)]
    values = s.grade((True, 32, ticks, pose, [0] * 620), [0] * 620, [True] * 620, pose, cuts, True, True)
    d = dict(zip(s.METRICS, values, strict=True))
    assert d["exact"] == 1 - extra and d["timely"] == 4 and d["longest"] == 42
    assert d["wrong_scope"] == 0


def test_rejected_start_counts_even_with_no_events():
    a = s.grade((False, 17, [], [0] * 3, [0] * 3), [1] * 3, [False] * 3, [0] * 3, [], False, True)
    assert not a[s.METRICS.index("exact")]
