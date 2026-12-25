"""First-response indistinguishability, independent integer allocation and fixed-cohort checks."""

import hashlib
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_entry_signal as check
import entry_signal_scores as score


@pytest.mark.parametrize("n", range(7))
def test_binary_separation(n):
    for word in product([False, True], repeat=n):
        possible = {truth for truth in [False, True] if sum(v != truth for v in word) <= 1}
        assert (len(possible) > 1) == (sum(word) < 2 and n - sum(word) < 2)


def brute(groups, capacity):
    # Enumerate mandatory first classes and all exact gain allocations.
    best = [10**7] * (capacity + 1)
    for modes in product([False, True], repeat=len(groups)):
        paths = []
        for forced, routes in zip(modes, groups.values(), strict=True):
            for win, world, a, b in routes:
                choices = []
                n = a + b - int(world == 3 and not forced and win)
                for g in range(n + 1):
                    pay = 0
                    for amt in (g, max(0, g - b)):
                        if amt:
                            add = check.bill(amt)
                            if forced:
                                add += 2 * (1 - win) - 3
                            pay += add
                    if forced:
                        pay += 3
                    choices.append((g, pay))
                paths.append(choices)
        for trial in product(*paths):
            k = sum(g for g, _ in trial)
            best[k] = min(best[k], sum(p for _, p in trial))
    return np.array(best, "<u4")


@pytest.mark.parametrize("seed", range(57))
def test_entry_curves_match_literal_assignments(seed):
    r = np.random.default_rng(seed)
    fixtures = []
    for _ in range(1 + seed % 4):
        key = int(r.integers(0, 3))
        win = int(r.integers(2))
        a, b = map(int, r.integers(0, 3, size=2))
        if win and not a + b:
            b = 1
        cue = (key,)
        fixtures.append((cue, win, 3, a, b))
        if a:
            fixtures.append((cue, win, 2, 0, 0))
    fixtures.append(((1,), 1, 1, 0, 0))
    groups = defaultdict(list)
    for cue, y, w, a, b in fixtures:
        groups[cue].append((y, w, a, b))
    total = sum(a + b for _, _, _, a, b in fixtures)
    target = int(r.integers(0, total + 1))
    cap = int(r.integers(0, 24))
    result = score.table(fixtures, (0,), target, cap)
    curve = brute(groups, total)
    assert result["curve"] == hashlib.sha256(curve.tobytes()).hexdigest()
    assert result["needed"] == curve[target] and result["possible"] == np.flatnonzero(curve <= cap)[-1]
    assert result == check.evaluate(groups, target, cap, total - target)
    coarse = score.table(fixtures, (), target, cap)
    assert coarse["needed"] >= result["needed"] >= result["base"]
    assert result["possible"] >= coarse["possible"]


def test_rejected_path_is_charged_without_any_attainable_gain():
    pair = [((3,), 1, 3, 0, 1), ((3,), 0, 0, 0, 0)]
    assert score.table(pair, (0,), 1, 5)["needed"] == 6
    assert score.table(pair, (0,), 1, 5)["possible"] == 0
    pair[1] = ((9,), 0, 0, 0, 0)
    assert score.table(pair, (0,), 1, 5)["needed"] == 3


def test_rejection_before_the_first_needed_win_costs_an_extra_pair():
    paths = [((3,), 1, 3, 0, 1), ((3,), 0, 3, 1, 0), ((3,), 0, 2, 0, 0)]
    item = score.table(paths, (0,), 2, 12)
    assert item["base"] == 9 and item["needed"] == 13 and item["possible"] == 1
    # Without first-win pressure, one may give up the first path altogether.
    assert score.table(paths, (0,), 1, 6)["needed"] == 6


def test_no_late_first_is_charged_twice():
    assert score.item(0, 1, 1, True).tolist() == [0, 0]
    assert score.item(0, 1, 1, False).tolist() == [0]
    assert score.item(0, 1, 0, True).tolist() == [0, 2]
    with pytest.raises(RuntimeError, match="path"):
        score.item(0, 0, 1, False)


def test_fixed_cohorts_refute_only_claimed_observations():
    data = json.loads((score.ROOT / "research/evidence/entry-signal.json").read_bytes())
    assert data["protocol"] == score.PLAN and data["parent"] == score.PARENT
    rows = [r for p in data["panels"].values() for r in p.values()]
    assert len(rows) == 62 and sum(v["entries"] for v in rows) == 122706
    names = ("blank", "signal", "answer", "support", "clock", "both", "free")
    assert [sum(r["views"][s]["needed"] > r["cap"] for r in rows) for s in names] == [
        19,
        10,
        9,
        6,
        1,
        0,
        0,
    ]
    for v in rows:
        info = v["views"]
        for x, y in score.EDGES:
            assert info[x]["needed"] >= info[y]["needed"]
            assert info[x]["possible"] <= info[y]["possible"]
        assert sum(i[1] for i in v["signals"]) == v["entries"]
        first = sum(i[1] for i in v["signals"] if i[4] > v["slack"])
        assert 3 * first == info["signal"]["base"]
    worst = data["panels"]["phone-393"]["dual64"]
    assert worst["views"]["signal"]["needed"] - worst["cap"] == 405
    assert worst["views"]["clock"]["needed"] - worst["cap"] == 23
