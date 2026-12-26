"""Test search direction, original controls, new clocks and paired adoption criteria."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_search_reward as audit
import search_reward_eval as generate
import search_reward_scores as score


@pytest.mark.parametrize("kind", ["T", "N", "P"])
def test_only_search_changes(kind):
    t, ctrl = generate.restrict("T")
    s, c = generate.restrict(kind)
    assert ctrl == c
    flag = {"T": "", "N": "!reward && ", "P": "reward && "}[kind]
    assert s.count(f"if {flag}wrong && (self.slow") == 1
    assert s.replace(f"if {flag}wrong && (self.slow", "if wrong && (self.slow") == t
    copy, _ = audit.altered(kind)
    if kind != "T":
        assert f"&& (reward == {str(kind == 'P').lower()})" in copy


@pytest.mark.parametrize("idx", [-1, 242, 999])
def test_refuse_index(idx):
    with pytest.raises(RuntimeError):
        generate.schedule(idx)


@pytest.mark.parametrize("idx", [0, 79, 80, 81, 82, 101, 102, 112, 125, 161, 162, 223, 241])
def test_cuts_and_future(idx):
    p, i, fault, cuts, y, t, *_ = generate.data(idx)
    assert audit.config(idx) == (p, i, cuts, fault)
    seen = np.flatnonzero(y != t[0])
    assert seen.size == sum(b - a for a, b in zip(cuts[::2], cuts[1::2], strict=True))
    if idx >= 162:
        assert not len(seen)
    else:
        assert len(cuts) == 4 and min(np.diff([*cuts, 680])) >= 62
        assert seen[0] == cuts[0] and seen[-1] == cuts[3] - 1
    if 82 <= idx < 162:
        base = [160, 300, 420, 560]
        assert all(8 <= s - a <= 24 for s, a in zip(cuts, base, strict=True))


def trials():
    out = {}
    for mode in "TNP":
        group = []
        for j in range(242):
            p, i, fault, cuts = generate.schedule(j)
            values = [
                [631, 229, 200, 680, 0, 0, 0, 0, -1, -1, 0, 0, *([21] * 4 if cuts else [-1] * 4)]
                for _ in range(8)
            ]
            if mode == "T" and j < 6:
                values[2][0] -= 1
            if mode == "N" and j in (0, 82):
                values[2][0] += 1
            group.append(dict(phase=p, founder=i + 200, missing=fault, cuts=cuts, values=values))
        out[mode] = group
    return out


def test_bound_and_baseline():
    v = trials()
    v["N"][2]["values"][2][7] = -1
    assert score.collect(v) == audit.combine(v) and score.collect(v)["advance"]
    assert score.collect(v)["groups"]["missing"]["T"]["C"]["by_phase"] == [None, 0, None, None]
    v["T"][0]["values"][2][0] += 1
    with pytest.raises(RuntimeError):
        score.collect(v)
    with pytest.raises(ValueError):
        audit.combine(v)


@pytest.mark.parametrize(("field", "value"), [(0, 629), (1, 230), (3, 679), (7, -2), (10, 1), (11, 1)])
@pytest.mark.parametrize("idx", [3, 81, 82, 161, 162])
def test_one_regression_denies_advance(field, value, idx):
    z = trials()
    z["N"][idx]["values"][2][field] = value
    result = score.collect(z)
    assert result == audit.combine(z)
    assert not result["advance"]


def test_earliest_shift():
    x = np.zeros(680, bool)
    y = x.copy()
    assert audit.different(x, y) == score.first(x != y) == -1
    y[-1] = True
    assert audit.different(x, y) == score.first(x != y) == 679
    y[0] = True
    assert audit.different(x, y) == score.first(x != y) == 0
