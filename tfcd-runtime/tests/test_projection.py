"""The offline study issues only a local or shared answer before observing each label."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import check_projected_route as checker
from locality_eval import contexts
from projected_route import choose, decide, score


def fixture_row(z, *, warm=None, block=(), shared=0, local=1, fallback=1):
    if warm is None:
        warm = [0, 1] * 5
    w = len(warm)
    n = len(z) + w
    x = np.zeros((n, 4))
    x[:, 0] = np.arange(n) % 2
    trace = dict(
        warm=w,
        reported=warm + z,
        history=[0] * n,
        route={"votes": [0] * n},
        forced=[int(i in block) for i in range(n)],
        candidate=[shared] * n,
        local=[local] * n,
        scoped={"action": [fallback] * n},
        warning=[0] * n,
        region={"pick": [1] * n},
        native=[0] * n,
        knn48=[local] * n,
        truth=[1] * n,
        changes=[],
        person=13,
        arm="survey",
        cuts=[12, 17],
    )
    trace["projection"] = decide(x, w, trace["reported"], trace)
    return x, trace


def test_current_and_future_reports_cannot_change_a_decision():
    x, r = fixture_row([0] * 24)
    _, s = fixture_row([0] * 8 + [1] * 16)
    for name, vals in r["projection"].items():
        assert vals[:19] == s["projection"][name][:19]
    assert r["projection"]["pick"][-1] == 0
    assert s["projection"]["pick"][-1] == 1
    assert not any(r["projection"]["reverse"])
    x[19:] = [300, -1, 2, 8]
    other = decide(x, 10, r["reported"], r)
    for name, vals in r["projection"].items():
        assert vals[:19] == other[name][:19]


def test_unreported_resets_after_action_and_forced_blocks_immediately():
    _, r = fixture_row([0] * 9 + [None, 1, 1])
    _, s = fixture_row([0] * 12, block={19})
    assert r["projection"]["pick"][19:21] == [0, 1]
    assert s["projection"]["pick"][19:21] == [1, 1]


def test_unsupported_cannot_use_a_favorable_fallback():
    x, r = fixture_row([0] * 20, warm=[0] * 10, fallback=0)
    r["arm"] = "single"
    assert r["projection"]["pick"] == r["local"]
    assert not any(r["projection"]["confident"])
    checker.assess(r, x, {})


def test_shared_mistakes_are_charged_even_if_both_answers_match():
    x, r = fixture_row([1] * 20, shared=0, local=0)
    a, b = {}, {}
    score(r, a)
    checker.assess(r, x, b)
    assert a == b and a["events"]["both"] == 20 and a["all"]["pick"] == 0
    assert a["events"]["uses"] == 0
    r["projection"]["axes"][-1] = 1
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="projection"):
        checker.assess(r, x, {})


def test_veto_only_stops_a_proposed_switch():
    x, r = fixture_row([1] * 16, fallback=0)
    r["route"]["votes"] = [1] * len(x)
    d = decide(x, 10, r["reported"], r)
    assert d["veto"][-1] == 1 and d["pick"][-1] == 1
    assert not any(d["confident"])
    r["scoped"]["action"] = [1] * len(x)
    assert not any(decide(x, 10, r["reported"], r)["veto"])


def test_two_tail_world_is_paired_and_separate_from_oblique():
    x = np.random.default_rng(13).normal(size=(90, 4))
    y = np.arange(90) % 2
    worlds = {
        name: (target, seen)
        for name, target, seen, _ in contexts(
            x, y, 16, 25, 66, np.zeros(90, int), 1, 7, 5, projection=True
        )
    }
    assert len(worlds) == 12
    for key in ("oblique", "band"):
        a, b = worlds[key][0], worlds["stay_" + key][0]
        assert np.array_equal(a[:66], b[:66]) and np.any(a[66:] != b[66:])
    assert np.any(worlds["oblique"][0] != worlds["band"][0])
    assert np.array_equal(worlds["masked"][1], worlds["fixed"][1])


@pytest.mark.parametrize("bad", [np.inf, np.nan])
def test_projection_rejects_nonfinite_features(bad):
    x, r = fixture_row([0] * 5)
    x[-1, 2] = bad
    v = [0] * len(x)
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="features"):
        choose(x, 10, r["reported"], v, v, v, v, v, v)
