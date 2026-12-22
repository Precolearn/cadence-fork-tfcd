"""Check the unsupervised sequence learner using only prefixes of the input."""

import json
import random
from dataclasses import replace

import pytest

from tfcd.rhythm import DEPTH, WINDOW, Trail, pattern, site_name, winner


def change(t, value):
    return t.step(value).step(value)


def test_single_spikes_and_interruptions_do_not_become_edges():
    t = Trail()
    assert t.forecast() is None
    for a in range(8):
        t = t.step(a)
    assert t.total == 0
    t = t.step(7)
    assert t.now == 7 and t.total == 1
    assert t.forecast().guess is None
    for i in [7, 1, 7, 3, 7, 7, 4]:
        t = t.step(i)
    assert t.total == 1 and t.candidate == 4
    t = t.interrupt().step(4)
    assert t.now is None and t.candidate == 4
    t = t.step(4)
    assert t.now == 4 and t.events[-1].start and not t.build().nodes
    t = change(t, 7)
    assert t.forecast().guess == 4 and t.forecast().supported is None
    assert (7,) not in t.build().nodes
    assert t.interrupt().forecast() is None


def test_threshold_and_rejection():
    x = tuple(127 if i == 0 else 128 if i == 10 else 256 if i == 20 else 0 for i in range(30))
    assert pattern(x, relative=False) == 6 and pattern(x, relative=True) == 4
    assert site_name(6) == "手臂、腿部"
    assert site_name(0) == "三處都未達門檻"
    for bad in [True, -1, 8, 1.0, "2"]:
        with pytest.raises(ValueError):
            Trail().step(bad)
        with pytest.raises(ValueError):
            site_name(bad)
    assert winner((1, 0, 0, 1)) == 1 and winner((0, 1, 1, 0)) == 0


def test_active_path_requires_delayed_evidence_and_can_be_lost():
    t = Trail()
    for z in [0, 1, 2, 1] * 8:
        t = change(t, z)
    forecast = t.forecast()
    assert forecast.path == (2, 1) and forecast.guess == forecast.supported == 0
    assert forecast.credit >= 2 and forecast.committee == 2
    assert forecast.seconds == 2 and 0 < len(forecast.matched) == forecast.votes[0]
    assert all(i <= t.elapsed for i in forecast.matched)
    assert (2, 1) in t.build().active
    for z in [4, 1, 6, 1] * 42:
        t = change(t, z)
    assert len(t.events) == WINDOW and t.total > WINDOW
    assert (2, 1) not in t.build().nodes and (6, 1) in t.build().active
    assert t.forecast().guess == 4 and t.forecast().matched[0] > 64
    assert t.events[0].start


def test_new_observations_can_override_a_formerly_correct_rule():
    t = Trail()
    for z in [0, 1, 2, 1] * 8:
        t = change(t, z)
    before = t.forecast()
    assert before.guess == 0
    for z in [4, 1, 2, 1] * 14:
        t = change(t, z)
    assert t.forecast().guess == 4
    assert before.guess == 0
    assert t.forecast().votes[4] > t.forecast().votes[0]


def test_exact_restore_during_transients_and_rolloff():
    rng = random.Random(21)
    t = Trail()
    for j in range(540):
        if j % 31 == 0:
            t = t.interrupt()
        mask = rng.randrange(8)
        candidate = t.step(mask)
        assert Trail.read(json.loads(json.dumps(candidate.pack()))) == candidate
        if j % 5 != 0:
            candidate = candidate.step(mask)
        t = candidate
        if j % 20 == 0:
            r = Trail.read(json.loads(json.dumps(t.pack())))
            assert r.forecast() == t.forecast()
            b = t.build()
            assert len(b.nodes) < WINDOW * DEPTH
            assert all(len(k) <= DEPTH and not n.votes[k[-1]] for k, n in b.nodes.items())
            if t.now is not None:
                f = t.forecast()
                assert f.guess != t.now
                if f.guess is not None:
                    assert len(f.matched) == f.votes[f.guess]
    assert t.total > WINDOW


def test_recovery_bounds():
    good = change(Trail(), 3)
    assert Trail.read(good.pack()) == good
    for data in [
        [1, 0, [], False, None],
        [2, 1, [[2, 3, False]], False, None],
        [2, 1, [[2, 3, True]], False, 4],
        [4, 2, [[2, 3, True], [4, 3, False]], False, None],
        [4, 2, [[2, 3, True], [3, 5, False]], False, None],
        [2, 1, [[2, 8, True]], False, None],
        [3, 1, [[2, 3, True]], False, 3],
        [True, 0, [], True, None],
        [2, 1, [[2, 3, 0]], False, None],
        [1, 1, [], True, 2],
        [2, 1, [[1, 3, True]], False, None],
    ]:
        with pytest.raises(ValueError):
            Trail.read(data)
    with pytest.raises(ValueError):
        replace(Trail(), elapsed=(1 << 63) - 1).step(0)
