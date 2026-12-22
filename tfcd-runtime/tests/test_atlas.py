import itertools
from copy import deepcopy

import numpy as np
import pytest

from tfcd.apparatus import Device
from tfcd.atlas import Atlas, Conflict, Learner, align, corresponding
from tfcd.continuity import PaidWindow
from tfcd.intervention import Interventions
from tfcd.journal import initialize, journal
from tfcd.maps import freeze, thaw


def fill(rows):
    g = Atlas()
    for i in range(len(rows)):
        assert g.locate(np.full(24, i / 10), learn=True) == i
    for i, row in enumerate(rows):
        for k, dest in enumerate(row):
            g.record(i, k, dest)
            g.record(i, k, dest)
    return g


def test_complete_requires_closed_verified_strongly_connected_graph():
    graph = fill([[0, 1, 0, 1], [1, 1, 1, 1]])
    assert not graph.complete and graph.route(1, 0) is None
    with pytest.raises(Conflict):
        graph.pack()
    graph = fill([[0, 1, 0, 1], [0, 0, 1, 1]])
    assert graph.complete
    assert graph.route(0, 1) == (1,)
    assert graph.next_key(0) is None
    graph.counts[1][3] = 1
    assert not graph.complete and graph.next_key(0) == 1
    with pytest.raises(Conflict):
        graph.record(1, 3, 0)
    assert graph.withdrawn and not graph.complete
    with pytest.raises(Conflict):
        graph.locate(np.zeros(24))


def test_sensor_separation_capacity_and_missing_observations():
    a = Atlas()
    assert a.locate(np.zeros(24), learn=True) == 0
    assert a.locate(np.full(24, 0.013)) == 0
    with pytest.raises(Conflict):
        a.locate(np.full(24, 0.031), learn=True)
    assert a.withdrawn
    g = Atlas()
    with pytest.raises(ValueError):
        g.locate(np.full(24, np.nan), learn=True)
    for i in range(64):
        assert g.locate(np.array([(i >> j) & 1 for j in range(24)], float), learn=True) == i
    with pytest.raises(Conflict):
        g.locate(np.ones(24), learn=True)
    with pytest.raises(Conflict):
        fill([[0, 1, 0, 1], [0, 0, 1, 1]]).record(0, 4, 1)


def test_propagation_equals_exhaustive_permutations_on_tiny_graphs():
    rng = np.random.default_rng(4829)
    for n in (3, 4, 5):
        for _ in range(4):
            a = rng.integers(n, size=(n, 4))
            a[:, 0] = (np.arange(n) + 1) % n
            swap = rng.permutation(n)
            keys = rng.permutation(4)
            b = np.empty_like(a)
            b[swap[:, None], keys] = swap[a]
            x, y = fill(a.tolist()), fill(b.tolist())
            actual = {(m.states, m.keys) for m in align(x, y)}
            expected = {
                (p, q)
                for p in itertools.permutations(range(n))
                for q in itertools.permutations(range(4))
                if all(p[a[i, k]] == b[p[i], q[k]] for i in range(n) for k in range(4))
            }
            assert actual and actual == expected
            assert len(actual) <= n * 24
    ring = fill([[(i + 1) % 5, (i - 1) % 5, (i + 2) % 5, (i - 2) % 5] for i in range(5)])
    assert corresponding(align(ring, ring), 3) is None
    assert not align(x, fill([[0, 1, 0, 1], [0, 0, 1, 1]]))


def test_memory_can_restore_data_but_cannot_restore_access(tmp_path):
    root = tmp_path / "atlas"
    initialize(root)
    win = PaidWindow(0, 768, seed=200, null_windows=True)
    win.gate = Interventions(200, randomize=False, null_windows=True)
    plant = Device(200, 0)
    u = Learner.listen(win, plant.read(), plant.tap)
    assert u.authorized
    seen = u.graph.coverage
    u.survey(plant.tap)
    assert not u.authorized and u.graph.complete and u.graph.coverage.edges > seen.edges
    with pytest.raises(Conflict):
        u.survey(plant.tap)
    with journal(root) as owner:
        mark = freeze(owner, u.graph, "晨霧", u.steps + u.prefix)
        with pytest.raises(ValueError):
            freeze(owner, u.graph, "其他", u.steps + u.prefix + 1)
    with journal(root) as owner:
        assert owner.current.digest == mark
        with pytest.raises(ValueError):
            thaw(owner, "其他")
        a = thaw(owner, "晨霧")
        assert a.pack() == u.graph.pack()
        raw = deepcopy(a.pack())
        raw["anchors"][0] = raw["anchors"][1]
        with pytest.raises(ValueError):
            Atlas.read(raw)
        raw = deepcopy(a.pack())
        raw["edges"][2][0] = True
        with pytest.raises(ValueError):
            Atlas.read(raw)
        with pytest.raises(Conflict):
            Learner(a, 0).survey(plant.tap)


def test_question_is_not_the_goal_and_can_disambiguate_a_ring():
    from tfcd.atlas import condition, question

    g = fill([[(i + 1) % 8, (i - 1) % 8, (i + 3) % 8, (i - 3) % 8] for i in range(8)])
    items = align(g, g)
    for j in range(8):
        q = question(items, j)
        assert q != j and q is not None
        assert corresponding(items, j) is None
        reduced = condition(items, q, q)
        assert corresponding(reduced, j) == j
        assert len(reduced) > 1
        assert question(reduced, j) is None
    with pytest.raises(ValueError):
        condition(items, True, 0)


def test_interactive_map_debits_ordinals_and_leaves_no_action_credit(tmp_path):
    from tfcd.atlas import PREFIX
    from tfcd.lab import Lab

    root = tmp_path / "agent"
    initialize(root)
    with journal(root) as j:
        lab = Lab(j, 200)
        lab.train("track")
        lab.reply("如果 右")
        before = j.current
        r = lab.apply(dict(action="devices", kind="symmetric", ask=True))["answer"]
        assert not r["physical_authority"] and r["keys"] == [] and not lab.token
        assert j.current.data == before.data and j.current.tick == before.tick
        assert before.reserved + 2 * PREFIX == j.current.reserved
        assert r["status"] == "matched"
        assert r["right"]["asked"] != 0 and r["right"]["remaining"] > 1
        with pytest.raises(ValueError):
            lab.apply(dict(action="devices", kind="paired", ask="true"))
        assert not lab.revoked
