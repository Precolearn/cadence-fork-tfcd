"""Check the distinction between score offsets and changes of the selected action."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from capacity_build import sources
from check_vote_origin import gap_info, recount
from check_vote_origin_bound import enumerate_votes, integer_scores
from vote_origin_eval import MODES, paired, variant


@pytest.mark.parametrize("layout", ["native", "dual64"])
@pytest.mark.parametrize("basis", MODES)
def test_exact_delta_stays_inside_vote_aggregation(layout, basis):
    actor, base = sources(layout)
    actual, control = variant(layout, basis)
    assert actor == actual
    before = "            let e = self.decisions[ix];"
    assert control.split(before)[0] == base.split(before)[0]
    assert control.split("fn inv_norm")[1] == base.split("fn inv_norm")[1]
    assert control != base


def test_equivalent_label_different_absolute_threshold():
    first = integer_scores([(0, 0, 4), (1, 0, 2)])
    assert first == dict(signed=[-8, -4], positive=[4, 8], negative=[-8, -4], center=[-2, 2])
    assert first["signed"][1] < -2 and first["center"][1] > -2
    assert {b - a for a, b in first.values()} == {4}
    assert integer_scores([(1, 1, 4), (0, 1, 2)])["center"] == first["center"]


def test_all_short_tables_are_checked():
    n, witnesses, items = enumerate_votes()
    assert n == 1 + 20 + 20**2 + 20**3 and 0 < witnesses < n
    assert len(items) == 80


def test_divergence_can_precede_the_first_action_difference():
    old = dict(action="0011", context="0101", local="1111")
    arm = dict(action="0001", context="0001", local="1110")
    assert gap_info(old, arm) == ([2, 1], 1)
    assert gap_info(old, old) == ([None, None], 0)


@pytest.mark.parametrize("task", ["real", "margin", "founders"])
def test_a_single_changed_local_decision_vetoes_even_a_tie(task):
    stream = "0" * 680
    y = dict(truth=stream, target=stream)
    paths = {
        k: dict(action=stream, hold=stream, local=stream, context=stream) for k in (*MODES, "signed")
    }
    for arm in ("knn48", "knn64"):
        paths[arm] = dict(action=stream, hold=stream)
    batch = [(paths, y)] * 20
    for ok in (True, False):
        scored = paired(batch, task)
        assert scored == recount([(truth, row) for row, truth in batch], task)
        assert scored["passed"] is ok
        assert scored["arms"]["center"]["local_changes"] == int(not ok)
        batch[0] = ({**paths, "center": {**paths["center"], "local": "1" + stream[1:]}}, y)
