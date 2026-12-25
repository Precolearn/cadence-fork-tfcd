"""A single terminal cue, personal selection, calibration mistakes and opposite futures."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_frozen_context as other
import frozen_context_eval as experiment
import frozen_context_scores as study


@pytest.mark.parametrize("k", range(1, 5))
@pytest.mark.parametrize("m", range(1, 5))
def test_all_binary_calibrations(k, m):
    if k * m > 10:
        cases = np.random.default_rng(10 * k + m).integers(2, size=(512, k * m))
    else:
        cases = product((0, 1), repeat=k * m)
    for case in cases:
        flags = np.array(case, dtype=bool).reshape(k, m)
        decisions = study.selected(flags)
        assert len(decisions) == m + 1
        for j, pick in enumerate(decisions):
            one = flags.copy()
            if j:
                one[:, j - 1] ^= True
            hits = one.sum(1)
            expected = hits.argmax() if hits.max() > hits[0] + 2 else 0
            assert pick == expected
            if pick:
                assert flags[pick].sum() > flags[0].sum()


@pytest.mark.parametrize("seed", range(16))
def test_single_error_matches_brute_relabeling(seed):
    rng = np.random.default_rng(seed)
    data = rng.integers(2, size=(1 + seed % 9, 21 + seed), dtype="u1").astype(bool)
    assert study.adopt(data) == other.pick_scores(data.tolist())


@pytest.mark.parametrize("n", [1, 4, 100])
def test_arbitrary_conflict_after_perfect_prefix(n):
    before = np.array([[False] * 20, [True] * 20])
    for later in (0, 1):
        suffix = np.full((2, n), bool(later))
        suffix[0] ^= True
        result = study.adopt(np.column_stack((before, suffix)))
        assert result["changed"] == 1 and result["fragile"] == 0
        assert result["clean"] == result["worst"] == later * n
        assert result["risk"] == 1 - later


def test_priority_of_fallback_and_equal_scores():
    flags = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1]], dtype=bool)
    assert study.selected(flags).tolist() == [1, 0, 0, 0, 0]
    assert study.selected(flags[[1, 0]]).tolist() == [0] * 5


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("n", [24, 48, 64])
def test_ring_order_and_similarity_cutoff(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(680, 4))
    y = rng.integers(2, size=680)
    q = rng.normal(size=(80, 4))
    x[-6:] = x[-1]
    q[0] = x[-1]
    y[-6:] = [0, 1, 1, 0, 1, 0]
    assert experiment.recent(x, y, q, n) == other.votes(x, y, q, n)


def test_never_votes_for_a_distant_or_missing_neighbor():
    x = np.tile(np.array([1, 0, 0, 0], float), (680, 1))
    q = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0]], float)
    y = np.ones(680, dtype=int)
    assert experiment.recent(x, y, q, 24) == "100"


@pytest.mark.parametrize("n", [10, 20, 21, 35])
def test_hindsight_can_use_different_cues_but_short_history_cannot(n):
    target = np.repeat([0, 1], n)
    who = np.repeat([11, 12], n)
    z = "0" * (2 * n)
    o = "1" * (2 * n)
    path = dict(end=0, last=1, banks=[z, o], reads=dict(local=o, ring=z, teacher=z, motor=z))
    refs = {k: study.bits(z) == target for k in study.REFS}
    score, people = study.trial(path, refs, target, who)
    assert score["full"]["single"] == n
    assert score["full"]["by_person"] == 2 * n
    assert score["tail"]["size"] == 2 * max(n - 20, 0)
    if n <= 20:
        assert score["choices"] == {} and not people["12"]["size"]
    else:
        assert score["choices"]["plus_worst"] == 2 * (n - 20)
        assert people["11"]["plus_changed"] == 0
        assert people["12"]["plus_changed"] == 1


def test_oracle_gap_and_frontier_replay():
    prior = json.loads((study.ROOT / "research/evidence/frozen-context.json").read_bytes())
    assert prior["protocol"] == study.PLAN and prior["fields"] == other.COLUMNS
    panels = [x["dual64"]["totals"] for x in prior["cells"].values()]
    assert len(panels) == 12 and sum(a["single_pass"] for a in panels) == 1
    assert all(a["full"]["by_person_h"] >= a["full"]["knn48"] for a in panels)
    assert all(
        a["choices"]["plus_clean"] >= a["tail"]["knn48"] and a["choices"]["plus_risk"] > 0 for a in panels
    )
    for a in panels:
        assert a["full"]["size"] == 13600 and a["tail"]["size"] == 10000
        assert a["meta"]["recipients"] == a["meta"]["scored"] == 180
        assert a["meta"]["move"] == 0 and not any(a["passed"].values())
