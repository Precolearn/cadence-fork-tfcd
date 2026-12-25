"""Test sharp class margins with exhaustive assignments and real grouped reports."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_label_count as independent
import label_count_scores as study


@pytest.mark.parametrize("n", range(1, 9))
def test_every_binary_assignment(n):
    possible = np.array(list(itertools.product((0, 1), repeat=n)))
    for p in range(n + 1):
        for q in range(n - p + 1):
            # The default gets the last n-p-q equal forecasts right or wrong with A.
            a = np.arange(n) < p
            d = (np.arange(n) >= p) & (np.arange(n) < p + q)
            delta = (possible == a).sum(1) - (possible == d).sum(1)
            for r in range(n + 1):
                scores = delta[possible.sum(1) == r]
                assert scores.min() == study.floor(n, p, q, r)
                assert scores.max() == -study.floor(n, q, p, r)
                single = delta[np.abs(possible.sum(1) - r) <= 1]
                assert single.min() == max(-p - q, scores.min() - 2)
                assert single.max() == min(p + q, scores.max() + 2)


@pytest.mark.parametrize("seed", range(40))
def test_bounds_match_independent_assignment_including_all_bad_reports(seed):
    rng = np.random.default_rng(seed)
    votes = rng.integers(2, size=(seed % 6 + 2, 20), dtype=np.uint8)
    if seed % 4 == 0:
        votes[1] = votes[0]
    if seed % 4 == 1:
        votes[0] = 0
    if seed % 4 == 2:
        votes[1] = 1 - votes[0]
    truth = rng.integers(2, size=20, dtype=np.uint8)
    actual = study.estimate(votes, truth)
    expected = independent.ranges(votes, truth)
    for a, b in zip(actual, expected, strict=True):
        assert np.array_equal(a, b)
    study.check_range(votes, truth, actual)
    assert np.array_equal(study.select(actual[4]), independent.decisions(actual[4]))
    assert actual[1][-1] == np.sum(votes[0] != votes[1])


@pytest.mark.parametrize("p,q,lower,upper", [(1, 2, -3, 3), (4, 1, -5, 5)])
def test_unchanged_posture_mix_allows_both_winners(p, q, lower, upper):
    assert study.floor(20, p, q, 13) == lower
    assert -study.floor(20, q, p, 13) == upper


def test_no_disagreements_means_no_counts_and_no_advance():
    votes = np.zeros((4, 40), np.uint8)
    truth = np.arange(40, dtype=np.uint8) % 2
    costs = study.estimate(votes[:2, :20], truth[:20])
    assert [a[-1] for a in costs[:2]] == [0, 0]
    totals, refs, _ = study.audit(votes, truth)
    assert np.all(refs == 10)
    assert np.all(totals["local"][:, [2, 3, 10, 12, 16, 19, 20]] == 0)


def test_one_error_total_instead_of_one_per_direction():
    d = np.array([0, 0, 1, 1] + [0] * 16, dtype=np.uint8)
    h = np.array([1, 1, 0, 0] + [0] * 16, dtype=np.uint8)
    counts = study.estimate(np.stack([d, h]), h)
    assert counts[0][-1] == 2 and counts[1][-1] == 4
    assert counts[2][-1, 0] == counts[3][-1, 0] == 4
    assert counts[4][-1, 0].tolist() == [2] + [0] * 4 + [2] * 16
    assert study.select(counts[4])[-1].tolist() == [1] + [0] * 4 + [1] * 16


def test_downstream_labels_cannot_change_who_was_selected():
    rng = np.random.default_rng(15)
    votes = rng.integers(2, size=(7, 40), dtype=np.uint8)
    y = votes[1].copy()
    before = study.audit(votes, y)[0]
    y[20:] = 1 - y[20:]
    after = study.audit(votes, y)[0]
    for arm in before:
        assert np.array_equal(before[arm][:, 16], after[arm][:, 16])
        assert before[arm][4, 19] == 0 and after[arm][4, 19] == 1


def test_recorded_review_and_future_scores_are_distinct():
    proof = json.loads((study.ROOT / "research/evidence/label-count.json").read_bytes())
    assert proof["protocol"] == study.PLAN and proof["parent"] == study.PARENT
    assert proof["fields"] == list(study.COLUMNS)
    assert len(proof["cells"]) == 12
    for panel in proof["cells"].values():
        for model in panel["panels"].values():
            for row in model.values():
                stats = row["local"]
                assert stats[4][2:] == stats[6][2:] == stats[7][2:]
                assert stats[7][0] <= stats[7][1] <= stats[4][1]
                assert stats[7][2:4] == stats[7][4:6]
                for entry in stats:
                    assert entry[14] >= row["ref"][0]
                    assert entry[15] == entry[8] <= entry[6] <= entry[4] <= entry[2]
                    assert entry[9] <= entry[7] <= entry[5] <= entry[3]
                    assert entry[19] <= entry[20]
    main = np.sum([p["panels"]["dual64"]["file"]["local"] for p in proof["cells"].values()], axis=0)
    assert main[0, 4:6].tolist() == [5, 9]
    assert main[-1, :4].tolist() == [1827, 7927, 713, 725]
    assert main[-1, 16:21].tolist() == [406, 31145, 30757, 104, 119]
