"""Use counterexamples and full calibration corrections to check the file-order controls."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_file_order as independent
import file_order_scores as study


@pytest.mark.parametrize("seed", range(32))
@pytest.mark.parametrize("n", [32, 40])
def test_threshold_matches_actual_corrections(seed, n):
    rng = np.random.default_rng(seed)
    m = 1 + seed % 8
    votes = rng.integers(2, size=(m + 1, 20), dtype=np.uint8)
    report = rng.integers(2, size=20, dtype=np.uint8)
    actual = study.decisions(votes, report, n)
    expected = independent.check_choices(votes.astype(np.int16), report, n, m)
    assert np.array_equal(actual, expected)
    assert np.array_equal(actual, study.decisions(1 - votes, 1 - report, n))
    order = rng.permutation(20)
    remapped = study.decisions(votes[:, order], report[order], n)
    assert np.array_equal(remapped, actual[:, np.r_[0, order + 1]])


def test_equal_posture_counts_do_not_make_the_second_half_safe():
    proof = json.loads((study.ROOT / "research/evidence/file-order.json").read_bytes())
    case = proof["cells"]["check1/fixed"]["examples"]["dual64"]
    assert case["option"] == 1 and case["index"] == 13
    y = study.bits(case["target"])
    votes = np.stack([study.bits(case[k]) for k in ("default", "alternative")])
    assert y[:20].sum() == y[20:].sum() == 13
    assert (votes[:, :20] == y[:20]).sum(1).tolist() == [17, 20]
    assert (votes[:, 20:] == y[20:]).sum(1).tolist() == [19, 16]
    pick = study.decisions(votes[:, :20], y[:20], 40)
    assert pick[2, 0] == 1 and not pick[3, 0]
    assert study.outcomes(np.array([19, 16]), pick)[0][2, 5] == 1


def test_one_sided_gains_are_not_evidence_of_two_improvements():
    truth = np.array([1] * 10 + [0] * 10)
    votes = np.stack([np.zeros(20, int), truth, truth])
    selected = study.decisions(votes, truth, 40)
    assert selected[0, 0] == 1 and not selected[2, 0]
    votes[0] = 1 - truth
    assert (study.decisions(votes, truth, 40) == 1).all()
    assert not study.decisions(votes, np.ones(20, int), 40)[2].any()


def test_interleaved_overlap_and_matched_reversal():
    rng = np.random.default_rng(5)
    rows = rng.permutation(70)
    halves = np.column_stack([rows, rows + 1])
    seq = dict(study.orders(np.arange(70), rows, halves))
    assert np.array_equal(seq["same/back"], seq["same/file"][::-1])
    for group in study.SETS:
        assert set(seq[group + "/draw"]) == set(seq[group + "/file"])
        assert (np.diff(rows[seq[group + "/file"]]) > 0).all()
    assert np.array_equal(rows[seq["unique/file"]], np.arange(0, 64, 2))
    assert study.describe(np.ones(40, int), halves[seq["early/file"]])[6] == 1
    assert study.describe(np.ones(32, int), halves[seq["unique/draw"]])[6] == 0
    with pytest.raises(RuntimeError, match="coverage"):
        list(
            study.orders(np.arange(58), np.arange(58), np.column_stack([np.arange(58), np.arange(1, 59)]))
        )


def test_no_silent_truncation():
    with pytest.raises(RuntimeError, match="twenty"):
        study.decisions(np.ones((2, 19)), np.ones(19), 40)


def test_same_population_new_risk_and_no_half_window_reuse():
    proof = json.loads((study.ROOT / "research/evidence/file-order.json").read_bytes())
    assert proof["protocol"] == study.PLAN and proof["study"] == study.PARENT
    cells = list(proof["cells"].values())
    assert len(cells) == 12
    for case in cells:
        for group in ("draw", "file"):
            assert case["features"]["unique/" + group][6] == 0
            assert case["features"]["same/" + group][3:5] == [0, 0]
        for model in case["cells"].values():
            for key in ("same", "early", "unique"):
                for arm in ("all", "local"):
                    for old, new in zip(
                        model[key + "/draw"][arm], model[key + "/file"][arm], strict=True
                    ):
                        assert old[6] == new[9] + new[10] and new[6] == new[8] + new[10]

    def count(tag, i, field):
        return sum(c["cells"]["dual64"][tag]["all"][i][field] for c in cells)

    assert count("same/draw", 1, 6) == 0 and count("same/file", 1, 6) == 13
    assert count("same/file", 2, 6) == 37 and count("unique/file", 2, 6) == 35
