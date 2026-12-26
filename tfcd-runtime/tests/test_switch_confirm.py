"""Check the frozen midpoint, row-by-row comparator, deadlines and termination witness."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import json
from fractions import Fraction

import check_switch_confirm as audit
import switch_confirm_eval as study
from check_shifted_delay import LAYOUT, recover


def test_exact_selection_locked_before_confirmation():
    result = json.loads(audit.RANGE.read_bytes())
    assert len(result["allowed"]["joint48"]) == 1
    a, b = result["allowed"]["joint48"][0]
    assert (
        float((Fraction(a) + Fraction(b)) / 2)
        == audit.CHOICE
        == study.CHOICE
        == result["allowed"]["chosen"]
    )
    assert study.CHOICE.hex() == "0x1.6c4287e3d8a4ap-1"
    with pytest.raises(RuntimeError):
        study.locked("other")


def test_one_loss_blocks_a_positive_total():
    cells = {}
    for i, s in enumerate(study.STARTS):
        hits = 19 if i in (17, 18) else 21
        rows = [[20, 21, 19, hits] for _ in range(20)]
        batch = dict(paired=rows, base={"K48": 400, "K96": 420, "H": 380}, arm={study.LABEL: [20 * hits]})
        cells[str(s)] = {"fixed": batch, "reversing": batch}
    actual = study.contrast(cells)
    assert actual == audit.order_stats(cells)
    assert actual["fixed"]["K48"] == [1200, -20, 2, study.STARTS[17]]
    cells[str(study.STARTS[19])]["fixed"]["paired"][19][-1] = 621
    with pytest.raises(RuntimeError):
        study.contrast(cells)


@pytest.mark.parametrize("cut", [0, 1, 19, 20, 21, 22, 23, 24, 25, 42, 63, 80])
def test_first_success_is_measured_from_the_actual_cut(cut):
    hits = np.ones((1, 680), bool)
    for x in LAYOUT[-1]:
        hits[0, x : x + cut] = False
    first, low = study.windows(hits, LAYOUT[-1])
    assert (first == max(20, cut + 19)).all()
    assert not low.any()


@pytest.mark.parametrize("second", [21, 22, 41, 42, 43, 61, 62, 63, 64])
def test_first_drop_after_success(second):
    ok = np.ones((1, 680), bool)
    for x in LAYOUT[0]:
        ok[0, x + second - 2 : x + second] = False
    first, drop = study.windows(ok, LAYOUT[0])
    assert (first == 20).all()
    assert (drop == (second if second <= 62 else 0)).all()


def test_no_evidence_cannot_be_first_success():
    hits = np.zeros((2, 680), bool)
    first, drop = study.windows(hits, LAYOUT[0])
    assert not first.any() and not drop.any()


@pytest.mark.parametrize("index", [0, 1, 71, 1024, 1571, 2569, 4095])
def test_against_independent_recovery_for_noncentral_cuts(index):
    rng = np.random.default_rng(index)
    cuts = LAYOUT[index]
    base = rng.integers(0, 2, 680)
    truth = base ^ (np.searchsorted(cuts, np.arange(680), side="right") % 2)
    output = truth[None, :] ^ (rng.random((95, 680)) < 0.14)
    first, falls = study.windows(output == truth, cuts)
    expected, miss = recover(output, base, cuts[None, :])
    assert np.array_equal(first.T, expected[0])
    assert np.array_equal(falls.T != 0, miss[0])


def test_first_failure_stops_after_a_complete_family():
    result = json.loads((audit.ROOT / "research/evidence/switch-confirm.json").read_bytes())
    runs = result["runs"]
    assert len(runs) == 38 and result["missing"] == 327642
    assert sum(v["paths"] for v in runs) == 9322
    for n, row in enumerate(runs):
        assert row["cuts"] == LAYOUT[0].tolist()
        assert divmod(n, 20) == (row["phase"], row["person"])
        assert row["failed"] == ([8] if n == 37 else [])
    assert runs[-1]["normal"][4] == 680 and runs[-1]["sample"][4] == 679
    assert runs[-1]["stages"] == [0, 1, 0, 1]
    assert not any(result["gates"].values())
