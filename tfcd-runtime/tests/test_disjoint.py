"""Adversarial examples for the de-overlapped comparison, no archive needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_disjoint import check_gates, draw
from disjoint_eval import VARIANTS, selection, summarize


def counts():
    cells = {"cost": {v: dict(queries=20400) for v in VARIANTS}}
    for key, n in (("stream", 2480), ("hold", 2720)):
        cells[key] = {
            v: {str(p): dict(n=n, pick=n // 2, k48=n // 2, k64=n // 2) for p in range(1, 16)}
            for v in VARIANTS
        }
    return cells


def test_balanced_sampling_without_replacement_matches_reconstruction():
    x = np.arange(4 * 928).reshape(-1, 4)
    y = np.array([0] * 447 + [1] * 481)
    owners = np.arange(len(y)) % 15
    for side in (0, 1):
        ids = selection(y, 2, 12, side)
        assert len(set(ids)) == 680 and y[ids].sum() == 340
        z, b, p = draw((x, y, owners), side, 2, 12, 0, 1)
        assert np.array_equal(z, x[ids]) and np.array_equal(b, y[ids]) and np.array_equal(p, owners[ids])
        assert not np.array_equal(ids, selection(y, 2, 12, 1 - side))


@pytest.mark.parametrize("phase", ["stream", "hold"])
def test_capacity_matched_control_cannot_be_dropped(phase):
    cells = counts()
    assert check_gates(cells) == summarize(cells)
    assert summarize(cells)["dual64"]["passed"]
    cells[phase]["dual64"]["1"]["k64"] += 1
    outcome = summarize(cells)
    assert outcome == check_gates(cells)
    assert not outcome["dual64"]["passed"] and outcome["native"]["passed"]
    gates = outcome["dual64"][phase]["tests"]
    assert gates["same48"] and not gates["same64"] and gates["own64"]


def test_a_single_extra_check_fails_the_budget():
    cells = counts()
    cells["cost"]["dual64"]["queries"] += 1
    assert check_gates(cells) == summarize(cells)
    assert not summarize(cells)["dual64"]["passed"]


def test_person_weighting_cannot_be_replaced_by_aggregate_hits():
    cells = counts()
    cells["stream"]["dual64"]["1"]["pick"] -= 1100
    cells["stream"]["dual64"]["2"]["pick"] += 1101
    v = summarize(cells)
    assert v == check_gates(cells)
    assert v["dual64"]["stream"]["tests"]["own64"]
    assert not v["dual64"]["stream"]["tests"]["floor"]
    assert not v["dual64"]["passed"]
