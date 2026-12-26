"""Finite domain exclusion, frozen memory swaps, signed neighbors and source slots."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import itertools
import json
import math

import check_switch_outage as audit
import outage_diagnosis as probe
import switch_outage_scores as score
from check_bank_count import HOT


@pytest.fixture(scope="module")
def record():
    return json.loads((audit.ROOT / "research/evidence/switch-outage.json").read_bytes())


@pytest.mark.parametrize("subset", [[], [[0.2, 1.0]], [[0.5, 0.5]], [[0.6, 0.7], [0.75, 1.0]]])
def test_no_skipped_singletons_in_previous_valid_ranges(subset):
    rows = {"s": {"fixed": [[0.2, score.STOP, 0, -1]]}}
    assert score.partition(rows, subset)["both"] == subset


def test_losing_order_excludes_only_its_own_interval():
    rows = {"one": {"fixed": [[0.2, 0.7, 0, 14], [0.7, 0.8, -1, 99], [0.8, score.STOP, 5, -3]]}}
    values = score.partition(rows, [[0.6, 0.9]])
    assert values["both"] == [[0.6, math.nextafter(0.7, 0.0)], [0.8, 0.9]]
    assert values["by_order"]["one"]["fixed"] == [3, -1, 5, -1]


@pytest.mark.parametrize("ring,read,weight", list(itertools.product([0, 1], repeat=3)))
def test_cube_sign_and_single_score(record, ring, read, weight):
    full = record["mechanism"]["cube"]
    item = full[f"{ring}{read}{weight}"]
    assert item["missed"] == ([621] if ring else [])
    v, w, a, b, c, d, f, g = item["parts"]
    assert v + a + c == f and w + b + d == g and g - f == item["margin"]
    assert b - a > 0 and d - c < 0
    assert (g > f) == (ring == 0)
    assert item["neighbors"] == full[f"{ring}{1 - read}{weight}"]["neighbors"]
    assert [v, w] == full[f"{ring}00"]["parts"][:2]
    assert [c, d] == full[f"00{weight}"]["parts"][4:6]
    assert [a, b] == full[f"0{read}{weight}"]["parts"][2:4]


def test_shifting_one_receipt_changes_the_voters_not_by_eviction(record):
    states = record["mechanism"]["states"]
    for n, state in enumerate(states):
        assert state["chosen"] == 0 and state["hits"] == [680 - n, 0]
        banks = state["history"]
        assert all(len(b) < 96 for b in banks)
        assert [j[:2] for j in banks[1 - n] if j[0] == 161] == [[161, 170 - n]]
        assert 7 in [j[0] for j in banks[0]]
        observed = record["mechanism"]["cube"][str(n) * 3]["neighbors"]
        assert all(v[-1] == 1 for v in observed)
        assert all(banks[0][s][0] == j and banks[0][s][-1] == signed for s, j, signed, *_ in observed)
        assert [v[1] for v in observed] == ([161, 417, 13] if n else [417, 13, 7])


def test_single_failure_is_sufficient_for_exclusion(record):
    late = record["late"]
    assert late["count"] == 244
    assert late["failures"] == [[0.2, score.STOP, 8, 29, 29, 29, 29, 0, 0, 0, 0, -1]]
    assert record["margins"]["both"] and not late["remaining"] and not record["admitted"]


@pytest.mark.parametrize("ctx", [0, 1])
@pytest.mark.parametrize("similarity", [0.699999, 0.7, math.nextafter(0.7, 1.0), 0.9, 1.0])
def test_cutoff_and_stable_order_of_ties(ctx, similarity):
    words = np.zeros(HOT + 2 * 482, "<u8")
    start = HOT + ctx * 482
    words[start : start + 2] = [4, 4]
    for i, label in enumerate((-2, 1, 1, 2)):
        pos = start + 2 + 5 * i
        words[pos : pos + 4].view("<f8")[:] = [similarity, 0.0, 0.0, 0.0]
        words[pos + 4] = 2 + label
    q = np.zeros((680, 16))
    q[:, 0] = 1.0
    sources = [15, 11, 18, 5]
    info, tally = probe.votes(words, ctx, q[621, :4], sources)
    extra, values = audit.local(words, ctx, q, sources)
    assert extra == info and values[621].tolist() == tally
    assert [v[1] for v in info] == (sources[:3] if similarity > 0.7 else [])
    assert all(v[-1] == 4 for v in info)
    assert tally[1] <= 0 <= tally[0]
