"""Behavioural controls for the matched order experiment."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_matched_order as other
import matched_order_scores as study


@pytest.mark.parametrize("size", [20, 30, 40, 41, 75])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_membership_and_both_kinds_of_order(size, mode):
    rng = np.random.default_rng([size, mode])
    raw = list(range(size))
    draw = raw[::-1] if mode == 0 else rng.permutation(size).tolist()
    y = [p % 2 if mode != 1 else 0 for p in raw]
    common = set(raw[20:]) & set(draw[20:])
    table = list(study.orderings(draw, raw, y))
    assert table == list(other.mixed(draw, raw, y))[2:]
    for k, seq in enumerate(table):
        head = (raw if k & 8 else draw)[:20]
        assert seq[:20] == sorted(head, key=(raw if k & 4 else draw).index)
        tail = seq[20:]
        assert set(tail) == common and len(tail) == len(common)
        assert [y[i] for i in tail] == [y[i] for i in (raw if k & 2 else draw) if i in common]
        for label in (0, 1):
            assert [i for i in tail if y[i] == label] == [
                i for i in (raw if k & 1 else draw) if i in common and y[i] == label
            ]


@pytest.mark.parametrize("size", range(9))
def test_all_short_gains_against_masks(size):
    for gains in product((0, 1, -1), repeat=size):
        y = [int(g > 0) for g in gains]
        c = [int(g != 0) for g in gains]
        row, net, chosen = study.process(y, [0] * size, c)

        def word(a):
            return sum(v << j for j, v in enumerate(a))

        assert (row, word(chosen)) == other.split_scores(size, word(y), word(c))
        assert net == [g * b for g, b in zip(gains, chosen, strict=True)]


def test_no_first_failure_before_receipt():
    row, _, _ = study.process([0, 1, 1, 1, 1, 1], [0] * 6, [1] * 6)
    assert row[:6] == [4, -1, 4, 1, 0, 1]


@pytest.mark.parametrize("coalition", range(16))
def test_all_binary_interactions(coalition):
    key = coalition
    v = [int(i & key == key) for i in range(16)]
    p = study.decompose(v)
    assert p == other.shares(v)
    assert p[:4] == [24 // key.bit_count() if j & key else 0 for j in (8, 4, 2, 1)]


def test_filter_precedes_the_warm_set():
    row = list(range(64))
    assert study.separate(row, [(i, i + 1) for i in row]) == row[::2]


@pytest.mark.parametrize("tag", ["all", "unique"])
def test_native_order_cost_on_the_same_questions(tag):
    report = json.loads((study.ROOT / "research/evidence/matched-order.json").read_bytes())
    assert report["protocol"] == study.PLAN
    key = "native/" + tag
    total = report["totals"][key]
    assert total["bridge"] == ([-5048, -735, 679, -4992] if tag == "all" else [-2156, -635, -44, -1477])
    assert total["shares"][0][6] < 0 < total["shares"][0][7]
    people = [v["paired"] for k, v in report["people"].items() if k.startswith(key + "/")]
    assert len(people) == 9
    assert np.array_equal(np.sum(people, axis=0), total["paired"])
    for table in people:
        assert len({tuple(a[:4]) for a in table}) == 1
        for j in (0, 12):
            assert table[j][5] > table[j + 3][5]
            assert table[j][14] == table[j + 3][14]
