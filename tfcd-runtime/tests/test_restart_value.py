"""Check causality of recent evidence, fresh starts, tie handling and strict thresholds."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_restart_value as audit
import restart_value_eval as study

from tfcd.artifacts import fixture
from tfcd.solver import LIBRARY


def test_only_settled_history_changes_the_choice():
    a = np.ones(7, int)
    h = 1 - a
    reports = a.copy()
    x, s = study.choices(a, h, reports, [False] * 7)
    assert s.tolist() == [0, 1, 2, 3, 3, 3, 3]
    assert x.tolist()[:4] == [[0, 0], [1, 0], [1, 0], [1, 1]]
    reports[3:] = 0
    new, t = study.choices(a, h, reports, [False] * 7)
    assert t.tolist() == [0, 1, 2, 3, 1, -1, -3]
    assert np.array_equal(x[:4], new[:4])


@pytest.mark.parametrize("force", range(7))
def test_hard_fallback_wins_and_resets_context(force):
    flags = np.arange(7) == force
    a = np.ones(7, int)
    p, margin = study.choices(a, 1 - a, a, flags)
    assert p[force].tolist() == [0, 0]
    assert margin[force] == 0
    if force < 6:
        assert margin[force + 1] == 0


def test_agreements_still_occupy_one_step():
    a = np.ones(5, int)
    h = np.array([0, 1, 1, 1, 0])
    p, m = study.choices(a, h, a, [False] * 5)
    assert m.tolist() == [0, 1, 1, 1, 0]
    assert p[-1].tolist() == [0, 0]


@pytest.mark.parametrize("length", [0, 1, 2, 4, 5, 10, 47, 48])
def test_equal_distances_and_most_recent_label(length):
    memory = study.Knn()
    for j in range(length):
        memory.mem.append((np.array([0.0, 0.0, 0.0, 1.0]), j % 2))
    guess = memory.act(np.zeros(4))[0]
    assert audit.nearest(np.zeros(4), memory.mem) == guess
    if length in (2, 4, 10, 48):
        assert guess == 1


def test_raw_fresh_record_matches_action_order():
    m, x, y = fixture()
    tape = study.blank(m[0], x[0, -120:], y[0, -120:], "replay", LIBRARY)
    issued, local, boot = study.columns(tape)
    assert len(tape) == 192 * 120
    assert boot.tolist() == [1, 1] + [0] * 118
    assert issued[:2].tolist() == local[:2].tolist()
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        study.unpack(bytearray(tape))


@pytest.mark.parametrize("k", range(6))
def test_seven_value_cap_checked_by_enumeration(k):
    rng = np.random.default_rng(1140 + k)
    rows = []
    alt = []
    for _ in range(20):
        truth = rng.integers(2, size=120)
        h = rng.integers(2, size=120)
        a = rng.integers(2, size=120)
        margin = rng.integers(-3, 4, size=120)
        hit = [0] * 8
        hit[0] = int(np.sum(a == truth))
        hit[1] = int(np.sum(a == 1))
        hit[2] = int(np.sum(h == truth))
        hit[6] = int(np.sum(np.where(margin > 0, a, h) == truth))
        hit[7] = int(np.sum(np.where(margin > 2, a, h) == truth))
        splits = [[0, 0] for _ in range(7)]
        same = [0, 0]
        for act, back, y, v in zip(a, h, truth, margin, strict=True):
            by_outcome = same if act == back else splits[3 + v]
            by_outcome[int(act != y)] += 1
        rows.append(dict(hits=hit, early=hit, later=hit, splits=splits, same=same))
        alt.append((hit, hit, hit, same, splits))
    assert study.combine(rows) == audit.recount(alt)
    ceiling = study.combine(rows)["ceiling"]
    scores = study.combine(rows)["hits"]
    assert ceiling >= max(scores[0], scores[2], scores[6], scores[7])
