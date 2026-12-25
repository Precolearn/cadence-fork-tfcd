"""Frozen repetitions, neighbor ties and individual score decomposition."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_confirmation_repeat import NAMES, judge, recount
from confirmation_repeat_eval import COLUMNS, PHASES, ledger, neighbors, passed, predict
from context_lock_eval import run_knn
from switch_direction_eval import route


@pytest.mark.parametrize("seed", [6, 183, 977])
@pytest.mark.parametrize("size", [48, 64])
def test_nearest_queries_match_reference_including_equal_distances(seed, size):
    rng = np.random.default_rng(seed)
    x = rng.integers(-1, 2, size=(110, 4)).astype(float)
    y = rng.integers(2, size=len(x))
    selected = neighbors(x, size)
    assert (selected < np.arange(len(x))[:, None]).all()
    assert "".join(map(str, predict(selected, y).astype(int))) == run_knn(x, y, x[:0], size)["action"]


def test_recent_tie_and_capacity():
    x = np.zeros((100, 4))
    y = np.arange(100) % 2
    ids = neighbors(x, 48)
    assert list(ids[-1]) == [98, 97, 96, 95, 94]
    assert predict(ids, y)[:5].tolist() == [False, False, True, False, True]
    y[0:40] = 1
    assert not predict(ids, y)[-1]


@pytest.mark.parametrize("seed", [3, 31, 81])
def test_full_score_partition_and_independent_counts(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(120, 4))
    a, h, c, m, truth, shown = rng.integers(2, size=(6, len(x)))
    ctx = np.arange(len(x)) // 12
    a[:2] = h[:2]
    out = route(ctx, a, h, c, m, shown)
    refs = [run_knn(x, shown, x[:0], k)["action"] for k in (48, 64)]
    credit, stats = ledger(out, truth, shown, [neighbors(x, k) for k in (48, 64)])
    raw, counts = recount(out.tolist(), truth.tolist(), shown.tolist(), refs)
    assert raw == credit.tobytes() and counts == stats.tobytes()
    assert list(COLUMNS) == NAMES
    assert (stats[:, 12] == stats[:, 13:].sum(1)).all()
    delta = stats.astype(int)
    assert (delta[:, 5] - delta[:, 2] == delta[:, 15] - delta[:, 14]).all()


def test_current_and_future_feedback_cannot_move_earlier_neighbor_votes():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(130, 4))
    target = rng.integers(2, size=len(x))
    for size in (48, 64):
        ids = neighbors(x, size)
        full = predict(ids, target)
        for j in (0, 1, 2, 31, 48, 64, 99):
            changed = target.copy()
            changed[j:] ^= 1
            assert np.array_equal(full[: j + 1], predict(ids, changed)[: j + 1])


def test_one_small_loss_fails_and_exact_tie_on_return_is_not_a_benefit():
    groups = {k: [42] * len(COLUMNS) for k in PHASES}
    assert not any(passed(groups).values())
    groups["aligned"][5] += 1
    assert passed(groups)["specific"]
    groups["fault"][7] += 1
    assert passed(groups) == judge(groups)
    assert passed(groups)["CH"] and not passed(groups)["specific"]
    groups["fixed"][5] -= 1
    assert not passed(groups)["CH"]
