"""Small exhaustive checks of the step from three decisions to five verification choices."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from selective_check_eval import optimal, prices, upgrade


def synth(seed, width):
    rng = np.random.default_rng(seed)
    data = []
    for _ in range(2):
        wins = rng.integers(0, 4, size=(width, 3))
        losses = rng.integers(0, 3, size=(width, 3))
        matrix = np.stack((np.zeros_like(wins), wins - losses, wins), axis=1)
        limits = np.maximum(0, (wins - losses).sum(0))
        signs = np.stack((losses.T > 0, wins.T > 0), axis=2).astype(int)
        data.append((matrix, limits, signs, (wins + losses).sum(1), wins.sum(1)))
    return data


def enumerate_votes(blocks):
    width = len(blocks[0][3])
    best = [None, None]
    relaxed = [None, None]
    for actions in itertools.product(range(5), repeat=width):
        expense = 0
        over = []
        for mat, required, loss, sizes, wins in blocks:
            clean = sum(mat[j, min(a, 2)] for j, a in enumerate(actions))
            amount = sum((0, 0, n, n + w, 2 * n)[a] for a, n, w in zip(actions, sizes, wins, strict=True))
            if np.any(clean < required):
                break
            affordable = True
            extra = False
            for j, a in enumerate(actions):
                for sign in (0, 1):
                    if (a == 2 or (a == 3 and sign)) and np.any(clean - loss[:, j, sign] < required):
                        affordable = False
                if (a == 3 and sizes[j] > wins[j]) or (a == 4 and sizes[j]):
                    extra = True
            over.append(int(amount) + int(extra) - int(sum(sizes)))
            if not affordable:
                break
            expense += int(amount)
        else:
            code = sum(min(a, 2) * 3**j for j, a in enumerate(actions))
            plan = [expense, code, list(actions)]
            for mode in (0, 1):
                if mode and 1 in actions:
                    continue
                candidate = [max(over), *plan]
                if relaxed[mode] is None or candidate < relaxed[mode]:
                    relaxed[mode] = candidate
                if max(over) <= 0 and (best[mode] is None or plan < best[mode]):
                    best[mode] = plan
    return best, relaxed


@pytest.mark.parametrize("seed", range(12))
def test_enumerated(seed):
    blocks = synth(seed, 4)
    result, extra = optimal(blocks, chunk=3)
    assert (list(result["choices"].values()), list(extra.values())) == enumerate_votes(blocks)


def test_charge_extra_for_only_one_error():
    protected = np.array([[0, 1, 2, 3, 4]])
    blocks = [(None, None, None, np.array([1, 5, 4, 2, 3]), np.array([1, 0, 2, 1, 3]))]
    cost, ok = prices(protected, blocks)
    assert (cost.tolist(), ok.tolist()) == ([13], [-1])
    blocks[0][3][1] = 3
    assert prices(protected, blocks)[1].tolist() == [1]


def test_winning_position_can_need_majority():
    table = np.array([[2, 2, 2]])
    target = np.array([1, 0])
    mat = np.zeros((3, 3, 2), dtype=int)
    mat[0, 2, 0] = 1
    loss = np.zeros((2, 3, 2), dtype=int)
    loss[0, 0, 1] = loss[1, 1, 0] = 1
    block = (mat, target, loss, None, None)
    assert upgrade(table, [block]).tolist() == [[4, 3, 2]]
