"""The prefix constraint must survive the next feedback and all remaining disagreements."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_dual_floor as independent
import dual_floor_scores as policy


@pytest.mark.parametrize("margin", [1, 2])
def test_with_adversarial_receipts(margin):
    for e, d, p, left in product(range(-1, 5), range(-2, 4), range(-1, 3), range(9)):
        assert independent.game(e, d, p, left, margin) == independent.future(e, d, left, margin)


@pytest.mark.parametrize("mode", list("STGB"))
def test_each_permitted_disagreement_against_both_outcomes(mode):
    for e, d, split, active, left, h in product(
        range(-1, 5), range(-2, 4), (0, 1), (False, True), range(13), (0, 1)
    ):
        if (split and (not active or e < 0)) or (not active and e != 0):
            continue
        r = h ^ split
        assert policy.permits(mode, e, d, bool(split), left, active) == independent.may(
            mode, e, d, h, r, 1 - r, left, active
        )


def test_identical_action_and_opposite_right_to_try():
    assert policy.permits("S", 0, 0, False, 500, False)
    assert not policy.permits("T", 0, 0, False, 500, False)
    assert not policy.permits("S", -1, 0, False, 500, True)
    assert policy.permits("B", -1, 0, False, 500, True)
    assert not policy.permits("S", 0, 0, False, 1, True)
    assert policy.permits("S", 0, 0, True, 1, True)
    with pytest.raises(RuntimeError, match="inactive"):
        policy.permits("S", -1, 0, True, 1, True)


@pytest.mark.parametrize("lead", range(9))
def test_one_missing_certificate_forces_a_loss(lead):
    assert policy.permits("S", lead, 0, False, lead, True)
    assert not policy.permits("S", lead, 0, False, lead + 1, True)
    assert policy.permits("G", lead, 0, False, lead + 1, True)
    # Lose once against both. R can still lose lead+1 times before stopping.
    e, d = lead, -1
    for left in range(lead, 0, -1):
        assert independent.future(e, d, left, 1)
        assert not independent.future(e, d, left + 1, 1)
        assert not policy.permits("S", e, d, True, left - 1, True)
        e -= 1
    assert independent.future(e, d, 0, 1)
    for action in (0, 1):
        assert not independent.may("G", e, d, 0, 1, action, 0, True)


def test_greedy_trap_and_delayed_settlement():
    h = np.zeros(596, int)
    r = h.copy()
    p = h.copy()
    r[1] = 1
    p[0] = 1
    ids = h.copy()
    truth = h.copy()
    g, stats = independent.contrast("G", h, r, p, truth, ids, True)
    assert tuple(g[:2]) == (1, 1)
    assert stats["stuck"] >= 1 and int((g == truth).sum()) == 594
    for key in ("S", "T"):
        a, stats = independent.contrast(key, h, r, p, truth, ids, True)
        assert np.array_equal(r, a) and not stats["stuck"]
    b, _ = independent.contrast("B", h, r, p, truth, ids, True)
    assert int((b == truth).sum()) == 594


def test_current_truth_is_not_a_choice_input():
    x = np.random.default_rng(211).normal(size=(680, 4))
    ids = np.arange(680) % 3
    donor = x[:24] * 1.1
    z = (x[:, 0] > 0.0).astype(int)

    def trial(y):
        a = policy.Dual("S", x, ids, donor, z[:24])
        out = []
        for i, label in enumerate(y):
            decision = a.choose(i, 0, 0)
            assert len(a.steps) == i
            out.append(decision)
            a.receive(i, int(decision == label))
        return out, a

    for j in (0, 47, 83, 84, 300, 678):
        other = z.copy()
        other[j:] ^= 1
        original, a = trial(z)
        changed, b = trial(other)
        assert original[: j + 1] == changed[: j + 1]
        assert a.r.truth == z[:48].tolist() and b.p.truth == other[:48].tolist()
        with pytest.raises(RuntimeError, match="unpaired"):
            a.receive(679, 1)


def test_real_warmup_and_two_sealing_orders(tmp_path):
    rng = np.random.default_rng(302)
    x = rng.normal(size=(680, 4))
    x /= np.linalg.norm(x, axis=1)[:, None]
    base = (x[:, 0] > 0.0).astype(int)
    ids = np.arange(680) % 9
    stream = (x, base, ids, np.arange(9))
    cuts = np.array([160, 300, 420, 560])
    models = policy.fixture()[0][:1]
    both = (stream, stream)
    first = independent.cell(independent.alternate(tmp_path), models, [(cuts, both)], 0, "all", 1337)
    ref = dict(home=first["home"], knn=first["knn"], methods=first["compare"], versus=first["compare"])
    actual = policy.panel(policy.library(tmp_path), models, [(both, cuts)], 0, "all", ref)
    assert first == actual
