"""No future outcome may pay for today's choice."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_realized_reserve as audit
import realized_reserve_scores as study
from realized_reserve_eval import fallback


@pytest.mark.parametrize("a", [0, 1, 7, 19, 20])
def test_one_adversarial_deletion_is_exact_for_all_five_step_words(a):
    # 0/1 = H failed/succeeded. 2/3 = C failed/succeeded. 4/5 = H/C still pending.
    for seq in product(range(6), repeat=5):
        h = seq.count(1)
        wins = seq.count(3)
        issued = sum(v in (2, 3, 5) for v in seq)
        possible = [None] + [i for i, s in enumerate(seq) if s < 4]
        values = []
        for bad in possible:
            signs = [s ^ (i == bad) for i, s in enumerate(seq)]
            chosen = sum(v in (1, 3) for v in signs)
            local = sum(v in (1, 2, 5) for v in signs)
            values.append(20 * (1 + chosen) - (20 - a) * local)
        assert study.balance(1, a, h, issued, wins, 1) == min(values)


@pytest.mark.parametrize("rule", study.POLICIES)
@pytest.mark.parametrize("seed", [4, 26, 233, 1098])
def test_prefixes_match_visible_time_and_personal_origin(rule, seed):
    rng = np.random.default_rng(seed)
    n = 180
    offers = [63, 74, 79, 80, 81, 85, 94, 95, 124, 126, 131, 152, 160, 176]
    owners = rng.integers(1, 4, size=n)
    shown = rng.random(n) > 0.18
    picks = study.decide(offers, owners, shown, rule)
    ref = audit.check_rule(rule, offers, owners, shown)
    assert np.array_equal(picks, ref[offers])
    lag = study.POLICIES[rule][2]
    for k, t in enumerate(offers):
        after = shown.copy()
        after[t - lag + 1 :] = ~after[t - lag + 1 :]
        assert study.decide(offers, owners, after, rule)[: k + 1] == picks[: k + 1]
        assert study.decide(offers[: k + 1], owners, shown, rule) == picks[: k + 1]
    actual = shown.copy()
    actual[rng.integers(60, n)] ^= True
    assert study.realized(np.flatnonzero(ref), owners, actual, shown, rule) == audit.floors(
        rule, ref, actual, shown, owners
    )


def test_no_credit_before_twenty_visible_wins_or_from_warmup():
    one = np.ones(160, dtype=bool)
    owner = np.ones(160, dtype=int)
    for trial in (60, 78, 79, 80, 81):
        assert study.decide([trial], owner, one, "zero") == [False]
        assert study.decide([trial], owner, one, "relative") == [trial >= 80]
        assert study.decide([trial], owner, one, "lag8") == [False]
        assert study.decide([trial], owner, one, "admitted") == [False]
    assert study.decide([87], owner, one, "lag8") == [True]
    owner[80] = 2
    assert study.decide([80], owner, one, "owner") == [False]


def test_old_margin_can_hide_a_recent_mistake():
    owner = np.ones(150, dtype=int)
    shown = np.arange(150) < 91
    assert study.decide([143], owner, shown, "relative") == [True]
    assert study.decide([143], owner, shown, "recent42") == [False]
    assert study.decide([143], owner, shown, "recent80") == [True]


def test_accepting_a_wrong_success_can_overdraw_while_robust_first_loan_stops():
    person = np.ones(85, dtype=int)
    shown = np.ones(85, dtype=bool)
    shown[60] = False
    actual = np.ones(85, dtype=bool)
    assert study.decide([60, 61, 62], person, shown, "one") == [True, False, False]
    assert study.decide([60, 61, 62], person, shown, "trust") == [True, True, True]
    z = study.realized([60, 61, 62], person, actual, shown, "trust")
    assert z[0] == 1 and z[6] == -40 and z[7] == -40


def test_loan_may_harm_a_different_owner_with_a_pooled_balance():
    identities = np.ones(96, dtype=int)
    identities[90] = 2
    seen = np.ones(96, dtype=bool)
    assert study.decide([90], identities, seen, "relative") == [True]
    assert study.decide([90], identities, seen, "owner") == [False]
    assert study.realized([90], identities, seen, seen, "relative")[-2:] == [1, -19]


def test_full_geometry_ignores_current_and_future_label_bits():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(48, 4))
    y = rng.integers(0, 2, size=(8, 48), dtype="u1")
    h = fallback(x, y)
    assert not h[:, 0].any()
    for t in (1, 2, 22, 24, 26, 45):
        flip = y.copy()
        flip[:, t:] ^= 1
        assert np.array_equal(h[:, : t + 1], fallback(x, flip)[:, : t + 1])


@pytest.mark.parametrize(
    "args", [(0, 1, 0, 1, 2, 1), (0, 1, -1, 6, 0, 1), (0, 1, 2, 1, 1, 3), (0, 21, 0, 0, 0, 1)]
)
def test_invalid_counts(args):
    with pytest.raises(RuntimeError):
        study.balance(*args)
