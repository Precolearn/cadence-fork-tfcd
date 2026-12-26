"""A policy must issue the action it charges. Labels are visible only on the next step."""

import hashlib
import sys
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_proposal_effect as c
import proposal_effect_scores as s

from tfcd.artifacts import fixture


@pytest.fixture(scope="module")
def libraries():
    with TemporaryDirectory() as tmp:
        yield s.library(Path(tmp)), c.alternate(Path(tmp))


def test_state_dependent_advice_can_reverse_the_best_first_choice():
    # H always misses. After an early take, D misses together with H.
    for n in (2, 3):
        achieved = {}
        for plan in product((0, 1), repeat=n):
            quality = [1] + [1 - plan[0]] * (n - 1)
            achieved[plan] = sum(x * y for x, y in zip(quality, plan, strict=True))
        assert sum([1] * n) > max(achieved.values()) == n - 1
        if n == 3:
            assert max(k[0] for k, v in achieved.items() if v == 2) == 0


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("key", [41, 73, 127])
def test_every_choice_matches_the_prefix_rule(split, key):
    rng = np.random.default_rng(key)
    y = rng.integers(0, 2, 680)
    d = y ^ (rng.uniform(size=680) > 0.7)
    h = y ^ (rng.uniform(size=680) > 0.8)
    d[24:60] = y[24:60]
    owners = rng.integers(0, 5, 680)
    policy = s.AdvicePolicy(owners, None, split)
    actions = []
    for t in range(680):
        z = policy.choose(t, int(d[t]), int(h[t]))
        actions.append(z)
        policy.receive(t, int(z == y[t]))
    assert actions[60:] == c.decide(d[24:], h, y, owners, split).tolist()
    assert min(policy.balance.values(), default=0) >= -1
    assert policy.previous is None


def test_agreement_is_not_evidence_of_superiority():
    d = np.arange(680) % 2
    h = d.copy()
    h[60] = 1 - h[60]
    p = np.zeros(680, int)
    assert c.decide(d[24:], h, d, p, True)[0] == h[60]
    assert c.decide(d[24:], h, d, p, False)[0] == d[60]


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_counterfactuals_are_scored_on_their_own_history(libraries, seed):
    before, after = libraries
    models, inputs, labels = fixture()
    x = inputs[seed]
    y = labels[seed].astype(int)
    m = models[seed]
    owners = np.arange(680) % 4
    a, b = hashlib.sha256(), hashlib.sha256()
    report = s.panel(before, m, x, y, owners, [160, 300, 420, 560], a)
    check = c.check_one(after, m, x, y, owners, report, True, b)
    assert report == check and a.digest() == b.digest()
    for name, row in report["arms"].items():
        if not name.startswith("live"):
            assert row["native"] == row["home"] == [*row["values"][:2], 0, 0]


def test_future_cannot_change_freeze(libraries):
    model, x, y = fixture()
    base = y[0].astype(int)
    changed = base.copy()
    changed[24:] ^= 1
    assert s.early(libraries[0], model[0], x[0], base) == s.early(libraries[0], model[0], x[0], changed)


def test_honest_receipts_must_match_issue_order():
    p = s.AdvicePolicy([0] * 680, None, True)
    p.choose(24, 0, 1)
    with pytest.raises(RuntimeError, match="unsettled"):
        p.choose(25, 1, 0)
    with pytest.raises(RuntimeError, match="receipt"):
        p.receive(25, 1)


def test_alarm_cutoff_at_first_and_final_eligible_steps():
    a = np.arange(656) % 2
    y = np.arange(680) % 2
    for when in (1, 42, 43):
        y[24:] = a
        y[160 + when - 8 :] ^= 1
        stats = c.bells(a, y, True)
        assert stats[5][0] == 160 + when
        assert stats[2] == int(when <= 42)
        assert stats[4] == int(when > 42)
