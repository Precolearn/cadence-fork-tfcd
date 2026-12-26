"""Guard against accidental credit refresh, self-confirmation and future replies."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fractions import Fraction
from hashlib import sha256
from itertools import product

import check_person_chain as check
import person_chain_scores as chain
from person_chain_eval import STARTS, TEST

HOT = [[9, 10]] * 16
MILD = [[2, 3]] * 16


def session(events):
    tape = [[1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 2] for _ in range(680)]
    for when, owner, success in events:
        tape[when][0] = owner
        tape[when][1] = 1
        tape[when][-1] = success
    return tape


def test_nonoverlap():
    assert len(set(STARTS)) == 192 and STARTS[:64] == tuple(TEST)
    assert STARTS[64:] == tuple(range(2027950101, 2027962901, 100))


@pytest.mark.parametrize("rule", chain.ARMS)
def test_live_and_restored_actions(rule):
    rng = np.random.default_rng(640)
    scenes = []
    for _ in range(8):
        times = rng.choice(np.arange(64, 676), 184, replace=False)
        scenes.append(
            session([(int(t), int(rng.integers(1, 6)), int(rng.random() < 0.73)) for t in times])
        )
    prior = [HOT, MILD, HOT]
    direct = chain.chain(scenes, rule, prior, 2, 1, False)
    assert direct == chain.chain(scenes, rule, prior, 2, 1, True)
    assert direct[:3] == check.audit(scenes, rule, prior, 2, 1)[:3]


@pytest.mark.parametrize("pos", range(4))
def test_checkpoint_bound_to_identity(pos):
    key = [6, 1, "A", 5]
    token = chain.encode(*key, [0] * 31)
    key[pos] = [7, 2, "L", 6][pos]
    with pytest.raises(RuntimeError, match="wrong checkpoint"):
        chain.restore(token, *key)


@pytest.mark.parametrize("bad", (-2, -3, -32, 33, 100))
def test_bad_checkpoint(bad):
    key = [6, 1, "V", 0]
    token = chain.encode(*key, [bad, bad] + [0] * 29)
    with pytest.raises(RuntimeError, match="invalid credit"):
        chain.restore(token, *key)


@pytest.mark.parametrize("n", range(9))
def test_only_strict_support(n):
    for w in range(n + 1):
        high = Fraction(1 + w, 2 + n) > Fraction(3, 4)
        for count in range(5):
            for recent in product([0, 1], repeat=count):
                enough = count >= 2 and sum(recent) > count - sum(recent)
                for arm, flag in zip(
                    "EHVAFM",
                    (enough, high, enough or high, enough and high, enough or high, enough or high),
                    strict=True,
                ):
                    assert chain.guard(arm, True, recent, [w, n], 0) == flag
                    assert chain.guard(arm, False, recent, [w, n], 0)


def test_one_loss_cannot_restart_at_next_session():
    histories = [session([(675, 4, 0)])] * 8
    reset = chain.chain(histories, "L", [HOT], 9, 2, True)
    carried = chain.chain(histories, "C", [HOT], 9, 2, True)
    assert reset[1][0] == reset[1][4] == -8
    assert carried[1][0] == carried[1][4] == -1
    assert carried[0][9:12] == [7, 7, 0]


def test_closed_person_cannot_use_others_credit():
    history = session([(64, 3, 1), (69, 4, 1)])
    before = [2, 0, 3, -1] + [0] * 27
    after, result = chain.act(history, before, "C", [HOT], sha256())
    assert after[3] == -1 and after[4] == 1 and result[9:11] == [1, 1]


@pytest.mark.parametrize("wait", range(1, 9))
def test_first_loan_condition_waits_for_maturity(wait):
    data = session([(68, 3, 1), (73, 3, 1), (73 + wait, 3, 0)])
    _, row = chain.act(data, [0] * 31, "E", [MILD], sha256())
    assert row[1] == int(wait >= 5)


@pytest.mark.parametrize("rule", "CEHVARUGFM")
def test_same_or_hidden_evidence_never_counts_as_credit(rule):
    data = session([(64 + j, 1, 1) for j in range(180)])
    for v in data:
        v[4:7] = [v[3]] * 3
    assert chain.act(data, [0] * 31, rule, [HOT] * 3, sha256())[1] == [0] * 16
    before = [-1, -1] + [0] * 29
    after, stats = chain.act(
        session([(64 + j, 1, 1) for j in range(180)]), before, rule, [HOT] * 3, sha256()
    )
    assert after == before and stats[9] == 180 and stats[1] == 0


@pytest.mark.parametrize("owner", (1, 2, 30))
def test_simultaneous_prefix_requirements(owner):
    data = session([(70 + 8 * j, owner, 1) for j in range(71)])
    for history in product((0, 1), repeat=5):
        for j, y in enumerate(history):
            data[70 + 8 * j][-1] = y
        result, row = chain.act(data, [0] * 31, "C", [HOT], sha256())
        assert result[0] == result[owner] and min(row[4:8]) >= -1 and row[1] <= 32
