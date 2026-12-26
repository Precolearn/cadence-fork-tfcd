"""Exhaustively compare sequential switching against crossing times on short sequences."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cascade_order_scores as policy
import check_cascade_order as independent


def run(ids, h, a, b, y):
    c = policy.Transfer()
    issued = []
    for person, v, f, g, z in zip(ids, h, a, b, y, strict=True):
        issued.append(c.step(person, v, f, g))
        c.settle(z)
    return issued, c


@pytest.mark.parametrize("ids", [[0, 0, 0], [1, 2, 1], [1, 2, 3]])
def test_receipt_prefixes_and_first_passages(ids):
    for bits in product((0, 1), repeat=9):
        # Complementing all three answers and the truth together preserves every ledger.
        h = np.array([0, 1, 0])
        a, b, y = np.array(bits).reshape(3, 3) ^ h
        args = (np.asarray(ids), h, a, b, y)
        expected, counts = independent.passages(*args)
        actual, book = run(*args)
        assert expected.tolist() == actual
        assert {k: book.stats[k] for k in counts} == counts
        assert min(book.home.values()) >= -1


@pytest.mark.parametrize("tail", [0, 1, 7, 595])
def test_stopping_can_miss_unbounded_future_wins(tail):
    ids = [8] * (1 + tail)
    h = [0] * (1 + tail)
    a = [1, *h[1:]]
    b = [0] + [1] * tail
    pred, cash = run(ids, h, a, b, b)
    assert pred == a and sum(v != t for v, t in zip(pred, b, strict=True)) == tail + 1
    assert cash.stats["stopped"] == cash.stats["handed"] == 1
    assert cash.stats["after"] == 0 and cash.home[8] == -1
    mirror, cash = run(ids, h, b, a, b)
    assert mirror == b and not cash.stats["stopped"]


def test_receipt_pairing_and_personal_handoff():
    c = policy.Transfer()
    with pytest.raises(RuntimeError, match="missing"):
        c.settle(0)
    assert c.step(2, 0, 0, 1) == 0
    with pytest.raises(RuntimeError, match="unsettled"):
        c.step(1, 0, 0, 1)
    c.settle(1)
    assert c.step(1, 0, 0, 1) == 0
    c.settle(0)
    assert c.step(2, 0, 0, 1) == 1
    c.settle(1)
    assert c.stats["handed"] == 1 and c.stats["after"] == 1 and not c.stats["stopped"]


@pytest.mark.parametrize("key", policy.ARMS)
def test_do_not_consult_current_or_later_receipts(key):
    x = np.random.default_rng(211).normal(size=(680, 4))
    ids = np.arange(680) % 3
    donor = x[:24] * 1.1
    z = (x[:, 0] > 0.0).astype(int)

    def trial(y):
        a = policy.Cascade(key, x, ids, donor, z[:24])
        out = []
        for i, label in enumerate(y):
            decision = a.choose(i, 0, 0)
            out.append(decision)
            a.receive(i, int(decision == label))
        return out, a

    original, a = trial(z)
    for j in (0, 23, 47, 83, 84, 300, 678):
        other = z.copy()
        other[j:] ^= 1
        changed, b = trial(other)
        assert original[: j + 1] == changed[: j + 1]
        assert a.r.truth == z[:48].tolist() and b.q.truth == other[:48].tolist()
        with pytest.raises(RuntimeError, match="order"):
            b.receive(679, 1)


@pytest.mark.parametrize("xtra,last,expected", [(1, 3, False), (2, 1, False), (2, 2, True)])
def test_filter_uses_two_disjoint_checks(monkeypatch, xtra, last, expected):
    y = [0] * 48
    c = policy.Cascade("FR", np.ones((48, 4)), [0] * 48, None, None)
    c.q.truth = y
    c.q.beta = object()
    c.r.visible.ready = c.q.visible.ready = True
    c.q.visible.warm = 28 + last
    c.r.visible.warm = 28

    def fit(x, y):
        assert len(x) == len(y) == 24
        return None

    def classify(beta, x):
        assert len(x) == 24
        return np.array([1] * int(beta is None) * xtra + [0] * (24 - int(beta is None) * xtra))

    monkeypatch.setattr(policy.hard, "ridge_fit", fit)
    monkeypatch.setattr(policy.hard, "ridge_pred", classify)
    c.authorize()
    assert c.enabled == expected
    c.r.visible.ready = False
    c.authorize()
    assert not c.enabled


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
    ref = dict(home=first["home"], knn=first["knn"], compare=first["baseline"])
    actual = policy.panel(policy.library(tmp_path), models, [(both, cuts)], 0, "all", 1337, ref)
    assert first == actual
