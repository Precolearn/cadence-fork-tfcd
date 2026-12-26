"""Receipt-only choices, two native interventions, and a floating point limit to vote invariance."""

import hashlib
import sys
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_issued_history as c
import issued_history_scores as s

from tfcd.artifacts import fixture


@pytest.fixture(scope="module")
def before_and_after():
    with TemporaryDirectory() as tmp:
        yield s.library(Path(tmp)), c.alternate(Path(tmp))


@pytest.mark.parametrize("seed", range(6))
def test_hidden_truth_cannot_change_the_current_choice(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(2, size=656).tolist()
    h = rng.integers(2, size=680).tolist()
    p = rng.integers(1, 6, size=680).tolist()
    y = [1] * 24 + a
    y[70:160] = [1 - v for v in y[70:160]]

    def play(truth):
        hist = s.Visible()
        issues = []
        for t in range(24, 680):
            z = hist.select(t, p[t], a[t - 24], h[t], 1 - h[t])
            if t >= 60:
                issues.append(z)
            hist.record(z == truth[t])
        on, bells, expected = s.shadow(None, truth, h, p, a)
        assert hist.ready == on and hist.bells == bells
        assert expected == issues
        assert min(hist.book.values(), default=0) >= -1
        return issues

    baseline = play(y)
    for j in (60, 61, 77, 78, 159, 160, 322, 679):
        assert play(y[:j] + [1 - v for v in y[j:]])[: j - 59] == baseline[: j - 59]


@pytest.mark.parametrize(
    ("ones", "right", "ok"),
    [(2, 36, False), (3, 24, True), (3, 23, False), (33, 36, True), (34, 36, False)],
)
def test_qualification_uses_all_36_settled_actions(ones, right, ok):
    h = s.Visible()
    for t in range(24, 60):
        v = int(t < 24 + ones)
        assert h.select(t, 3, v, 0, 1 - v) == 1 - v
        assert not h.ready
        h.record(int(t >= 24 + right))
    assert h.ready == ok and h.pending is None


def test_loss_is_personal_and_is_not_released_by_the_next_alarm():
    h = s.Visible()
    for t in range(24, 60):
        v = t % 2
        z = h.select(t, 4, v, 1, v)
        h.record(int(z == v))
    assert h.ready
    for t in range(60, 68):
        z = h.select(t, 4, 0, 1, 0)
        h.record(int(z == 1))
        assert z == int(t > 60)
    assert h.bells == [68] and h.book[4] == -1 and not h.local
    for t in range(68, 73):
        assert h.select(t, 4, 1, 0, 1) == 0
        h.record(1)
    assert sum(h.log) == 2
    assert h.select(73, 5, 0, 0, 0) == 0
    h.record(0)
    for t in (74, 75, 76):
        assert h.select(t, 4, 0, 0, 0) == 0
        h.record(0)
    assert sum(h.log) == 10 and h.book[4] == -1
    assert h.select(77, 5, 0, 0, 0) == 1


def test_same_digest_across_two_intervention_sites_and_protected_late_step(before_and_after):
    first, second = before_and_after
    models, x, y = fixture()
    m, x, y = models[0], x[0], y[0].astype(int)
    h0 = hashlib.sha256()
    p = [0] * 680
    # Use a fixed, balanced synthetic probe and a labelled warmup.
    a = [v % 2 for v in range(656)]
    y[24:60] = a[:36]
    got = s.run(first, m, x, y, p, a, "pair", h0)
    local = np.array([v[3] for v in got[1]])
    planned = s.shadow(x, y, local, p, a)[2]
    h1 = hashlib.sha256()
    records, end = c.replay(second, m, x, y, local, planned, h1)
    assert records[:, 4].tolist() == got[0] and end == got[2]
    assert h0.digest() == h1.digest()
    k = next(t for t in range(60, 680) if planned[t - 60] != local[t])
    refused = s.run(first, m, x, y, p, a, "pair", hashlib.sha256(), late=k)
    assert refused[0][:k] == got[0][:k]
    assert refused[0][k] == local[k] and got[0][k] != local[k]
    assert refused[4].pending is None and min(refused[4].book.values(), default=0) >= -1


def test_wrong_step_stale_stamp_and_safe_override(before_and_after):
    _, lib = before_and_after
    m, x, y = fixture()
    host = s.Host(lib, m[0], x[0], y[0])
    last = None
    for t in range(61):
        host.next(t, last, "late")
        last = host.frame[11]
    f = host.frame
    assert f[12] == 1 and f[11] == f[10]
    invoke = lib.tfcd_history_after
    assert invoke(host.addr[1], f, 60, 2) == -1
    assert invoke(host.addr[1], f, f[0], 1 - last) == -2
    f[13] -= 1
    assert invoke(host.addr[1], f, 60, 1 - last) == -2
    f[13] += 1
    assert invoke(host.addr[1], f, 60, 1 - last) == 0
    assert f[11] == last


def test_numerical_near_tie_is_outside_the_exact_equivalence(before_and_after):
    _, lib = before_and_after
    x = np.tile([0.0, 0.0, 0.0, 1.0], (680, 1))
    x[60:64] = [
        [0.705, 0.7092073039669008, 0.0, 0.0],
        [0.703, 0.7111898480715259, 0.0, 0.0],
        [0.702, 0.7121769443052759, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    y = np.zeros(680, int)
    y[60] = 1
    a, b, d = [(float(row[0]) - 0.70) / 0.30 for row in x[60:63]]
    assert Fraction(a) - Fraction(b) - Fraction(d) == Fraction(1, 2**59)
    assert a == b + d and a - b > d
    results = []
    model = fixture()[0][0]
    for z in ((1, 0, 0), (1, 1, 0)):
        host = s.Host(lib, model, x, y)
        last = None
        for t in range(64):
            host.next(t, last, "timely")
            if t in (60, 61, 62):
                assert lib.tfcd_history_after(host.addr[1], host.frame, t, z[t - 60]) == 0
            last = host.frame[11]
        results.append(host.frame[10])
    assert results == [0, 1]
