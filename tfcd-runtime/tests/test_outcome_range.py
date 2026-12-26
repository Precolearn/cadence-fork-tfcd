"""Live ledger checks, causal prefix tests, deliberate defects and a moving-H witness."""

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_outcome_range as check
import outcome_range_scores as score


@pytest.mark.parametrize("rule", score.CONTRACTS)
@pytest.mark.parametrize("budget", range(2))
@pytest.mark.parametrize("w", (3, 8))
def test_attainable_extremes_for_every_histogram(rule, budget, w):
    lots = [row for row in product(range(w + 1), repeat=4) if sum(row) <= w]
    p = np.array(
        [[i for i, x in enumerate(row) for _ in range(x)] + [4] * (w - sum(row)) for row in lots]
    )
    right = p % 2 == 1
    a, b = score.bounds(rule, p >= 2, right, p != 4)
    c, d = score.bounds(rule, p >= 2, ~right, p != 4)
    lo, hi = score.extrema(a, b, a - c, d - b, budget)
    key = np.array(lots) @ np.array([1, 9, 81, 729])
    assert np.array_equal(np.stack((lo, hi), 1), check.catalog(rule, budget)[key])


def test_gaps_are_not_filled():
    assert check.support([(0, 0), (0, 0), (0, 0)], "unique", 1) == {1, 3}
    assert check.support([(0, 0), (0, 0), (1, 1)], "atleast", 1) == {0, 1, 2, 3}


def case(delay, steps=36):
    # Three past failures on orthogonal inputs, then a new point used again at receipt.
    x = np.tile(np.eye(4)[0], (1, steps, 1))
    c = np.zeros((1, steps), bool)
    result = np.zeros((1, steps), bool)
    j = 24 - delay
    c[0, j - 2 : j + 1] = True
    result[0, j - 2 : j + 1] = True
    x[0, j - 2 : j + 1] = np.eye(4)[1:]
    x[0, [24, 24 + delay]] = -np.eye(4)[0]
    c[0, [24, 24 + delay]] = True
    result[0, 24] = True
    return x, c, result


def audit_inputs(local, issued, heard, low, high, log, world, rule, delay, w=3):
    x, c, y = world
    n = c.shape[1]
    assert len(log) == max(n - delay, 0), "extent"
    for i, (j, a) in enumerate(log):
        assert j == i and np.array_equal(a, issued[:, i]), "receipt owner"
        assert np.array_equal(heard[:, i], a == y[:, j]), "receipt bit"
    assert not heard[:, max(n - delay, 0) :].any(), "outside ledger"
    for t in range(n):
        last = t - delay
        for b in range(len(c)):
            scores = [0.0, 0.0]
            point = x[b, t] / np.linalg.norm(x[b, t])
            recent = []
            for j in range(max(0, last - 23), last + 1):
                dot = sum(point * x[b, j] / np.linalg.norm(x[b, j]))
                if dot > 0.7:
                    recent.append((-dot, j % 24, j))
            for neg, _, j in sorted(recent)[:3]:
                scores[int(issued[b, j])] += (-neg - 0.7) / 0.3 * (1 if heard[b, j] else -1)
            assert local[b, t] == (scores[1] > scores[0]), "memory"
            history = [
                (int(issued[b, j] != local[b, j]), int(heard[b, j]))
                for j in range(last + 1 - w, last + 1)
                if j >= 0 and c[b, j] != local[b, j]
            ]
            values = {0} if last + 1 < w else check.support(history, rule, 1)
            assert (low[b, t], high[b, t]) == (min(values), max(values)), "range"
            assert issued[b, t] == (c[b, t] if t >= 24 and min(values) > 0 else local[b, t]), "choice"


def launch(world, d, rule="atleast", w=3):
    x, c, y = world
    calls = []

    def receive(t, action):
        calls.append((t, action.copy()))
        return action == y[:, t]

    state = score.play(score.geometry(x, d), c, receive, d, rule, 1, w)
    return state, calls


@pytest.mark.parametrize("d", [1, 4])
@pytest.mark.parametrize("rule", score.CONTRACTS)
def test_paid_ledger_and_two_outcome_intervention(d, rule):
    original = case(d)
    x, c, y = original
    trace, calls = launch(original, d, rule)
    audit_inputs(*trace, calls, original, rule, d)
    h, a, r, lo, u = trace
    borrow = rule in ("atleast", "unique")
    assert bool(a[0, 24]) == borrow
    assert not h[0, 24] and not a[0, :24].any()
    if not borrow:
        assert not (h != a).any()
        return
    assert r[0, 24] and h[0, 24 + d] and h[0, 24 + d] == c[0, 24 + d]
    if d == 1 and rule == "atleast":
        assert lo[0, 24] == 1 and lo[0, 25] == 0 and u[0, 25] > 0

    # Under the weaker premise both actions may succeed at 24. Re-run H alone.
    def tied(j, act):
        return (act == y[:, j]) | (j == 24)

    alternate = score.play(score.geometry(x, d), c, tied, d, rule, 1, 3)
    assert all(np.array_equal(a, b) for a, b in zip(trace, alternate, strict=True))
    shadow = score.play(score.geometry(x, d), c, tied, d)[1]
    assert not shadow[0, 24 + d]

    def total(v):
        return np.count_nonzero((v == y) | (np.arange(len(y[0])) == 24))

    assert total(a) == total(shadow) - 1


@pytest.mark.parametrize("d", [1, 4])
@pytest.mark.parametrize(
    "fault,reason",
    [
        ("opposite", "receipt owner"),
        ("local", "receipt owner"),
        ("drop", "extent"),
        ("shift", "receipt owner"),
        ("fabricate", "receipt bit"),
        ("overwrite", "memory"),
        ("hide", "memory"),
        ("ignore", "range"),
        ("early", "range"),
        ("eager", "choice"),
    ],
)
def test_ledger_rejects_each_injected_fault_at_its_own_check(d, fault, reason):
    world = case(d)
    state, log = launch(world, d)
    h, a, r, lo, _ = state
    if fault == "opposite":
        log[1] = (1, ~log[1][1])
    if fault == "local":
        log[24] = (24, h[:, 24].copy())
    if fault == "drop":
        log.pop()
    if fault == "shift":
        log[0] = (1, log[0][1])
    if fault == "fabricate":
        r[0, 24] = False
    if fault == "overwrite":
        h[0, 24 + d] = False
    if fault == "hide":
        h[0, 24] = True
    if fault == "ignore":
        lo[0, 24] = 0
    if fault == "early":
        lo[0, 23] = 1
    if fault == "eager":
        a[0, -1] = not a[0, -1]
    with pytest.raises(AssertionError, match=reason):
        audit_inputs(*state, log, world, "atleast", d)


def compare_earlier(normal, output, cutoffs, d):
    for i, stop in enumerate(cutoffs):
        for which, (first, changed) in enumerate(zip(normal, output, strict=True)):
            end = max(0, stop - d) if which == 2 else stop
            assert np.array_equal(first[0, :end], changed[i, :end]), "causal prefix"


def shifted(d, w, source):
    base = case(d)
    original, _ = launch(base, d, w=w)
    n = base[0].shape[1]
    indices = np.arange(n)
    alt = [np.repeat(x, n, axis=0) for x in base]
    if source == 0:
        alt[0][indices, indices] = np.roll(alt[0][indices, indices], 1, axis=1)
    else:
        alt[source][indices, indices] ^= True
    order = np.random.default_rng(25123531).permutation(n)
    world = [v[order] for v in alt]
    other, _ = launch(world, d, w=w)
    return original, other, np.minimum(n, order + (d if source == 2 else 0))


@pytest.mark.parametrize("d,w,source", list(product((1, 4), (3, 8), range(3))))
def test_one_future_change_at_every_location(d, w, source):
    first, second, stops = shifted(d, w, source)
    compare_earlier(first, second, stops, d)
    i = np.flatnonzero(stops == 25)[0]
    second[1][i, 24] = ~first[1][0, 24]
    with pytest.raises(AssertionError, match="causal prefix"):
        compare_earlier(first, second, stops, d)


@pytest.mark.parametrize("d", [1, 4])
def test_decisions_do_not_depend_on_final_length(d):
    data = case(d)
    ref, _ = launch(data, d)
    for end in range(1, len(data[1][0])):
        shorter = [x[:, :end] for x in data]
        got, _ = launch(shorter, d)
        compare_earlier(ref, got, [end], d)
    got[1][0, 24] = ~got[1][0, 24]
    with pytest.raises(AssertionError, match="causal prefix"):
        compare_earlier(ref, got, [end], d)


@pytest.mark.parametrize("delay", (1, 4))
def test_logged_success_and_failure_both_follow_the_borrowed_action(delay):
    template = case(delay)
    batch = [np.repeat(t, 256, axis=0) for t in template]
    batch[2][:, 24:32] = np.array(list(product((0, 1), repeat=8)), bool)
    result, calls = launch(batch, delay)
    h, a, r, _, _ = result
    assert a[:, 24].all() and not h[:, 24].any()
    assert r[:, 24].sum() == 128
    assert np.array_equal(r[:, 24], h[:, 24 + delay])
    assert np.array_equal(calls[24][1], a[:, 24])
    a[:] = False
    assert calls[24][1].all()


def test_a_noncausal_or_a_changed_contract_can_alter_admission():
    observed = [(0, 1), (0, 0), (0, 0), (0, 0)]
    assert min(check.support(observed, "atleast", 1)) == 0
    assert min(check.support(observed[1:], "atleast", 1)) == 1
    assert max(check.support([(0, 1)] * 3, "unique", 1)) < 0


def test_archive_invariants():
    research = score.ROOT / "research"
    doc = json.loads((research / "evidence/outcome-range.json").read_bytes())
    assert (
        hashlib.sha256((research / "OUTCOME_RANGE_PROTOCOL.md").read_bytes()).hexdigest()
        == doc["protocol"]
        == score.PLAN
        == check.PLAN
    )
    assert (
        doc["previous"]
        == hashlib.sha256((research / "evidence/shared-return.json").read_bytes()).hexdigest()
    )
    assert doc["checks"] == score.count(doc["panels"])
    assert doc["worlds"] == list(score.KINDS)
    assert doc["columns"] == score.COLS == check.COLUMNS and doc["paired"] == score.PAIRED == check.PAIRS
    for p in doc["panels"].values():
        assert len(p["groups"]) == 32
        for key, group in p["groups"].items():
            assert len(group["cases"]) == 8
            for i, case_ in enumerate(group["cases"]):
                row = dict(zip(score.COLS, case_, strict=True))
                assert row["steps"] == 96 * p["count"] == row["lead"] + row["trail"] + row["unknown"]
                assert row["elected"] - row["H"] == row["wins"] - row["losses"]
                assert row["borrowed"] == row["wins"] + row["losses"]
                assert row["uncertain"] >= row["after_success"]
                if key.startswith(("free-", "atmost-")):
                    assert row["lead"] == row["borrowed"] == 0
                if key in score.CONTROLS:
                    for j, pair in enumerate(group["twins"][i]):
                        v = dict(zip(score.PAIRED, pair, strict=True))
                        assert v["same"] == row["elected"]
                        assert v["score"] == v["direct"] + v["indirect"] == v["same"] - v["alternate"]
                        assert v["direct"] == (row["wins"] if j else -row["losses"])
                        assert v["score"] >= 0 if j else v["score"] <= 0
