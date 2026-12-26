"""A score is determined by the act, a report may still lie, and the reference keeps learning."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_shadow_receipt as check
import shadow_receipt_scores as score


def exercise(stream, d, mode, fault=-1, mask=3, table=((0, 1), (1, 0))):
    z = np.array([list(map(int, stream))])
    c = np.ones_like(z, bool)
    truth = np.array(table, dtype=bool)[z]
    errors = np.zeros_like(truth)
    if fault >= 0:
        errors[0, fault] = [mask & 1, mask & 2]
    result = score.simulate(z, c, truth, errors, d, mode)
    oracle = check.small_run(z, c.astype(int), d, mode, np.array([table]), np.array([[fault, mask]]))
    assert np.array_equal(result, oracle)
    return result[:, 0].astype(int)


def test_first_possible_loss_follows_a_false_receipt_on_the_borrowed_step():
    h, b, a, mode, injected, local, receipt, paid, other, _ = exercise(
        "000001", 1, "twice", 4, 3, ((0, 0), (1, 0))
    )
    assert a.tolist() == [0, 1, 0, 1, 1, 1]
    assert mode.tolist() == [0, 0, 0, 0, 1, 0]
    assert receipt[4] == local[4] == 1 and injected[4] == 0
    assert h[5] == 1 and b[5] == 0
    assert sum(paid) == 0 and sum(other) == 1
    controlled = exercise("000001", 1, "spent", 4, 3, ((0, 0), (1, 0)))
    assert not controlled[3].any()
    assert np.array_equal(controlled[7], controlled[8])


@pytest.mark.parametrize(
    "mode,d,words,j,where",
    [
        ("spent", 4, "000100001111", 7, 0),
        ("paired", 4, "0011001100001111", 11, -1),
        ("paired", 1, "0001110101", 8, -1),
        ("spent", 1, "000011001", 6, 0),
    ],
)
def test_nonvacuous_and_restored_at_delivery(mode, d, words, j, where):
    h, b, a, g, fill, other, _, paid, base, bad = exercise(words, d, mode, where)
    assert j + d < len(words) and g[j] == (1 if mode == "spent" else 2)
    assert h[j] != a[j] and paid[j] > base[j]
    assert not bad.any() and np.all(paid >= base)
    assert np.array_equal(fill, other) and np.array_equal(h, b)


@pytest.mark.parametrize("mask", (1, 2, 3))
def test_unobserved_alternative_fails_when_only_one_action_report_is_flipped(mask):
    state = exercise("0011001100001111", 4, "paired", 11, mask)
    assert state[3, 11] == 2
    assert bool(state[4, 11] == state[5, 11]) == (mask == 3)


@pytest.mark.parametrize("mode", score.METHODS)
@pytest.mark.parametrize("lag", (1, 4))
def test_decision_already_sent_before_the_error_is_seen(mode, lag):
    seq = "0001000011110001110111011010010"
    normal = exercise(seq, lag, mode)
    for j in range(len(seq)):
        changed = exercise(seq, lag, mode, j)
        assert np.array_equal(normal[:4, : j + lag], changed[:4, : j + lag])
        assert np.array_equal(normal[9, : j + lag], changed[9, : j + lag])


@pytest.mark.parametrize("f,w", list(product(range(4), repeat=2)))
def test_all_available_and_absent_single_bit_decoders(f, w):
    for g, v, e in product(range(4), range(4), range(2)):
        counts = f, w, g, v, e
        inputs = np.array([[[f, w], [g, v]]])
        charge = min(f, w) + min(g, v) + e
        for shared, mode in [(False, "spent"), (True, "paired")]:
            target = check.transfer(counts, shared)
            prediction = int(
                score.decide(
                    mode, np.array([False]), np.array([True]), inputs, np.array([charge]), np.array([0])
                )[0]
            )
            if target is None:
                assert prediction == 0
            elif target[0]:
                assert bool(prediction) == bool(target[1])


def test_conflict_cannot_be_treated_as_stable_when_the_environment_changes():
    # All four actions had the same key but the necessary answer changed twice.
    z = np.zeros((1, 6), int)
    c = np.ones((1, 6), bool)
    label = np.array([[0, 0, 1, 1, 1, 1]])
    truth = label[:, :, None] == np.arange(2)
    raw = score.simulate(z, c, truth, np.zeros_like(truth), 1, "label")
    assert raw[-1, 0].tolist() == [0, 0, 0, 0, 1, 1]
    assert not raw[3, 0, 4:].any()
    assert score.contradiction(z, label).all()


def test_separate_failure_account_and_unique_inversion():
    assert check.laws() == score.logic()
    source = score.ROOT / "research/evidence/shadow-receipt.json"
    table = json.loads(source.read_bytes())
    assert table["support"] == check.laws()
    assert score.PLAN == check.PLAN == table["protocol"]
    assert score.PARENT == check.PARENT == table["parent"]
    assert len(table["finite"]) == 24
    for key, item in table["finite"].items():
        mode, d, group = key.split("-")
        stat = item["values"]
        assert not stat["invalid_switch"]
        if mode == "spent" or (mode != "twice" and group != "single"):
            assert stat["steps_lost"] == stat["mismatch"] == stat["different"] == 0
        if d == "4":
            assert not stat["loan"]
    for panel in table["panels"].values():
        for name, cases in panel["panels"].items():
            for row in cases.values():
                stat = row["values"]
                assert stat["paths"] == panel["count"]
                assert stat["gain"] == stat["steps_won"] - stat["steps_lost"]
                assert stat["ends"] <= stat["prefix"] <= stat["harm"]
                if name.endswith("-label"):
                    assert stat["mismatch"] == stat["different"] == 0
                if name.startswith("exact-"):
                    assert stat["loan"] == 0
