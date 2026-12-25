"""Recompute stakes, changes of reference, late corruptions, and causal action selection."""

import hashlib
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_frozen_alarm as verify
import frozen_alarm_eval as capture
import frozen_alarm_scores as study

ROOT = Path(__file__).resolve().parents[1]


def test_correction_only_replaces_the_discarded_shortcut():
    document = (ROOT / "research/FROZEN_ALARM_PROTOCOL.md").read_text()
    previous, extra = document.split("### 計算更正")
    passage, tail = extra.split("\n> ")[1].split("\n\n", 1)
    initial = previous + passage + "\n\n" + tail
    assert (
        hashlib.sha256(initial.encode()).hexdigest()
        == "87ca170978765569b39a3cd9cbc5e002212868a50580abd458bdb6965040e9b3"
    )
    assert hashlib.sha256(document.encode()).hexdigest() == capture.PLAN == verify.PLAN


@pytest.mark.parametrize("cut", [40, 61, 77])
@pytest.mark.parametrize("size", [1, 2, 5, 8])
def test_all_corruptions_including_changed_calibration(cut, size):
    rng = np.random.default_rng([432, cut, size])
    bank = rng.integers(0, 2, (120, size), dtype="u1")
    labels = rng.integers(0, 2, 120, dtype="u1")
    bank[:, 0] = labels ^ (rng.random(120) < (size + 3) / 25)
    got = study.flag(bank, labels, cut)
    assert got == verify.brute(bank, labels, cut)
    assert study.flag(bank, 1 - labels, cut) == [cut, -got[1], *got[2:]]


def test_earliest_error_of_each_kind_is_not_enough():
    errors = np.zeros((120, 1), dtype=bool)
    errors[60:] = True
    times = {}
    for k in (32, 59, 60, 66):
        probe = errors.copy()
        probe[k] = ~probe[k]
        times[k] = study.clock(probe, 0, 1)[0]
    assert times == {32: 72, 59: 71, 60: 73, 66: 74}
    assert study.extremes(errors)[2] == ((71, 74), (69, 72))


def test_disagreement_found_by_independent_verifier():
    rng = np.random.default_rng(794)
    x = rng.integers(0, 2, (120, 1))
    y = rng.integers(0, 2, 120)
    witness = [40, -1, 120, 120, 120, 120, 116, 120, 120, 120, 116, 72, 88, 120]
    assert study.flag(x, y, 40) == verify.brute(x, y, 40) == witness


@pytest.mark.parametrize("hits,orient", [(0, -1), (14, -1), (15, 0), (16, 0), (17, 0), (18, 1), (32, 1)])
def test_supported_direction_and_first_tie(hits, orient):
    assert study.orient(np.array([hits, 32 - hits])) == (0, orient)


def test_possible_abstention_counts_as_late():
    y = np.zeros(120, dtype=int)
    bank = np.zeros((120, 1), dtype=int)
    bank[:14] = 1
    record = study.flag(bank, y, 50)
    assert record[1] == 1 and record[4] < 92 and record[7] == 120
    report = study.measure([record] * 80)["protected"]
    assert report["timely"] == 80 and not report["always_timely"] and not report["passed"]


def test_final_receipt_cannot_change_a_decision():
    y = np.zeros(120, dtype=int)
    bank = np.zeros((120, 1), dtype=int)
    a = study.flag(bank, y, 43)
    y[-1] = 1
    assert study.flag(bank, y, 43) == a


@pytest.mark.parametrize("errors", [0, 1, 3, 6, 9])
def test_direct_fractions_and_one_vote_factor(errors):
    rng = np.random.default_rng([662, errors])
    bad = rng.integers(0, 10, 87) < errors
    answers = [120, 120]
    products = []
    for tick, lost in enumerate(bad, start=33):
        products.append(Fraction(1))
        factor = Fraction(2) if lost else Fraction(1, 2)
        products = [v * factor for v in products]
        total = sum(products) + (119 - tick)
        for j, bound in enumerate((80, 20)):
            if tick >= 40 and total >= 87 * bound and answers[j] == 120:
                answers[j] = tick
    assert list(study.crossings(bad)) == answers
    for k in range(len(bad)):
        copy = bad.copy()
        copy[k] = not copy[k]
        assert study.crossings(copy)[0] >= answers[1]


@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_no_route_before_the_report_is_visible(sign):
    q = np.ones(120, dtype=int)
    h = np.zeros_like(q)
    taken = study.decide(q, h, sign, 63, "toggle")
    assert not np.any(taken[:32])
    assert np.all(taken[32:63] == (sign > 0))
    assert np.all(taken[63:] == (sign < 0))
    assert not np.any(study.decide(q, h, sign, 63, "retreat")[63:])
    assert np.all(study.decide(q, h, sign, 63, "hold")[63:] == (sign > 0))


def test_every_choice_is_scored_against_physical_label():
    y = np.zeros(120, dtype="u1")
    bank = np.zeros((120, 1), dtype="u1")
    history = np.ones((3, 120, 2), dtype="u1")
    receipt = study.flag(bank, y, 60)
    result = study.moves(bank[:, 0], y, history, receipt)
    assert result == verify.route(bank[:, 0], y, history, receipt)
    assert result[0] == result[1]
    assert result[0][5] == 88 and result[2][5] == 76


def test_neighbor_equal_distances_favor_recent_history():
    x = np.ones((48, 4))
    y = np.zeros(48, dtype=int)
    y[-3:] = 1
    assert np.all(capture.nearest(x, y, x[:2]) == 1)
    assert np.all(verify.neighbor(x, y, x[:2]) == 1)


def test_c_replay_receives_unrotated_data_but_neighbors_get_rotated_rows():
    x = np.random.default_rng(741).normal(size=(680, 4))
    y = np.arange(680) % 2
    m = np.array([2.2, 4.4])
    _, data, _, _, _, last = verify.example((x, y), (x, y), m, 22, 0, np.ones(5))
    lead, prior = verify.balanced((x, y), 420200, 55)
    q, _ = verify.balanced((x, y), 420200, 56)
    replay = np.frombuffer(data, dtype="<f8", count=420 * 4, offset=16).reshape(-1, 4)
    assert np.array_equal(replay, lead[:420])
    assert np.array_equal(last, capture.nearest(lead[372:420][:, [2, 3, 0, 1]], prior[372:420], q[:120]))
    assert not np.array_equal(last, capture.nearest(lead[372:420], prior[372:420], q[:120]))


def test_panel_fingerprint_binds_methods_in_order():
    rng = np.random.default_rng(8531280)
    raw = []
    oracle = []
    for i in range(80):
        y = rng.integers(0, 2, 120, dtype="u1")
        k = 40 + i % 38
        data = [y[:, None], (1 - y)[:, None], np.zeros((120, 1), dtype="u1"), np.column_stack((y, 1 - y))]
        log = rng.integers(0, 2, (2, 3, 120, 2), dtype="u1")
        oracle.append((k, i, y, data, log))
        bank = np.pad(data[-1], ((0, 0), (0, 6)), constant_values=255)
        raw.append(
            np.concatenate(
                ([22 + i // 20, i % 20, k], y, *[z.ravel() for z in data[:3]], bank.ravel(), log.ravel())
            ).astype("u1")
        )
    assert study.layout(np.array(raw), 22) == verify.report(22, oracle)
