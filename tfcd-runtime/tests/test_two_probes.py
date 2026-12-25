"""Time ordering, representativeness, error and action-ceiling controls for two probes."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_two_probes import compare_arms, decisions, expected_states
from quorum_eval import pack
from two_probes_eval import TRIALS, desired, probe_answers, routes, select, states


def test_wrong_action_decodes_the_other_old_answer_and_never_uses_holdout():
    zeros = np.zeros(680, dtype=int)
    asked = zeros.copy()
    asked[[1, 2, 65]] = 1
    correct = np.ones_like(zeros)
    correct[[0, 2, 65]] = 0
    row = {"queries": pack(asked), "actions": pack(zeros), "judgments": pack(correct)}
    assert select(row) == [1, 2]
    asked[2] = 0
    row["queries"] = pack(asked)
    with pytest.raises(ValueError, match="missing donor"):
        select(row)


def test_one_wrong_probe_sounds_for_eight_steps_only_with_single_confirmation():
    q = np.zeros(45, dtype=int)
    q[11::8] = 1
    q[7] = 1
    view = states(q)
    assert np.flatnonzero(view[0, 0]).tolist() == list(range(12, 20))
    assert not view[0, 1].any() and not view[1].any()
    assert np.array_equal(view, decisions(q))


def test_exact_first_joint_report_and_source_scope():
    q = np.zeros(58, dtype=int)
    q[7::8] = 1
    views = states(q)
    assert np.flatnonzero(views[0].all(axis=0))[0] == 16
    assert np.flatnonzero(views[1].all(axis=0))[0] == 24
    assert not views[1, 1, 23] and views[1, 0, 23]
    for j in range(7, len(q), 4):
        later = q.copy()
        later[j:] ^= 1
        assert np.array_equal(states(later)[:, :, : j + 5], views[:, :, : j + 5])


@pytest.mark.parametrize("case", TRIALS)
def test_alternate_world_never_supplies_the_answer_to_a_non_oracle_policy(case):
    rng = np.random.default_rng(36)
    bits = rng.integers(2, size=49)
    base = rng.integers(2, size=(6, len(bits)))
    truth = desired(len(bits), int(bits[1]), case)
    assert np.array_equal(truth, expected_states(bits, case))
    q, cost = probe_answers(bits, [0, 1], np.ones((len(bits), 5)), truth, case)
    assert cost == 72
    signals = states(q)
    assert np.array_equal(signals, decisions(q))
    out = routes(base, signals, bits)
    assert np.array_equal(out, compare_arms(base, bits, signals))
    assert np.array_equal(out[:-1], routes(base, signals, bits ^ 1)[:-1])
    assert np.array_equal(out[-1] == bits, (base[0] == bits) | (base[4] == bits))
    assert np.all(out[6, base[0] == base[4]] == base[0, base[0] == base[4]])


def test_receiver_change_does_not_imply_sender_change_and_conversely():
    v = np.zeros(80, dtype=int)
    x = np.ones((len(v), 5))

    def event(mode):
        flipped = desired(len(v), 0, mode)
        report, cost = probe_answers(v, [0, 1], x, flipped, mode)
        return states(report), flipped, cost

    unchanged = event("fixed")
    sender = event("sender")
    receiver = event("receiver")
    both = event("whole")
    assert np.array_equal(unchanged[0], receiver[0]) and np.array_equal(sender[0], both[0])
    assert np.array_equal(unchanged[1], sender[1]) and np.array_equal(receiver[1], both[1])
    assert sender[0][:, :, -1].all() and not receiver[0].any()
    assert unchanged[2] == sender[2] == receiver[2] == both[2]
