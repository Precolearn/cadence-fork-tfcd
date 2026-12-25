"""Separate a one-step clock intervention from a repeatedly applied choice."""

import sys
from pathlib import Path

import numpy as np
import pytest

from tfcd.artifacts import fixture
from tfcd.session import LIBRARY, AuditSession, native

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_expiry import Host, schedule, tally
from expiry_eval import MODES, branch_ok, early_ok, keep_local, step, trace
from expiry_scores import forks, route_record


@pytest.mark.parametrize("net", [-8, -1, 0, 1, 8])
@pytest.mark.parametrize("different", [False, True])
def test_only_past_local_lead_can_trigger_a_selective_fallback(net, different):
    assert [keep_local(name, net, different) for name in MODES] == [
        False,
        True,
        different,
        net > 0,
        net > 0 and different,
    ]
    with pytest.raises(ValueError):
        keep_local("oracle", net, different)


def test_expiry_is_at_seal_and_earlier_stamps_have_no_next_step_effect():
    m, x, y = fixture()
    s = AuditSession(m[0], guarded=True)
    for t in range(60):
        step(s, x[0], y[0], t, 10)
    before = s.checkpoint()
    clones = [AuditSession.restore(m[0], before) for _ in range(3)]
    early, on_time, late = [
        step(a, x[0], y[0], 60, lag) for a, lag in zip(clones, (9, 10, 11), strict=True)
    ]
    assert early_ok(on_time[0], early[0]) and branch_ok(on_time[0], late[0])
    assert not early[-1] and not on_time[-1] and late[-1]
    assert late[4] == on_time[3]
    for t in range(61, 103):
        assert step(clones[0], x[0], y[0], t, 10) == step(clones[1], x[0], y[0], t, 10)
    assert clones[0].checkpoint() == clones[1].checkpoint()


@pytest.mark.parametrize("mode", MODES)
def test_preview_and_split_call_agree_even_when_their_policies_change_history(mode):
    m, x, y = fixture()
    primary, steps, _ = trace(LIBRARY, m[1], x[1], y[1], mode)
    direct, records, _ = schedule(Host(native(LIBRARY), m[1], x[1], y[1]), mode)
    assert primary == direct and records == [s[0] for s in steps]
    labels = "".join(str(int(c)) for c in y[1])
    assert tally(direct, labels, True) == list(route_record(primary, labels, True))


def example():
    zeros = "0" * 680
    return dict(routes={"timely": [zeros] * 5}, pairs=[[0, 0] for _ in range(578)])


@pytest.mark.parametrize(("a", "b"), [(-1, 0), (0, -2), (1 << 43, 0), (0, 1 << 43), (0, 1), (1, 0)])
def test_invalid_fork_bit_masks_and_missing_fallback_are_rejected(a, b):
    item = example()
    item["pairs"][-1] = [a, b]
    with pytest.raises(RuntimeError):
        forks(item, "0" * 680, 1)


def test_same_issued_action_can_still_change_the_following_42nd_answer():
    item = example()
    item["pairs"][-1] = [1 << 42, 2]
    counts, witness = forks(item, "0" * 680, 9)
    assert witness == [9, 637, 42, 1, -1]
    assert counts["agree"] == [578, 0, -1, 1, 1, 0, 1, 0, 0]


def test_immediate_gain_cannot_hide_two_subsequent_losses():
    item = example()
    item["routes"]["timely"][2] = "0" * 60 + "1" + "0" * 619
    item["pairs"][0] = [7, 0]
    truth = "0" * 60 + "1" + "0" * 619
    counts, _ = forks(item, truth, 8)
    assert counts["tie"] == [1, 1, -2, 0, 1, 0, 1, 1, 0]


def test_current_truth_is_excluded_from_current_lead():
    m, x, y = fixture()
    altered = np.array(y[0])
    altered[90:] ^= 1
    a = trace(LIBRARY, m[0], x[0], y[0], "lead_diff")[1]
    b = trace(LIBRARY, m[0], x[0], altered, "lead_diff")[1]
    assert a[:91] == b[:91]
    assert a[91:] != b[91:]


def test_warmup_excluded_and_all_four_reversals_scored():
    y = "0" * 680
    route = ["0" * 680, "0" * 680, "0" * 680, "0" * 680, "1" * 680]
    assert route_record(route, y, True) == (620, 620, 620, [20] * 4)
