"""Local learning must restart at every person, without using the next receipt."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_personal import replay, unpack
from personal_eval import METHODS, ballot, decisions, personal, segments
from quorum_eval import pack


def simulate(y, noise):
    x = np.zeros((len(y), 4))
    mask, answers, votes = ballot(y, noise)
    local, count, covered, missing = personal(x, mask, answers)
    choices = {"dual": np.ones_like(y), "matched": np.zeros_like(y)}
    result = decisions(local, count, covered, choices, mask, answers)
    assert np.array_equal(result, replay(x, answers, list(choices.values())))
    return dict(zip(METHODS, result, strict=True)), count, covered, missing, votes


def test_only_one_class_at_handover_and_an_unseen_second_class():
    y = np.zeros(40, dtype=int)
    y[20:] = 1
    policy, count, covered, missing, votes = simulate(y, np.ones((40, 5)))
    assert votes == 60 and not missing
    assert np.flatnonzero(count)[0] == 6
    assert count[13] == 4 and count[14] == 5
    assert np.flatnonzero(covered)[0] == 26
    assert policy["dual_start"][13:15].tolist() == [1, 0]
    assert policy["dual_covered"][25:27].tolist() == [1, 0]
    parts = segments(y, count)
    assert [int(a.sum()) for a in parts] == [40, 14, 26, 20, 8, 8]
    blank = np.zeros_like(y)
    group, _, enough, only, _ = simulate(blank, np.ones((40, 5)))
    assert only and not enough.any()
    assert not segments(blank, count)[-1].any()
    assert group["dual_covered"].all()


def test_last_unreturned_queries_are_charged_but_never_used():
    noise = np.ones((35, 5))
    noise[1::2, :2] = 0
    base = np.ones(35, dtype=int)
    alternate = base.copy()
    alternate[-4:] = 0
    before = simulate(base, noise)
    after = simulate(alternate, noise)
    assert before[-1] == after[-1] == 17 * 5
    assert before[-2] and after[-2]
    for name in METHODS:
        assert np.array_equal(before[0][name], after[0][name])
    cold = simulate(np.zeros(35, dtype=int), noise)
    assert cold[1][0] == 0 and not cold[0]["both"].any()
    assert not before[0]["local"][:6].any()


def test_one_bad_report_can_create_the_appearance_of_coverage():
    y = np.zeros(33, dtype=int)
    noise = np.ones((33, 5))
    noise[3, :3] = 0
    _, _, enough, _, _ = simulate(y, noise)
    assert enough[14] and not enough[13]
    assert not y.any()


def test_masked_replay_agrees_at_ties_and_after_both_evictions():
    rng = np.random.default_rng(111)
    x = rng.integers(-1, 2, (159, 4)).astype(float)
    x[:12] = 0
    y = rng.integers(2, size=len(x))
    mask, answers, _ = ballot(y, rng.random((len(x), 5)))
    local, count, ready, _ = personal(x, mask, answers)
    providers = {name: rng.integers(2, size=len(x)) for name in ("dual", "matched")}
    original = decisions(local, count, ready, providers, mask, answers)
    assert count[-1] > 64
    assert np.array_equal(original, replay(x, answers.astype(np.uint8), list(providers.values())))
    changed = answers.copy()
    changed[121] ^= 1
    later = replay(x, changed, list(providers.values()))
    assert np.array_equal(original[:, :126], later[:, :126])


def test_padded_bits_cannot_create_an_extra_choice():
    data = np.ones((11, 29), dtype=int)
    packed = pack(data)
    assert np.array_equal(unpack(packed, data.size).reshape(11, 29), data)
    with pytest.raises(ValueError, match="padding"):
        unpack("ff" * (len(packed) // 2), data.size)
