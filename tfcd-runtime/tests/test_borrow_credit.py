"""Check the local floor for every possible raw reply and lock the untouched draw numbers."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import borrow_credit_eval as build
import borrow_credit_scores as policy
import check_borrow_credit as independent
import check_recipient
import recipient_eval


@pytest.mark.parametrize("rule", policy.METHODS)
@pytest.mark.parametrize("length", range(5))
def test_full_reply_tree(rule, length):
    for path in product(((3, False), (3, True), (6, False), (6, True)), repeat=length):
        clean, choices = policy.simulate(path, rule)
        branches = independent.branches(rule, path)
        assert branches[0] == tuple(choices)
        observed = []
        for i in range(clean + 1):
            cost, actions = policy.simulate(path, rule, i)
            assert cost == sum(fee for _, fee in actions)
            observed.append(tuple(actions))
            score = 0
            for (_, y), (take, _) in zip(path, actions, strict=True):
                score += take * (1 if y else -1)
                assert score >= 0
        assert Counter(observed) == Counter(branches)


@pytest.mark.parametrize("key", range(16))
def test_precheck_permission(key):
    for name in policy.METHODS:
        if name != "first":
            assert policy.permits(key, name) == independent.approved(key, name)
    assert policy.permits(key, "am") == (key in (3, 7, 11, 15))


def test_arbitrary_unseen_truth_cannot_change_first_question_or_skip():
    for known in product(((6, True), (3, False)), repeat=4):
        _, prefix = policy.simulate(known, "am")
        for key in (3, 6, 9, 15):
            _, a = policy.simulate((*known, (key, True)), "am")
            _, b = policy.simulate((*known, (key, False)), "am")
            assert a[:-1] == b[:-1] == prefix
            assert (a[-1][1] == 0) == (b[-1][1] == 0)
            if a[-1][1] == 0:
                assert a[-1] == b[-1] == (1, 0)


def test_after_conflicting_replies_no_further_double_check():
    path = ((3, True), (7, True), (3, False), (6, True))
    assert policy.simulate(path, "am", 2) == (4, [(0, 2), (1, 1), (1, 0), (1, 1)])
    # A silent error on a first H reply does not establish a disagreement.
    assert policy.simulate(path, "am", 1) == (5, [(0, 1), (1, 2), (1, 0), (1, 2)])


def test_first_singleton_is_not_a_second_confirmed_point():
    path = ((3, True), (6, False), (7, True), (3, False))
    assert policy.simulate(path, "am", 3) == (4, [(1, 2), (1, 1), (1, 1), (1, 0)])
    assert policy.simulate(path, "withdraw", 3) == (4, [(1, 2), (1, 1), (1, 1), (0, 0)])


@pytest.mark.parametrize(
    "origin,draws",
    [(0, range(249, 297)), (241, range(250, 298)), (240, range(248, 296)), (-24, range(9, 57))],
)
def test_no_overflow_or_misaligned_origin(origin, draws, tmp_path):
    with pytest.raises(RuntimeError, match="draw encoding"):
        recipient_eval.extract(None, tmp_path, draws, origin=origin)
    with pytest.raises(ValueError, match="draw"):
        check_recipient.reconstruct(tmp_path, None, draws, origin=origin)


def test_generated_selection_matches_real_draws(monkeypatch, tmp_path):
    source = tmp_path / "har.zip"
    digest = build.digest
    calls = []
    monkeypatch.setattr(build, "digest", lambda p: build.SOURCE if p == source else digest(p))

    def record(har, folder, draws, *, origin):
        calls.append((har, draws, origin))
        return b"", "dry-run"

    monkeypatch.setattr(build, "extract", record)
    out = tmp_path / "output"
    build.capture(source, out)
    assert calls == [(source, range(249, 297), 240)]
    trace = json.loads((out / "trace.json").read_bytes())
    assert trace["selection"]["draws"] == [[249, 272], [273, 296]]
    assert trace["selection"]["origin"] == 240
