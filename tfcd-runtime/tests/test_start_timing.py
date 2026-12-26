"""Independent enumeration of legal entries and true chronological ledgers."""

import hashlib
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_start_timing as c
import start_timing_scores as s

from tfcd.artifacts import fixture


def brute(sequences):
    observed = {}
    for slots in product(*(range(len(v) + 1) for v in sequences)):
        key = tuple(sorted(r for r in slots if r))
        row = observed.setdefault(key, [0, 0, 0])
        row[0] += 1
        for stream, start in zip(sequences, slots, strict=True):
            if not start:
                continue
            row[1] += int(stream[start - 1] < 0)
            balance = 0
            for delta in stream[start - 1 :]:
                balance += delta
                if balance < 0:
                    break
            row[2] += balance
    return observed


@pytest.mark.parametrize("size", range(5))
def test_every_feasible_histogram(size):
    for lengths in product((1, 2, 3), repeat=size):
        seqs = [tuple(1 if (j + i) % 2 else -1 for j in range(n)) for i, n in enumerate(lengths)]
        for signature, (n, loss, total) in brute(seqs).items():
            slots = Counter(signature)
            assert c.multiplicity(lengths, slots) == n
            report = s.matched(dict(enumerate(seqs)), slots)
            assert report == c.control(seqs, slots)
            assert report["Q"] == [str(Fraction(loss, n)), str(Fraction(total, n))]


def test_each_person_can_only_start_once():
    answers = {0: [1, -1, 1], 1: [-1, 1]}
    compare = s.matched(answers, {2: 1, 3: 1})
    assert compare["Q"] == ["0", "2"]
    assert compare["repeat"] == ["1/2", "1"]
    with pytest.raises(RuntimeError, match="impossible"):
        s.matched(answers, {3: 2})


@pytest.mark.parametrize("n", range(1, 8))
def test_lock_never_uses_later_shadow_profit(n):
    for seq in product((-1, 1), repeat=n):
        for rank in range(n):
            assert tuple(c.settle(seq, rank)[:2]) == s.payoff(seq, rank + 1)
        for name in "AJWB":
            positions = [i for i in range(n) if s.allowed(name, seq[:i])]
            assert (positions[0] if positions else n) == c.position(name, np.asarray(seq))


def test_last_observation_must_be_settled():
    _, x, _ = fixture()
    trial = s.Start(x[0], np.arange(680), "W")
    trial.choose(0, 0, 1)
    with pytest.raises(RuntimeError, match="missing receipt"):
        trial.choose(1, 0, 1)
    with pytest.raises(RuntimeError, match="receipt order"):
        trial.receive(1, 0)
    trial.receive(0, 0)
    assert trial.initial == [0]


@pytest.mark.parametrize("rev", [True, False])
def test_foregrounds_agree_and_only_past_can_affect_actions(rev):
    models, x, y = fixture()
    who = np.arange(680) % 7
    labels = y[0].astype(int)
    if rev:
        labels[160:300] ^= 1
        labels[420:560] ^= 1
    with TemporaryDirectory() as path:
        a = s.library(Path(path))
        b = c.alternate(Path(path))
        before, after = hashlib.sha256(), hashlib.sha256()
        got = s.one(a, models[0], x[0], labels, who.tolist(), rev, before)
        assert c.inspect(b, models[0], x[0], labels, who, rev, after) == got
        assert before.digest() == after.digest()
        future = labels.copy()
        future[170:] ^= 1
        for name in "AJWB":

            def play(bits, arm=name):
                return s.issue(a, models[0], x[0], bits, s.Start(x[0], who, arm), hashlib.sha256())[0]

            assert play(future)[:171] == play(labels)[:171]
