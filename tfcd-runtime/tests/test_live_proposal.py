"""Separate the realized proposal from a proposal recorded in another history."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_live_proposal as c
import live_proposal_scores as s

from tfcd.artifacts import fixture


@pytest.fixture(scope="module")
def libs():
    with TemporaryDirectory() as tmp:
        yield s.library(Path(tmp)), c.alternate(Path(tmp))


def test_cannot_cross_the_first_local_overdraft():
    home = np.zeros(7, int)
    ids = np.array([0, 1, 2, 3, 1, 1, 2])
    truth = np.array([0, 1, 1, 1, 0, 0, 1])
    issues = np.array([1, 1, 1, 0, 1, 1, 1])
    assert c.starts(issues, home, truth, ids) == [2, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="loan after lock"):
        c.starts(issues, home, truth, np.array([0, 0, 2, 3, 1, 1, 2]))


def test_two_person_counterexample_to_one_shared_ledger():
    # The third loan loses a second time for person B, although the shared balance is still -1.
    suggest = np.ones(3, int)
    local = np.zeros(3, int)
    truth = np.array([1, 0, 0])
    owners = np.array([0, 1, 1])
    group, _ = c.budget(suggest, truth, np.zeros_like(owners), local, suggest, True)
    individual, _ = c.budget(suggest, truth, owners, local, suggest, True)
    assert group.tolist() == [1, -1, -1]
    assert individual.tolist() == [1, -1, 0]


@pytest.mark.parametrize("bad", ["00" * 77, "00" * 79, "00" * 77 + "10", "00" * 77 + "80"])
def test_padding_and_width(bad):
    with pytest.raises(ValueError, match="width"):
        c.decode(bad, np.zeros(680, int))


@pytest.mark.parametrize("kind", s.MODES)
def test_two_native_paths_and_no_preview(libs, kind):
    pre, post = libs
    models, x, y = fixture()
    z = x[0]
    truth = y[0].astype(int)
    owners = np.arange(680) % 3
    h, k = c.comparators(z, truth)
    baseline, _ = c.replay(post, models[0], z, truth, h, None, hashlib.sha256())
    mark = hashlib.sha256()
    row = s.simulate(pre, models[0], z, truth, owners, kind, mark)
    result = s.row(row, baseline[:, 0], truth, owners, k)
    actions = c.decode(result["changes"], h)
    check = hashlib.sha256()
    realized, _ = c.replay(post, models[0], z, truth, h, actions, check)
    assert mark.digest() == check.digest()
    assert c.history(kind, realized, baseline, truth, h, owners, c.fit(z, truth), k) == result
    if kind.startswith("direct"):
        assert all(act in (a, b) for act, a, b in zip(*[q[60:] for q in row[:3]], strict=True))
    for t in (23, 59, 171):
        mutated = truth.copy()
        mutated[t:] ^= 1
        later = s.simulate(pre, models[0], z, mutated, owners, kind, hashlib.sha256())
        for left, right in zip(row[:3], later[:3], strict=True):
            assert left[: t + 1] == right[: t + 1]


def test_reject_illegal_substitution_after_budget():
    n = np.zeros((680, 5), int)
    truth = np.zeros(680, int)
    fake = n.copy()
    fake[66, 4] = 1
    with pytest.raises(ValueError, match="unjustified intervention"):
        c.history("direct", fake, n, truth, truth, truth, None, 620)


def test_row_pass_requires_coverage_and_rejects_personal_loss():
    vals = [620, 28, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1]
    assert not s.measure([dict(values=vals)], 620, 590)["passed"]
    vals[4:7] = [2, 1, 1]
    assert s.measure([dict(values=vals)], 620, 590)["passed"]
    vals[10] = 2
    assert not s.measure([dict(values=vals)], 620, 590)["passed"]
